package qwen4

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unsafe"

	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/kfd"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/kernels"
)

type runArgs struct {
	Target, Cache, Rows, Barrier, Embedding, PLE, Logits, Scores, Selected, Ticks, Verify, Winners, Routes uint64
	Start, Count, Capacity, Stride, First, End, LogitFrom, AuxFrom                                         int32
	PriorState                                                                                             uint64
}
type residentKernels struct {
	forward, prefillSpan, contextKV, propose *kfd.Kernel
	verify                                   [9]*kfd.Kernel
}

type chunkKernels struct {
	begin, resume, factors, propagate *kfd.Kernel
	projectedFactors, projectedResume *kfd.Kernel
	projectedResident                 uint32
}

type projectionKernels struct {
	begin, resume, gemm, w4 *kfd.Kernel
	resident                uint32
	rowOffset               uint64
}

type GPU struct {
	residentKernels
	gws                               residentKernels
	chunks                            chunkKernels
	chunkResident                     uint32
	projection                        projectionKernels
	d                                 *kfd.Device
	q                                 *kfd.Queue
	done                              *kfd.Signal
	bandwidth, peak, rollback, repack *kfd.Kernel
	fp16Panel                         *kfd.Kernel
	blit, geometry                    *kfd.Kernel
	sparsePrefill                     *kfd.Kernel
	initGWS                           *kfd.Kernel
	hardwareVerifier                  bool
	gdnInputBytes, expertPadding      uint64
	shape                             [6]uint64
	groups, targetGroups, draftGroups uint32
}

func OpenGPU() (*GPU, error) {
	d, err := kfd.Open()
	if err != nil {
		return nil, err
	}
	g := &GPU{d: d, groups: uint32(d.Props["simd_count"] / max(1, d.Props["simd_per_cu"]))}
	p, err := d.LoadCodeObject(kernels.Qwen4)
	if err != nil {
		return nil, err
	}
	for name, out := range map[string]**kfd.Kernel{"qwen4_gws_init": &g.initGWS, "qwen4_sparse_prefill": &g.sparsePrefill, "qwen4_geometry": &g.geometry, "qwen4_repack": &g.repack, "qwen4_fp16_panel": &g.fp16Panel, "qwen4_rollback": &g.rollback, "qwen4_bw": &g.bandwidth, "qwen4_peak": &g.peak} {
		*out, err = p.KernelWithScratch(name)
		if err != nil {
			return nil, err
		}
	}
	// A grid barrier requires every workgroup to be resident. Each 256-thread
	// block places one wave on each of the four gfx906 SIMDs. Account for all
	// three register/LDS limits before enabling a second block per CU.
	residentGroups := func(k *kfd.Kernel) uint32 {
		if k.GroupSize <= 32<<10 && k.VGPRCount > 0 && k.VGPRCount <= 128 && k.SGPRCount > 0 && k.SGPRCount <= 128 && os.Getenv("QWEN4_SINGLE_BLOCK") == "" {
			return 2 * g.groups
		}
		return g.groups
	}
	loadResident := func(program *kfd.Program, entries *residentKernels) error {
		for name, dest := range map[string]**kfd.Kernel{
			"qwen4_forward": &entries.forward, "qwen4_prefill_span": &entries.prefillSpan,
			"qwen4_draft_context": &entries.contextKV, "qwen4_draft_propose": &entries.propose,
		} {
			k, err := program.KernelWithScratch(name)
			if err != nil {
				return err
			}
			*dest = k
		}
		return nil
	}
	if err := loadResident(p, &g.residentKernels); err != nil {
		return nil, err
	}
	g.targetGroups = min(residentGroups(g.forward), residentGroups(g.prefillSpan))
	g.draftGroups = min(residentGroups(g.contextKV), residentGroups(g.propose))
	b, err := d.LoadCodeObject(kernels.Blit)
	if err != nil {
		return nil, err
	}
	g.blit, err = b.KernelWithScratch("blit")
	if err != nil {
		return nil, err
	}
	scratch := max(g.forward.PrivateSize, g.prefillSpan.PrivateSize, g.sparsePrefill.PrivateSize, g.geometry.PrivateSize, g.blit.PrivateSize, g.contextKV.PrivateSize, g.propose.PrivateSize)
	if d.Props["num_gws"] != 0 {
		program, err := d.LoadCodeObject(kernels.Qwen4GWS)
		if err != nil {
			return nil, err
		}
		if err := loadResident(program, &g.gws); err != nil {
			return nil, err
		}
		for name, out := range map[string]**kfd.Kernel{
			"qwen4_project_w4": &g.projection.w4, "qwen4_projection_begin": &g.projection.begin, "qwen4_projection_resume": &g.projection.resume,
			"qwen4_chunk_begin": &g.chunks.begin, "qwen4_chunk_resume": &g.chunks.resume,
			"qwen4_projected_gdn_factors": &g.chunks.projectedFactors, "qwen4_projected_chunk_resume": &g.chunks.projectedResume,
			"qwen4_gdn_factors": &g.chunks.factors, "qwen4_gdn_propagate": &g.chunks.propagate,
		} {
			*out, err = program.KernelWithScratch(name)
			if err != nil {
				return nil, err
			}
			scratch = max(scratch, (*out).PrivateSize)
		}
		gemm, err := d.LoadCodeObject(kernels.Qwen4Projection)
		if err != nil {
			return nil, err
		}
		g.projection.gemm, err = gemm.KernelWithScratch("qwen4_projection_128")
		if err != nil {
			return nil, err
		}
		if g.projection.gemm.KernargSize != uint32(unsafe.Sizeof(projectionGEMMArgs{})) {
			return nil, fmt.Errorf("GDN GEMM ABI mismatch: kernel %d, host %d", g.projection.gemm.KernargSize, unsafe.Sizeof(projectionGEMMArgs{}))
		}
		scratch = max(scratch, g.projection.gemm.PrivateSize)
		g.projection.resident = min(residentGroups(g.projection.begin), residentGroups(g.projection.resume))
		g.chunkResident = min(residentGroups(g.chunks.begin), residentGroups(g.chunks.resume))
		g.chunks.projectedResident = residentGroups(g.chunks.projectedResume)
		g.targetGroups = min(g.targetGroups, residentGroups(g.gws.forward), residentGroups(g.gws.prefillSpan))
		g.draftGroups = min(g.draftGroups, residentGroups(g.gws.contextKV), residentGroups(g.gws.propose))
		scratch = max(scratch, g.gws.forward.PrivateSize, g.gws.prefillSpan.PrivateSize, g.gws.contextKV.PrivateSize, g.gws.propose.PrivateSize)
	}
	for _, variant := range []struct {
		width int
		code  []byte
		gws   bool
	}{
		{1, kernels.Qwen4Verify1, false}, {1, kernels.Qwen4Verify1GWS, true},
		{2, kernels.Qwen4Verify2, false}, {2, kernels.Qwen4Verify2GWS, true},
		{3, kernels.Qwen4Verify3, false}, {3, kernels.Qwen4Verify3GWS, true},
		{4, kernels.Qwen4Verify4, false}, {4, kernels.Qwen4Verify4GWS, true},
		{5, kernels.Qwen4Verify5, false}, {5, kernels.Qwen4Verify5GWS, true},
		{6, kernels.Qwen4Verify6, false}, {6, kernels.Qwen4Verify6GWS, true},
		{7, kernels.Qwen4Verify7, false}, {7, kernels.Qwen4Verify7GWS, true},
		{8, kernels.Qwen4Verify8, false}, {8, kernels.Qwen4Verify8GWS, true},
	} {
		if variant.gws && d.Props["num_gws"] == 0 {
			continue
		}
		width, code := variant.width, variant.code
		program, err := d.LoadCodeObject(code)
		if err != nil {
			return nil, fmt.Errorf("load %d-row verifier: %w", width, err)
		}
		kernel, err := program.KernelWithScratch("qwen4_forward")
		if err != nil {
			return nil, fmt.Errorf("load %d-row entry: %w", width, err)
		}
		if variant.gws {
			g.gws.verify[width] = kernel
		} else {
			g.verify[width] = kernel
		}
		// Every target entry uses the same barrier page and resident grid.
		g.targetGroups = min(g.targetGroups, residentGroups(kernel))
		scratch = max(scratch, kernel.PrivateSize)
	}
	g.q, err = d.NewQueueWithScratch(scratch)
	if err != nil {
		return nil, err
	}
	g.done = g.q.NewSignal()
	sizes, err := d.Alloc(4096, kfd.GTT)
	if err != nil {
		return nil, err
	}
	if err = dispatch(g, g.geometry, 1, &sizes.VA); err != nil {
		return nil, err
	}
	for i := range g.shape {
		g.shape[i] = binary.LittleEndian.Uint64(sizes.Bytes()[8*i:])
	}
	panelSize := binary.LittleEndian.Uint64(sizes.Bytes()[64:])
	panelOffset := binary.LittleEndian.Uint64(sizes.Bytes()[72:])
	if panelSize != draftPanelSize || panelOffset != draftPanelOffset {
		return nil, fmt.Errorf("draft vocabulary ABI mismatch: GPU panel size %d, offset %d", panelSize, panelOffset)
	}
	g.gdnInputBytes = binary.LittleEndian.Uint64(sizes.Bytes()[48:])
	g.expertPadding = binary.LittleEndian.Uint64(sizes.Bytes()[80:])
	g.projection.rowOffset = binary.LittleEndian.Uint64(sizes.Bytes()[56:])
	if g.projection.rowOffset == 0 || g.projection.rowOffset+gdnProjectionWidth*2 > g.shape[0] || g.gdnInputBytes == 0 || g.shape[3] != uint64(unsafe.Sizeof(runArgs{})) || g.shape[0] < 4*8192 || g.shape[4] != uint64(len(strings.Split(strings.TrimSpace(kernels.Qwen4LayerFields), "\n"))) {
		return nil, fmt.Errorf("Go/HIP ABI mismatch: %v", g.shape)
	}
	return g, nil
}
func (g *GPU) VerifierBarrier() string {
	if g.hardwareVerifier {
		return "GWS"
	}
	return "software"
}

func (g *GPU) Close() error        { return g.q.Destroy() }
func (g *GPU) Geometry() [6]uint64 { return g.shape }
func enqueue[T any](g *GPU, k *kfd.Kernel, groups uint32, arg *T) {
	g.q.Submit(&kfd.Dispatch{Kernel: k, Grid: [3]uint32{groups * 256, 1, 1}, Block: [3]uint16{256, 1, 1}, Args: unsafe.Pointer(arg), ArgSize: unsafe.Sizeof(*arg), Acquire: kfd.ScopeSystem, Release: kfd.ScopeSystem})
}
func submit[T any](g *GPU, k *kfd.Kernel, groups uint32, arg *T) {
	enqueue(g, k, groups, arg)
	g.done.Reset()
	g.q.SubmitBarrier(g.done, kfd.ScopeSystem)
}
func dispatch[T any](g *GPU, k *kfd.Kernel, groups uint32, arg *T) error {
	submit(g, k, groups, arg)
	return g.q.Wait(g.done, 10*time.Minute)
}
func (g *GPU) copy(src, dst, size uint64) error {
	if size == 0 {
		return nil
	}
	arg := [3]uint64{src, dst, size}
	return dispatch(g, g.blit, uint32((size+4095)/4096), &arg)
}

type promptSlot struct{ embedding, engram *kfd.Buffer }

type Engine struct {
	fp16DraftHead bool
	// FusedPrefill keeps the dense GDN projections inside the target span.
	FusedPrefill                            bool
	chunkedGDN                              bool
	promptSlots                             [2]promptSlot
	deviceTrace, deviceRoutes, deviceLogits *kfd.Buffer
	routeFile                               *os.File
	routeBuffer                             *kfd.Buffer
	routeWriter                             *json.Encoder
	winners                                 *kfd.Buffer
	deviceGreedy                            bool
	Progress                                func(int, int, time.Duration)
	verifyLog                               uint64
	prefix                                  prefixCache
	trace                                   *kfd.Buffer
	traceAll                                bool
	*GPU
	Model                     *Pack
	args                      runArgs
	tile                      int
	addr                      map[string]uint64
	embedding                 *os.File
	eng                       *Engram
	emb, ple, output, staging *kfd.Buffer
	recurrent, backup         *kfd.Buffer
	backupCache               uint64
	recurrentBytes            uint64
	History                   History
	Position                  int
	Draft                     draftArgs
	candidates                *kfd.Buffer
}

func (e *Engine) Close() error {
	if e.routeFile != nil {
		e.routeFile.Close()
	}
	if e.embedding != nil {
		e.embedding.Close()
	}
	if e.eng != nil {
		e.eng.Close()
	}
	return e.GPU.Close()
}

// Match the FP16 channel layout used by the target, draft and vocabulary kernels.
func panelShift(t Tensor) int32 {
	if len(t.Shape) == 3 {
		return 4
	}
	n, m := t.Shape[1], t.Shape[0]
	if m == Vocab {
		return 2
	}
	if n == 8192 && m == 256 || n >= 512 && m >= 1024 {
		return 6
	}
	if n >= 1024 && m <= 512 {
		return 0
	}
	if n >= 512 {
		return 2
	}
	return 3
}

// panelWeight matches the target matrices consumed by linear_panel.
func panelWeight(key string, t Tensor) bool {
	if t.File != "tensors.bin" || t.Format != "fp16" {
		return false
	}
	if len(t.Shape) == 3 && (strings.HasSuffix(key, ".experts.gate_up_proj") || strings.HasSuffix(key, ".experts.down_proj")) {
		return t.Shape[1]%64 == 0 && t.Shape[2]%32 == 0
	}
	if len(t.Shape) != 2 || t.Shape[0]%64 != 0 || t.Shape[1]%32 != 0 {
		return false
	}
	if key == "lm_head.weight" || key == "draft.lm_head.weight" {
		return true
	}
	if strings.HasPrefix(key, "draft.") {
		return strings.HasPrefix(key, "draft.layers.") || key == "draft.fc.weight" || key == "draft.candidate_selector.hidden_projection.weight"
	}
	if !strings.HasPrefix(key, "layers.") && !strings.HasPrefix(key, "hyper_connection_mixer.") {
		return false
	}
	for _, suffix := range []string{".input_mix_weight_down.weight", ".input_mix_weight_up.weight", ".ple.key_proj.weight", ".ple.value_proj.weight", ".mlp.gate.weight", ".mlp.shared_expert.gate_proj.weight", ".mlp.shared_expert.up_proj.weight", ".mlp.shared_expert.down_proj.weight", ".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight", ".linear_attn.out_proj.weight", ".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".self_attn.o_proj.weight", ".self_attn.indexer.index_qk_proj.weight"} {
		if strings.HasSuffix(key, suffix) {
			return true
		}
	}
	return false
}
func (e *Engine) loadWeights(dir string) error {
	f, err := os.Open(filepath.Join(dir, "tensors.bin"))
	if err != nil {
		return err
	}
	defer f.Close()
	var keys []string
	for k, t := range e.Model.Tensors {
		if t.File == "tensors.bin" && t.Format != "i64" && (k != "draft.lm_head.weight" || e.fp16DraftHead) {
			keys = append(keys, k)
		}
	}
	sort.Slice(keys, func(i, j int) bool { return e.Model.Tensors[keys[i]].Offset < e.Model.Tensors[keys[j]].Offset })
	// Upload one bounded chunk at a time. Transform weights directly into their final allocation.
	scratch, err := e.d.Alloc(16<<20, kfd.VRAM)
	if err != nil {
		return err
	}
	for len(keys) > 0 {
		begin := e.Model.Tensors[keys[0]].Offset
		var size, padding uint64
		count := 0
		for _, key := range keys {
			t := e.Model.Tensors[key]
			extra := e.weightPadding(t)
			end := uint64(t.Offset+t.Size-begin) + padding + extra
			if count != 0 && end > 1<<30 {
				break
			}
			padding += extra
			size = end
			count++
		}
		dst, err := e.d.Alloc(size, kfd.VRAM)
		if err != nil {
			return fmt.Errorf("weight %s: %w", keys[0], err)
		}
		padding = 0
		for _, key := range keys[:count] {
			t := e.Model.Tensors[key]
			addr := dst.VA + uint64(t.Offset-begin) + padding
			if err := e.uploadWeight(f, key, t, addr, scratch); err != nil {
				return fmt.Errorf("weight %s: %w", key, err)
			}
			e.addr[key] = addr
			padding += e.weightPadding(t)
		}
		keys = keys[count:]
	}
	return nil
}

func (e *Engine) weightPadding(t Tensor) uint64 {
	if t.Format == "w4g32" && len(t.Shape) == 3 {
		return uint64(t.Shape[0]) * e.expertPadding
	}
	return 0
}

func (e *Engine) uploadWeight(f *os.File, key string, t Tensor, dst uint64, scratch *kfd.Buffer) error {
	width := t.Shape[len(t.Shape)-1]
	rowBytes := uint64(width / 32 * 18)
	alignRows := 64
	var layout int32
	var kernel *kfd.Kernel
	switch {
	case t.Format == "w4g32" && len(t.Shape) == 3:
		kernel, layout, alignRows = e.repack, 1, t.Shape[1]
	case t.Format == "w4g32" && t.Shape[0] >= 64:
		kernel = e.repack
	case t.Format == "w4g32" && (strings.HasSuffix(key, ".linear_attn.in_proj_a.weight") || strings.HasSuffix(key, ".linear_attn.in_proj_b.weight")):
		kernel, layout, alignRows = e.repack, 2, 1
	case panelWeight(key, t):
		kernel, layout = e.fp16Panel, panelShift(t)
		rowBytes = uint64(width * 2)
	}

	chunk := e.staging.Size
	var unit uint64
	if kernel != nil {
		unit = rowBytes * uint64(alignRows)
		chunk = min(chunk, scratch.Size) / unit * unit
		if chunk == 0 {
			return fmt.Errorf("repack unit of %d bytes exceeds the upload buffer", unit)
		}
	}
	for off := uint64(0); off < uint64(t.Size); off += chunk {
		n := min(chunk, uint64(t.Size)-off)
		if _, err := f.ReadAt(e.staging.Bytes()[:n], t.Offset+int64(off)); err != nil {
			return err
		}
		if kernel == nil {
			if err := e.copy(e.staging.VA, dst+off, n); err != nil {
				return err
			}
			continue
		}
		if err := e.copy(e.staging.VA, scratch.VA, n); err != nil {
			return err
		}
		addr := dst + off
		if e.weightPadding(t) != 0 {
			addr += off / unit * e.expertPadding
		}
		args := struct {
			Src, Dst            uint64
			Rows, Width, Layout int32
		}{scratch.VA, addr, int32(n / rowBytes), int32(width), layout}
		if err := dispatch(e.GPU, kernel, e.groups*16, &args); err != nil {
			return err
		}
	}
	return nil
}

// KFD allocations use the low virtual address range. Dense matrix descriptors
// carry the G32 layout in the high bit. Expert and draft descriptors stay untagged.
func (e *Engine) matrixAddress(name string) uint64 {
	addr := e.addr[name]
	t := e.Model.Tensors[name]
	if addr != 0 && len(t.Shape) == 2 && t.Format == "w4g32" {
		return addr | (uint64(1) << 63)
	}
	return addr
}

func (e *Engine) descriptor(words []uint64) (uint64, error) {
	length := uint64(len(words) * 8)
	if length > e.staging.Size {
		return 0, fmt.Errorf("device descriptor exceeds staging capacity")
	}
	b, err := e.d.Alloc(length, kfd.VRAM)
	if err != nil {
		return 0, err
	}
	for j, v := range words {
		binary.LittleEndian.PutUint64(e.staging.Bytes()[8*j:], v)
	}
	if err = e.copy(e.staging.VA, b.VA, length); err != nil {
		return 0, err
	}
	return b.VA, nil
}

// Options selects the draft vocabulary projection at model load time.
type Options struct {
	FP16DraftHead bool
}

func New(dir string, capacity, tile, cacheBytes int) (*Engine, error) {
	return NewWithOptions(dir, capacity, tile, cacheBytes, Options{})
}

func NewWithOptions(dir string, capacity, tile, cacheBytes int, options Options) (*Engine, error) {
	if tile < 8 || tile > 7168 || capacity < tile || capacity > MaxContext {
		return nil, fmt.Errorf("invalid tile or context capacity")
	}
	p, err := ReadPack(dir)
	if err != nil {
		return nil, err
	}
	g, err := OpenGPU()
	if err != nil {
		return nil, err
	}
	e := &Engine{GPU: g, Model: p, fp16DraftHead: options.FP16DraftHead, tile: tile, addr: make(map[string]uint64), History: StartHistory()}
	ok := false
	defer func() {
		if !ok {
			e.Close()
		}
	}()
	// Reserving GWS updates the live queue. Do this before weights and caches
	// fill VRAM so the command processor can remap the ring.
	if g.gws.verify[2] != nil {
		if first, allocErr := g.q.AllocateGWS(); allocErr == nil && first == 0 {
			limit := g.targetGroups - 1
			if err = dispatch(g, g.initGWS, 1, &limit); err != nil {
				return nil, fmt.Errorf("initialize verifier barrier: %w", err)
			}
			// The counter is initialized for the target grid. A different draft
			// grid continues to use its independent software barrier.
			if g.draftGroups != g.targetGroups {
				g.gws.propose, g.gws.contextKV = g.propose, g.contextKV
			}
			g.residentKernels = g.gws
			g.hardwareVerifier = true
		}
	}
	e.embedding, err = os.Open(filepath.Join(dir, "embedding.bin"))
	if err != nil {
		return nil, err
	}
	e.eng, err = openEngram(dir, p, cacheBytes)
	if err != nil {
		return nil, err
	}
	e.staging, err = e.d.Alloc(16<<20, kfd.GTT)
	if err != nil {
		return nil, err
	}
	var words []uint64
	var allocationErr error
	alloc := func(n uint64, kind kfd.Kind) *kfd.Buffer {
		if allocationErr != nil {
			return &kfd.Buffer{}
		}
		var b *kfd.Buffer
		b, allocationErr = e.d.Alloc(n, kind)
		if allocationErr != nil {
			return &kfd.Buffer{}
		}
		return b
	}
	const state = 30 * 32 * 128 * 128 * 2
	const conv = 30 * 3 * 8192 * 2
	const pleTail = 9 * 8192 * 2
	e.recurrentBytes = state + conv + pleTail + 10*4*128*4
	e.recurrent = alloc(e.recurrentBytes, kfd.VRAM)
	e.backup = alloc(e.recurrentBytes, kfd.VRAM)
	base := e.recurrent.VA
	words = []uint64{base, base + state, base + state + conv}
	stride := (capacity + 3) / 4
	for i := 0; i < 10; i++ {
		words = append(words, alloc(uint64(stride)*4096, kfd.VRAM).VA, alloc(uint64(capacity)*32, kfd.VRAM).VA, alloc(uint64(stride)*256, kfd.VRAM).VA, base+state+conv+pleTail+uint64(i*4*128*4))
	}
	if uint64(len(words)*8) != g.shape[2] {
		return nil, fmt.Errorf("cache descriptor size mismatch")
	}
	cacheWords := words
	e.args.Rows = alloc(uint64(tile)*g.shape[0], kfd.VRAM).VA
	e.verifyLog = alloc(8*g.shape[5], kfd.VRAM).VA
	e.args.Barrier = alloc(4096, kfd.VRAM).VA
	e.emb = alloc(uint64(tile*Hidden*2), kfd.GTT)
	e.ple = alloc(uint64(tile*Hidden*2), kfd.GTT)
	e.promptSlots = [2]promptSlot{{e.emb, e.ple}, {alloc(uint64(tile*Hidden*2), kfd.GTT), alloc(uint64(tile*Hidden*2), kfd.GTT)}}
	e.winners = alloc(4096, kfd.GTT)
	e.output = alloc(uint64(8*Vocab*4), kfd.GTT)
	e.args.Embedding = e.emb.VA
	e.args.PLE = e.ple.VA
	e.deviceLogits = alloc(uint64(8*Vocab*4), kfd.VRAM)
	e.args.Logits = e.deviceLogits.VA
	// The GDN convolution and QSA index use this allocation at different times.
	scoreRows := min(tile, 256)
	if tile >= 128 {
		gdnFloats := tile * int(g.gdnInputBytes) / 4
		stride = max(stride, (gdnFloats+scoreRows-1)/scoreRows)
	}
	e.args.Scores = alloc(uint64(scoreRows*stride*4), kfd.VRAM).VA
	e.args.Selected = alloc(uint64(tile*512*4), kfd.VRAM).VA
	if profile := os.Getenv("QWEN4_PROFILE"); profile != "" {
		e.traceAll = profile == "all"
		e.trace = alloc(8192, kfd.GTT)
		e.deviceTrace = alloc(8192, kfd.VRAM)
		e.args.Ticks = e.deviceTrace.VA
	}
	if name := os.Getenv("QWEN4_ROUTE_TRACE"); name != "" {
		e.routeFile, err = os.Create(name)
		if err != nil {
			return nil, err
		}
		e.routeWriter = json.NewEncoder(e.routeFile)
		e.routeBuffer = alloc(uint64(tile*40*8), kfd.GTT)
		e.deviceRoutes = alloc(uint64(tile*40*8), kfd.VRAM)
		e.args.Routes = e.deviceRoutes.VA
	}
	e.args.End = 40
	e.args.Capacity = int32(capacity)
	e.args.Stride = int32(stride)
	if allocationErr != nil {
		return nil, allocationErr
	}
	// Reserve the full cache, row workspace and host mappings before streaming
	// weights. Adding them in one burst to an almost-full active gfx906 VM
	// caused a command-processor page fault on its next queue-ring read.
	if err = e.loadWeights(dir); err != nil {
		return nil, err
	}
	words = nil
	fields := fieldNames(kernels.Qwen4LayerFields)
	for i := 0; i < 41; i++ {
		for j, suffix := range fields {
			name := fmt.Sprintf("layers.%d.%s", i, suffix)
			needed := j < 15 || (i%4 == 3 && j >= 24 && j < 33) || (i%4 != 3 && j >= 15 && j < 24) || (i == 1 && j >= 33)
			if i == 40 {
				name = "hyper_connection_mixer." + strings.TrimPrefix(suffix, "attn_hyper_connection.")
				needed = j < 3
			}
			a := e.matrixAddress(name)
			if a == 0 && needed {
				return nil, fmt.Errorf("missing device tensor %s", name)
			}
			words = append(words, a)
		}
	}
	words = append(words, e.matrixAddress("lm_head.weight"))
	if uint64(len(words)*8) != g.shape[1] {
		return nil, fmt.Errorf("target descriptor size mismatch")
	}
	e.args.Target, err = e.descriptor(words)
	if err != nil {
		return nil, err
	}
	e.args.Cache, err = e.descriptor(cacheWords)
	if err != nil {
		return nil, err
	}
	// Both descriptors share the append-only KV. Each descriptor owns its
	// GDN state and its short history rings.
	for i := range cacheWords {
		if i < 3 || (i-3)%4 == 3 {
			cacheWords[i] = e.backup.VA + (cacheWords[i] - e.recurrent.VA)
		}
	}
	e.backupCache, err = e.descriptor(cacheWords)
	if err != nil {
		return nil, err
	}
	clear(e.staging.Bytes()[:4096])
	if err = e.copy(e.staging.VA, e.args.Barrier, 4096); err != nil {
		return nil, err
	}
	if err = e.initDraft(); err != nil {
		return nil, err
	}
	ok = true
	return e, nil
}
func (e *Engine) stage(h History, ids []int32, slot promptSlot, offset int) (History, error) {
	h, err := e.eng.Gather(h, ids, slot.engram.Bytes()[offset*Hidden*2:])
	if err != nil {
		return h, err
	}
	for i, id := range ids {
		dst := slot.embedding.Bytes()[(offset+i)*Hidden*2 : (offset+i+1)*Hidden*2]
		n, err := e.embedding.ReadAt(dst, int64(id)*Hidden*2)
		if err != nil {
			return h, err
		}
		if n != len(dst) {
			return h, io.ErrUnexpectedEOF
		}
	}
	return h, nil
}
func (e *Engine) target(ids []int32, logits int, anchorStaged bool, rowOffset int) error {
	slot := e.promptSlots[0]
	h, offset := e.History, 0
	if anchorStaged {
		h = h.advance(int64(ids[0]))
		offset = 1
	}
	if offset < len(ids) {
		var err error
		h, err = e.stage(h, ids[offset:], slot, offset)
		if err != nil {
			return err
		}
	}
	return e.targetStaged(ids, logits, h, slot, 0, rowOffset)
}
func (e *Engine) targetStaged(ids []int32, logits int, h History, slot promptSlot, auxFrom, rowOffset int) error {
	n := len(ids)
	if n < 1 || rowOffset < 0 || n > e.tile-rowOffset || logits < 0 || logits > min(n, 8) || auxFrom < 0 || auxFrom > n || e.Position+n > int(e.args.Capacity) {
		return fmt.Errorf("target tile out of bounds at %d (%d rows at offset %d, %d logits)", e.Position, n, rowOffset, logits)
	}
	var err error
	arg := e.args
	arg.Rows += uint64(rowOffset) * e.shape[0]
	arg.Embedding = slot.embedding.VA
	arg.PLE = slot.engram.VA
	arg.Start = int32(e.Position)
	arg.Count = int32(n)
	arg.LogitFrom = int32(n - logits)
	arg.AuxFrom = int32(auxFrom)
	if e.deviceGreedy {
		arg.Winners = e.winners.VA
	}
	if logits == n && n > 1 {
		arg.Verify = e.verifyLog
		arg.PriorState = e.recurrent.VA
		arg.Cache = e.backupCache
	}
	begin := time.Now()
	kernel := e.forward
	if logits == n && n < len(e.verify) && e.verify[n] != nil {
		kernel = e.verify[n]
	}
	if n >= 512 {
		err = e.prefillSpans(arg, ids)
	} else {
		err = dispatch(e.GPU, kernel, e.targetGroups, &arg)
	}
	if err != nil {
		return err
	}
	if e.trace != nil && (e.traceAll || e.Position < e.tile*2 || n <= 8 || e.Position%8192 == 0) {
		wall := time.Since(begin)
		if err = e.copy(e.deviceTrace.VA, e.trace.VA, 8192); err != nil {
			return err
		}
		e.reportTrace(n, wall, n >= 512 && logits == 0)
	}
	if logits > 0 && !e.deviceGreedy {
		if err = e.copy(e.deviceLogits.VA, e.output.VA, uint64(logits*Vocab*4)); err != nil {
			return err
		}
	}
	if e.routeWriter != nil {
		if err = e.copy(e.deviceRoutes.VA, e.routeBuffer.VA, uint64(n*40*8)); err != nil {
			return err
		}
		ids := e.routeBuffer.Bytes()
		var counts [40]int
		layers := len(counts)
		if n >= 512 && logits == 0 {
			layers--
		}
		for layer := range layers {
			var seen [256]bool
			for _, id := range ids[layer*n*8 : (layer+1)*n*8] {
				if !seen[id] {
					counts[layer]++
					seen[id] = true
				}
			}
		}
		if err = e.routeWriter.Encode(struct {
			Event                     string
			Position, Rows, LogitRows int
			Distinct                  [40]int
		}{"target", e.Position, n, logits, counts}); err != nil {
			return err
		}
	}
	if arg.PriorState != 0 {
		e.recurrent, e.backup = e.backup, e.recurrent
		e.args.Cache, e.backupCache = e.backupCache, e.args.Cache
	}
	e.Position += n
	e.History = h
	return nil
}

// EnableChunkedGDN selects 32-position GDN blocks for eligible prefill tiles.
// The packed convolution uses fifteen wave64s for each of 32 value heads.
func (e *Engine) EnableChunkedGDN() error {
	if !e.hardwareVerifier || e.targetGroups != 120 || e.chunkResident < e.targetGroups {
		return fmt.Errorf("32-position GDN chunks require a 120-workgroup hardware barrier")
	}
	e.chunkedGDN = true
	return nil
}

func (e *Engine) enqueueGDNChunk(arg *runArgs, factors *kfd.Kernel) {
	// A 512-thread block prepares a key head for its two value heads.
	groups := uint32(arg.Count/32) * 16
	e.q.Submit(&kfd.Dispatch{Kernel: factors, Grid: [3]uint32{groups * 512, 1, 1},
		Block: [3]uint16{512, 1, 1}, Args: unsafe.Pointer(arg), ArgSize: unsafe.Sizeof(*arg),
		Acquire: kfd.ScopeSystem, Release: kfd.ScopeSystem})
	enqueue(e.GPU, e.chunks.propagate, 32*4, arg)
}

func (e *Engine) prefillChunks(arg runArgs) error {
	span := e.chunks.begin
	for layer := int32(0); layer < 40; layer++ {
		arg.End = layer + 1
		if layer == 39 && arg.LogitFrom == arg.Count {
			return dispatch(e.GPU, span, e.targetGroups, &arg)
		}
		enqueue(e.GPU, span, e.targetGroups, &arg)
		arg.First = layer
		span = e.chunks.resume
		if layer%4 == 3 {
			enqueue(e.GPU, e.sparsePrefill, min(uint32(arg.Count)*2, e.groups*32), &arg)
		} else {
			e.enqueueGDNChunk(&arg, e.chunks.factors)
		}
	}
	return dispatch(e.GPU, span, e.targetGroups, &arg)
}

// Keep the three GDN layers, projections, MoE, and residuals in one span.
// Hand off only the selected KV reads to the independent sparse-attention grid.
func (e *Engine) prefillSpans(arg runArgs, ids []int32) error {
	if e.chunkedGDN && arg.Count >= 1024 && arg.Count%32 == 0 &&
		uint64(arg.Count)*e.gdnInputBytes <= 256*uint64(arg.Stride)*4 {
		if e.chunks.projectedResident >= e.targetGroups && e.canProjectGDN(arg) {
			return e.prefillProjections(arg, ids)
		}
		if e.Model.Version != 2 {
			return e.prefillChunks(arg)
		}
	}
	if !e.chunkedGDN && !e.FusedPrefill && e.canProjectGDN(arg) {
		return e.prefillProjections(arg, ids)
	}
	// Submit copies each argument block and orders GPU writes before the next
	// dispatch. The host consumes the tile only after the final span.
	for layer := int32(3); layer < 40; layer += 4 {
		arg.End = layer + 1
		if layer == 39 && arg.LogitFrom == arg.Count {
			return dispatch(e.GPU, e.prefillSpan, e.targetGroups, &arg)
		}
		enqueue(e.GPU, e.prefillSpan, e.targetGroups, &arg)
		arg.First = layer
		enqueue(e.GPU, e.sparsePrefill, min(uint32(arg.Count)*2, e.groups*32), &arg)
	}
	return dispatch(e.GPU, e.prefillSpan, e.targetGroups, &arg)
}

func (e *Engine) reportTrace(rows int, wall time.Duration, finalCacheOnly bool) {
	times := unsafe.Slice((*uint64)(e.trace.Ptr()), 600)
	var hc, gdn, qsa, fp, w4 uint64
	var stages [2][5]uint64
	var experts [2][4]uint64
	for i := 0; i < 40; i++ {
		t := times[i*6 : i*6+6]
		if i == 39 && finalCacheOnly {
			projected, stored := times[240+i*4], times[240+i*4+1]
			hc += t[1] - t[0]
			stages[1][0] += projected - t[1]
			stages[1][1] += stored - projected
			qsa += stored - t[1]
			continue
		}
		hc += t[1] - t[0] + t[3] - t[2] + t[5] - t[4]
		family := 0
		if i%4 == 3 {
			family = 1
		}
		start := t[1]
		for j := 0; j < 4; j++ {
			next := times[240+i*4+j]
			stages[family][j] += next - start
			start = next
		}
		stages[family][4] += t[2] - start
		if i%4 == 3 {
			qsa += t[2] - t[1]
		} else {
			gdn += t[2] - t[1]
		}
		precision := 0
		if i == 0 || i == 6 || i == 7 || i == 22 {
			precision = 1
			fp += t[4] - t[3]
		} else {
			w4 += t[4] - t[3]
		}
		start = t[3]
		for j := 0; j < 3; j++ {
			next := times[440+i*4+j]
			experts[precision][j] += next - start
			start = next
		}
		experts[precision][3] += t[4] - start
	}
	fmt.Fprintf(os.Stderr, "target start=%d rows=%d wall=%s ticks hc=%d gdn=%d qsa=%d fp16_moe=%d w4_moe=%d gdn_stages=%v qsa_stages=%v w4_stages=%v fp16_stages=%v\n", e.Position, rows, wall, hc, gdn, qsa, fp, w4, stages[0], stages[1], experts[0], experts[1])
}

type MemoryStats struct {
	VRAMUsedMiB, VRAMTotalMiB uint64
	EngramHits, EngramMisses  uint64
}

func (e *Engine) Memory() (MemoryStats, error) {
	free, err := e.d.FreeVRAM()
	if err != nil {
		return MemoryStats{}, err
	}
	total := e.d.VRAMBytes()
	return MemoryStats{(total - free) >> 20, total >> 20, e.eng.Hits, e.eng.Misses}, nil
}
