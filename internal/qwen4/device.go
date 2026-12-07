package qwen4

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unsafe"

	"inkling-2-mini/internal/kfd"
	"inkling-2-mini/kernels"
)

type runArgs struct {
	Target, Cache, Rows, Barrier, Embedding, PLE, Logits, Scores, Selected, Ticks, Verify, Winners uint64
	Start, Count, Capacity, Stride, First, End, LogitFrom                                          int32
}
type GPU struct {
	d                                 *kfd.Device
	q                                 *kfd.Queue
	done                              *kfd.Signal
	bandwidth, peak, rollback, repack *kfd.Kernel
	forward, blit, geometry           *kfd.Kernel
	contextKV, propose                *kfd.Kernel
	shape                             [6]uint64
	groups                            uint32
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
	for name, out := range map[string]**kfd.Kernel{"qwen4_forward": &g.forward, "qwen4_geometry": &g.geometry, "qwen4_repack": &g.repack, "qwen4_rollback": &g.rollback, "qwen4_bw": &g.bandwidth, "qwen4_peak": &g.peak, "qwen4_draft_context": &g.contextKV, "qwen4_draft_propose": &g.propose} {
		*out, err = p.KernelWithScratch(name)
		if err != nil {
			return nil, err
		}
	}
	b, err := d.LoadCodeObject(kernels.Blit)
	if err != nil {
		return nil, err
	}
	g.blit, err = b.KernelWithScratch("blit")
	if err != nil {
		return nil, err
	}
	g.q, err = d.NewQueueWithScratch(max(g.forward.PrivateSize, g.geometry.PrivateSize, g.blit.PrivateSize, g.contextKV.PrivateSize, g.propose.PrivateSize))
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
	if g.shape[3] != uint64(unsafe.Sizeof(runArgs{})) || g.shape[0] < 4*8192 || g.shape[4] != uint64(len(strings.Split(strings.TrimSpace(kernels.Qwen4LayerFields), "\n"))) {
		return nil, fmt.Errorf("Go/HIP ABI mismatch: %v", g.shape)
	}
	return g, nil
}
func (g *GPU) Close() error        { return g.q.Destroy() }
func (g *GPU) Geometry() [6]uint64 { return g.shape }
func dispatch[T any](g *GPU, k *kfd.Kernel, groups uint32, arg *T) error {
	g.q.Submit(&kfd.Dispatch{Kernel: k, Grid: [3]uint32{groups * 256, 1, 1}, Block: [3]uint16{256, 1, 1}, Args: unsafe.Pointer(arg), ArgSize: unsafe.Sizeof(*arg), Acquire: kfd.ScopeSystem, Release: kfd.ScopeSystem})
	g.done.Reset()
	g.q.SubmitBarrier(g.done, kfd.ScopeSystem)
	return g.q.Wait(g.done, 10*time.Minute)
}
func (g *GPU) copy(src, dst, size uint64) error {
	arg := [3]uint64{src, dst, size}
	return dispatch(g, g.blit, uint32((size+4095)/4096), &arg)
}

type Engine struct {
	winners      *kfd.Buffer
	deviceGreedy bool
	Progress     func(int, int, time.Duration)
	verifyLog    uint64
	prefix       prefixCache
	trace        *kfd.Buffer
	*GPU
	Model                     *Pack
	args                      runArgs
	tile                      int
	addr                      map[string]uint64
	embedding                 *os.File
	eng                       *Engram
	emb, ple, output, staging *kfd.Buffer
	recurrent, backup         *kfd.Buffer
	recurrentBytes            uint64
	History                   History
	Position                  int
	Draft                     draftArgs
	candidates                *kfd.Buffer
}

func (e *Engine) Close() error {
	if e.embedding != nil {
		e.embedding.Close()
	}
	if e.eng != nil {
		e.eng.Close()
	}
	return e.GPU.Close()
}
func (e *Engine) loadWeights(dir string) error {
	f, err := os.Open(filepath.Join(dir, "tensors.bin"))
	if err != nil {
		return err
	}
	defer f.Close()
	var keys []string
	for k, t := range e.Model.Tensors {
		if t.File == "tensors.bin" && t.Format != "i64" {
			keys = append(keys, k)
		}
	}
	sort.Slice(keys, func(i, j int) bool { return e.Model.Tensors[keys[i]].Offset < e.Model.Tensors[keys[j]].Offset })
	// Keep a tensor contiguous. Adjacent tensors share a KFD allocation.
	for len(keys) > 0 {
		begin := e.Model.Tensors[keys[0]].Offset
		count := 1
		for count < len(keys) {
			t := e.Model.Tensors[keys[count]]
			if t.Offset+t.Size-begin > 1<<30 {
				break
			}
			count++
		}
		last := e.Model.Tensors[keys[count-1]]
		size := uint64(last.Offset + last.Size - begin)
		dst, err := e.d.Alloc(size, kfd.VRAM)
		if err != nil {
			return fmt.Errorf("weight %s: %w", keys[0], err)
		}
		for off := uint64(0); off < size; {
			n := min(size-off, e.staging.Size)
			if _, err := f.ReadAt(e.staging.Bytes()[:n], begin+int64(off)); err != nil {
				return err
			}
			if err := e.copy(e.staging.VA, dst.VA+off, n); err != nil {
				return err
			}
			off += n
		}
		for _, key := range keys[:count] {
			e.addr[key] = dst.VA + uint64(e.Model.Tensors[key].Offset-begin)
		}
		keys = keys[count:]
	}
	// Reorder each 64-output panel on the device. Only one bounded transfer
	// buffer is needed while changing from the portable on-disk layout.
	scratch, err := e.d.Alloc(16<<20, kfd.VRAM)
	if err != nil {
		return err
	}
	for key, t := range e.Model.Tensors {
		if t.Format != "w4g32" {
			continue
		}
		width := t.Shape[len(t.Shape)-1]
		rowBytes := uint64(width / 32 * 18)
		rows := int(uint64(t.Size) / rowBytes)
		chunk := int(scratch.Size/rowBytes) / 64 * 64
		for first := 0; first < rows; first += chunk {
			count := min(chunk, rows-first)
			addr := e.addr[key] + uint64(first)*rowBytes
			args := struct {
				Src, Dst    uint64
				Rows, Width int32
			}{addr, scratch.VA, int32(count), int32(width)}
			if err = dispatch(e.GPU, e.repack, e.groups*16, &args); err != nil {
				return err
			}
			if err = e.copy(scratch.VA, addr, uint64(count)*rowBytes); err != nil {
				return err
			}
		}
	}
	return nil
}

func (e *Engine) descriptor(words []uint64) (uint64, error) {
	b, err := e.d.Alloc(uint64(len(words)*8), kfd.GTT)
	if err != nil {
		return 0, err
	}
	for j, v := range words {
		binary.LittleEndian.PutUint64(b.Bytes()[8*j:], v)
	}
	return b.VA, nil
}
func New(dir string, capacity, tile, cacheBytes int) (*Engine, error) {
	if tile < 8 || tile > 512 || capacity < tile || capacity > MaxContext {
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
	e := &Engine{GPU: g, Model: p, tile: tile, addr: make(map[string]uint64), History: StartHistory()}
	ok := false
	defer func() {
		if !ok {
			e.Close()
		}
	}()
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
	if err = e.loadWeights(dir); err != nil {
		return nil, err
	}
	var words []uint64
	fields := fieldNames(kernels.Qwen4LayerFields)
	for i := 0; i < 41; i++ {
		for j, suffix := range fields {
			name := fmt.Sprintf("layers.%d.%s", i, suffix)
			needed := j < 15 || (i%4 == 3 && j >= 24 && j < 33) || (i%4 != 3 && j >= 15 && j < 24) || (i == 1 && j >= 33)
			if i == 40 {
				name = "hyper_connection_mixer." + strings.TrimPrefix(suffix, "attn_hyper_connection.")
				needed = j < 3
			}
			a := e.addr[name]
			if a == 0 && needed {
				return nil, fmt.Errorf("missing device tensor %s", name)
			}
			words = append(words, a)
		}
	}
	words = append(words, e.addr["lm_head.weight"])
	if uint64(len(words)*8) != g.shape[1] {
		return nil, fmt.Errorf("target descriptor size mismatch")
	}
	e.args.Target, err = e.descriptor(words)
	if err != nil {
		return nil, err
	}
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
		words = append(words, alloc(uint64(capacity)*1024, kfd.VRAM).VA, alloc(uint64(capacity)*32, kfd.VRAM).VA, alloc(uint64(stride)*256, kfd.VRAM).VA, base+state+conv+pleTail+uint64(i*4*128*4))
	}
	if uint64(len(words)*8) != g.shape[2] {
		return nil, fmt.Errorf("cache descriptor size mismatch")
	}
	e.args.Cache, err = e.descriptor(words)
	if err != nil {
		return nil, err
	}
	e.args.Rows = alloc(uint64(tile)*g.shape[0], kfd.VRAM).VA
	e.verifyLog = alloc(8*g.shape[5], kfd.VRAM).VA
	e.args.Barrier = alloc(4096, kfd.VRAM).VA
	e.emb = alloc(uint64(tile*Hidden*2), kfd.GTT)
	e.ple = alloc(uint64(tile*Hidden*2), kfd.GTT)
	e.winners = alloc(4096, kfd.GTT)
	e.output = alloc(uint64(8*Vocab*4), kfd.GTT)
	e.args.Embedding = e.emb.VA
	e.args.PLE = e.ple.VA
	e.args.Logits = e.output.VA
	e.args.Scores = alloc(uint64(tile*stride*4), kfd.VRAM).VA
	e.args.Selected = alloc(uint64(tile*512*4), kfd.VRAM).VA
	if os.Getenv("QWEN4_PROFILE") != "" {
		e.trace = alloc(4096, kfd.GTT)
		e.args.Ticks = e.trace.VA
	}
	e.args.End = 40
	e.args.Capacity = int32(capacity)
	e.args.Stride = int32(stride)
	if allocationErr != nil {
		return nil, allocationErr
	}
	clear(e.staging.Bytes()[:16])
	if err = e.copy(e.staging.VA, e.args.Barrier, 16); err != nil {
		return nil, err
	}
	if err = e.initDraft(); err != nil {
		return nil, err
	}
	ok = true
	return e, nil
}
func (e *Engine) stage(ids []int32) (History, error) {
	h, err := e.eng.Gather(e.History, ids, e.ple.Bytes())
	if err != nil {
		return h, err
	}
	for i, id := range ids {
		dst := e.emb.Bytes()[i*Hidden*2 : (i+1)*Hidden*2]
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
func (e *Engine) target(ids []int32, logits int) error {
	n := len(ids)
	if n < 1 || n > e.tile || logits < 0 || logits > min(n, 8) || e.Position+n > int(e.args.Capacity) {
		return fmt.Errorf("target tile out of bounds at %d (%d rows, %d logits)", e.Position, n, logits)
	}
	h, err := e.stage(ids)
	if err != nil {
		return err
	}
	arg := e.args
	arg.Start = int32(e.Position)
	arg.Count = int32(n)
	arg.LogitFrom = int32(n - logits)
	if e.deviceGreedy {
		arg.Winners = e.winners.VA
	}
	if logits == n && n > 1 {
		arg.Verify = e.verifyLog
	}
	begin := time.Now()
	if err = dispatch(e.GPU, e.forward, e.groups, &arg); err != nil {
		return err
	}
	if e.trace != nil && (e.Position < e.tile*2 || n <= 8 || e.Position%8192 == 0) {
		e.reportTrace(n, time.Since(begin))
	}
	e.Position += n
	e.History = h
	return nil
}

func (e *Engine) reportTrace(rows int, wall time.Duration) {
	times := unsafe.Slice((*uint64)(e.trace.Ptr()), 240)
	var hc, gdn, qsa, fp, w4 uint64
	for i := 0; i < 40; i++ {
		t := times[i*6 : i*6+6]
		hc += t[1] - t[0] + t[3] - t[2] + t[5] - t[4]
		if i%4 == 3 {
			qsa += t[2] - t[1]
		} else {
			gdn += t[2] - t[1]
		}
		if i == 0 || i == 6 || i == 7 || i == 22 {
			fp += t[4] - t[3]
		} else {
			w4 += t[4] - t[3]
		}
	}
	fmt.Fprintf(os.Stderr, "target start=%d rows=%d wall=%s ticks hc=%d gdn=%d qsa=%d fp16_moe=%d w4_moe=%d\n", e.Position, rows, wall, hc, gdn, qsa, fp, w4)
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
