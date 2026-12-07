package qwen4

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"

	"time"
	"unsafe"

	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/kfd"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/model"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/sample"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/kernels"
)

type draftArgs struct {
	Model, Rows, Barrier, KV, Scales, Embedding, Logits, IDs uint64
	Start, Count, Anchor, VocabPanels                        int32
}

func (e *Engine) initDraft() error {
	var words []uint64
	names := []string{}
	for i := 0; i < 5; i++ {
		for _, field := range fieldNames(kernels.Qwen4DraftFields) {
			names = append(names, fmt.Sprintf("draft.layers.%d.%s", i, field))
		}
	}
	head := "lm_head.weight"
	if e.fp16DraftHead && e.Model.Version == 2 {
		head = "draft.lm_head.weight"
	}
	names = append(names, "draft.fc.weight", "draft.hidden_norm.weight", "draft.norm.weight", "draft.candidate_selector.hidden_projection.weight", "draft.candidate_selector.predecessor_codebook", "draft.candidate_selector.successor_codebook", head)
	for _, name := range names {
		v := e.matrixAddress(name)
		if v == 0 {
			return fmt.Errorf("missing draft tensor %s", name)
		}
		words = append(words, v)
	}
	model, err := e.descriptor(words)
	if err != nil {
		return err
	}
	kv, err := e.d.Alloc(5*2048*512, kfd.VRAM)
	if err != nil {
		return err
	}
	scales, err := e.d.Alloc(5*2048*8*2, kfd.VRAM)
	if err != nil {
		return err
	}
	lg, err := e.d.Alloc(7*Vocab*4, kfd.VRAM)
	if err != nil {
		return err
	}
	e.candidates, err = e.d.Alloc(draftBufferWords*4, kfd.GTT)
	if err != nil {
		return err
	}
	if os.Getenv("QWEN4_DRAFT_TRACE") != "" {
		e.candidates.Bytes()[64] = 1
	}
	flags, err := e.d.Alloc(4096, kfd.VRAM)
	if err != nil {
		return err
	}
	clear(e.staging.Bytes()[:4096])
	if err = e.copy(e.staging.VA, flags.VA, 4096); err != nil {
		return err
	}
	e.Draft = draftArgs{Model: model, Rows: e.args.Rows, Barrier: flags.VA, KV: kv.VA, Scales: scales.VA, Embedding: e.emb.VA, Logits: lg.VA, IDs: e.candidates.VA}
	return nil
}
func (e *Engine) install(start, from, count int) error {
	if count == 0 {
		return nil
	}
	a := e.Draft
	a.Start = int32(start + from)
	a.Count = int32(count)
	a.Rows += uint64(from) * e.shape[0]
	return dispatch(e.GPU, e.contextKV, e.draftGroups, &a)
}
func (e *Engine) draft(anchor int32, panels []int32) ([]int32, error) {
	// Only the anchor has a different embedding. Seven mask slots share one disk read.
	buf := e.emb.Bytes()
	for i, id := range []int32{anchor, 248077} {
		if _, err := e.embedding.ReadAt(buf[i*Hidden*2:(i+1)*Hidden*2], int64(id)*Hidden*2); err != nil {
			return nil, err
		}
	}
	for i := 2; i < 8; i++ {
		copy(buf[i*Hidden*2:], buf[Hidden*2:2*Hidden*2])
	}
	a := e.Draft
	a.Start = int32(e.Position)
	a.Count = 8
	a.Anchor = anchor
	a.VocabPanels = int32(len(panels))
	copy(unsafe.Slice((*int32)(e.candidates.Ptr()), draftBufferWords)[draftPanelOffset:], panels)
	// The draft reads embeddings. The target also needs the anchor's Engram row.
	submit(e.GPU, e.propose, e.draftGroups, &a)
	_, readErr := e.eng.Gather(e.History, []int32{anchor}, e.ple.Bytes())
	if err := e.q.Wait(e.done, 10*time.Minute); err != nil {
		return nil, err
	}
	if readErr != nil {
		return nil, readErr
	}
	ids := unsafe.Slice((*int32)(e.candidates.Ptr()), 8)
	if ids[0] != anchor {
		return nil, fmt.Errorf("DFlash2 anchor mismatch: have %d, want %d", ids[0], anchor)
	}
	out := append([]int32(nil), ids...)
	for _, id := range out {
		if id < 0 || id >= Vocab {
			return nil, fmt.Errorf("invalid DFlash2 proposal %v, numeric trace [nonfinite, maxabs, min, first] %v", out, unsafe.Slice((*float32)(unsafe.Pointer(uintptr(e.candidates.VA+128))), 40))
		}
	}
	return out, nil
}

// The GPU records seven sets of candidates and the best successor for each
// possible predecessor. A correction can reuse that path inside this request.
type draftLattice struct {
	tokens     [7][16]int32
	edges      [7][16]int32
	confidence [7][16]float32
	second     [7][16]int32
}

func (l *draftLattice) continuation(offset int, anchor int32) []int32 {
	// Keep at least four new proposals to amortize the target weight read.
	if offset < 1 || offset > 3 {
		return nil
	}
	rank := slices.Index(l.tokens[offset-1][:], anchor)
	if rank < 0 {
		return nil
	}
	ids := []int32{anchor}
	for t := offset; t < len(l.tokens); t++ {
		rank = int(l.edges[t][rank])
		if rank < 0 || rank >= 16 {
			return nil
		}
		id := l.tokens[t][rank]
		if id < 0 || id >= Vocab {
			return nil
		}
		ids = append(ids, id)
	}
	return ids
}

const draftKVBytes = 5 * 2048 * 512
const draftScaleBytes = 5 * 2048 * 8 * 2

type prefixCache struct {
	memory  *kfd.Buffer
	ids     []int32
	history History
	salt    string
	spec    bool
	logits  []float32
}

func (e *Engine) ResetCache() { e.Position = 0; e.History = StartHistory(); e.prefix.ids = nil }
func (e *Engine) copyPrefix(save bool, spec bool) error {
	if e.prefix.memory == nil {
		b, err := e.d.Alloc(e.recurrentBytes+draftKVBytes+draftScaleBytes, kfd.VRAM)
		if err != nil {
			return err
		}
		e.prefix.memory = b
	}
	transfer := func(live, saved, n uint64) error {
		if save {
			return e.copy(live, saved, n)
		}
		return e.copy(saved, live, n)
	}
	p := e.prefix.memory.VA
	if err := transfer(e.recurrent.VA, p, e.recurrentBytes); err != nil {
		return err
	}
	if spec {
		p += e.recurrentBytes
		if err := transfer(e.Draft.KV, p, draftKVBytes); err != nil {
			return err
		}
		return transfer(e.Draft.Scales, p+draftKVBytes, draftScaleBytes)
	}
	return nil
}
func (e *Engine) restorePrompt(req *model.Request, spec bool) (int, error) {
	p := &e.prefix
	if len(p.ids) == 0 || p.salt != req.Salt || p.spec != spec || len(req.Prompt) < len(p.ids) || !slices.Equal(p.ids, req.Prompt[:len(p.ids)]) {
		e.ResetCache()
		return 0, nil
	}
	if err := e.copyPrefix(false, spec); err != nil {
		return 0, err
	}
	e.Position = len(p.ids)
	e.History = p.history
	if e.Position == len(req.Prompt) {
		copy(e.logits(0), p.logits)
	}
	return e.Position, nil
}
func (e *Engine) rememberPrompt(req *model.Request, spec bool) error {
	if err := e.copyPrefix(true, spec); err != nil {
		return err
	}
	p := &e.prefix
	p.history = e.History
	p.salt = req.Salt
	p.spec = spec
	p.ids = append(p.ids[:0], req.Prompt...)
	p.logits = append(p.logits[:0], e.logits(0)...)
	return nil
}
func (e *Engine) logits(row int) []float32 {
	return unsafe.Slice((*float32)(e.output.Ptr()), 8*Vocab)[row*Vocab : (row+1)*Vocab]
}

// The disk worker stages the next prompt tile while the GPU processes the
// current tile. It owns the host row cache. Join it on every return path.
func (e *Engine) prefill(prompt []int32, start int, spec bool, res *model.Result, started time.Time) error {
	if start == len(prompt) {
		return nil
	}
	type prepared struct {
		history History
		err     error
	}
	ready := make(chan prepared, 1)
	slot := 0
	n := min(e.tile, len(prompt)-start)
	history, err := e.stage(e.History, prompt[start:start+n], e.promptSlots[slot], 0)
	if err != nil {
		return err
	}
	pending := false
	defer func() {
		if pending {
			<-ready
		}
	}()
	for {
		next := start + n
		nextCount := min(e.tile, len(prompt)-next)
		if nextCount > 0 {
			pending = true
			go func(h History, ids []int32, buf promptSlot) {
				final, err := e.stage(h, ids, buf, 0)
				ready <- prepared{final, err}
			}(history, prompt[next:next+nextCount], e.promptSlots[1-slot])
		}
		score := 0
		if next == len(prompt) {
			score = 1
		}
		auxFrom := n
		if spec {
			auxFrom = min(n, max(0, len(prompt)-2048-start))
		}
		if err = e.targetStaged(prompt[start:next], score, history, e.promptSlots[slot], auxFrom, 0); err != nil {
			return err
		}
		if auxFrom < n {
			if err = e.install(start, auxFrom, n-auxFrom); err != nil {
				return err
			}
			res.DraftWindowRows += n - auxFrom
		}
		if e.Progress != nil && (next/8192 != start/8192 || next == len(prompt)) {
			e.Progress(next, len(prompt), time.Since(started))
		}
		if !pending {
			return nil
		}
		tile := <-ready
		pending = false
		if tile.err != nil {
			return tile.err
		}
		start, n, slot, history = next, nextCount, 1-slot, tile.history
	}
}

func (e *Engine) Generate(req *model.Request, emit func(model.Step) bool) (*model.Result, error) {
	return e.generate(req, emit, true)
}
func (e *Engine) GenerateSerial(req *model.Request, emit func(model.Step) bool) (*model.Result, error) {
	return e.generate(req, emit, false)
}
func (e *Engine) generate(req *model.Request, emit func(model.Step) bool, spec bool) (*model.Result, error) {
	if len(req.Prompt) == 0 || req.MaxTokens < 0 || len(req.Prompt) > int(e.args.Capacity)-req.MaxTokens {
		return nil, fmt.Errorf("request exceeds context capacity or has empty input")
	}
	e.deviceGreedy = false
	res := &model.Result{PromptTokens: len(req.Prompt)}
	if e.routeWriter != nil {
		if err := e.routeWriter.Encode(struct {
			Event                   string
			Speculative             bool
			PromptTokens, MaxTokens int
			SharedDraftHead         bool `json:",omitempty"`
		}{"begin", spec, len(req.Prompt), req.MaxTokens, e.Model.Version == 2 && !e.fp16DraftHead}); err != nil {
			return nil, err
		}
	}
	seed := rand.Uint64()
	if req.Seed != nil {
		seed = *req.Seed
	}
	rng := rand.New(rand.NewPCG(seed, seed+1))
	state := sample.NewState(Vocab, req.Prompt)
	started := time.Now()
	hit, err := e.restorePrompt(req, spec)
	if err != nil {
		return nil, err
	}
	res.CachedTokens = hit
	if hit < len(req.Prompt) {
		e.prefix.ids = nil
	}
	if err = e.prefill(req.Prompt, hit, spec, res, started); err != nil {
		return nil, err
	}
	if hit < len(req.Prompt) {
		if err = e.rememberPrompt(req, spec); err != nil {
			return nil, err
		}
	}
	res.PrefillTime = time.Since(started)
	if req.MaxTokens == 0 {
		return res, nil
	}
	choose := func(row int) (model.Step, error) {
		if e.deviceGreedy {
			id := unsafe.Slice((*int32)(e.winners.Ptr()), 8)[row]
			if id < 0 || id >= Vocab {
				return model.Step{}, fmt.Errorf("invalid greedy result")
			}
			state.Observe(id)
			return model.Step{Token: id}, nil
		}
		lg := e.logits(row)
		if math.IsNaN(float64(lg[0])) || math.IsInf(float64(lg[0]), 0) {
			return model.Step{}, fmt.Errorf("nonfinite target logits at %d", e.Position)
		}
		if res.Output < req.MinTokens {
			if !req.IgnoreEOS {
				lg[248044] = float32(math.Inf(-1))
				lg[248046] = float32(math.Inf(-1))
			}
			for id := range req.StopTokens {
				if id >= 0 && id < Vocab {
					lg[id] = float32(math.Inf(-1))
				}
			}
		}
		sample.Penalize(lg, &req.Params, state)
		id := sample.Draw(lg, &req.Params, rng)
		if f := float64(lg[id]); math.IsInf(f, 0) || math.IsNaN(f) {
			return model.Step{}, fmt.Errorf("invalid selected logit at %d", e.Position)
		}
		st := model.Step{Token: id}
		if req.Logprobs >= 0 {
			st.LogProb, st.Top = sample.LogSoftmaxTop(lg, id, req.Logprobs)
		}
		state.Observe(id)
		return st, nil
	}
	first, err := choose(0)
	if err != nil {
		return nil, err
	}
	var vocab draftVocabulary
	if spec {
		vocab.init(req.Prompt)
	}
	deliver := func(st model.Step) bool {
		if res.Output >= req.MinTokens && !req.IgnoreEOS && (st.Token == 248044 || st.Token == 248046 || req.StopTokens[st.Token]) {
			res.Stopped = true
			res.StopToken = st.Token
			return false
		}
		if spec {
			vocab.observe(st.Token)
		}
		res.Output++
		return emit(st) && res.Output < req.MaxTokens
	}
	more := deliver(first)
	tick := time.Now()
	anchor := first.Token
	latticeStart := -1
	lattice := (*draftLattice)(unsafe.Pointer(uintptr(e.candidates.VA + 80*4)))
	var draftWall, verifyWall, restoreWall, contextWall time.Duration
	// Hold accepted target features until the next proposal reads the draft KV.
	pending := 0
	var policy verificationPolicy
	for more {
		start, h := e.Position, e.History
		stageStart := time.Now()
		ids := []int32{anchor}
		fresh := false
		draftRows := 0
		var confidence [7]float32
		if spec && req.MaxTokens-res.Output > 1 {
			var path []int32
			if latticeStart >= 0 {
				path = lattice.continuation(start-latticeStart, anchor)
			}
			if len(path) != 0 {
				res.DraftLatticeHits++
			} else {
				if pending > 0 {
					begin := time.Now()
					if err = e.install(start-pending, 0, pending); err != nil {
						return nil, err
					}
					elapsed := time.Since(begin)
					contextWall += elapsed
					stageStart = stageStart.Add(elapsed)
					pending = 0
				}
				panels := vocab.panels()
				path, err = e.draft(anchor, panels)
				if err != nil {
					return nil, err
				}
				draftRows = len(panels) * draftPanelSize
				if draftRows == 0 {
					draftRows = Vocab
					vocab.learn(lattice)
				}
				if e.routeWriter != nil {
					if err = e.routeWriter.Encode(struct {
						Event                 string
						Position              int
						Tokens, Edges, Second [7][16]int32
					}{"lattice", start, lattice.tokens, lattice.edges, lattice.second}); err != nil {
						return nil, err
					}
				}
				res.DraftLatticeBuilds++
				latticeStart, fresh = start, true
			}
			ids = path[:min(len(path), req.MaxTokens-res.Output)]
			confidence = lattice.pathConfidence(start-latticeStart, ids)
			ids = ids[:policy.width(confidence, len(ids), time.Since(stageStart), fresh)]
			res.Rounds++
			res.Verified += len(ids) - 1
		} else {
			// The last target step has no subsequent proposal.
			pending = 0
		}
		draftWall += time.Since(stageStart)
		stageStart = time.Now()
		p := &req.Params
		e.deviceGreedy = p.Greedy() && req.Logprobs < 0 && res.Output >= req.MinTokens && len(p.LogitBias) == 0 && len(p.AllowedTokens) == 0 && (p.RepetitionPenalty == 0 || p.RepetitionPenalty == 1) && p.FrequencyPenalty == 0 && p.PresencePenalty == 0
		// A reused path ends within the original eight-row proposal. Append
		// after the accepted rows and overwrite the rejected features.
		if err = e.target(ids, len(ids), fresh, pending); err != nil {
			return nil, err
		}
		verifiedTime := time.Since(stageStart)
		verifyWall += verifiedTime
		if spec {
			policy.observeCost(len(ids), verifiedTime)
		}
		acceptedInputs := 0
		for j := range ids {
			st, err := choose(j)
			if err != nil {
				return nil, err
			}
			anchor = st.Token
			acceptedInputs = j + 1
			match := j+1 < len(ids) && st.Token == ids[j+1]
			if spec && j+1 < len(ids) {
				policy.observeEdge(confidence[j], match, fresh, j)
			}
			if match {
				res.Accepted++
			}
			more = deliver(st)
			if !more || !match {
				break
			}
		}
		if e.routeWriter != nil {
			if err = e.routeWriter.Encode(struct {
				Event                                             string
				Position, VerifiedInputs, AdmittedInputs, Emitted int
				FreshDraft                                        bool
				DraftVocabRows                                    int `json:",omitempty"`
			}{"round", start, len(ids), acceptedInputs, res.Output, fresh, draftRows}); err != nil {
				return nil, err
			}
		}
		if more && spec {
			stageStart = time.Now()
			if acceptedInputs < len(ids) {
				args := struct {
					Cache, Snapshot, Log uint64
					Start, Count         int32
				}{e.args.Cache, e.backup.VA, e.verifyLog, int32(start), int32(acceptedInputs)}
				if err = dispatch(e.GPU, e.rollback, e.groups*8, &args); err != nil {
					return nil, err
				}
				e.Position = start + acceptedInputs
				e.History = h
				for _, id := range ids[:acceptedInputs] {
					e.History = e.History.advance(int64(id))
				}
			}
			restoreWall += time.Since(stageStart)
			pending += acceptedInputs
		}
	}
	res.DecodeTime = time.Since(tick)
	if e.trace != nil {
		fmt.Fprintf(os.Stderr, "decode stages draft_snapshot=%s target=%s rollback=%s context=%s\n", draftWall, verifyWall, restoreWall, contextWall)
	}
	if e.routeWriter != nil {
		if err = e.routeWriter.Encode(struct {
			Event                    string
			Output, Accepted, Rounds int
		}{"end", res.Output, res.Accepted, res.Rounds}); err != nil {
			return nil, err
		}
	}
	return res, nil
}
