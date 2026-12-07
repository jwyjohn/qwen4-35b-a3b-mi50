package qwen4

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"

	"time"
	"unsafe"

	"inkling-2-mini/internal/kfd"
	"inkling-2-mini/internal/model"
	"inkling-2-mini/internal/sample"
	"inkling-2-mini/kernels"
)

type draftArgs struct {
	Model, Rows, Barrier, KV, Scales, Embedding, Logits, IDs uint64
	Start, Count, Anchor                                     int32
}

func (e *Engine) initDraft() error {
	var words []uint64
	names := []string{}
	for i := 0; i < 5; i++ {
		for _, field := range fieldNames(kernels.Qwen4DraftFields) {
			names = append(names, fmt.Sprintf("draft.layers.%d.%s", i, field))
		}
	}
	names = append(names, "draft.fc.weight", "draft.hidden_norm.weight", "draft.norm.weight", "draft.candidate_selector.hidden_projection.weight", "draft.candidate_selector.predecessor_codebook", "draft.candidate_selector.successor_codebook", "lm_head.weight")
	for _, name := range names {
		v := e.addr[name]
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
	e.candidates, err = e.d.Alloc(4096, kfd.GTT)
	if err != nil {
		return err
	}
	if os.Getenv("QWEN4_DRAFT_TRACE") != "" {
		e.candidates.Bytes()[64] = 1
	}
	e.Draft = draftArgs{Model: model, Rows: e.args.Rows, Barrier: e.args.Barrier, KV: kv.VA, Scales: scales.VA, Embedding: e.emb.VA, Logits: lg.VA, IDs: e.candidates.VA}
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
	return dispatch(e.GPU, e.contextKV, e.groups, &a)
}
func (e *Engine) draft(anchor int32) ([]int32, error) {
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
	if err := dispatch(e.GPU, e.propose, e.groups, &a); err != nil {
		return nil, err
	}
	ids := unsafe.Slice((*int32)(e.candidates.Ptr()), 8)
	out := append([]int32(nil), ids...)
	for _, id := range out {
		if id < 0 || id >= Vocab {
			return nil, fmt.Errorf("invalid DFlash2 proposal %v, numeric trace [nonfinite, maxabs, min, first] %v", out, unsafe.Slice((*float32)(unsafe.Pointer(uintptr(e.candidates.VA+128))), 40))
		}
	}
	return out, nil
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
	for start := hit; start < len(req.Prompt); {
		n := min(e.tile, len(req.Prompt)-start)
		score := 0
		if start+n == len(req.Prompt) {
			score = 1
		}
		if err := e.target(req.Prompt[start:start+n], score); err != nil {
			return nil, err
		}
		if spec {
			from := max(0, len(req.Prompt)-2048-start)
			if from < n {
				if err := e.install(start, from, n-from); err != nil {
					return nil, err
				}
				res.DraftWindowRows += n - from
			}
		}
		start += n
		if e.Progress != nil && (start/8192 != (start-n)/8192 || start == len(req.Prompt)) {
			e.Progress(start, len(req.Prompt), time.Since(started))
		}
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
	deliver := func(st model.Step) bool {
		if res.Output >= req.MinTokens && !req.IgnoreEOS && (st.Token == 248044 || st.Token == 248046 || req.StopTokens[st.Token]) {
			res.Stopped = true
			res.StopToken = st.Token
			return false
		}
		res.Output++
		return emit(st) && res.Output < req.MaxTokens
	}
	more := deliver(first)
	tick := time.Now()
	anchor := first.Token
	for more {
		start, h := e.Position, e.History
		ids := []int32{anchor}
		if spec && req.MaxTokens-res.Output > 1 {
			ids, err = e.draft(anchor)
			if err != nil {
				return nil, err
			}
			ids = ids[:min(8, req.MaxTokens-res.Output)]
			if err = e.copy(e.recurrent.VA, e.backup.VA, e.recurrentBytes); err != nil {
				return nil, err
			}
			res.Rounds++
			res.Verified += len(ids) - 1
		}
		p := &req.Params
		e.deviceGreedy = p.Greedy() && req.Logprobs < 0 && res.Output >= req.MinTokens && len(p.LogitBias) == 0 && len(p.AllowedTokens) == 0 && (p.RepetitionPenalty == 0 || p.RepetitionPenalty == 1) && p.FrequencyPenalty == 0 && p.PresencePenalty == 0
		if err = e.target(ids, len(ids)); err != nil {
			return nil, err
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
			if match {
				res.Accepted++
			}
			more = deliver(st)
			if !more || !match {
				break
			}
		}
		if more && spec {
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
			if err = e.install(start, 0, acceptedInputs); err != nil {
				return nil, err
			}
		}
	}
	res.DecodeTime = time.Since(tick)
	return res, nil
}
