package qwen4

import (
	"slices"
	"time"
)

type edgeCounts struct{ matches, trials int }

// Measure each verification width within the request. Start with two, four and eight rows.
// Estimate the number of admitted target outputs from observed draft edges.
type verificationPolicy struct {
	draftCost                      time.Duration
	draftSamples                   int
	cost                           [9]time.Duration
	samples                        [9]int
	bins                           [8]edgeCounts
	freshFirst, reusedFirst, later [8]edgeCounts
}

func (l *draftLattice) pathConfidence(offset int, ids []int32) (out [7]float32) {
	rank := 0
	if offset > 0 {
		rank = slices.Index(l.tokens[offset-1][:], ids[0])
	}
	for i := 1; i < len(ids) && rank >= 0 && rank < 16; i++ {
		pos := offset + i - 1
		out[i-1] = l.confidence[pos][rank]
		rank = int(l.edges[pos][rank])
	}
	return out
}

func confidenceBin(v float32) int { return min(7, max(0, int(v*8))) }

// The first edge of a reused lattice follows a target correction or a truncated block.
func (p *verificationPolicy) edgeBin(bin int, fresh bool, depth int) *edgeCounts {
	if depth > 0 {
		return &p.later[bin]
	}
	if fresh {
		return &p.freshFirst[bin]
	}
	return &p.reusedFirst[bin]
}

func (p *verificationPolicy) observeEdge(confidence float32, match bool, fresh bool, depth int) {
	bin := confidenceBin(confidence)
	global, local := &p.bins[bin], p.edgeBin(bin, fresh, depth)
	global.trials++
	local.trials++
	if match {
		global.matches++
		local.matches++
	}
}

func (p *verificationPolicy) observeCost(rows int, elapsed time.Duration) {
	p.samples[rows]++
	p.cost[rows] += (elapsed - p.cost[rows]) / time.Duration(min(24, p.samples[rows]))
}

func (p *verificationPolicy) width(confidence [7]float32, rows int, draftTime time.Duration, fresh bool) int {
	// A fresh lattice can serve multiple rounds. Charge each width the
	// recent average for both new proposals and reused paths.
	p.draftSamples++
	p.draftCost += (draftTime - p.draftCost) / time.Duration(min(48, p.draftSamples))
	if rows <= 2 || p.samples[8] < 3 {
		return rows
	}
	if p.samples[4] < 2 {
		return min(rows, 4)
	}
	if p.samples[2] < 2 {
		return 2
	}
	var admitted [9]float64
	admitted[1] = 1
	survival := 1.
	for i, c := range confidence[:rows-1] {
		bin := confidenceBin(c)
		b := p.bins[bin]
		global := (4*float64(c) + float64(b.matches)) / (4 + float64(b.trials))
		// Eight observations at the pooled rate stabilize rare edge types.
		local := p.edgeBin(bin, fresh, i)
		survival *= (8*global + float64(local.matches)) / (8 + float64(local.trials))
		admitted[i+2] = admitted[i+1] + survival
	}
	// Interpolate between measured widths until a new width has its own timing.
	var costs [9]time.Duration
	for w := 2; w <= rows; w++ {
		costs[w] = p.cost[w]
		if p.samples[w] == 0 {
			low, high := 4, 8
			if w < 4 {
				low, high = 2, 4
			}
			costs[w] = p.cost[low] + (p.cost[high]-p.cost[low])*time.Duration(w-low)/time.Duration(high-low)
		}
	}
	// Choose the shortest block within two percent of the best estimated
	// throughput. Extra rows near a tie read more expert weights on rejection.
	var rates [9]float64
	var best float64
	for w := 2; w <= rows; w++ {
		rates[w] = admitted[w] / float64(max(costs[w]+p.draftCost, time.Nanosecond))
		best = max(best, rates[w])
	}
	width := 2
	for rates[width] < 0.98*best {
		width++
	}
	return width
}

// The draft reads contiguous panels of the shared output head.
// A target correction in a new panel requests another full-vocabulary draft.
const (
	draftPanelSize   = 256
	draftPanels      = Vocab / draftPanelSize
	draftPanelOffset = 80 + 4*7*16 // Header and four candidate lattice arrays.
	draftBufferWords = draftPanelOffset + draftPanels
)

type draftVocabulary struct {
	prompt         [draftPanels]bool
	expires        [draftPanels]int
	list           [draftPanels]int32
	calls, refresh int
}

func (v *draftVocabulary) init(prompt []int32) {
	for i := range 16384 / draftPanelSize {
		v.prompt[i] = true
	}
	// The final 512 IDs include the chat controls and both stop tokens.
	for i := (Vocab - 512) / draftPanelSize; i < draftPanels; i++ {
		v.prompt[i] = true
	}
	for _, token := range prompt {
		v.prompt[token/draftPanelSize] = true
	}
}

func (v *draftVocabulary) observe(token int32) {
	panel := token / draftPanelSize
	if !v.prompt[panel] && v.expires[panel] <= v.calls {
		v.refresh = v.calls
	}
	v.expires[panel] = v.calls + 16
}

func (v *draftVocabulary) panels() []int32 {
	v.calls++
	n := 0
	for i := range v.prompt {
		if v.prompt[i] || v.expires[i] >= v.calls {
			v.list[n] = int32(i)
			n++
		}
	}
	if v.calls >= v.refresh || n*5 >= draftPanels*4 {
		v.refresh = v.calls + 8
		return nil
	}
	return v.list[:n]
}

func (v *draftVocabulary) learn(lattice *draftLattice) {
	for _, row := range lattice.tokens {
		for _, token := range row {
			if token >= 0 && token < Vocab {
				panel := token / draftPanelSize
				v.expires[panel] = max(v.expires[panel], v.calls+8)
			}
		}
	}
}
