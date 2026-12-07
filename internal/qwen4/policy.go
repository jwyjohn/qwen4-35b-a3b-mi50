package qwen4

import (
	"slices"
	"time"
)

// Measure the two-, four-, and eight-row verification paths within each request.
// Estimate the number of admitted target outputs from observed draft edges.
type verificationPolicy struct {
	cost    [9]time.Duration
	samples [9]int
	bins    [8]struct{ matches, trials int }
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

func (p *verificationPolicy) observeEdge(confidence float32, match bool) {
	bin := &p.bins[confidenceBin(confidence)]
	bin.trials++
	if match {
		bin.matches++
	}
}

func (p *verificationPolicy) observeCost(rows int, elapsed time.Duration) {
	p.samples[rows]++
	p.cost[rows] += (elapsed - p.cost[rows]) / time.Duration(min(24, p.samples[rows]))
}

func (p *verificationPolicy) width(confidence [7]float32, rows int, draftTime time.Duration) int {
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
		b := p.bins[confidenceBin(c)]
		survival *= (4*float64(c) + float64(b.matches)) / (4 + float64(b.trials))
		admitted[i+2] = admitted[i+1] + survival
	}
	cost := p.cost[rows]
	if cost == 0 {
		low, high := 4, 8
		if rows < 4 {
			low, high = 2, 4
		}
		cost = p.cost[low] + (p.cost[high]-p.cost[low])*time.Duration(rows-low)/time.Duration(high-low)
	}
	best := rows
	for _, width := range [...]int{4, 2} {
		if width >= best {
			continue
		}
		if admitted[width]*float64(cost+draftTime) > 1.03*admitted[best]*float64(p.cost[width]+draftTime) {
			best, cost = width, p.cost[width]
		}
	}
	return best
}
