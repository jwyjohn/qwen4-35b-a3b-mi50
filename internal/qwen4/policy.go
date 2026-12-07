package qwen4

import (
	"slices"
	"time"
)

// The verifier uses different projections for up to four and up to eight
// inputs. Learn both wall times and draft calibration within each request.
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
	if rows <= 4 || p.samples[8] < 3 {
		return rows
	}
	if p.samples[4] < 2 {
		return 4
	}
	fullCost := p.cost[rows]
	if fullCost == 0 {
		fullCost = p.cost[4] + (p.cost[8]-p.cost[4])*time.Duration(rows-4)/4
	}
	var four float64
	expected, survival := 1., 1.
	for i, c := range confidence[:rows-1] {
		b := p.bins[confidenceBin(c)]
		survival *= (4*float64(c) + float64(b.matches)) / (4 + float64(b.trials))
		expected += survival
		if i == 2 {
			four = expected
		}
	}
	if four*float64(fullCost+draftTime) > 1.03*expected*float64(p.cost[4]+draftTime) {
		return 4
	}
	return rows
}
