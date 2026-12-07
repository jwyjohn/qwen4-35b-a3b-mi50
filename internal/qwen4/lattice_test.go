package qwen4

import (
	"slices"
	"testing"
	"time"
)

func TestDraftLatticeCorrection(t *testing.T) {
	var l draftLattice
	for position := range l.tokens {
		for rank := range l.tokens[position] {
			l.tokens[position][rank] = int32(position*16 + rank + 1)
			l.edges[position][rank] = int32((rank + 3) % 16)
		}
	}
	// The target chose rank 11 at the second position. Follow the draft
	// selector from that rank and keep the corrected token as the anchor.
	anchor := l.tokens[1][11]
	got := l.continuation(2, anchor)
	want := []int32{anchor, l.tokens[2][14], l.tokens[3][1], l.tokens[4][4], l.tokens[5][7], l.tokens[6][10]}
	if !slices.Equal(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	if l.continuation(2, 1234) != nil || l.continuation(4, l.tokens[3][0]) != nil {
		t.Fatal("a new proposal is required for an absent anchor or short suffix")
	}
}

func TestVerificationWidthUsesAdmittedEdges(t *testing.T) {
	var p verificationPolicy
	for range 3 {
		p.observeCost(8, 50*time.Millisecond)
	}
	for range 2 {
		p.observeCost(4, 32*time.Millisecond)
		p.observeCost(2, 31*time.Millisecond)
	}
	var confidence [7]float32
	for i := range confidence {
		confidence[i] = 0.99
	}
	if n := p.width(confidence, 8, 5*time.Millisecond, true); n != 8 {
		t.Fatalf("high acceptance chose %d rows", n)
	}
	for range 4 {
		p.observeEdge(0.99, false, true, 0)
	}
	if n := p.width(confidence, 8, 5*time.Millisecond, true); n != 4 {
		t.Fatalf("rejected edges chose %d rows", n)
	}
	// Repeated first-edge rejection puts extra rows within the tie margin.
	for range 28 {
		p.observeEdge(0.99, false, true, 0)
	}
	if n := p.width(confidence, 8, 5*time.Millisecond, true); n != 2 {
		t.Fatalf("near-equal rates chose %d rows", n)
	}
	// A faster two-row path wins once additional proposals have low admission.
	for range 24 {
		p.observeCost(2, 20*time.Millisecond)
	}
	if n := p.width(confidence, 8, time.Millisecond, true); n != 2 {
		t.Fatalf("low admission chose %d rows", n)
	}
	if n := p.width(confidence, 2, 0, true); n != 2 {
		t.Fatalf("tail grew to %d rows", n)
	}
}

func TestCorrectedLatticeConfidence(t *testing.T) {
	var l draftLattice
	l.tokens[1][11] = 725
	l.confidence[2][11] = 0.875
	l.edges[2][11] = 5
	l.confidence[3][5] = 0.5
	conf := l.pathConfidence(2, []int32{725, 16, 19})
	if conf[0] != 0.875 || conf[1] != 0.5 {
		t.Fatalf("corrected path has confidence %v", conf)
	}
}

func TestDraftVocabularyRefresh(t *testing.T) {
	var v draftVocabulary
	const promptID = 147000
	const rareID = 213210
	v.init([]int32{promptID})
	if v.panels() != nil {
		t.Fatal("first proposal needs the full vocabulary")
	}
	var l draftLattice
	l.tokens[0][2] = 181234
	v.learn(&l)
	panels := v.panels()
	if len(panels) == 0 || !slices.IsSorted(panels) {
		t.Fatal("draft panels must be nonempty and ordered")
	}
	for _, id := range []int32{0, 16383, promptID, 181234, 248044, 248046, Vocab - 1} {
		if !slices.Contains(panels, id/draftPanelSize) {
			t.Fatalf("draft omitted token %d", id)
		}
	}
	v.observe(rareID)
	if v.panels() != nil {
		t.Fatal("target correction outside the list needs a full draft")
	}
	for i := 0; i < 7; i++ {
		if !slices.Contains(v.panels(), int32(rareID/draftPanelSize)) {
			t.Fatal("new target panel disappeared")
		}
	}
	if v.panels() != nil {
		t.Fatal("periodic full draft did not run")
	}
}
