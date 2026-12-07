package qwen4

import (
	"slices"
	"testing"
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
