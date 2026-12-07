package qwen4

import "testing"

func TestFirstProjectionRows(t *testing.T) {
	const weightBytes = gdnProjectionWidth * Hidden * 2
	const rowBytes = (Hidden + gdnProjectionWidth) * 2
	ids := make([]int32, 512)
	for i := range ids {
		ids[i] = int32((i*97)%131 + 100)
	}
	plan := make([]int32, 1+2*len(ids))
	for i := range plan {
		plan[i] = -1
	}
	if got := firstProjectionRows(ids, plan, weightBytes+256*rowBytes); got != 256 || plan[0] != 256 {
		t.Fatalf("compact rows %d, header %d", got, plan[0])
	}
	for i, slot := range plan[len(ids)+1:] {
		if slot < 0 || slot >= 131 || ids[plan[1+slot]] != ids[i] {
			t.Fatalf("row %d uses incorrect slot %d", i, slot)
		}
	}
	for _, padded := range plan[1+131 : 1+256] {
		if padded != 0 {
			t.Fatalf("padding references row %d", padded)
		}
	}
	if firstProjectionRows(ids, plan, weightBytes+256*rowBytes-1) != 0 {
		t.Fatal("compact output crosses the workspace limit")
	}
	for i := range ids {
		ids[i] = int32(i)
	}
	if firstProjectionRows(ids, plan, weightBytes+512*rowBytes) != 0 {
		t.Fatal("expanded a tile with distinct inputs")
	}
}
