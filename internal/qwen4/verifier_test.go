package qwen4

import (
	"os"
	"testing"
	"unsafe"

	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/model"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/sample"
)

// The verifier must produce each serial row even when later rows are rejected.
func TestVerifierLogits(t *testing.T) {
	dir := os.Getenv("QWEN4_TEST_PACK")
	if dir == "" {
		t.Skip("requires the dense G32 pack and a gfx906 KFD device")
	}
	e, err := New(dir, 512, 512, 256<<20)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	req := model.Request{Prompt: []int32{248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198}, Logprobs: -1}
	if _, err := e.Generate(&req, func(model.Step) bool { return true }); err != nil {
		t.Fatal(err)
	}
	ids := []int32{35944, 279, 783, 40019, 314, 279, 45044, 19697}
	var serial [][]float32
	for _, id := range ids {
		if err := e.target([]int32{id}, 1, false, 0); err != nil {
			t.Fatal(err)
		}
		serial = append(serial, append([]float32(nil), e.logits(0)...))
	}
	for width := 1; width <= len(ids); width++ {
		if hit, err := e.restorePrompt(&req, true); err != nil || hit != len(req.Prompt) {
			t.Fatalf("restore prefix for width %d: hit=%d err=%v", width, hit, err)
		}
		e.deviceGreedy = false
		if err := e.target(ids[:width], width, false, 0); err != nil {
			t.Fatal(err)
		}
		for i := range width {
			for token, value := range e.logits(i) {
				if value != serial[i][token] {
					t.Fatalf("width %d row %d token %d: got %g, serial %g", width, i, token, value, serial[i][token])
				}
			}
		}
		if _, err := e.restorePrompt(&req, true); err != nil {
			t.Fatal(err)
		}
		e.deviceGreedy = true
		if err := e.target(ids[:width], width, false, 0); err != nil {
			t.Fatal(err)
		}
		for row, id := range unsafe.Slice((*int32)(e.winners.Ptr()), width) {
			if want := sample.Argmax(serial[row]); id != want {
				t.Fatalf("width %d row %d: greedy ID %d, serial argmax %d", width, row, id, want)
			}
		}
	}
}
