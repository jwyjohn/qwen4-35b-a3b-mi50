package qwen4

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// A rejected speculative suffix may warm the row cache, but it must not change
// the two predecessor IDs used by the next admitted token.
func TestEngramRollbackAndParallelReads(t *testing.T) {
	const rows = 16 * 13
	raw := make([]byte, rows*256)
	for i := 0; i < rows; i++ {
		binary.LittleEndian.PutUint32(raw[i*256:], uint32(i))
	}
	name := filepath.Join(t.TempDir(), "table")
	if err := os.WriteFile(name, raw, 0600); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(name)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	e := &Engram{table: f, factors: [3]int64{3, 7, 13}, keys: make([]int32, 31), data: make([]byte, 31*256)}
	for i := range e.mod {
		e.mod[i] = 13
		e.offsets[i] = int64(13 * i)
	}
	ids := []int32{9, 11, 8, int32(eos), 3, 4, 4, 3, 7, 11}
	out := make([]byte, len(ids)*4096)
	final, err := e.Gather(StartHistory(), ids, out)
	if err != nil {
		t.Fatal(err)
	}
	h := StartHistory()
	for i, id := range ids {
		mixed := int64(id)*3 ^ h.Last*7
		for head := 0; head < 16; head++ {
			if head == 8 {
				mixed ^= h.Previous * 13
			}
			want := uint32(mixed%13) + uint32(head*13)
			if got := binary.LittleEndian.Uint32(out[(i*16+head)*256:]); got != want {
				t.Fatalf("token %d head %d got %d want %d", i, head, got, want)
			}
		}
		h = h.advance(int64(id))
	}
	if h != final {
		t.Fatal("wrong final history")
	}
	prefix, err := e.Gather(StartHistory(), ids[:5], make([]byte, 5*4096))
	if err != nil {
		t.Fatal(err)
	}
	if _, err = e.Gather(prefix, []int32{99, 4, 18}, make([]byte, 3*4096)); err != nil {
		t.Fatal(err)
	}
	suffix := make([]byte, 5*4096)
	got, err := e.Gather(prefix, ids[5:], suffix)
	if err != nil || got != final || !bytes.Equal(suffix, out[5*4096:]) {
		t.Fatal("rejected suffix affected admitted rows", err)
	}
}
