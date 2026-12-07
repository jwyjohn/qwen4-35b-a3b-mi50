// Package tokenizer encodes and decodes Qwen4 text and control tokens.
package tokenizer

import (
	"container/heap"
	"strings"
)

type mergeRule struct {
	rank int32
	id   int32
}

// Tokenizer encodes and decodes. It is safe for concurrent use after loading.
type Tokenizer struct {
	tokens  [][]byte
	whole   map[string]int32
	merges  map[uint64]mergeRule
	byteIDs [256]int32
	added   []addedToken // longest first
	addedBy map[byte][]int
}

type addedToken struct {
	text string
	id   int32
}

func (t *Tokenizer) VocabSize() int { return len(t.tokens) }

type bpeItem struct {
	rank  int32
	pos   int32
	left  int32
	right int32
}

type bpeHeap []bpeItem

func (h bpeHeap) Len() int { return len(h) }
func (h bpeHeap) Less(a, b int) bool {
	if h[a].rank != h[b].rank {
		return h[a].rank < h[b].rank
	}
	return h[a].pos < h[b].pos
}
func (h bpeHeap) Swap(a, b int) { h[a], h[b] = h[b], h[a] }
func (h *bpeHeap) Push(x any)   { *h = append(*h, x.(bpeItem)) }
func (h *bpeHeap) Pop() any {
	o := *h
	v := o[len(o)-1]
	*h = o[:len(o)-1]
	return v
}

// bpe encodes one pre-tokenized piece, appending to out.
func (t *Tokenizer) bpe(piece string, out []int32) []int32 {
	// ignore_merges: a piece that is itself a vocabulary entry is emitted whole.
	if id, ok := t.whole[piece]; ok {
		return append(out, id)
	}
	n := len(piece)
	ids := make([]int32, 0, n)
	for i := 0; i < n; i++ {
		if id := t.byteIDs[piece[i]]; id >= 0 {
			ids = append(ids, id)
		}
	}
	m := len(ids)
	if m == 0 {
		return out
	}
	next := make([]int32, m)
	prev := make([]int32, m)
	alive := make([]bool, m)
	for i := 0; i < m; i++ {
		next[i], prev[i], alive[i] = int32(i+1), int32(i-1), true
	}
	h := make(bpeHeap, 0, m)
	push := func(i int32) {
		j := next[i]
		if int(j) >= m {
			return
		}
		if rule, ok := t.merges[uint64(ids[i])<<32|uint64(ids[j])]; ok {
			heap.Push(&h, bpeItem{rule.rank, i, ids[i], ids[j]})
		}
	}
	for i := 0; i < m-1; i++ {
		push(int32(i))
	}
	for h.Len() > 0 {
		it := heap.Pop(&h).(bpeItem)
		i := it.pos
		if !alive[i] || ids[i] != it.left {
			continue
		}
		j := next[i]
		if int(j) >= m || ids[j] != it.right {
			continue
		}
		rule := t.merges[uint64(it.left)<<32|uint64(it.right)]
		ids[i] = rule.id
		alive[j] = false
		next[i] = next[j]
		if int(next[j]) < m {
			prev[next[j]] = i
		}
		if prev[i] >= 0 {
			push(prev[i])
		}
		push(i)
	}
	for i := int32(0); int(i) < m; i = next[i] {
		out = append(out, ids[i])
	}
	return out
}

func (t *Tokenizer) encodePlain(s string, out []int32) []int32 {
	s = strings.ToValidUTF8(s, "�")
	for i := 0; i < len(s); {
		e := i + qwen4Split(s[i:])
		out = t.bpe(s[i:e], out)
		i = e
	}
	return out
}

// Encode tokenizes text. Added tokens are recognized anywhere in it, as they are
// by the reference tokenizer for rendered chat prompts and plain completions.
func (t *Tokenizer) Encode(s string) []int32 {
	out := make([]int32, 0, len(s)/3+4)
	start := 0
	for i := 0; i < len(s); i++ {
		cands, ok := t.addedBy[s[i]]
		if !ok {
			continue
		}
		for _, c := range cands {
			a := t.added[c]
			if strings.HasPrefix(s[i:], a.text) {
				out = t.encodePlain(s[start:i], out)
				out = append(out, a.id)
				i += len(a.text) - 1
				start = i + 1
				break
			}
		}
	}
	return t.encodePlain(s[start:], out)
}

// IsSpecial reports whether id is a special token, which output text omits.
func (t *Tokenizer) IsSpecial(id int32) bool {
	return id >= qwenBaseTokens && int(id) < len(t.tokens)
}

// TokenBytes returns the raw bytes of id; unknown ids have none.
func (t *Tokenizer) TokenBytes(id int32) []byte {
	if id < 0 || int(id) >= len(t.tokens) {
		return nil
	}
	return t.tokens[id]
}

// Decode converts ids to text, replacing invalid UTF-8.
func (t *Tokenizer) Decode(ids []int32, skipSpecial bool) string {
	var b []byte
	for _, id := range ids {
		if skipSpecial && t.IsSpecial(id) {
			continue
		}
		b = append(b, t.TokenBytes(id)...)
	}
	return strings.ToValidUTF8(string(b), "�")
}

// Stream is an incremental detokenizer: it holds back a trailing partial UTF-8
// sequence so streamed text never splits a character.
type Stream struct {
	t           *Tokenizer
	skipSpecial bool
	pending     []byte
}

// NewStream starts incremental decoding.
func (t *Tokenizer) NewStream(skipSpecial bool) *Stream {
	return &Stream{t: t, skipSpecial: skipSpecial}
}

// Push adds one token and returns any text now complete.
func (s *Stream) Push(id int32) string {
	if s.skipSpecial && s.t.IsSpecial(id) {
		return ""
	}
	s.pending = append(s.pending, s.t.TokenBytes(id)...)
	cut := len(s.pending)
	for back := 1; back <= 3 && back <= len(s.pending); back++ {
		c := s.pending[len(s.pending)-back]
		if c < 0x80 {
			break
		}
		if c >= 0xC0 {
			need := 2
			if c >= 0xF0 {
				need = 4
			} else if c >= 0xE0 {
				need = 3
			}
			if back < need {
				cut = len(s.pending) - back
			}
			break
		}
	}
	out := strings.ToValidUTF8(string(s.pending[:cut]), "�")
	s.pending = append(s.pending[:0], s.pending[cut:]...)
	return out
}

// Flush returns whatever is left when the stream ends.
func (s *Stream) Flush() string {
	out := strings.ToValidUTF8(string(s.pending), "�")
	s.pending = s.pending[:0]
	return out
}
