package tokenizer

import (
	"bufio"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

var qwen4Piece = regexp.MustCompile(`^(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\p{Z}\t-\r\x{0085}\p{L}\p{M}\p{N}]+[\r\n]*|[\p{Z}\t-\r\x{0085}]*[\r\n]+)`)

func qwen4Split(s string) int {
	if m := qwen4Piece.FindStringIndex(s); m != nil {
		return m[1]
	}
	end, last := 0, 0
	for end < len(s) {
		r, n := utf8.DecodeRuneInString(s[end:])
		if !unicode.IsSpace(r) {
			break
		}
		last = end
		end += n
	}
	if end == 0 {
		_, size := utf8.DecodeRuneInString(s)
		return size
	}
	if end < len(s) && last > 0 {
		return last
	}
	return end
}

// LoadQwen4 reads the target's original tiktoken ranks. Any pair with a ranked
// concatenation can participate in a merge. The concatenation's ID is its rank.
func LoadQwen4(dir string) (*Tokenizer, error) {
	const count = 248320
	f, err := os.Open(filepath.Join(dir, "tiktoken.model"))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	t := &Tokenizer{tokens: make([][]byte, count), flags: make([]byte, count), whole: map[string]int32{}, merges: map[uint64]mergeRule{}, split: qwen4Split}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		a := strings.Fields(sc.Text())
		if len(a) != 2 {
			return nil, fmt.Errorf("invalid vocabulary record")
		}
		v, err := base64.StdEncoding.DecodeString(a[0])
		if err != nil {
			return nil, err
		}
		id, err := strconv.Atoi(a[1])
		if err != nil || id < 0 || id >= 248044 || t.tokens[id] != nil {
			return nil, fmt.Errorf("invalid base token ID")
		}
		t.tokens[id] = v
		t.whole[string(v)] = int32(id)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(t.whole) != 248044 {
		return nil, fmt.Errorf("incomplete Qwen4 vocabulary")
	}
	for i := range t.byteIDs {
		id, ok := t.whole[string([]byte{byte(i)})]
		if !ok {
			return nil, fmt.Errorf("missing byte %d", i)
		}
		t.byteIDs[i] = id
	}
	for v, id := range t.whole {
		for i := 1; i < len(v); i++ {
			a, ok := t.whole[v[:i]]
			if !ok || a >= id {
				continue
			}
			b, ok := t.whole[v[i:]]
			if ok && b < id {
				t.merges[uint64(a)<<32|uint64(b)] = mergeRule{id, id}
			}
		}
	}
	raw, err := os.ReadFile(filepath.Join(dir, "tokenizer_config.json"))
	if err != nil {
		return nil, err
	}
	var config struct {
		Added map[int]struct{ Content string } `json:"added_tokens_decoder"`
	}
	if err = json.Unmarshal(raw, &config); err != nil {
		return nil, err
	}
	for i := 248044; i < count; i++ {
		s := config.Added[i].Content
		if s == "" {
			s = fmt.Sprintf("<|reserved_token_%d|>", i)
		}
		t.tokens[i] = []byte(s)
		t.flags[i] = flagSpecial | flagAdded
		t.added = append(t.added, addedToken{s, int32(i)})
	}
	sort.Slice(t.added, func(i, j int) bool { return len(t.added[i].text) > len(t.added[j].text) })
	t.addedBy = map[byte][]int{}
	for i, a := range t.added {
		t.addedBy[a.text[0]] = append(t.addedBy[a.text[0]], i)
	}
	return t, nil
}

// EncodeOrdinary preserves literal control strings in message content.
func (t *Tokenizer) EncodeOrdinary(s string) []int32 { return t.encodePlain(s, nil) }
