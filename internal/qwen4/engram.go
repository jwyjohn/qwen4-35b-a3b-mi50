package qwen4

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"
	"syscall"
)

// History belongs to the admitted prefix. Copy it before speculative verification.
type History struct{ Last, Previous int64 }

const eos int64 = 248044

func StartHistory() History { return History{eos, eos} }
func (h History) advance(id int64) History {
	if id == eos {
		return StartHistory()
	}
	return History{Last: id, Previous: h.Last}
}

type Engram struct {
	table        *os.File
	factors      [3]int64
	mod, offsets [16]int64
	keys         []int32
	data         []byte
	Hits, Misses uint64
}

func openEngram(dir string, p *Pack, cacheBytes int) (*Engram, error) {
	if cacheBytes < 260 {
		return nil, fmt.Errorf("row cache needs at least 260 bytes")
	}
	n := min(cacheBytes/260, engRows)
	e := &Engram{keys: make([]int32, n), data: make([]byte, n*256)}
	f, err := os.Open(filepath.Join(dir, "tensors.bin"))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	for name, dest := range map[string][]int64{"layer_multipliers": e.factors[:], "ngram_heads_vocab_sizes": e.mod[:], "ngram_heads_offsets": e.offsets[:]} {
		t := p.Tensors["layers.1.ple.ple_embedding."+name]
		if t.Format != "i64" || t.Size != int64(8*len(dest)) {
			return nil, fmt.Errorf("invalid Engram %s", name)
		}
		if err = binary.Read(io.NewSectionReader(f, t.Offset, t.Size), binary.LittleEndian, dest); err != nil {
			return nil, err
		}
	}
	for i, m := range e.mod {
		if m <= 0 || e.offsets[i] < 0 || m > engRows-e.offsets[i] {
			return nil, fmt.Errorf("invalid Engram head %d", i)
		}
	}
	e.table, err = os.Open(filepath.Join(dir, "engram.bin"))
	if err == nil {
		// NVMe row IDs are hashed. Sequential file readahead wastes bandwidth.
		_, _, _ = syscall.Syscall6(syscall.SYS_FADVISE64, e.table.Fd(), 0, 0, 1, 0, 0)
	}
	return e, err
}
func (e *Engram) Close() error { return e.table.Close() }

type lookup struct {
	id                int64
	slot, destination int
}

func (e *Engram) Gather(h History, ids []int32, out []byte) (History, error) {
	if len(ids) > len(out)/4096 {
		return h, io.ErrShortBuffer
	}
	for _, id := range ids {
		if id < 0 || id >= Vocab {
			return h, fmt.Errorf("invalid token %d", id)
		}
	}
	workers := min(16, max(1, len(ids)))
	if len(ids) <= 8 {
		// Each verifier row can require 16 independent NVMe reads.
		workers = min(32, max(1, 8*len(ids)))
	}
	buckets := make([][]lookup, workers)
	next := h
	for i, id := range ids {
		mixed := int64(id)*e.factors[0] ^ next.Last*e.factors[1]
		for head, mod := range e.mod {
			if head == 8 {
				mixed ^= next.Previous * e.factors[2]
			}
			r := mixed % mod
			if r < 0 {
				r += mod
			}
			r += e.offsets[head]
			slot := int(r % int64(len(e.keys)))
			bucket := slot % workers
			buckets[bucket] = append(buckets[bucket], lookup{r, slot, (16*i + head) * 256})
		}
		next = next.advance(int64(id))
	}
	// One worker owns each cache slot in a call. Repeated rows in that slot
	// see prior reads in input order. Misses in other slots can run concurrently.
	type stats struct {
		hits, misses uint64
		err          error
	}
	results := make([]stats, workers)
	read := func(i int) {
		result := &results[i]
		for _, item := range buckets[i] {
			tag := int32(item.id + 1)
			row := e.data[item.slot*256 : (item.slot+1)*256]
			if e.keys[item.slot] != tag {
				e.keys[item.slot] = 0
				if _, err := e.table.ReadAt(row, item.id*256); err != nil {
					result.err = err
					return
				}
				e.keys[item.slot] = tag
				result.misses++
			} else {
				result.hits++
			}
			copy(out[item.destination:item.destination+256], row)
		}
	}
	var wg sync.WaitGroup
	for i := 1; i < workers; i++ {
		if len(buckets[i]) != 0 {
			wg.Go(func() { read(i) })
		}
	}
	read(0)
	wg.Wait()
	for _, r := range results {
		e.Hits += r.hits
		e.Misses += r.misses
		if r.err != nil {
			return h, r.err
		}
	}
	return next, nil
}
