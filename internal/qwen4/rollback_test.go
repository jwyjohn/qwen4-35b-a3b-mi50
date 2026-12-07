package qwen4

import (
	"encoding/binary"
	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/kfd"
	"math"
	"os"
	"testing"
	"unsafe"
)

// Device descriptors can end on an eight-byte boundary inside a buffer.
func testDeviceCopyRange(t *testing.T, g *GPU) {
	b, err := g.d.Alloc(3*4096, kfd.GTT)
	if err != nil {
		t.Fatal(err)
	}
	data := b.Bytes()
	for i := range data[:4096] {
		data[i] = byte(11*i + 37)
	}
	for _, tc := range []struct{ src, dst, size int }{{0, 0, 344}, {0, 24, 8}, {3, 5, 73}, {0, 0, 0}, {0, 0, 4096}} {
		dst := data[4096:]
		for i := range dst {
			dst[i] = 0xcc
		}
		if err := g.copy(b.VA+uint64(tc.src), b.VA+4096+uint64(tc.dst), uint64(tc.size)); err != nil {
			t.Fatal(err)
		}
		for i, v := range dst {
			want := byte(0xcc)
			if i >= tc.dst && i < tc.dst+tc.size {
				want = data[tc.src+i-tc.dst]
			}
			if v != want {
				t.Fatalf("copy %+v changed byte %d to %x, want %x", tc, i, v, want)
			}
		}
	}
}

// Check a rejected block across the 3-, 4- and 9-position ring boundaries.
// The test runs on the same KFD code object as the server.
func TestDeviceRollback(t *testing.T) {
	if os.Getenv("QWEN4_TEST_GPU") == "" {
		t.Skip("requires a gfx906 KFD device")
	}
	g, err := OpenGPU()
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	t.Run("CopyRange", func(t *testing.T) { testDeviceCopyRange(t, g) })
	alloc := func(n uint64) *kfd.Buffer {
		b, err := g.d.Alloc(n, kfd.GTT)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	const state = 30 * 32 * 128 * 128 * 2
	const conv = 30 * 3 * 8192 * 2
	const ple = 9 * 8192 * 2
	const mem = state + conv + ple + 10*4*128*4
	saved, live, log := alloc(mem), alloc(mem), alloc(3*g.shape[5])
	for i := 0; i < mem; i += 2 {
		binary.LittleEndian.PutUint16(saved.Bytes()[i:], 0x3c00)
	}
	words := []uint64{live.VA, live.VA + state, live.VA + state + conv}
	for l := 0; l < 10; l++ {
		words = append(words, 0, 0, 0, live.VA+state+conv+ple+uint64(l*4*128*4))
	}
	desc := alloc(4096)
	for j, v := range words {
		binary.LittleEndian.PutUint64(desc.Bytes()[8*j:], v)
	}
	const keys = 30 * 2048 * 4
	const deltas = 30 * 4096 * 4
	const alphas = 30 * 32 * 4
	const convLog = 30 * 8192 * 2
	for j := 0; j < 3; j++ {
		base := uint64(j) * g.shape[5]
		for i := 0; i < (keys + deltas + alphas); i += 4 {
			binary.LittleEndian.PutUint32(log.Bytes()[base+uint64(i):], math.Float32bits(1))
		}
		// Vary a key whose physical location changes under the lane layout.
		binary.LittleEndian.PutUint32(log.Bytes()[base+19*4:], math.Float32bits(2))
		for i := 0; i < convLog+8192*2; i += 2 {
			binary.LittleEndian.PutUint16(log.Bytes()[base+keys+deltas+alphas+uint64(i):], uint16(0x4000+j))
		}
		for i := 0; i < 10*128*4; i += 4 {
			binary.LittleEndian.PutUint32(log.Bytes()[base+keys+deltas+alphas+convLog+8192*2+uint64(i):], math.Float32bits(float32(9+j)))
		}
	}
	args := struct {
		Cache, Snapshot, Log uint64
		Start, Count         int32
	}{desc.VA, saved.VA, log.VA, 8, 2}
	if err = dispatch(g, g.rollback, g.groups*8, &args); err != nil {
		t.Fatal(err)
	}
	if got := binary.LittleEndian.Uint16(live.Bytes()[2*((19%16)*8+19/16):]); got != 0x4500 {
		t.Fatalf("GDN key 19 got %x want FP16 5", got)
	}
	if got := binary.LittleEndian.Uint16(live.Bytes()[state-2:]); got != 0x4200 {
		t.Fatalf("GDN got %x want FP16 3", got)
	}
	for _, v := range []struct {
		addr int
		want uint16
	}{{state, 0x4001}, {state + 8192*2, 0x3c00}, {state + 2*8192*2, 0x4000}, {state + conv, 0x4001}, {state + conv + 8*8192*2, 0x4000}} {
		if got := binary.LittleEndian.Uint16(live.Bytes()[v.addr:]); got != v.want {
			t.Fatalf("ring offset %d got %x want %x", v.addr, got, v.want)
		}
	}
	tail := unsafe.Slice((*float32)(unsafe.Pointer(uintptr(live.VA+state+conv+ple))), 512)
	if tail[0] != 9 || tail[128] != 10 {
		t.Fatalf("index tail got %f %f", tail[0], tail[128])
	}
}
