package qwen4

import (
	"unsafe"

	"inkling-2-mini/internal/kfd"
)

// Argument offsets match the AMDGPU metadata in gdn_projection.s.
// The solution uses 128 x 128 tiles, FP16 inputs and FP32 accumulation.
type projectionGEMMArgs struct {
	SizeC, SizeA, SizeB, D, C, A, B       uint64
	OffsetD, OffsetC, OffsetA, OffsetB    uint64
	Alpha, Beta                           float32
	StrideD, BatchD, StrideC, BatchC      uint32
	StrideA, BatchA, StrideB, BatchB      uint32
	M, N, Batch, K, Stagger, GridM, GridN uint32
	Blocks, Remainder, Magic, Padding     uint32
}

const gdnProjectionWidth = 8192 + 4096

func (e *Engine) canProjectGDN(arg runArgs) bool {
	rows := uint64(arg.Count)
	return e.hardwareVerifier && e.projection.resident >= e.targetGroups && arg.PriorState == 0 &&
		rows >= 4096 && rows%128 == 0 && rows*Hidden*2 <= e.backup.Size &&
		(Hidden+rows)*gdnProjectionWidth*2 <= uint64(arg.Stride)*256*4
}

func (e *Engine) prefillProjections(arg runArgs) error {
	p := struct {
		runArgs
		Input uint64
	}{arg, e.backup.VA}
	// The QSA score workspace holds the transposed weights followed by the
	// output matrix. Each following QSA layer can overwrite both matrices.
	m, n, k := uint32(gdnProjectionWidth), uint32(arg.Count), uint32(Hidden)
	dst := arg.Scores + uint64(m*k)*2
	gemm := projectionGEMMArgs{
		SizeC: uint64(m * n), SizeA: uint64(m * k), SizeB: uint64(k * n),
		D: dst, C: dst, A: arg.Scores, B: p.Input, Alpha: 1,
		StrideD: m, BatchD: m * n, StrideC: m, BatchC: m * n,
		StrideA: m, BatchA: m * k, StrideB: k, BatchB: k * n,
		M: m, N: n, Batch: 1, K: k, GridM: m / 128, GridN: n / 128,
		Blocks: n / 128, Remainder: 1, Magic: 0x80000001,
	}
	// A zero Stagger keeps the original ascending DOT2 accumulation order.
	span := e.projection.begin
	for layer := int32(0); layer < 40; layer++ {
		p.End = layer + 1
		enqueue(e.GPU, span, e.targetGroups, &p)
		p.First = layer
		span = e.projection.resume
		if layer%4 == 3 {
			enqueue(e.GPU, e.sparsePrefill, min(n*2, e.groups*32), &p.runArgs)
		} else {
			e.q.Submit(&kfd.Dispatch{
				Kernel: e.projection.gemm, Grid: [3]uint32{gemm.GridM * 256, gemm.GridN, 1},
				Block: [3]uint16{256, 1, 1}, Args: unsafe.Pointer(&gemm), ArgSize: unsafe.Sizeof(gemm),
				Acquire: kfd.ScopeSystem, Release: kfd.ScopeSystem,
			})
		}
	}
	return dispatch(e.GPU, span, e.targetGroups, &p)
}
