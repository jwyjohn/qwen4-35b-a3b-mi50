package qwen4

import (
	"slices"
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
		rows >= 4096 && rows%128 == 0 &&
		(gdnProjectionWidth+rows)*Hidden*2 <= uint64(arg.Stride)*256*4 &&
		rows*e.shape[0]/2 <= uint64(^uint32(0))
}

func (e *Engine) prefillProjections(arg runArgs) error {
	// The operands share the QSA score buffer until GEMM finishes. The output
	// goes directly into the row storage consumed by convolution and gating.
	m, n, k := uint32(gdnProjectionWidth), uint32(arg.Count), uint32(Hidden)
	dst := arg.Rows + e.projection.rowOffset
	stride := uint32(e.shape[0] / 2)
	gemm := projectionGEMMArgs{
		SizeC: uint64(stride*(n-1) + m), SizeA: uint64(m * k), SizeB: uint64(k * n),
		D: dst, C: dst, A: arg.Scores, B: arg.Scores + uint64(m*k)*2, Alpha: 1,
		StrideD: stride, BatchD: stride * n, StrideC: stride, BatchC: stride * n,
		StrideA: m, BatchA: m * k, StrideB: k, BatchB: k * n,
		M: m, N: n, Batch: 1, K: k, GridM: m / 128, GridN: n / 128,
		Blocks: n / 128, Remainder: 1, Magic: 0x80000001,
	}
	// A zero Stagger keeps the original ascending DOT2 accumulation order.
	span := e.projection.begin
	// Use the recurrent state update for protected dense layers and for the
	// tile that supplies the first target logit.
	denseG32 := e.Model.Version == 2
	chunkTile := e.chunkedGDN && (!denseG32 || arg.LogitFrom == arg.Count)
	for layer := int32(0); layer < 40; layer++ {
		arg.End = layer + 1
		enqueue(e.GPU, span, e.targetGroups, &arg)
		arg.First = layer
		span = e.projection.resume
		w4Layer := denseG32 && !slices.Contains(protectedLayers, int(layer))
		if layer%4 == 3 {
			enqueue(e.GPU, e.sparsePrefill, min(n*2, e.groups*32), &arg)
		} else if w4Layer {
			enqueue(e.GPU, e.projection.w4, e.groups*16, &arg)
		} else {
			e.q.Submit(&kfd.Dispatch{
				Kernel: e.projection.gemm, Grid: [3]uint32{gemm.GridM * 256, gemm.GridN, 1},
				Block: [3]uint16{256, 1, 1}, Args: unsafe.Pointer(&gemm), ArgSize: unsafe.Sizeof(gemm),
				Acquire: kfd.ScopeSystem, Release: kfd.ScopeSystem,
			})
		}
		if chunkTile && layer%4 != 3 && (!denseG32 || w4Layer) {
			span = e.chunks.projectedResume
			e.enqueueGDNChunk(&arg, e.chunks.projectedFactors)
		}
	}
	return dispatch(e.GPU, span, e.targetGroups, &arg)
}
