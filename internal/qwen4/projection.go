package qwen4

import (
	"slices"
	"unsafe"

	"github.com/jwyjohn/qwen4-35b-a3b-mi50/internal/kfd"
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

type projectionSpanArgs struct {
	runArgs
	FirstRowMap uint64
	ConvolveGDN uint64
}

// The first GDN projection consumes only the token embedding. Later layers
// depend on the prefix. Map equal tokens to one column before convolution.
func firstProjectionRows(ids, plan []int32, workspaceBytes uint64) uint32 {
	const columns = gdnProjectionWidth
	const weightBytes = columns * Hidden * 2
	if workspaceBytes < weightBytes || len(plan) < 1+2*len(ids) {
		return 0
	}
	// Include both the compact inputs and the compact GEMM output. Require a
	// twofold reduction to cover the cost of restoring original row order.
	maxRows := min(uint64(len(ids)/2), (workspaceBytes-weightBytes)/((Hidden+columns)*2)) / 128 * 128
	if maxRows == 0 {
		return 0
	}
	reps, index := plan[1:1+len(ids)], plan[1+len(ids):]
	seen := make(map[int32]int32)
	for i, id := range ids {
		slot, ok := seen[id]
		if !ok {
			if uint64(len(seen)) >= maxRows {
				return 0
			}
			slot = int32(len(seen))
			seen[id] = slot
			reps[slot] = int32(i)
		}
		index[i] = slot
	}
	rounded := (len(seen) + 127) / 128 * 128
	clear(reps[len(seen):rounded])
	plan[0] = int32(rounded)
	return uint32(rounded)
}

func (a projectionGEMMArgs) compact(rows uint32) projectionGEMMArgs {
	a.N, a.GridN, a.Blocks = rows, rows/128, rows/128
	a.BatchB = rows * a.K
	a.SizeB = uint64(a.BatchB)
	a.D = a.B + 2*a.SizeB
	a.C = a.D
	a.StrideD, a.StrideC = a.M, a.M
	a.BatchD, a.BatchC = rows*a.M, rows*a.M
	a.SizeC = uint64(a.BatchC)
	return a
}

func (e *Engine) prefillProjections(run runArgs, ids []int32) error {
	// All three span kernels take this extended argument block. Other kernels
	// in the queue consume its Run prefix.
	spanArgs := projectionSpanArgs{runArgs: run}
	arg := &spanArgs.runArgs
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
	var first projectionGEMMArgs
	if denseG32 {
		// The disk worker uses separate prompt slots. The upload buffer is
		// idle during inference and the final dispatch waits for the tile.
		plan := unsafe.Slice((*int32)(e.staging.Ptr()), 1+2*len(ids))
		if rows := firstProjectionRows(ids, plan, uint64(arg.Stride)*256*4); rows != 0 {
			first = gemm.compact(rows)
			spanArgs.FirstRowMap = e.staging.VA
		}
	}
	chunkTile := e.chunkedGDN && (!denseG32 || arg.LogitFrom == arg.Count)
	// Packed recurrence uses 120 workgroups and one 16-head block per position.
	// The projected chunk path consumes every raw row in its own factor kernel.
	convolve := !chunkTile && arg.Verify == 0 && e.targetGroups == 120 && n%64 == 0 &&
		uint64(n)*e.gdnInputBytes <= uint64(arg.Stride)*256*4
	for layer := int32(0); layer < 40; layer++ {
		arg.End = layer + 1
		if layer == 39 && arg.LogitFrom == arg.Count {
			return dispatch(e.GPU, span, e.targetGroups, &spanArgs)
		}
		enqueue(e.GPU, span, e.targetGroups, &spanArgs)
		arg.First = layer
		spanArgs.ConvolveGDN = 0
		span = e.projection.resume
		w4Layer := denseG32 && !slices.Contains(protectedLayers, int(layer))
		if layer%4 == 3 {
			enqueue(e.GPU, e.sparsePrefill, min(n*2, e.groups*32), arg)
		} else if w4Layer {
			if convolve {
				spanArgs.ConvolveGDN = 1
			}
			enqueue(e.GPU, e.projection.w4, e.groups*16, &spanArgs)
		} else {
			launch := &gemm
			if layer == 0 && first.N != 0 {
				launch = &first
			}
			e.q.Submit(&kfd.Dispatch{
				Kernel: e.projection.gemm, Grid: [3]uint32{launch.GridM * 256, launch.GridN, 1},
				Block: [3]uint16{256, 1, 1}, Args: unsafe.Pointer(launch), ArgSize: unsafe.Sizeof(gemm),
				Acquire: kfd.ScopeSystem, Release: kfd.ScopeSystem,
			})
		}
		if chunkTile && layer%4 != 3 && (!denseG32 || w4Layer) {
			span = e.chunks.projectedResume
			e.enqueueGDNChunk(arg, e.chunks.projectedFactors)
		}
	}
	return dispatch(e.GPU, span, e.targetGroups, &spanArgs)
}
