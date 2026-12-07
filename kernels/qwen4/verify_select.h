#pragma once
#include "prefill_select.h"

namespace q4 {
// Return the exact pivot and the number of ties needed to complete top-512.
__device__ unsigned refine_verify_bin(SelectionScratch &s, const float *values, int count, int &rank) {
  int lid = threadIdx.x, waveID = lid / 64;
  float lo = INFINITY, hi = 0;
  for (int i = lid; i < count; i += 256) {
    lo = fminf(lo, values[i]);
    hi = fmaxf(hi, values[i]);
  }
  lo = -maxval(-lo);
  hi = maxval(hi);
  if (!lane()) {
    s.above[waveID] = __float_as_int(lo);
    s.equal[waveID] = __float_as_int(hi);
  }
  __syncthreads();
  unsigned low = min(min(s.above[0], s.above[1]), min(s.above[2], s.above[3]));
  unsigned high = max(max(s.equal[0], s.equal[1]), max(s.equal[2], s.equal[3]));
  if (low == high)
    return low;
  int first = (31 - __builtin_clz(low ^ high)) & ~7;
  unsigned prefix = first == 24 ? 0u : low & (~0u << (first + 8));
  for (int shift = first; shift >= 0; shift -= 8) {
    s.histogram[lid] = 0;
    __syncthreads();
    unsigned mask = shift == 24 ? 0u : ~0u << (shift + 8);
    for (int i = lid; i < count; i += 256) {
      unsigned bits = __float_as_uint(values[i]);
      if ((bits & mask) == prefix)
        atomicAdd(s.histogram + ((bits >> shift) & 255), 1u);
    }
    select_digit(s, shift, prefix, rank);
  }
  return prefix;
}

// Short verification has too few rows to occupy the card with one block per
// row. Each part counts a contiguous section. Only the bin that contains the
// 512th score needs full FP32 refinement. Counts also determine the stable
// output offsets of all parts.
__device__ __noinline__ void verify_topk(Run &run, uint32_t &epoch) {
  constexpr int bins = 256, maxParts = 32, capacity = 4096;
  static_assert((bins + 1) * maxParts + 1 <= sizeof(Row::expert) / sizeof(float));
  static_assert(capacity <= sizeof(Row::gu) / sizeof(float));
  auto &s = *reinterpret_cast<SelectionScratch *>(workgroup_scratch());
  int lid = threadIdx.x, w = lid / 64;
  int parts = min(maxParts, int(gridDim.x) / run.count);
  bool active = blockIdx.x < parts * run.count;
  int t = min(int(blockIdx.x) / parts, run.count - 1), part = blockIdx.x % parts;
  int groups = (run.start + t + 1) / 4, section = part * NW + w;
  int first = groups * section / (parts * NW), end = groups * (section + 1) / (parts * NW);
  const float *scores = run.scores + size_t(t) * run.scoreStride;
  auto *hist = reinterpret_cast<unsigned *>(run.r[t].expert);
  unsigned *aboveBin = hist + parts * bins;
  float *candidates = run.r[t].gu;
  // Every wave takes the same 64 samples. The scale changes the bin widths
  // only. Exact counts and refinement preserve the selected IDs.
  float mean = sum(scores[(groups / 64) * lane() + groups / 128]) / 64.f;
  float inverse = mean > 0 ? 64.f / mean : 1.f;
  auto bucket = [=](float value) { return unsigned(fminf(255.f, value * inverse)); };
  if (active) {
    s.histogram[lid] = 0;
    __syncthreads();
    for (int i = first + lane(); i < end; i += 64)
      atomicAdd(s.histogram + bucket(scores[i]), 1u);
    __syncthreads();
    hist[part * bins + lid] = s.histogram[lid];
  }
  sync(run.barrier, epoch);

  unsigned bin = 0;
  int rank = 512, count = 0, base = 0;
  if (active) {
    unsigned total = 0;
    for (int p = 0; p < parts; p++)
      total += hist[p * bins + lid];
    s.histogram[lid] = total;
    select_digit(s, 0, bin, rank);
    for (int p = 0; p < parts; p++) {
      int n = hist[p * bins + bin];
      count += n;
      if (p < part)
        base += n;
    }
    int above = int(sum(float(lid > bin ? hist[part * bins + lid] : 0)));
    if (!lane())
      s.above[w] = above;
    __syncthreads();
    if (!lid) {
      aboveBin[part] = s.above[0] + s.above[1] + s.above[2] + s.above[3];
      if (!part)
        aboveBin[parts] = count;
      s.nextRank = 0;
    }
    __syncthreads();
    if (count <= capacity)
      for (int start = first; start < end; start += 64) {
        int i = start + lane();
        float value = i < end ? scores[i] : 0.f;
        auto keep = __ballot(i < end && bucket(value) == bin);
        if (keep) {
          int at = !lane() ? atomicAdd(&s.nextRank, __popcll(keep)) : 0;
          at = __shfl(at, 0);
          if ((keep >> lane()) & 1)
            candidates[base + at + lane_prefix(keep)] = value;
        }
      }
  }
  sync(run.barrier, epoch);
  // The fallback uses different scratch. All blocks must decide before one
  // block can overwrite the counts that another block still needs to read.
  bool overflow = false;
  for (int j = 0; j < run.count; j++)
    overflow |= reinterpret_cast<const unsigned *>(run.r[j].expert)[parts * (bins + 1)] > capacity;
  if (overflow) {
    sync(run.barrier, epoch);
    distributed_topk(run, epoch);
    return;
  }
  if (!active)
    return;
  unsigned pivot = refine_verify_bin(s, candidates, count, rank);
  __syncthreads();
  int before = lid < part ? aboveBin[lid] : 0, equalBefore = 0;
  for (int j = lid; j < base; j += 256) {
    unsigned bits = __float_as_uint(candidates[j]);
    before += bits > pivot;
    equalBefore += bits == pivot;
  }
  before = int(sum(float(before)));
  equalBefore = int(sum(float(equalBefore)));
  if (!lane()) {
    s.above[w] = before;
    s.equal[w] = equalBefore;
  }
  __syncthreads();
  before = s.above[0] + s.above[1] + s.above[2] + s.above[3];
  equalBefore = s.equal[0] + s.equal[1] + s.equal[2] + s.equal[3];
  __syncthreads();
  int larger = 0, equal = 0;
  for (int start = first; start < end; start += 64) {
    int i = start + lane();
    unsigned bits = i < end ? __float_as_uint(scores[i]) : 0;
    larger += __popcll(__ballot(i < end && bits > pivot));
    equal += __popcll(__ballot(i < end && bits == pivot));
  }
  if (!lane()) {
    s.above[w] = larger;
    s.equal[w] = equal;
  }
  __syncthreads();
  for (int preceding = 0; preceding < w; preceding++) {
    before += s.above[preceding];
    equalBefore += s.equal[preceding];
  }
  int *ids = run.selected + t * 512;
  for (int start = first; start < end; start += 64) {
    int i = start + lane();
    unsigned bits = i < end ? __float_as_uint(scores[i]) : 0;
    auto greater = __ballot(i < end && bits > pivot), tied = __ballot(i < end && bits == pivot);
    int tie = equalBefore + lane_prefix(tied);
    if ((greater >> lane()) & 1)
      ids[before + lane_prefix(greater)] = i;
    else if (((tied >> lane()) & 1) && tie < rank)
      ids[512 - rank + tie] = i;
    before += __popcll(greater);
    equalBefore += __popcll(tied);
  }
}
} // namespace q4
