#pragma once
#include "common.h"
namespace q4 {
struct RadixRow {
  unsigned histogram[256], prefix;
  int rank, larger[32], equal[32];
  unsigned hint;
  int above, ties;
};
__device__ RadixRow &radix_row(Row &r) { return *reinterpret_cast<RadixRow *>(r.gu); }
__device__ int lane_prefix(uint64_t mask) { return __popcll(mask & ((uint64_t(1) << lane()) - 1)); }
// Sample one block per stratum. The sample controls work only. Full-row
// counts certify the pivot. If the bounded candidate slab is insufficient,
// refine the complete score row. Both paths retain the original tie order.
__device__ void filtered_pivots(Run &run, int parts, uint32_t &epoch) {
  constexpr int capacity = 4096;
  int lid = threadIdx.x;
  auto sh = workgroup_scratch();
  for (int t = blockIdx.x; t < run.count; t += gridDim.x) {
    int n = (run.start + t + 1) / 4;
    const float *row = run.scores + size_t(t) * run.scoreStride;
    int first = n * lid / 256, end = n * (lid + 1) / 256;
    unsigned hash = (unsigned(t) * 1237331u + unsigned(lid) * 2654435761u) ^ 0x94d049bbu;
    sh[lid] = __float_as_uint(row[first + hash % unsigned(end - first)]);
    __syncthreads();
    for (int length = 2; length <= 256; length *= 2) {
      for (int offset = length / 2; offset; offset /= 2) {
        unsigned a = sh[lid], b = sh[lid ^ offset];
        bool low = ((lid & length) == 0) == ((lid & offset) == 0);
        __syncthreads();
        sh[lid] = low ? min(a, b) : max(a, b);
        __syncthreads();
      }
    }
    if (!lid) {
      auto &s = radix_row(run.r[t]);
      int quantile = min(255, max(1, 2048 * 256 / n));
      s.hint = sh[256 - quantile];
      s.above = 0;
      s.ties = 0;
    }
    __syncthreads();
  }
  sync(run.barrier, epoch);
  for (int job = blockIdx.x; job < run.count * parts; job += gridDim.x) {
    int t = job / parts, p = job % parts, n = (run.start + t + 1) / 4;
    auto &s = radix_row(run.r[t]);
    const float *row = run.scores + size_t(t) * run.scoreStride;
    auto &scratch = run.r[t].expert;
    unsigned hint = s.hint;
    int last = n * (p + 1) / parts;
    int equal = 0;
    for (int base = n * p / parts; base < last; base += 256) {
      int i = base + lid;
      float v = i < last ? row[i] : 0.f;
      auto keep = __ballot(i < last && __float_as_uint(v) > hint);
      equal += i < last && __float_as_uint(v) == hint;
      int count = __popcll(keep), start = 0;
      if (!lane() && count)
        start = atomicAdd(&s.above, count);
      start = __shfl(start, 0);
      int index = start + lane_prefix(keep);
      if ((keep & (uint64_t(1) << lane())) && index < capacity)
        scratch[index] = v;
    }
    for (int k = 32; k; k /= 2)
      equal += __shfl_down(equal, k);
    if (!lane() && equal)
      atomicAdd(&s.ties, equal);
  }
  sync(run.barrier, epoch);
  for (int t = blockIdx.x; t < run.count; t += gridDim.x) {
    auto &s = radix_row(run.r[t]);
    if (s.above < 512 && s.above + s.ties >= 512) {
      if (!lid) {
        s.prefix = s.hint;
        s.rank = 512 - s.above;
      }
      continue;
    }
    bool compact = s.above >= 512 && s.above <= capacity;
    int n = compact ? s.above : (run.start + t + 1) / 4;
    const float *row = compact ? run.r[t].expert : run.scores + size_t(t) * run.scoreStride;
    unsigned prefix = 0;
    int rank = 512;
    for (int shift = 24; shift >= 0; shift -= 8) {
      sh[lid] = 0;
      __syncthreads();
      unsigned mask = shift == 24 ? 0 : ~0u << (shift + 8);
      for (int i = lid; i < n; i += 256) {
        unsigned u = __float_as_uint(row[i]);
        if ((u & mask) == prefix)
          atomicAdd(sh + ((u >> shift) & 255), 1u);
      }
      __syncthreads();
      if (!lid) {
        int bucket = 255;
        while (bucket && rank > int(sh[bucket]))
          rank -= sh[bucket--];
        prefix |= unsigned(bucket) << shift;
        sh[256] = prefix;
        sh[257] = rank;
      }
      __syncthreads();
      prefix = sh[256];
      rank = sh[257];
      __syncthreads();
    }
    if (!lid) {
      s.prefix = prefix;
      s.rank = rank;
    }
  }
  sync(run.barrier, epoch);
}
// Thirty-two workgroups can select blocks for one decode row. The shared
// histograms merge into a 256-bin radix one byte at a time. Final offsets
// preserve block order within the two sets of strictly greater and equal keys.
__device__ void distributed_topk(Run &run, uint32_t &epoch) {
  int parts = min(32, max(1, (run.start + run.count + 4095) / 4096));
  int lid = threadIdx.x, wid = lid / 64;
  auto sh = workgroup_scratch();
  if (run.count >= 16 && run.start / 4 >= 8192) {
    filtered_pivots(run, parts, epoch);
  } else {
    for (int t = blockIdx.x; t < run.count; t += gridDim.x) {
      auto &s = radix_row(run.r[t]);
      s.histogram[lid] = 0;
      if (!lid) {
        s.prefix = 0;
        s.rank = 512;
      }
    }
    sync(run.barrier, epoch);
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (int job = blockIdx.x; job < run.count * parts; job += gridDim.x) {
        int t = job / parts, p = job % parts, groups = (run.start + t + 1) / 4;
        if (groups <= 512)
          continue;
        auto &s = radix_row(run.r[t]);
        sh[lid] = 0;
        __syncthreads();
        unsigned mask = shift == 24 ? 0u : ~0u << (shift + 8), prefix = s.prefix;
        int first = groups * p / parts, end = groups * (p + 1) / parts;
        const float *row = run.scores + size_t(t) * run.scoreStride;
        for (int base = first; base < end; base += 256) {
          int b = base + lid;
          unsigned u = b < end ? __float_as_uint(row[b]) : 0;
          bool hit = b < end && (u & mask) == prefix;
          unsigned bucket = (u >> shift) & 255, firstBucket = __shfl(bucket, 0);
          auto same = __ballot(hit && bucket == firstBucket);
          if (!lane() && same)
            atomicAdd(sh + firstBucket, __popcll(same));
          if (hit && bucket != firstBucket)
            atomicAdd(sh + bucket, 1u);
        }
        __syncthreads();
        unsigned count = sh[lid];
        if (count)
          atomicAdd(s.histogram + lid, count);
        __syncthreads();
      }
      sync(run.barrier, epoch);
      for (int t = blockIdx.x; t < run.count; t += gridDim.x) {
        if ((run.start + t + 1) / 4 <= 512)
          continue;
        auto &s = radix_row(run.r[t]);
        int rank = s.rank;
        unsigned count = s.histogram[255 - lid], total = count;
#pragma unroll
        for (int k = 1; k < 64; k *= 2) {
          auto u = __shfl_up(total, k);
          if (lane() >= k)
            total += u;
        }
        if (lane() == 63)
          sh[wid] = total;
        __syncthreads();
        for (int w = 0; w < wid; w++)
          total += sh[w];
        if (total >= rank && total - count < rank) {
          s.rank = rank - int(total - count);
          s.prefix |= unsigned(255 - lid) << shift;
        }
        s.histogram[255 - lid] = 0;
        __syncthreads();
      }
      sync(run.barrier, epoch);
    }
  }
  for (int job = blockIdx.x; job < run.count * parts; job += gridDim.x) {
    int t = job / parts, p = job % parts, groups = (run.start + t + 1) / 4;
    if (groups <= 512)
      continue;
    auto &s = radix_row(run.r[t]);
    unsigned pivot = s.prefix;
    const float *row = run.scores + size_t(t) * run.scoreStride;
    int gt = 0, eq = 0;
    for (int b = groups * p / parts + lid; b < groups * (p + 1) / parts; b += 256) {
      unsigned u = __float_as_uint(row[b]);
      gt += u > pivot;
      eq += u == pivot;
    }
    for (int k = 32; k; k /= 2) {
      gt += __shfl_down(gt, k);
      eq += __shfl_down(eq, k);
    }
    if (!lane()) {
      sh[wid] = gt;
      sh[4 + wid] = eq;
    }
    __syncthreads();
    if (!lid) {
      s.larger[p] = sh[0] + sh[1] + sh[2] + sh[3];
      s.equal[p] = sh[4] + sh[5] + sh[6] + sh[7];
    }
    __syncthreads();
  }
  sync(run.barrier, epoch);
  for (int t = tid(); t < run.count; t += nt()) {
    auto &s = radix_row(run.r[t]);
    int a = 0, b = 0;
    if ((run.start + t + 1) / 4 <= 512)
      continue;
    for (int p = 0; p < parts; p++) {
      int x = s.larger[p], y = s.equal[p];
      s.larger[p] = a;
      s.equal[p] = b;
      a += x;
      b += y;
    }
  }
  sync(run.barrier, epoch);
  for (int job = blockIdx.x; job < run.count * parts; job += gridDim.x) {
    int t = job / parts, p = job % parts, groups = (run.start + t + 1) / 4;
    if (groups <= 512)
      continue;
    auto &s = radix_row(run.r[t]);
    unsigned pivot = s.prefix;
    int gt = s.larger[p], eq = s.equal[p], first = groups * p / parts, end = groups * (p + 1) / parts;
    const float *row = run.scores + size_t(t) * run.scoreStride;
    int *out = run.selected + t * 512;
    for (int base = first; base < end; base += 256) {
      int b = base + lid;
      unsigned u = b < end ? __float_as_uint(row[b]) : 0;
      auto g = __ballot(b < end && u > pivot), e = __ballot(b < end && u == pivot);
      if (!lane()) {
        sh[wid] = __popcll(g);
        sh[4 + wid] = __popcll(e);
      }
      __syncthreads();
      int ix = gt + lane_prefix(g), equal = eq + lane_prefix(e);
      for (int w = 0; w < wid; w++) {
        ix += sh[w];
        equal += sh[4 + w];
      }
      if (b < end) {
        if (u > pivot)
          out[ix] = b;
        else if (u == pivot && equal < s.rank)
          out[512 - s.rank + equal] = b;
      }
      gt += sh[0] + sh[1] + sh[2] + sh[3];
      eq += sh[4] + sh[5] + sh[6] + sh[7];
      __syncthreads();
    }
  }
}
} // namespace q4
