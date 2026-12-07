#pragma once
#include "common.h"
namespace q4 {
constexpr int pivotCapacity = 4096;
constexpr int candidateIDs = 8192;
static_assert(pivotCapacity + candidateIDs <= sizeof(Row::expert) / sizeof(float));
struct RadixRow {
  unsigned histogram[256], prefix;
  int rank, larger[128], equal[128], retained[128];
  unsigned hint;
  int above, ties;
};
__device__ RadixRow &radix_row(Row &r) { return *reinterpret_cast<RadixRow *>(r.gu); }
__device__ int lane_prefix(uint64_t mask) { return __popcll(mask & ((uint64_t(1) << lane()) - 1)); }
// Sample one block per stratum. The sample controls work only. Full-row
// counts certify the pivot. If the bounded candidate slab is insufficient,
// refine the complete score row. Both paths retain the original tie order.
__device__ void filtered_pivots(Run &run, int parts, uint32_t &epoch) {
  int lid = threadIdx.x;
  auto sh = workgroup_scratch();
  for (int t = blockIdx.x; t < run.count; t += gridDim.x) {
    int n = (run.start + t + 1) / 4;
    const float *row = run.scores + size_t(t) * run.scoreStride;
    int first = n * lid / 256, end = n * (lid + 1) / 256;
    unsigned hash = (unsigned(t) * 1237331u + unsigned(lid) * 2654435761u) ^ 0x94d049bbu;
    unsigned sample = __float_as_uint(row[first + hash % unsigned(end - first)]);
    for (int length = 2; length <= 256; length *= 2) {
      for (int offset = length / 2; offset; offset /= 2) {
        unsigned other;
        if (offset < 64) {
          other = __shfl_xor(sample, offset);
        } else {
          sh[lid] = sample;
          __syncthreads();
          other = sh[lid ^ offset];
          __syncthreads();
        }
        bool low = ((lid & length) == 0) == ((lid & offset) == 0);
        sample = low ? min(sample, other) : max(sample, other);
      }
    }
    sh[lid] = sample;
    __syncthreads();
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
    int section = p * 4 + lid / 64, divisions = parts * 4;
    int first = n * section / divisions, end = n * (section + 1) / divisions;
    int slots = candidateIDs / divisions, retained = 0, equal = 0;
    auto *ids = reinterpret_cast<int *>(scratch + pivotCapacity) + section * slots;
    for (int base = first; base < end; base += 64) {
      int i = base + lane();
      float v = i < end ? row[i] : 0.f;
      auto keep = __ballot(i < end && __float_as_uint(v) > hint);
      equal += i < end && __float_as_uint(v) == hint;
      int count = __popcll(keep), start = 0;
      if (!lane() && count)
        start = atomicAdd(&s.above, count);
      start = __shfl(start, 0);
      int offset = lane_prefix(keep);
      if (keep & (uint64_t(1) << lane())) {
        if (start + offset < pivotCapacity)
          scratch[start + offset] = v;
        if (retained + offset < slots)
          ids[retained + offset] = i;
      }
      retained += count;
    }
    for (int k = 32; k; k /= 2)
      equal += __shfl_down(equal, k);
    if (!lane()) {
      s.retained[section] = retained;
      if (equal)
        atomicAdd(&s.ties, equal);
    }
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
    bool compact = s.above >= 512 && s.above <= pivotCapacity;
    int n = compact ? s.above : (run.start + t + 1) / 4;
    const float *row = compact ? run.r[t].expert : run.scores + size_t(t) * run.scoreStride;
    unsigned prefix = 0;
    int rank = 512, firstShift = 24;
    // Keep bounded candidates in LDS across radix passes. Their extreme values
    // identify equal leading bytes in the positive FP32 representation.
    unsigned *values = sh + 512;
    if (compact) {
      float lo = INFINITY, hi = 0;
      for (int i = lid; i < n; i += 256) {
        float value = row[i];
        values[i] = __float_as_uint(value);
        lo = fminf(lo, value);
        hi = fmaxf(hi, value);
      }
      lo = -maxval(-lo);
      hi = maxval(hi);
      if (!lane()) {
        sh[256 + lid / 64] = __float_as_uint(lo);
        sh[260 + lid / 64] = __float_as_uint(hi);
      }
      __syncthreads();
      unsigned lower = min(min(sh[256], sh[257]), min(sh[258], sh[259]));
      unsigned upper = max(max(sh[260], sh[261]), max(sh[262], sh[263]));
      if (lower == upper) {
        prefix = lower;
        firstShift = -8;
      } else {
        firstShift = (31 - __clz(lower ^ upper)) & ~7;
        prefix = firstShift == 24 ? 0 : lower & (~0u << (firstShift + 8));
      }
      __syncthreads();
    }
    for (int shift = firstShift; shift >= 0; shift -= 8) {
      sh[lid] = 0;
      __syncthreads();
      unsigned mask = shift == 24 ? 0 : ~0u << (shift + 8);
      for (int i = lid; i < n; i += 256) {
        unsigned u = compact ? values[i] : __float_as_uint(row[i]);
        if ((u & mask) == prefix)
          atomicAdd(sh + ((u >> shift) & 255), 1u);
      }
      __syncthreads();
      unsigned v = sh[255 - lid], total = v;
#pragma unroll
      for (int k = 1; k < 64; k *= 2) {
        auto p = __shfl_up(total, k);
        if (lane() >= k)
          total += p;
      }
      if (lane() == 63)
        sh[256 + lid / 64] = total;
      __syncthreads();
      for (int i = 0; i < int(lid / 64); i++)
        total += sh[256 + i];
      if (total >= rank && total - v < rank) {
        sh[260] = prefix | (unsigned(255 - lid) << shift);
        sh[261] = rank - (total - v);
      }
      __syncthreads();
      prefix = sh[260];
      rank = sh[261];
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
__device__ __noinline__ void distributed_topk(Run &run, uint32_t &epoch) {
  verifier_rows(run.count);
  int parts = min(32, max(1, (run.start + run.count + 4095) / 4096));
  int lid = threadIdx.x, wid = lid / 64;
  auto sh = workgroup_scratch();
  if (run.start / 4 >= 8192) {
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
  // Each wave owns a contiguous interval. When the sampled bound holds,
  // read the retained IDs in their original order. A full interval handles
  // an overflow or a tie at the sampled score.
  int divisions = parts * 4, slots = candidateIDs / divisions;
  bool filtered = run.start / 4 >= 8192;
  for (int pass = 0; pass < 2; pass++) {
    for (int job = wave(); job < run.count * divisions; job += waves()) {
      int t = job / divisions, section = job % divisions;
      int groups = (run.start + t + 1) / 4;
      if (groups <= 512)
        continue;
      auto &s = radix_row(run.r[t]);
      unsigned pivot = s.prefix;
      int first = groups * section / divisions, n = groups * (section + 1) / divisions - first;
      const float *row = run.scores + size_t(t) * run.scoreStride;
      const auto *ids = reinterpret_cast<const int *>(run.r[t].expert + pivotCapacity) + section * slots;
      bool compact = filtered && pivot > s.hint && s.retained[section] <= slots;
      if (compact)
        n = s.retained[section];
      int gt = pass ? s.larger[section] : 0, eq = pass ? s.equal[section] : 0;
      auto out = run.selected + t * 512;
      int rank = s.rank;
      for (int base = 0; base < n; base += 64) {
        int i = base + lane(), b = first + i;
        if (compact && i < n)
          b = ids[i];
        unsigned u = i < n ? __float_as_uint(row[b]) : 0;
        auto g = __ballot(i < n && u > pivot), e = __ballot(i < n && u == pivot);
        if (pass && i < n) {
          if (u > pivot)
            out[gt + lane_prefix(g)] = b;
          else if (u == pivot && eq + lane_prefix(e) < rank)
            out[512 - rank + eq + lane_prefix(e)] = b;
        }
        gt += __popcll(g);
        eq += __popcll(e);
      }
      if (!pass && !lane()) {
        s.larger[section] = gt;
        s.equal[section] = eq;
      }
    }
    if (!pass) {
      sync(run.barrier, epoch);
      for (int job = wave(); job < run.count * 2; job += waves()) {
        int t = job / 2;
        if ((run.start + t + 1) / 4 <= 512)
          continue;
        auto &s = radix_row(run.r[t]);
        int *counts = job % 2 ? s.equal : s.larger;
        int carry = 0;
        for (int base = 0; base < divisions; base += 64) {
          int i = base + lane(), count = i < divisions ? counts[i] : 0, total = count;
#pragma unroll
          for (int k = 1; k < 64; k *= 2) {
            int prev = __shfl_up(total, k);
            if (lane() >= k)
              total += prev;
          }
          if (i < divisions)
            counts[i] = carry + total - count;
          carry += __shfl(total, 63);
        }
      }
      sync(run.barrier, epoch);
    }
  }
}
} // namespace q4
