#pragma once
#include "topk.h"
namespace q4 {
// One resident workgroup owns one prefill query. Index scores are nonnegative,
// so the unsigned FP32 encoding has the same order as the scores.
struct SelectionScratch {
  unsigned histogram[256];
  int above[NW], equal[NW];
  unsigned waveSums[NW], nextPrefix;
  int nextRank;
  static constexpr int waveCapacity = 768;
  unsigned values[NW * waveCapacity];
  int ids[NW * waveCapacity];
};
static_assert(sizeof(SelectionScratch) <= 32768);

__device__ __forceinline__ unsigned wave_prefix(unsigned n) {
#pragma unroll
  for (int step = 1; step < 64; step *= 2) {
    unsigned before = __shfl_up(n, step);
    if (lane() >= step)
      n += before;
  }
  return n;
}
// Select one radix digit. rank is one-based within the current prefix.
__device__ void select_digit(SelectionScratch &s, int shift, unsigned &prefix, int &rank) {
  __syncthreads();
  int digit = 255 - threadIdx.x, waveID = threadIdx.x / 64;
  unsigned bins = s.histogram[digit], total = wave_prefix(bins);
  if (lane() == 63)
    s.waveSums[waveID] = total;
  __syncthreads();
  for (int w = 0; w < waveID; w++)
    total += s.waveSums[w];
  if (total - bins < unsigned(rank) && total >= unsigned(rank)) {
    s.nextPrefix = prefix | (unsigned(digit) << shift);
    s.nextRank = rank - (total - bins);
  }
  __syncthreads();
  prefix = s.nextPrefix;
  rank = s.nextRank;
  __syncthreads();
}
__device__ unsigned selection_hint(SelectionScratch &s, const float *scores, int groups, int t) {
  constexpr int samples = 2048;
  unsigned values[samples / 256], prefix = 0;
  int rank = max(1, 1024 * samples / groups);
#pragma unroll
  for (int i = 0; i < samples / 256; i++) {
    int stratum = 256 * i + threadIdx.x;
    int first = groups * stratum / samples, end = groups * (stratum + 1) / samples;
    unsigned hash = (unsigned(stratum) * 2654435761u + unsigned(t) * 1237331u) ^ 0x94d049bbu;
    values[i] = __float_as_uint(scores[first + hash % unsigned(end - first)]);
  }
  for (int shift = 24; shift >= 16; shift -= 8) {
    s.histogram[threadIdx.x] = 0;
    __syncthreads();
    unsigned mask = shift == 24 ? 0u : 0xff000000u;
#pragma unroll
    for (int i = 0; i < samples / 256; i++)
      if ((values[i] & mask) == prefix)
        atomicAdd(s.histogram + ((values[i] >> shift) & 255), 1u);
    select_digit(s, shift, prefix, rank);
  }
  return prefix;
}
__device__ __noinline__ void prefill_topk(Run &run) {
  auto &s = *reinterpret_cast<SelectionScratch *>(workgroup_scratch());
  constexpr int cap = SelectionScratch::waveCapacity;
  int w = threadIdx.x / 64;
  for (int t = blockIdx.x; t < run.count; t += gridDim.x) {
    int groups = (run.start + t + 1) / 4, first = groups * w / NW, end = groups * (w + 1) / NW;
    const float *scores = run.scores + size_t(t) * run.scoreStride;
    unsigned hint = selection_hint(s, scores, groups, t);
    int offset = w * cap, retained = 0;
    // Each wave starts with an equal share of LDS. If one wave exceeds its
    // share, give it space from the other waves and repeat the gather.
    for (int pass = 0; pass < 2; pass++) {
      retained = 0;
      int ties = 0;
      for (int base = (first & ~255); base < end; base += 256) {
        unsigned values[4] = {};
        int key = base + 4 * lane();
        if (key + 3 < groups && !(reinterpret_cast<uintptr_t>(scores + key) & 15)) {
          auto v = *reinterpret_cast<const uint4 *>(scores + key);
          values[0] = v.x;
          values[1] = v.y;
          values[2] = v.z;
          values[3] = v.w;
        } else {
#pragma unroll
          for (int j = 0; j < 4; j++)
            if (key + j < groups)
              values[j] = __float_as_uint(scores[key + j]);
        }
        int count = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          bool valid = key + j >= first && key + j < end;
          count += valid && values[j] > hint;
          ties += valid && values[j] == hint;
        }
        int sum = wave_prefix(count), pos = retained + sum - count;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          if (key + j >= first && key + j < end && values[j] > hint) {
            if (pass || pos < cap) {
              s.values[offset + pos] = values[j];
              s.ids[offset + pos] = key + j;
            }
            pos++;
          }
        }
        retained += __shfl(sum, 63);
      }
      for (int step = 32; step; step /= 2)
        ties += __shfl_down(ties, step);
      if (!lane()) {
        s.above[w] = retained;
        s.equal[w] = ties;
      }
      __syncthreads();
      int count = s.above[0] + s.above[1] + s.above[2] + s.above[3];
      if (pass || count < 512 || count > NW * cap ||
          max(max(s.above[0], s.above[1]), max(s.above[2], s.above[3])) <= cap)
        break;
      offset = 0;
      for (int i = 0; i < w; i++)
        offset += s.above[i];
      __syncthreads();
    }
    int count = s.above[0] + s.above[1] + s.above[2] + s.above[3];
    int ties = s.equal[0] + s.equal[1] + s.equal[2] + s.equal[3];
    bool compact = count >= 512 && count <= NW * cap;
    bool exactHint = count < 512 && count + ties >= 512;
    int length = compact ? retained : end - first;
    int rank = exactHint ? 512 - count : 512;
    unsigned pivot = exactHint ? hint : 0;
    __syncthreads();
    // The complete counts certify the sample. An insufficient or oversized
    // candidate set uses the original score row for exact radix selection.
    for (int shift = exactHint ? -8 : 24; shift >= 0; shift -= 8) {
      s.histogram[threadIdx.x] = 0;
      __syncthreads();
      unsigned mask = shift == 24 ? 0u : ~0u << (shift + 8);
      for (int i = lane(); i < length; i += 64) {
        unsigned v = compact ? s.values[offset + i] : __float_as_uint(scores[first + i]);
        if ((v & mask) == pivot)
          atomicAdd(s.histogram + ((v >> shift) & 255), 1u);
      }
      select_digit(s, shift, pivot, rank);
    }
    auto selected = run.selected + t * 512;
    for (int pass = 0; pass < 2; pass++) {
      int above = 0, equal = 0;
      if (pass)
        for (int i = 0; i < w; i++) {
          above += s.above[i];
          equal += s.equal[i];
        }
      for (int base = 0; base < length; base += 64) {
        int i = base + lane();
        unsigned v = i < length ? (compact ? s.values[offset + i] : __float_as_uint(scores[first + i])) : 0;
        auto gt = __ballot(i < length && v > pivot), eq = __ballot(i < length && v == pivot);
        if (pass && i < length) {
          int id = compact ? s.ids[offset + i] : first + i;
          if (v > pivot)
            selected[above + lane_prefix(gt)] = id;
          else if (v == pivot && equal + lane_prefix(eq) < rank)
            selected[512 - rank + equal + lane_prefix(eq)] = id;
        }
        above += __popcll(gt);
        equal += __popcll(eq);
      }
      if (!pass && !lane()) {
        s.above[w] = above;
        s.equal[w] = equal;
      }
      __syncthreads();
    }
  }
}
} // namespace q4
