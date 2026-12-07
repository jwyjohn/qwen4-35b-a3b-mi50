#pragma once
#include "panels.h"
namespace q4 {
// One record describes up to four token/slot pairs routed to the same expert.
// QSA selection scratch is available until the following attention block.
template <int Width> struct ExpertGroupT {
  int expert, used, pairs[Width];
};
using ExpertGroup = ExpertGroupT<4>;
template <int Width = 4> __device__ void group_experts(Row *r, int n, int *plan) {
  if (blockIdx.x)
    return;
  int *counts = reinterpret_cast<int *>(workgroup_scratch()), *bases = counts + 256, *cursors = bases + 256,
      *order = n <= 512 ? cursors + 256 : plan + size_t(n) * 64;
  int lid = threadIdx.x;
  counts[lid] = 0;
  __syncthreads();
  for (int p = lid; p < n * 8; p += 256)
    atomicAdd(counts + r[p / 8].ids[p % 8], 1);
  __syncthreads();
  if (!lid) {
    int count = 0, batch = 0;
    for (int j = 0; j < 256; j++) {
      cursors[j] = count;
      bases[j] = batch;
      count += counts[j];
      batch += (counts[j] + Width - 1) / Width;
    }
    *plan = batch;
  }
  __syncthreads();
  for (int p = lid; p < n * 8; p += 256) {
    int w = atomicAdd(cursors + r[p / 8].ids[p % 8], 1);
    order[w] = p;
  }
  __syncthreads();
  auto groups = reinterpret_cast<ExpertGroupT<Width> *>(plan + 1);
  for (int off = 0; off < counts[lid]; off += Width) {
    auto &g = groups[bases[lid] + off / Width];
    g.expert = lid;
    g.used = min(Width, counts[lid] - off);
    for (int j = 0; j < g.used; j++)
      g.pairs[j] = order[cursors[lid] - counts[lid] + off + j];
  }
}
// Count each expert's routes per chunk, then scatter the token/slot pairs
// into fixed-width records. Each pair has a unique destination.
template <int Width>
__device__ __noinline__ void parallel_experts(Row *rows, int n, int *plan, uint32_t *flags, uint32_t &epoch) {
  constexpr int Chunk = 1024;
  int lid = threadIdx.x, total = n * 8, chunks = (total + Chunk - 1) / Chunk;
  int *rank = plan + size_t(n) * 64, *offset = rank + total;
  int *bases = offset + chunks * 256, *counts = bases + 256;
  auto local = reinterpret_cast<int *>(workgroup_scratch());
  for (int chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x) {
    local[lid] = 0;
    __syncthreads();
    for (int i = lid; i < Chunk && chunk * Chunk + i < total; i += 256) {
      int p = chunk * Chunk + i, id = rows[p / 8].ids[p % 8];
      rank[p] = atomicAdd(local + id, 1);
    }
    __syncthreads();
    offset[chunk * 256 + lid] = local[lid];
    __syncthreads();
  }
  sync(flags, epoch);
  if (!blockIdx.x) {
    int sum = 0;
    for (int chunk = 0; chunk < chunks; chunk++) {
      int *entry = offset + chunk * 256 + lid, next = *entry;
      *entry = sum;
      sum += next;
    }
    counts[lid] = sum;
    int records = (sum + Width - 1) / Width, prefix = records;
#pragma unroll
    for (int width = 1; width < 64; width *= 2) {
      int v = __shfl_up(prefix, width);
      if (lane() >= width)
        prefix += v;
    }
    if (lane() == 63)
      local[lid / 64] = prefix;
    __syncthreads();
    for (int i = 0; i < lid / 64; i++)
      prefix += local[i];
    bases[lid] = prefix - records;
    if (lid == 255)
      *plan = prefix;
  }
  sync(flags, epoch);
  auto records = reinterpret_cast<ExpertGroupT<Width> *>(plan + 1);
  for (int p = tid(); p < total; p += nt()) {
    int id = rows[p / 8].ids[p % 8];
    int at = offset[(p / Chunk) * 256 + id] + rank[p], slot = at % Width;
    auto &record = records[bases[id] + at / Width];
    record.pairs[slot] = p;
    if (!slot) {
      record.expert = id;
      record.used = min(Width, counts[id] - at);
    }
  }
}
// A short verifier routes up to 64 (row,slot) pairs. Each bit identifies one pair.
__device__ void group_verifier(Row *r, int rows, int *plan) {
  auto membership = workgroup_scratch();
  auto waveTotals = membership + 512;
  int id = threadIdx.x;
  membership[id] = membership[256 + id] = 0;
  __syncthreads();
  if (id < rows * 8)
    atomicOr(membership + (id / 32) * 256 + r[id / 8].ids[id % 8], 1u << (id % 32));
  __syncthreads();
  uint64_t mask = uint64_t(membership[id]) | (uint64_t(membership[256 + id]) << 32);
  unsigned count = __popcll(mask), groups = (count + 3) / 4, inclusive = groups;
#pragma unroll
  for (int k = 1; k < 64; k *= 2) {
    auto x = __shfl_up(inclusive, k);
    if (lane() >= k)
      inclusive += x;
  }
  if (lane() == 63)
    waveTotals[id / 64] = inclusive;
  __syncthreads();
  for (int w = 0; w < id / 64; w++)
    inclusive += waveTotals[w];
  if (id == 255)
    *plan = inclusive;
  auto record = reinterpret_cast<ExpertGroup *>(plan + 1) + inclusive - groups;
  for (unsigned start = 0; start < count; start += 4) {
    record->expert = id;
    record->used = min(4u, count - start);
    for (int i = 0; i < record->used; i++) {
      record->pairs[i] = __builtin_ctzll(mask);
      mask &= mask - 1;
    }
    ++record;
  }
  __syncthreads();
}
// Each wave consumes a weight panel for all tokens assigned to this expert.
template <bool Down, int Width, bool Cached>
__device__ void expert_fp16(const H *w, Row *r, int expert, const int (&pairs)[Width], int used, int panel) {
  constexpr int K = Down ? 512 : D, N = Down ? D : 1024, Cols = 16;
  int col = panel * Cols + lane() % Cols;
  const uint4 *weights = fp16_panel(w, expert * N + col, K, 4);
  const uint4 *x[Width];
#pragma unroll
  for (int t = 0; t < Width; t++) {
    int p = pairs[t];
    Row &v = r[p / 8];
    if constexpr (Cached)
      x[t] = reinterpret_cast<const uint4 *>(workgroup_scratch()) + (Down ? p * (K / 8) : (p / 8) * (K / 8));
    else
      x[t] = reinterpret_cast<const uint4 *>(
          Down ? reinterpret_cast<const uint32_t *>(v.gu) + (p % 8) * (K / 2) : v.panelInput);
  }
  float acc[Width] = {};
  for (int k = lane() / Cols; k < K / 8; k += 64 / Cols) {
    uint4 w8 = weights[k * Cols];
#pragma unroll
    for (int t = 0; t < Width; t++)
      acc[t] = packed_dot8(w8, x[t][k], acc[t]);
  }
#pragma unroll
  for (int t = 0; t < Width; t++)
    if (t < used) {
      float v = acc[t];
      v += __shfl_down(v, 32);
      v += __shfl_down(v, 16);
      if (lane() < Cols) {
        int p = pairs[t];
        float *out = Down ? r[p / 8].expert : r[p / 8].gu;
        out[(p % 8) * N + col] = fp16(v);
      }
    }
}
} // namespace q4
namespace q4 {
__device__ __forceinline__ int dot8nibbles(uint32_t w, uint32_t a, uint32_t b, int s, bool start) {
  uint32_t low = (w << 4) & 0xf0f0f0f0u, high = w & 0xf0f0f0f0u;
#if QWEN4_VERIFY_ROWS == 2
  int first;
  if (start)
    asm("v_dot4_i32_i8 %0,%1,%2,0" : "=v"(first) : "v"(low), "v"(a));
  else
    asm("v_dot4_i32_i8 %0,%1,%2,%3" : "=v"(first) : "v"(low), "v"(a), "v"(s));
  asm("v_dot4_i32_i8 %0,%1,%2,%3" : "=v"(s) : "v"(high), "v"(b), "v"(first));
#else
  asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(s) : "v"(low), "v"(a));
  asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(s) : "v"(high), "v"(b));
#endif
  return s;
}
template <bool Down, int W, bool Cached, bool SingleRoute = false>
__device__ void panel_dot(const H *weights, Row *r, int expert, const int (&pairs)[W], int used, int panel) {
  constexpr int K = Down ? 512 : D, N = Down ? D : 1024;
  int col = 64 * panel + lane();
  auto base = reinterpret_cast<const uint8_t *>(weights) + expert_panel_base((expert * N + col) / 64, K / 32);
  float accum[W] = {};
  const int8_t *src[W];
#pragma unroll
  for (int v = 0; v < W; v++) {
    int p = pairs[v];
    if constexpr (SingleRoute)
      src[v] = reinterpret_cast<const int8_t *>(workgroup_scratch());
    else if constexpr (Cached)
      src[v] = reinterpret_cast<const int8_t *>(workgroup_scratch()) + (Down ? p * K : (p / 8) * K);
    else
      src[v] = Down ? r[p / 8].qm + (p % 8) * 512 : r[p / 8].denseInput;
  }

  // Schedule four independent G32 loads on the longer gate/up projection.
  if constexpr (Cached && !Down) {
    constexpr int Burst = 4;
    for (int k = 0; k < K / 32; k += Burst) {
      uint4 packed[Burst];
      float scales[Burst];
#pragma unroll
      for (int g = 0; g < Burst; g++) {
        const auto *block = base + (k + g) * expertPanels * 1152;
        packed[g] = reinterpret_cast<const uint4 *>(block + 128)[lane()];
        scales[g] = __half2float(reinterpret_cast<const H *>(block)[lane()]);
      }
#pragma unroll
      for (int v = 0; v < W; v++) {
        uint4 a[Burst], b[Burst];
        int dot[Burst] = {};
#pragma unroll
        for (int g = 0; g < Burst; g++) {
          auto p = reinterpret_cast<const uint4 *>(src[v] + (k + g) * 32);
          a[g] = p[0];
          b[g] = p[1];
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int g = 0; g < Burst; g++) {
            uint32_t wt[] = {packed[g].x, packed[g].y, packed[g].z, packed[g].w};
            uint32_t act[] = {a[g].x, a[g].y, a[g].z, a[g].w, b[g].x, b[g].y, b[g].z, b[g].w};
            dot[g] = dot8nibbles(wt[j], act[j * 2], act[j * 2 + 1], dot[g], j == 0);
          }
#pragma unroll
        for (int g = 0; g < Burst; g++)
          accum[v] = fmaf(scales[g], float(dot[g]), accum[v]);
      }
    }
  } else {
#pragma unroll 2
    for (int k = 0; k < K / 32; k++) {
      const uint8_t *group = base + k * expertPanels * 1152;
      int j = col % 64;
      float s = __half2float(reinterpret_cast<const H *>(group)[j]);
      uint4 w = reinterpret_cast<const uint4 *>(group + 128)[j];
#pragma unroll
      for (int v = 0; v < W; v++) {
        const uint4 *a = reinterpret_cast<const uint4 *>(src[v] + k * 32);
        uint4 lo = a[0], hi = a[1];
        int d = dot8nibbles(w.x, lo.x, lo.y, 0, true) + dot8nibbles(w.y, lo.z, lo.w, 0, true) +
                dot8nibbles(w.z, hi.x, hi.y, 0, true) + dot8nibbles(w.w, hi.z, hi.w, 0, true);
        accum[v] = fmaf(s, float(d), accum[v]);
      }
    }
  }
#pragma unroll
  for (int v = 0; v < W; v++)
    if (v < used) {
      int p = pairs[v], slot = p % 8;
      Row &a = r[p / 8];
      float scale = Down ? a.midScale[slot] : a.denseScale;
      float *dst = Down ? a.expert + slot * N : a.gu + slot * N;
      dst[col] = fp16(accum[v] * (scale / 16.f));
    }
}
template <bool Down, bool High, int Width, bool Cached>
__device__ void run_expert_panel(const H *w, Row *r, int expert, const int *items, int used, int panel) {
  int pairs[Width];
#pragma unroll
  for (int j = 0; j < Width; j++)
    pairs[j] = items[min(j, used - 1)];
  if constexpr (High)
    expert_fp16<Down, Width, Cached>(w, r, expert, pairs, used, panel);
  else
    panel_dot<Down, Width, Cached>(w, r, expert, pairs, used, panel);
}
template <bool Down, bool High = false, bool Cached = false>
__device__ void panel_projection(const Layer &l, Row *r, int n, const int *plan) {
  verifier_rows(n);
  constexpr int N = Down ? D : 1024, panels = N / (High ? 16 : 64);
  const H *weights = l.w[Down ? DOWN : GATEUP];
#if QWEN4_VERIFY_ROWS == 2 || QWEN4_VERIFY_ROWS == 3
  if constexpr (Cached && !High && (!Down || QWEN4_VERIFY_ROWS == 2)) {
    constexpr int width = Down ? 512 : D;
    static_assert(panels % NW == 0);
    // All waves in this workgroup consume panels from the same route.
    for (int first = blockIdx.x * NW; first < n * 8 * panels; first += waves()) {
      int pair = first / panels, slot = pair % 8;
      Row &token = r[pair / 8];
      const int8_t *input = Down ? token.qm + slot * width : token.denseInput;
      if (threadIdx.x < width / 16)
        reinterpret_cast<uint4 *>(workgroup_scratch())[threadIdx.x] = reinterpret_cast<const uint4 *>(input)[threadIdx.x];
      __syncthreads();
      int pairs[] = {pair};
      panel_dot<Down, 1, true, true>(weights, r, token.ids[slot], pairs, 1, first % panels + threadIdx.x / 64);
      __syncthreads();
    }
    return;
  }
#endif
  if constexpr (Cached) {
    constexpr int vectors = (High ? 2 : 1) * (Down ? 4096 : 2048) / 16;
    auto dst = reinterpret_cast<uint4 *>(workgroup_scratch());
    for (int i = threadIdx.x; i < n * vectors; i += 256) {
      Row &v = r[i / vectors];
      const uint4 *src;
      if constexpr (High)
        src = Down ? reinterpret_cast<const uint4 *>(v.gu) : reinterpret_cast<const uint4 *>(v.panelInput);
      else
        src = reinterpret_cast<const uint4 *>(Down ? v.qm : v.denseInput);
      dst[i] = src[i % vectors];
    }
    __syncthreads();
  }
  const auto *groups = reinterpret_cast<const ExpertGroup *>(plan + 1);
  bool grouped = n >= 4;
  int count = grouped ? *plan : n * 8;
  for (int i = wave(); i < count * panels; i += waves()) {
    int group = i / panels, panel = i % panels;
    if (!grouped) {
      run_expert_panel<Down, High, 1, Cached>(weights, r, r[group / 8].ids[group % 8], &group, 1, panel);
      continue;
    }
    const auto &g = groups[group];
    if (g.used == 1)
      run_expert_panel<Down, High, 1, Cached>(weights, r, g.expert, g.pairs, 1, panel);
    else if (g.used <= 2)
      run_expert_panel<Down, High, 2, Cached>(weights, r, g.expert, g.pairs, g.used, panel);
    else
      run_expert_panel<Down, High, 4, Cached>(weights, r, g.expert, g.pairs, g.used, panel);
  }
  if constexpr (Cached)
    __syncthreads();
}
} // namespace q4
