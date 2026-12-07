#pragma once
#include "common.h"
namespace q4 {
// One record describes up to four token/slot pairs routed to the same expert.
// QSA selection scratch is available until the following attention block.
struct ExpertGroup {
  int expert, used, pairs[4];
};
__device__ void group_experts(Row *r, int n, int *plan) {
  if (blockIdx.x)
    return;
  __shared__ int counts[256], bases[256], cursors[256], order[4096];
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
      batch += (counts[j] + 3) / 4;
    }
    *plan = batch;
  }
  __syncthreads();
  for (int p = lid; p < n * 8; p += 256) {
    int w = atomicAdd(cursors + r[p / 8].ids[p % 8], 1);
    order[w] = p;
  }
  __syncthreads();
  auto groups = reinterpret_cast<ExpertGroup *>(plan + 1);
  for (int off = 0; off < counts[lid]; off += 4) {
    auto &g = groups[bases[lid] + off / 4];
    g.expert = lid;
    g.used = min(4, counts[lid] - off);
    for (int j = 0; j < g.used; j++)
      g.pairs[j] = order[cursors[lid] - counts[lid] + off + j];
  }
}
template <bool Down, bool High> __device__ void grouped_projection(const Layer &l, Row *r, const int *plan) {
  constexpr int K = Down ? 512 : D, N = Down ? D : 1024;
  const H *base = l.w[Down ? DOWN : GATEUP];
  const auto groups = reinterpret_cast<const ExpertGroup *>(plan + 1);
  for (int i = wave(); i < *plan * N; i += waves()) {
    const auto &g = groups[i / N];
    int j = i % N, used = g.used;
    size_t off = (size_t(g.expert) * N + j) * K;
    const float *input[4];
    const int8_t *codes[4];
    float factors[4], *output[4];
#pragma unroll
    for (int v = 0; v < 4; v++)
      if (v < used) {
        int p = g.pairs[v], slot = p % 8;
        Row &a = r[p / 8];
        input[v] = Down ? a.mid + slot * K : a.x;
        codes[v] = Down ? a.qm + slot * K : a.qx;
        factors[v] = Down ? a.midScale[slot] : a.xScale;
        output[v] = Down ? a.expert + slot * N + j : a.gu + slot * N + j;
      }
    float acc[4] = {};
    if constexpr (High) {
      for (int k = lane() * 2; k < K; k += 128) {
        uint32_t w = *reinterpret_cast<const uint32_t *>(base + off + k);
#pragma unroll
        for (int v = 0; v < 4; v++)
          if (v < used)
            acc[v] = dot2(w, halfPair(input[v][k], input[v][k + 1]), acc[v]);
      }
    } else {
      const uint8_t *w = reinterpret_cast<const uint8_t *>(base) + off / 32 * 18;
      int part = lane() % 4;
      for (int k = lane() / 4; k < K / 32; k += 16) {
        const uint8_t *p = w + 18 * k;
        float s = __half2float(*reinterpret_cast<const H *>(p));
        auto q = reinterpret_cast<const uint16_t *>(p + 2) + 2 * part;
        uint32_t wa = unpack4(q[0]), wb = unpack4(q[1]);
#pragma unroll
        for (int v = 0; v < 4; v++)
          if (v < used) {
            auto x = reinterpret_cast<const uint32_t *>(codes[v] + 32 * k) + 2 * part;
            int a = 0;
            asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(a) : "v"(wa), "v"(x[0]));
            asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(a) : "v"(wb), "v"(x[1]));
            acc[v] = fmaf(s, float(a), acc[v]);
          }
      }
    }
#pragma unroll
    for (int v = 0; v < 4; v++)
      if (v < used) {
        float out = sum(acc[v]);
        if constexpr (!High)
          out *= factors[v];
        if (!lane())
          *output[v] = fp16(out);
      }
  }
}
} // namespace q4
namespace q4 {
__device__ int dot8nibbles(uint32_t w, uint32_t a, uint32_t b, int s) {
  uint32_t low = (w << 4) & 0xf0f0f0f0u, high = w & 0xf0f0f0f0u;
  asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(s) : "v"(low), "v"(a));
  asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(s) : "v"(high), "v"(b));
  return s;
}
template <bool Down, int W>
__device__ void panel_dot(const H *weights, Row *r, int expert, const int (&pairs)[W], int used, int panel) {
  constexpr int K = Down ? 512 : D, N = Down ? D : 1024;
  int col = 16 * panel + lane() % 16, shard = lane() / 16;
  auto base = reinterpret_cast<const uint8_t *>(weights) + (size_t(expert * N + col) / 64) * (K / 32) * 1152;
  float accum[W] = {};
  const int8_t *src[W];
#pragma unroll
  for (int v = 0; v < W; v++) {
    int p = pairs[v];
    src[v] = Down ? r[p / 8].qm + (p % 8) * 512 : r[p / 8].qx;
  }
  for (int k = shard; k < K / 32; k += 4) {
    const uint8_t *group = base + k * 1152;
    int j = col % 64;
    float s = __half2float(reinterpret_cast<const H *>(group)[j]);
    uint4 w = reinterpret_cast<const uint4 *>(group + 128)[j];
#pragma unroll
    for (int v = 0; v < W; v++)
      if (v < used) {
        const uint4 *a = reinterpret_cast<const uint4 *>(src[v] + k * 32);
        uint4 lo = a[0], hi = a[1];
        int d = dot8nibbles(w.x, lo.x, lo.y, 0);
        d = dot8nibbles(w.y, lo.z, lo.w, d);
        d = dot8nibbles(w.z, hi.x, hi.y, d);
        d = dot8nibbles(w.w, hi.z, hi.w, d);
        accum[v] = fmaf(s, float(d), accum[v]);
      }
  }
#pragma unroll
  for (int v = 0; v < W; v++)
    if (v < used) {
      float sum = accum[v];
      sum += __shfl_down(sum, 32);
      sum += __shfl_down(sum, 16);
      if (!shard) {
        int p = pairs[v], slot = p % 8;
        Row &a = r[p / 8];
        float scale = Down ? a.midScale[slot] : a.xScale;
        float *dst = Down ? a.expert + slot * N : a.gu + slot * N;
        dst[col] = fp16(sum * (scale / 16.f));
      }
    }
}
template <bool Down> __device__ void panel_projection(const Layer &l, Row *r, int n, const int *plan) {
  constexpr int N = Down ? D : 1024, panels = N / 16;
  const H *weights = l.w[Down ? DOWN : GATEUP];
  bool grouped = n >= 32;
  int groups = grouped ? *plan : n * 8;
  for (int i = wave(); i < groups * panels; i += waves()) {
    int group = i / panels, panel = i % panels;
    if (!grouped) {
      int pairs[1] = {group};
      panel_dot<Down, 1>(weights, r, r[group / 8].ids[group % 8], pairs, 1, panel);
      continue;
    }
    const auto &g = reinterpret_cast<const ExpertGroup *>(plan + 1)[group];
    if (g.used == 1) {
      int pairs[1] = {g.pairs[0]};
      panel_dot<Down, 1>(weights, r, g.expert, pairs, 1, panel);
    } else {
      int pairs[4];
      for (int j = 0; j < 4; j++)
        pairs[j] = g.pairs[min(j, g.used - 1)];
      panel_dot<Down, 4>(weights, r, g.expert, pairs, g.used, panel);
    }
  }
}
} // namespace q4
