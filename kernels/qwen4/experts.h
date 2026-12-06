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
    for (int v = 0; v < used; v++) {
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
        for (int v = 0; v < used; v++)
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
        for (int v = 0; v < used; v++) {
          auto x = reinterpret_cast<const uint32_t *>(codes[v] + 32 * k) + 2 * part;
          int a = 0;
          asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(a) : "v"(wa), "v"(x[0]));
          asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(a) : "v"(wb), "v"(x[1]));
          acc[v] = fmaf(s, float(a), acc[v]);
        }
      }
    }
    for (int v = 0; v < used; v++) {
      float out = sum(acc[v]);
      if constexpr (!High)
        out *= factors[v];
      if (!lane())
        *output[v] = fp16(out);
    }
  }
}
} // namespace q4
