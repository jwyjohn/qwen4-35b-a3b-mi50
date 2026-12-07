#pragma once
#include "common.h"
namespace q4 {
// A key head shares queries and keys across two value heads. Store the time
// axis contiguously and transpose the 16 lane slices for vector loads.
struct alignas(16) GDNBlock {
  float q[128], k[128], v[256], alpha[2], beta[2];
};
// Each subgroup retains its FP16 state over the input tile.
template <int cols, bool Packed>
__device__ __forceinline__ void gdn_columns(Run &run, H *state, int idx, int col, int h) {
  verifier_rows(run.count);
  constexpr int lanes = 16, keys = 128 / lanes;
  int sub = lane() % lanes;
  float st[cols][keys];
#pragma unroll
  for (int c = 0; c < cols; c++) {
    const H *src = state + (col + c) * 128;
#pragma unroll
    for (int j = 0; j < keys; j++)
      st[c][j] = run.start ? __half2float(src[sub + lanes * j]) : 0;
  }
  for (int t = 0; t < run.count; t++) {
    Row &r = run.r[t];
    const auto &b = reinterpret_cast<const GDNBlock *>(run.scores)[(h / 2) * run.count + t];
    const float *q = r.gu + (h / 2) * 128, *k = q + 2048;
    float kv[keys], qv[keys];
    if constexpr (Packed) {
      auto destQ = reinterpret_cast<float4 *>(qv), destK = reinterpret_cast<float4 *>(kv);
#pragma unroll
      for (int j = 0; j < 2; j++) {
        destQ[j] = reinterpret_cast<const float4 *>(b.q + sub * 8)[j];
        destK[j] = reinterpret_cast<const float4 *>(b.k + sub * 8)[j];
      }
    } else {
#pragma unroll
      for (int j = 0; j < keys; j++) {
        kv[j] = k[sub + lanes * j];
        qv[j] = q[sub + lanes * j];
      }
    }
    float alpha = Packed ? b.alpha[h % 2] : r.alpha[h], beta = Packed ? b.beta[h % 2] : r.beta[h];
#pragma unroll
    for (int c = 0; c < cols; c++) {
      float pred = 0;
#pragma unroll
      for (int j = 0; j < keys; j++) {
        st[c][j] *= alpha;
        pred = fmaf(st[c][j], kv[j], pred);
      }
      pred = row_sum(pred);
      float d = ((Packed ? b.v[col % 256 + c] : r.gu[4096 + col + c]) - pred) * beta, out = 0;
#pragma unroll
      for (int j = 0; j < keys; j++) {
        float next = fp16(fmaf(d, kv[j], st[c][j]));
        st[c][j] = next;
        out = fmaf(next, qv[j], out);
      }
      out = row_sum(out);
      if (!sub) {
        r.c[col + c] = fp16(out * rsqrtf(128.f));
        if (run.verify)
          run.verify[t].delta[idx][col + c] = d;
      }
    }
  }
#pragma unroll
  for (int c = 0; c < cols; c++) {
    H *dst = state + (col + c) * 128;
#pragma unroll
    for (int j = 0; j < keys; j++)
      dst[sub + lanes * j] = H(st[c][j]);
  }
}
__device__ bool packed_gdn_input(const Run &run) {
  return !run.verify && run.count >= 128 && waves() == 480 &&
         size_t(min(run.count, 256)) * run.scoreStride * sizeof(float) >=
             size_t(run.count) * 16 * sizeof(GDNBlock);
}
// The long packed loop uses a separate register allocation. The fixed-width
// verifier keeps its short state update inside the target forward.
#ifndef QWEN4_VERIFY_ROWS
__attribute__((noinline))
#endif
__device__ void gdn_recurrent(Run &run, H *state, int idx) {
  verifier_rows(run.count);
  if (packed_gdn_input(run)) {
    // Fifteen waves cover one value head. Two waves compute three columns
    // per subgroup. The other thirteen compute two.
    int w = wave(), h = w / 15, worker = w % 15;
    int first = worker * 32 / 15, columns = (worker + 1) * 32 / 15 - first;
    int col = h * 128 + first * 4 + (lane() / 16) * columns;
    if (columns == 2)
      gdn_columns<2, true>(run, state, idx, col, h);
    else
      gdn_columns<3, true>(run, state, idx, col, h);
  } else {
    for (int base = wave() * 8; base < 4096; base += waves() * 8) {
      int col = base + (lane() / 16) * 2;
      gdn_columns<2, false>(run, state, idx, col, col / 128);
    }
  }
}
} // namespace q4
