#pragma once
#include "common.h"
namespace q4 {
// Four 16-lane subgroups share the query and key for neighboring value
// columns. A subgroup retains two columns of FP16 state over the input tile.
__device__ void gdn_recurrent(Run &run, H *state, int idx) {
  constexpr int lanes = 16, cols = 2, keys = 128 / lanes, perWave = 64 / lanes * cols;
  int sub = lane() % lanes;
  for (int base = wave() * perWave; base < 4096; base += waves() * perWave) {
    int col = base + (lane() / lanes) * cols, h = col / 128;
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
      const float *q = r.gu + (h / 2) * 128, *k = q + 2048;
      float kv[keys], qv[keys];
#pragma unroll
      for (int j = 0; j < keys; j++) {
        kv[j] = k[sub + lanes * j];
        qv[j] = q[sub + lanes * j];
      }
      float alpha = r.alpha[h], beta = r.beta[h];
#pragma unroll
      for (int c = 0; c < cols; c++) {
        float pred = 0;
#pragma unroll
        for (int j = 0; j < keys; j++) {
          st[c][j] *= alpha;
          pred = fmaf(st[c][j], kv[j], pred);
        }
#pragma unroll
        for (int offset = lanes / 2; offset; offset /= 2)
          pred += __shfl_xor(pred, offset);
        float d = (r.gu[4096 + col + c] - pred) * beta, out = 0;
#pragma unroll
        for (int j = 0; j < keys; j++) {
          float next = fp16(fmaf(d, kv[j], st[c][j]));
          st[c][j] = next;
          out = fmaf(next, qv[j], out);
        }
#pragma unroll
        for (int offset = lanes / 2; offset; offset /= 2)
          out += __shfl_xor(out, offset);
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
}
} // namespace q4
