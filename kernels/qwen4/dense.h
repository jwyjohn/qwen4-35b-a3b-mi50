#pragma once
#include "panels.h"
#include "w4_tile.h"

namespace q4 {
__device__ bool dense_w4(const H *w) { return uintptr_t(w) >> 63; }
__device__ const uint8_t *dense_bytes(const H *w) {
  return reinterpret_cast<const uint8_t *>(uintptr_t(w) & ~(uintptr_t(1) << 63));
}

// All projections of the same activation share one symmetric A8 row.
__device__ __noinline__ void prepare_dense(Row *r, const uint32_t *packed, int k, int n, uint32_t *flags,
                                           uint32_t &epoch) {
  for (int t = wave(); t < n; t += waves()) {
    auto x = reinterpret_cast<const H *>(row(packed, t));
    float peak = 0;
    for (int j = lane(); j < k; j += 64)
      peak = fmaxf(peak, fabsf(__half2float(x[j])));
    float scale = maxval(peak) / 127.f, inv = scale ? 1.f / scale : 0.f;
    if (!lane())
      r[t].denseScale = scale;
    for (int j = lane(); j < k; j += 64)
      r[t].denseInput[j] = int8_t(rintf(fminf(127.f, fmaxf(-127.f, __half2float(x[j]) * inv))));
  }
  sync(flags, epoch);
}

// Gate matrices with fewer than 64 outputs keep their portable nibble layout.
__device__ __noinline__ void dense_narrow(const uint8_t *base, Row *r, float *out, int k, int m, int n) {
  for (int task = wave(); task < n * m; task += waves()) {
    int t = task / m, c = task % m;
    float acc = 0;
    for (int g = lane(); g < k / 32; g += 64) {
      const uint8_t *w = base + size_t(c * (k / 32) + g) * 18;
      int dot = 0;
      for (int j = 0; j < 16; j++) {
        unsigned b = w[2 + j];
        int lo = int(b & 15) - int((b & 8) << 1), hi = int(b >> 4) - int((b & 128) >> 3);
        dot += lo * r[t].denseInput[g * 32 + 2 * j] + hi * r[t].denseInput[g * 32 + 2 * j + 1];
      }
      acc = fmaf(float(dot), __half2float(*reinterpret_cast<const H *>(w)), acc);
    }
    acc = sum(acc);
    if (!lane())
      row(out, t)[c] = fp16(acc * r[t].denseScale);
  }
}

// Use the K dimension to fill the machine for narrow verifier matrices.
// Each workgroup computes Columns outputs for Width consecutive tokens.
template <int Width, int Columns>
__device__ __noinline__ void dense_short(const uint8_t *w, Row *r, float *out, int k, int m, int n,
                                         int stride) {
  constexpr int Parts = 256 / Columns;
  const int groups = k / 32, tiles = m / Columns;
  int lid = threadIdx.x, part = lid / Columns, ch = lid % Columns;
  auto partial = reinterpret_cast<float(*)[Width][Columns]>(workgroup_scratch());
  for (int job = blockIdx.x; job < ((n + Width - 1) / Width) * tiles; job += gridDim.x) {
    const int t0 = job / tiles * Width, c = job % tiles * Columns + ch;
    const uint8_t *panel = w + size_t(c / 64) * groups * 1152;
    float acc[Width] = {};
    for (int g = part; g < groups; g += Parts) {
      const auto *p = panel + g * 1152;
      uint4 wt = reinterpret_cast<const uint4 *>(p + 128)[c % 64];
      uint32_t words[4] = {wt.x, wt.y, wt.z, wt.w};
      float scale = __half2float(reinterpret_cast<const H *>(p)[c % 64]);
#pragma unroll
      for (int t = 0; t < Width; t++) {
        const auto *x = reinterpret_cast<const uint4 *>(r[min(t0 + t, n - 1)].denseInput + 32 * g);
        uint4 a = x[0], b = x[1];
        uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          dot = __builtin_amdgcn_sdot4((words[j] << 4) & 0xf0f0f0f0u, v[2 * j], dot, false);
          dot = __builtin_amdgcn_sdot4(words[j] & 0xf0f0f0f0u, v[2 * j + 1], dot, false);
        }
        acc[t] = fmaf(float(dot), scale, acc[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < Width; t++) {
      float v = acc[t];
#pragma unroll
      for (int shift = 32; shift >= Columns; shift /= 2)
        v += __shfl_down(v, shift);
      if (lane() < Columns)
        partial[lid / 64][t][ch] = v;
    }
    __syncthreads();
    for (int i = lid; i < Width * Columns; i += 256) {
      int t = i / Columns, col = i % Columns;
      if (t0 + t < n) {
        float value =
            ((partial[0][t][col] + partial[1][t][col]) + (partial[2][t][col] + partial[3][t][col])) *
            (r[t0 + t].denseScale / 16.f);
        int output = job % tiles * Columns + col;
        if (stride)
          out[(t0 + t) * stride + output] = value;
        else
          row(out, t0 + t)[output] = fp16(value);
      }
    }
    __syncthreads();
  }
}
template <int Width>
__device__ void dense_verify(const uint8_t *w, Row *r, float *out, int k, int m, int n, int stride) {
  if (m <= 640)
    dense_short<Width, 4>(w, r, out, k, m, n, stride);
  else if (m <= 4096)
    dense_short<Width, 16>(w, r, out, k, m, n, stride);
  else
    dense_short<Width, 32>(w, r, out, k, m, n, stride);
}
struct DenseOperands {
  Row *rows;
  float *dst;
  __device__ const int8_t *input(int i) const { return rows[i].denseInput; }
  __device__ float *output(int i) const { return row(dst, i); }
  __device__ float scale(int i) const { return rows[i].denseScale; }
};
template <int Rows, int Cols>
__device__ __forceinline__ void dense_tile(const uint8_t *w, Row *r, float *out, int k, int used, int panel) {
  int col = panel * Cols;
  w4_tile<Rows, Cols>(w + size_t(col / 64) * (k / 32) * 1152, k, DenseOperands{r, out + col}, used);
}

template <int Cols>
__device__ __noinline__ void dense_long(const uint8_t *w, Row *r, float *out, int k, int m, int n) {
  constexpr int Rows = 64;
  const int panels = m / Cols;
  for (int job = blockIdx.x; job < ((n + Rows - 1) / Rows) * panels; job += gridDim.x) {
    int t = job / panels * Rows;
    dense_tile<Rows, Cols>(w, r + t, row(out, t), k, min(Rows, n - t), job % panels);
  }
}
__device__ void dense_project(const H *w, Row *r, float *out, int k, int m, int n, int stride = 0) {
  const uint8_t *weights = dense_bytes(w);
  if (m < 64)
    dense_narrow(weights, r, out, k, m, n);
  else if (n >= 16 && !stride) {
    if (n >= 256 && m >= 2048)
      dense_long<128>(weights, r, out, k, m, n);
    else
      dense_long<64>(weights, r, out, k, m, n);
  }
  else if (n == 1)
    dense_verify<1>(weights, r, out, k, m, n, stride);
  else if (n <= 4)
    dense_verify<verifier_width(4)>(weights, r, out, k, m, n, stride);
  else
    dense_verify<verifier_width(8)>(weights, r, out, k, m, n, stride);
}
template <int K, int M>
__device__ void target_projection(const H *w, Row *r, const uint32_t *x, float *out, int n) {
  if (dense_w4(w))
    dense_project(w, r, out, K, M, n);
  else if constexpr (M < 64)
    small_projection<K, M>(w, x, out, n);
  else
    linear_panel<K, M>(w, x, out, n);
}
} // namespace q4
