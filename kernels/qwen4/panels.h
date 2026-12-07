#pragma once
#include "common.h"

namespace q4 {
// Wide dense matrices store 64 contiguous channels for the tiled GEMM.
// The verifier partitions each panel across several short dot products.
__device__ int panel_shift(int n, int m) {
  if (n == 8192 && m == 256)
    return 6;
  return n >= 512 && m >= 1024 ? 6 : n >= 1024 && m <= 512 ? 0 : n >= 512 ? 2 : 3;
}
__device__ const uint4 *fp16_panel(const H *w, int col, int width, int shift) {
  return reinterpret_cast<const uint4 *>(w) + (size_t(col >> shift) * (width / 8) << shift) +
         (col & ((1 << shift) - 1));
}
__device__ uint4 read_activation8(const float *p) {
  float4 x = reinterpret_cast<const float4 *>(p)[0];
  float4 y = reinterpret_cast<const float4 *>(p)[1];
  return make_uint4(halfPair(x.x, x.y), halfPair(x.z, x.w), halfPair(y.x, y.y), halfPair(y.z, y.w));
}
__device__ float packed_dot8(uint4 w, uint4 x, float v) {
  v = dot2(w.x, x.x, v);
  v = dot2(w.y, x.y, v);
  v = dot2(w.z, x.z, v);
  return dot2(w.w, x.w, v);
}
// Pack each activation once. Several projections of the same hidden state share it.
__device__ void pack_input(float *x, uint32_t *out, int n, int rows, uint32_t *f, uint32_t &e) {
  verifier_rows(rows);
  for (int i = tid(); i < rows * (n / 8); i += nt()) {
    int t = i / (n / 8), k = i % (n / 8);
    reinterpret_cast<uint4 *>(row(out, t))[k] = read_activation8(row(x, t) + k * 8);
  }
  sync(f, e);
}
template <int Width, int Cols, bool Raw = false, int Physical = Cols, bool Cached = false>
__device__ __forceinline__ void panel_short(const H *w, const uint32_t *x, float *out, int n, int m, int rows,
                                            const float *factors = nullptr) {
  verifier_rows(rows);
  constexpr int shards = 64 / Cols;
  auto cache = reinterpret_cast<uint4 *>(workgroup_scratch());
  if constexpr (Cached) {
    for (int i = threadIdx.x; i < Width * (n / 8); i += 256) {
      int t = i / (n / 8), k = i % (n / 8);
      cache[i] = reinterpret_cast<const uint4 *>(row(x, min(t, rows - 1)))[k];
    }
    __syncthreads();
  }
  for (int task = wave(); task < (m / Cols) * ((rows + Width - 1) / Width); task += waves()) {
    int col = task % (m / Cols) * Cols + lane() % Cols, t0 = task / (m / Cols) * Width;
    int used = min(Width, rows - t0);
    const uint4 *weights = fp16_panel(w, col, n, __builtin_ctz(Physical));
    const uint4 *activations[Width];
#pragma unroll
    for (int t = 0; t < Width; t++)
      if constexpr (Cached)
        activations[t] = cache + t * (n / 8);
      else
        activations[t] = reinterpret_cast<const uint4 *>(row(x, t0 + min(t, used - 1)));
    float acc[Width] = {};
    // Read four consecutive stripes before consuming them. The gfx906
    // verifier can overlap these HBM requests with independent dot products.
    constexpr int burst = 4;
    for (int k = lane() / Cols; k < n / 8; k += shards * burst) {
      uint4 wt[burst];
#pragma unroll
      for (int j = 0; j < burst; j++)
        wt[j] = weights[(k + j * shards) * Physical];
#pragma unroll
      for (int t = 0; t < Width; t++) {
        uint4 inputs[burst];
#pragma unroll
        for (int j = 0; j < burst; j++)
          inputs[j] = activations[t][k + j * shards];
#pragma unroll
        for (int j = 0; j < burst; j++)
          acc[t] = packed_dot8(wt[j], inputs[j], acc[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < Width; t++)
      if (t < used) {
        float v = acc[t];
#pragma unroll
        for (int shift = 32; shift >= Cols; shift /= 2)
          v += __shfl_down(v, shift);
        if (lane() < Cols)
          if constexpr (Raw)
            row(out, t0 + t)[col] = v * (factors ? *row(factors, t0 + t) : 1.f);
          else
            row(out, t0 + t)[col] = fp16(v);
      }
  }
  if constexpr (Cached)
    __syncthreads();
}
template <int M, int Splits = 1>
__device__ __forceinline__ void panel_gemm(const H *w, const uint32_t *x, float *out, int n, int m,
                                           int rows) {
  constexpr int depth = 16;
  constexpr int mr = M / 16;
  auto b = reinterpret_cast<uint32_t (*)[64]>(workgroup_scratch());
  auto a = reinterpret_cast<uint32_t (*)[M]>(workgroup_scratch() + depth * 64);
  int lid = threadIdx.x, c = (lid % 16) * 4, r = (lid / 16) * mr, panels = m / 64;
  for (int job = blockIdx.x; job < Splits * panels * ((rows + M - 1) / M); job += gridDim.x) {
    int tile = job / Splits, stripe = job % Splits;
    int c0 = tile % panels * 64, t0 = tile / panels * M;
    int shift = panel_shift(n, m), pw = 1 << shift;
    int j = (lid >> (shift + 2)) * pw + (lid & (pw - 1)), kblock = (lid >> shift) & 3;
    const uint4 *src = fp16_panel(w, c0 + j, n, shift);
    float sum[mr][4] = {};
    for (int start = stripe * (n / Splits); start < (stripe + 1) * (n / Splits); start += 32) {
      uint4 v = src[((start / 8) + kblock) * pw];
      int k = kblock * 4;
      b[k][j] = v.x;
      b[k + 1][j] = v.y;
      b[k + 2][j] = v.z;
      b[k + 3][j] = v.w;
      if (lid < M * 4) {
        int t = lid / 4, l = lid % 4 * 4;
        uint4 u = t0 + t < rows ? reinterpret_cast<const uint4 *>(row(x, t0 + t))[(start + 2 * l) / 8]
                                : make_uint4(0, 0, 0, 0);
        a[l][t] = u.x;
        a[l + 1][t] = u.y;
        a[l + 2][t] = u.z;
        a[l + 3][t] = u.w;
      }
      __syncthreads();
#pragma unroll 4
      for (int k = 0; k < depth; k++) {
        uint4 wb = *reinterpret_cast<const uint4 *>(&b[k][c]);
#pragma unroll
        for (int rj = 0; rj < mr; rj++) {
          uint32_t at = a[k][r + rj];
          sum[rj][0] = dot2(wb.x, at, sum[rj][0]);
          sum[rj][1] = dot2(wb.y, at, sum[rj][1]);
          sum[rj][2] = dot2(wb.z, at, sum[rj][2]);
          sum[rj][3] = dot2(wb.w, at, sum[rj][3]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int rj = 0; rj < mr; rj++)
      if (t0 + r + rj < rows) {
        auto *dst = reinterpret_cast<float4 *>(row(out, t0 + r + rj) + stripe * m + c0 + c);
        if constexpr (Splits > 1)
          *dst = make_float4(sum[rj][0], sum[rj][1], sum[rj][2], sum[rj][3]);
        else
          *dst = make_float4(fp16(sum[rj][0]), fp16(sum[rj][1]), fp16(sum[rj][2]), fp16(sum[rj][3]));
      }
  }
}
// Store four successive half pairs in K-major order for the dot loop.
template <int Columns>
__device__ __forceinline__ void stage_panel_vector(uint32_t (*tile)[Columns], int k, int idx, uint4 values) {
  tile[k][idx] = values.x;
  tile[k + 1][idx] = values.y;
  tile[k + 2][idx] = values.z;
  tile[k + 3][idx] = values.w;
}

// Each lane updates eight rows and eight channels. Fetch the next K stripe
// before consuming the current stripe in LDS.
enum class PanelUse { Linear, ResidualMix, SharedRouter, QsaKVIndex };
template <int Shift, int ColumnStripe = 8, int RowStripe = 8, int Splits = 1, PanelUse Use = PanelUse::Linear>
__device__ __noinline__ void large_panel(const H *w, const uint32_t *input, float *out, int kdim, int m,
                                         int rows, Row *controls = nullptr, const Layer *layer = nullptr) {
  constexpr bool MixControls = Use == PanelUse::ResidualMix;
  constexpr bool SharedRouter = Use == PanelUse::SharedRouter, QsaInputs = Use == PanelUse::QsaKVIndex;
  static_assert(!(SharedRouter || QsaInputs) || (Shift == 0 && Splits == 1));
  static_assert(!MixControls || (ColumnStripe == 8 && RowStripe == 4 && Splits == 1));
  auto weights = reinterpret_cast<uint32_t (*)[128]>(workgroup_scratch());
  auto inputs = weights + 16;
  int lid = threadIdx.x, col = lid % 16 * ColumnStripe, rowBase = lid / 16 * RowStripe;
  for (int job = blockIdx.x; job < Splits * (m / 128) * ((rows + 127) / 128); job += gridDim.x) {
    int tile = job / Splits, k0 = (job % Splits) * (kdim / Splits);
    int c0 = tile % (m / 128) * (MixControls ? 32 : 128), t0 = tile / (m / 128) * 128;
    const H *weight = w;
    float *output = out;
    int weightShift = Shift;
    if constexpr (SharedRouter || QsaInputs) {
      // The three projections share an input. The QSA index stores four channels per panel.
      if (c0 >= 1024) {
        weight = layer->w[SharedRouter ? ROUTER : IDX];
        output = SharedRouter ? controls->route : controls->idx;
        weightShift = SharedRouter ? 0 : 2;
        c0 -= 1024;
      } else if (c0 >= 512) {
        weight = layer->w[SharedRouter ? SU : AV];
        output = SharedRouter ? controls->su : controls->c;
        c0 -= 512;
      }
    }
    int physical = 1 << weightShift;
    int sourceCol = (lid / (4 * physical)) * physical + lid % physical, sourceGroup = lid / physical % 4;
    // Interleave the four residual streams in LDS. Two adjacent outputs then belong to one lane.
    int channel = MixControls ? sourceCol % 32 + (sourceCol / 32) * D : sourceCol;
    int slot = MixControls ? (sourceCol % 32 / 2) * 8 + sourceCol % 2 + sourceCol / 32 * 2 : sourceCol;
    auto w0 = fp16_panel(weight, c0 + channel, kdim, weightShift) + (sourceGroup + k0 / 8) * physical;
    // Duplicated tail rows supply a valid source address. Only valid rows are written.
    auto x0 = reinterpret_cast<const uint4 *>(row(input, min(t0 + lid / 4, rows - 1))) + lid % 4 + k0 / 8;
    auto x1 =
        reinterpret_cast<const uint4 *>(row(input, min(t0 + lid / 4 + 64, rows - 1))) + lid % 4 + k0 / 8;
    uint4 wl = w0[0], wh = w0[(MixControls ? 2 * D / 8 : 8) * kdim], xl = x0[0], xh = x1[0];
    float acc[8][8] = {};
    for (int start = 0; start < kdim / Splits; start += 32) {
      stage_panel_vector(weights, 4 * sourceGroup, slot, wl);
      stage_panel_vector(weights, 4 * sourceGroup, slot + (MixControls ? 4 : 64), wh);
      stage_panel_vector(inputs, 4 * (lid % 4), lid / 4, xl);
      stage_panel_vector(inputs, 4 * (lid % 4), lid / 4 + 64, xh);
      __syncthreads();
      if (start + 32 < kdim / Splits) {
        w0 += 4 * physical;
        x0 += 4;
        x1 += 4;
        wl = w0[0];
        wh = w0[(MixControls ? 2 * D / 8 : 8) * kdim];
        xl = x0[0];
        xh = x1[0];
        asm volatile("" : : "v"(wl.x), "v"(wh.x), "v"(xl.x), "v"(xh.x));
      }
#pragma unroll 4
      for (int k = 0; k < 16; k++) {
        const auto *w = reinterpret_cast<const uint4 *>(&weights[k][col]);
        const auto *x = reinterpret_cast<const uint4 *>(&inputs[k][rowBase]);
        uint4 ws[2] = {w[0], w[ColumnStripe == 4 ? 16 : 1]}, xs[2] = {x[0], x[RowStripe == 4 ? 16 : 1]};
        auto channels = reinterpret_cast<const uint32_t *>(ws);
        auto activations = reinterpret_cast<const uint32_t *>(xs);
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
          for (int j = 0; j < 8; j++)
            acc[i][j] = dot2(activations[i], channels[j], acc[i][j]);
      }
      __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      int t = t0 + rowBase + (i / RowStripe) * 16 * RowStripe + i % RowStripe;
      if (t >= rows)
        continue;
      if constexpr (MixControls) {
        int j = c0 + (lid % 16) * 2;
        float x = 0, y = 0;
#pragma unroll
        for (int stream = 0; stream < 4; stream++) {
          auto norm =
              __half22float2(*reinterpret_cast<const __half2 *>(controls[t].controlNorm + stream * D + j));
          x += norm.x * sig(fp16(acc[i][2 * stream]));
          y += norm.y * sig(fp16(acc[i][2 * stream + 1]));
        }
        x = fp16(x * .25f);
        y = fp16(y * .25f);
        *reinterpret_cast<float2 *>(controls[t].x + j) = make_float2(x, y);
        controls[t].panelInput[j / 2] = halfPair(x, y);
      } else {
#pragma unroll
        for (int j = 0; j < 8; j += 4) {
          auto dest = reinterpret_cast<float4 *>(row(output, t) + (job % Splits) * m + c0 + col +
                                                 (j / ColumnStripe) * 16 * ColumnStripe + j % ColumnStripe);
          if constexpr (Splits > 1)
            *dest = make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
          else
            *dest =
                make_float4(fp16(acc[i][j]), fp16(acc[i][j + 1]), fp16(acc[i][j + 2]), fp16(acc[i][j + 3]));
        }
      }
    }
  }
}
template <int Width, bool Raw = false, bool Cached = false>
__device__ __forceinline__ void short_projection(const H *w, const uint32_t *x, float *out, int n, int m,
                                                 int rows, const float *factors = nullptr) {
  verifier_rows(rows);
  int shift = panel_shift(n, m);
  if (shift == 6)
    panel_short<Width, 4, Raw, 64, Cached>(w, x, out, n, m, rows, factors);
  else if (shift == 0)
    panel_short<Width, 1, Raw, 1, Cached>(w, x, out, n, m, rows, factors);
  else if (shift == 2)
    panel_short<Width, 4, Raw, 4, Cached>(w, x, out, n, m, rows, factors);
  else
    panel_short<Width, 8, Raw, 8, Cached>(w, x, out, n, m, rows, factors);
}
// The 8192 by 256 hyperconnection projects into too few channel panels to
// fill the card. Assign independent K stripes and merge their FP32 results.
constexpr int controlSplits = 8;
constexpr int shortControlSplits = 16;
constexpr int wideControlSplits = 32;
__device__ int control_splits(int rows) {
  return rows < 16 ? shortControlSplits : rows >= 64 ? wideControlSplits : controlSplits;
}
template <int Width> __device__ void small_control(const H *w, Row *r, int n) {
  verifier_rows(n);
  constexpr int K = 8192, M = 256, C = 16, S = shortControlSplits, span = K / S / 8;
  int lid = threadIdx.x, waveIn = lid / 64, channel = lane() % C, part = lid / C;
  auto tile = reinterpret_cast<uint4(*)[span]>(workgroup_scratch());
  auto partial = reinterpret_cast<float (*)[Width][C]>(workgroup_scratch() + Width * span * 4);
  for (int job = blockIdx.x; job < (M / C) * S * ((n + Width - 1) / Width); job += gridDim.x) {
    int col = job % (M / C) * C + channel, stripe = job / (M / C) % S, t0 = job / ((M / C) * S) * Width;
    for (int i = lid; i < Width * span; i += 256) {
      int t = i / span, k = i % span;
      const uint4 *x = reinterpret_cast<const uint4 *>(r[min(t0 + t, n - 1)].controlNorm);
      tile[t][k] = x[stripe * span + k];
    }
    __syncthreads();
    float sum[Width] = {};
    const uint4 *wt = fp16_panel(w, col, K, 6) + stripe * span * 64;
#pragma unroll
    for (int k = part; k < span; k += 256 / C) {
      uint4 b = wt[k * 64];
#pragma unroll
      for (int t = 0; t < Width; t++)
        sum[t] = packed_dot8(b, tile[t][k], sum[t]);
    }
#pragma unroll
    for (int t = 0; t < Width; t++) {
      float p = sum[t];
#pragma unroll
      for (int k = 32; k >= C; k /= 2)
        p += __shfl_down(p, k);
      if (lane() < C)
        partial[waveIn][t][channel] = p;
    }
    __syncthreads();
    for (int i = lid; i < Width * C; i += 256) {
      int t = i / C, c = i % C;
      if (t0 + t < n)
        r[t0 + t].a[stripe * M + col - channel + c] =
            (partial[0][t][c] + partial[1][t][c]) + (partial[2][t][c] + partial[3][t][c]);
    }
    __syncthreads();
  }
}
__device__ __noinline__ void control_down(const H *w, Row *r, int n, bool compactFirst) {
  verifier_rows(n);
  if (n >= 1024 || compactFirst)
    large_panel<6, 4, 4, wideControlSplits>(w, reinterpret_cast<const uint32_t *>(r->controlNorm), r->a, 8192,
                                            256, n);
  else if (n >= 64)
    panel_gemm<64, wideControlSplits>(w, reinterpret_cast<const uint32_t *>(r->controlNorm), r->a, 8192, 256,
                                      n);
  else if (n >= 16)
    panel_gemm<32, controlSplits>(w, reinterpret_cast<const uint32_t *>(r->controlNorm), r->a, 8192, 256, n);
  else if (n == 1)
    small_control<1>(w, r, n);
  else if (n <= 4)
    small_control<verifier_width(4)>(w, r, n);
  else
    small_control<verifier_width(8)>(w, r, n);
}
// A verifier block shares one 512-value activation stripe across four waves.
template <int Width>
__device__ __noinline__ void verifier_projection(const H *w, const uint32_t *x, float *out, int n, int m,
                                                 int rows) {
  verifier_rows(rows);
  constexpr int Columns = 32, Depth = 512, Burst = 2, span = Depth / 8;
  int lid = threadIdx.x, ch = lid % Columns, part = lid / Columns;
  auto tile = reinterpret_cast<uint4(*)[span]>(workgroup_scratch());
  auto partial = reinterpret_cast<float (*)[Width][Columns]>(workgroup_scratch());
  for (int task = blockIdx.x; task < (m / Columns) * ((rows + Width - 1) / Width); task += gridDim.x) {
    int t0 = task / (m / Columns) * Width, c0 = task % (m / Columns) * Columns;
    const uint4 *weights = fp16_panel(w, c0 + ch, n, 6);
    float acc[Width] = {};
    for (int start = 0; start < n / 8; start += span) {
      for (int i = lid; i < Width * span; i += 256) {
        int t = i / span, k = i % span;
        tile[t][k] = reinterpret_cast<const uint4 *>(row(x, t0 + min(t, rows - t0 - 1)))[start + k];
      }
      __syncthreads();
      for (int k0 = part; k0 < span; k0 += (256 / Columns) * Burst) {
        uint4 wt[Burst];
#pragma unroll
        for (int j = 0; j < Burst; j++)
          wt[j] = weights[(start + k0 + j * (256 / Columns)) * 64];
#pragma unroll
        for (int t = 0; t < Width; t++) {
#pragma unroll
          for (int j = 0; j < Burst; j++)
            acc[t] = packed_dot8(wt[j], tile[t][k0 + j * (256 / Columns)], acc[t]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < Width; t++) {
      float d = acc[t];
#pragma unroll
      for (int s = 32; s >= Columns; s /= 2)
        d += __shfl_down(d, s);
      if (lane() < Columns)
        partial[lid / 64][t][ch] = d;
    }
    __syncthreads();
    for (int i = lid; i < Width * Columns; i += 256) {
      int t = i / Columns, c = i % Columns;
      if (t0 + t < rows)
        row(out, t0 + t)[c0 + c] =
            fp16((partial[0][t][c] + partial[1][t][c]) + (partial[2][t][c] + partial[3][t][c]));
    }
    __syncthreads();
  }
}
// A 32-row tile supplies enough independent workgroups on short prompts.
// Every group stages four K stripes. The dot products retain their original order.
template <int Columns>
__device__ __noinline__ void prompt_panel(const H *matrix, const uint32_t *input, float *output,
                                          int width, int channels, int rows) {
  constexpr int Rows = 32, outputs = Columns / 16;
  auto weights = reinterpret_cast<uint32_t (*)[Columns]>(workgroup_scratch());
  auto inputs = reinterpret_cast<uint32_t (*)[Rows]>(weights + 16);
  int lid = threadIdx.x, rowBase = (lid / 16) * 2, column = (lid % 16) * outputs;
  int panels = channels / Columns;
  for (int job = blockIdx.x; job < ((rows + Rows - 1) / Rows) * panels; job += gridDim.x) {
    int c0 = (job % panels) * Columns, t0 = (job / panels) * Rows;
    int channel = lid % 64, stripe = lid / 64;
    auto wp = fp16_panel(matrix, c0 + channel, width, 6) + stripe * 64;
    auto xp = reinterpret_cast<const uint4 *>(row(input, min(t0 + lid / 4, rows - 1))) + lid % 4;
    uint4 left = wp[0], right = {}, activation = {};
    if constexpr (Columns == 128)
      right = wp[8 * width];
    if (lid < Rows * 4)
      activation = xp[0];
    float accum[2][outputs] = {};
    for (int start = 0; start < width; start += 32) {
      stage_panel_vector(weights, stripe * 4, channel, left);
      if constexpr (Columns == 128)
        stage_panel_vector(weights, stripe * 4, channel + 64, right);
      if (lid < Rows * 4)
        stage_panel_vector(inputs, (lid % 4) * 4, lid / 4, activation);
      __syncthreads();
      if (start + 32 < width) {
        wp += 256;
        xp += 4;
        left = wp[0];
        if constexpr (Columns == 128)
          right = wp[8 * width];
        if (lid < Rows * 4)
          activation = xp[0];
        asm volatile("" : : "v"(left.x));
      }
#pragma unroll 4
      for (int k = 0; k < 16; k++) {
#pragma unroll
        for (int j = 0; j < outputs; j += 4) {
          uint4 w = *reinterpret_cast<const uint4 *>(&weights[k][column + j]);
#pragma unroll
          for (int t = 0; t < 2; t++) {
            uint32_t x = inputs[k][rowBase + t];
            float *a = accum[t] + j;
            a[0] = dot2(w.x, x, a[0]);
            a[1] = dot2(w.y, x, a[1]);
            a[2] = dot2(w.z, x, a[2]);
            a[3] = dot2(w.w, x, a[3]);
          }
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < 2; t++) {
      int index = t0 + rowBase + t;
      if (index < rows) {
#pragma unroll
        for (int j = 0; j < outputs; j += 4) {
          const float *a = accum[t] + j;
          *reinterpret_cast<float4 *>(row(output, index) + c0 + column + j) =
              make_float4(fp16(a[0]), fp16(a[1]), fp16(a[2]), fp16(a[3]));
        }
      }
    }
  }
}
// Keep dimensions constant inside the inner loops. Reuse one compiled operation
// at every layer with that shape.
template <int n, int m>
__device__ __noinline__ void linear_panel(const H *w, const uint32_t *x, float *out, int rows) {
  verifier_rows(rows);
  if (rows <= 8 && n >= 512 && n <= 2048 && m >= 2048) {
    if (rows == 1)
      panel_short<1, 4, false, 64>(w, x, out, n, m, rows);
    else if (rows <= 4)
      panel_short<verifier_width(4), 4, false, 64, true>(w, x, out, n, m, rows);
    else
      panel_short<verifier_width(8), 4, false, 64, true>(w, x, out, n, m, rows);
  } else if (rows < 16 && n >= 512 && m >= 2048) {
    if (rows == 1)
      verifier_projection<1>(w, x, out, n, m, rows);
    else if (rows <= 4)
      verifier_projection<verifier_width(4)>(w, x, out, n, m, rows);
    else
      verifier_projection<verifier_width(8)>(w, x, out, n, m, rows);
  } else if (rows >= 2 && rows <= 8 && n <= 2048) {
    if (rows <= 4)
      short_projection<verifier_width(4), false, true>(w, x, out, n, m, rows);
    else
      short_projection<verifier_width(8), false, true>(w, x, out, n, m, rows);
  } else if (rows < 16) {
    if (rows == 1)
      short_projection<1>(w, x, out, n, m, rows);
    else if (rows <= 4)
      short_projection<verifier_width(4)>(w, x, out, n, m, rows);
    else
      short_projection<verifier_width(8)>(w, x, out, n, m, rows);
  } else if (rows >= 32 && rows < 128 && n >= 512 && m >= 2048) {
    if constexpr (n <= 2048)
      prompt_panel<128>(w, x, out, n, m, rows);
    else
      prompt_panel<64>(w, x, out, n, m, rows);
  } else if (rows >= 256 && n == 2048 && (m == 512 || m == 256))
    large_panel<0, 4, 4>(w, x, out, n, m, rows);
  else if (rows >= 256 && n == 256 && m == 8192)
    large_panel<3, 4, 4>(w, x, out, n, m, rows);
  else if (m >= 2048 && n >= 512 && rows >= 256)
    large_panel<6>(w, x, out, n, m, rows);
  else if (m >= 2048 && rows >= 64)
    panel_gemm<64>(w, x, out, n, m, rows);
  else
    panel_gemm<16>(w, x, out, n, m, rows);
}
// Four rows and four output channels share vector loads. Keep the original
// four accumulators and the same wave reduction for every output.

template <int K, int M>
__device__ __noinline__ void small_projection_tile(const H *w, const uint32_t *input, float *out, int n) {
  constexpr int Rows = 4, Cols = 4, stride = K / 8, ntile = M / Cols;
  for (int task = wave(); task < ((n + Rows - 1) / Rows) * ntile; task += waves()) {
    int t0 = task / ntile * Rows, c0 = task % ntile * Cols;
    float4 acc[Rows][Cols] = {};
    for (int k = lane(); k < stride; k += 64) {
      uint4 act[Rows], weights[Cols];
#pragma unroll
      for (int i = 0; i < Rows; i++)
        act[i] = reinterpret_cast<const uint4 *>(row(input, min(t0 + i, n - 1)))[k];
#pragma unroll
      for (int j = 0; j < Cols; j++)
        weights[j] = reinterpret_cast<const uint4 *>(w + (c0 + j) * K)[k];
#pragma unroll
      for (int i = 0; i < Rows; i++)
#pragma unroll
        for (int j = 0; j < Cols; j++) {
          auto &v = acc[i][j];
          auto a = act[i], b = weights[j];
          v.x = dot2(a.x, b.x, v.x);
          v.y = dot2(a.y, b.y, v.y);
          v.z = dot2(a.z, b.z, v.z);
          v.w = dot2(a.w, b.w, v.w);
        }
    }
#pragma unroll
    for (int i = 0; i < Rows; i++)
#pragma unroll
      for (int j = 0; j < Cols; j++) {
        auto v = acc[i][j];
        float d = sum((v.x + v.y) + (v.z + v.w));
        if (!lane() && t0 + i < n)
          row(out, t0 + i)[c0 + j] = fp16(d);
      }
  }
}
template <int K, int M>
__device__ void small_projection(const H *w, const uint32_t *x, float *out, int rows) {
  verifier_rows(rows);
  if constexpr ((K == 2048 && M == 32) || (K == 8192 && M == 4)) {
    if (rows >= 128) {
      small_projection_tile<K, M>(w, x, out, rows);
      return;
    }
  }
  for (int work = wave(); work < rows * M; work += waves()) {
    int t = work / M, j = work % M;
    const uint4 *a = reinterpret_cast<const uint4 *>(row(x, t)),
                *b = reinterpret_cast<const uint4 *>(w + j * K);
    float p = 0, q = 0, u = 0, v = 0;
#pragma unroll 4
    for (int k = lane(); k < K / 8; k += 64) {
      uint4 w8 = b[k], x8 = a[k];
      p = dot2(w8.x, x8.x, p);
      q = dot2(w8.y, x8.y, q);
      u = dot2(w8.z, x8.z, u);
      v = dot2(w8.w, x8.w, v);
    }
    float d = sum((p + q) + (u + v));
    if (!lane())
      row(out, t)[j] = fp16(d);
  }
}
} // namespace q4

extern "C" __global__ void qwen4_fp16_panel(const uint4 *src, uint4 *dst, int rows, int width, int shift) {
  int chunks = width / 8, pw = 1 << shift;
  for (int i = q4::tid(); i < rows * chunks; i += q4::nt()) {
    int col = (i / (pw * chunks)) * pw + (i & (pw - 1)), k = (i >> shift) % chunks;
    dst[i] = src[size_t(col) * chunks + k];
  }
}
