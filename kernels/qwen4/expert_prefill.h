#pragma once
#include "experts.h"
namespace q4 {
// Each workgroup expands four G32 groups. Use a 64-route by 128-channel
// matrix in the largest prefill tile. Shorter tiles keep 64 channels.
template <bool Down, int Rows, int Cols, int Width>
__device__ __forceinline__ void w4_expert_tile(const H *weights, Row *rows, const ExpertGroupT<Width> &g,
                                               int panel) {
  constexpr int K = Down ? 512 : D, N = Down ? D : 1024, Tiles = N / 64;
  constexpr int columnLanes = Rows == 8 ? 32 : 16, rowLanes = 256 / columnLanes;
  constexpr int nr = Cols / columnLanes, mr = Rows / rowLanes;
  static_assert((4 * 8 * (Cols + Rows) + 4 * Cols) * sizeof(uint32_t) <= 32768);
  auto data = workgroup_scratch();
  auto w = reinterpret_cast<uint32_t (*)[8][Cols]>(data);
  auto x = reinterpret_cast<uint32_t (*)[8][Rows]>(data + 4 * 8 * Cols);
  auto scale = reinterpret_cast<float (*)[Cols]>(data + 4 * 8 * (Cols + Rows));
  int lid = threadIdx.x, t = lid / columnLanes, col = (lid % columnLanes) * nr;
  const uint8_t *base = reinterpret_cast<const uint8_t *>(weights) +
                        size_t(g.expert * Tiles + panel * (Cols / 64)) * (K / 32) * 1152;
  float accum[mr][nr] = {};
  for (int block = 0; block < K / 32; block += 4) {
#pragma unroll
    for (int pp = 0; pp < Cols / 64; pp++) {
      int group = lid / 64, ch = lid % 64, lc = pp * 64 + ch;
      const uint8_t *src = base + (pp * (K / 32) + block + group) * 1152;
      uint4 pack = reinterpret_cast<const uint4 *>(src + 128)[ch];
      scale[group][lc] = __half2float(reinterpret_cast<const H *>(src)[ch]);
      uint32_t words[] = {pack.x, pack.y, pack.z, pack.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        w[group][2 * j][lc] = (words[j] << 4) & 0xf0f0f0f0u;
        w[group][2 * j + 1][lc] = words[j] & 0xf0f0f0f0u;
      }
    }
    if (lid < Rows * 4) {
      int r = lid % Rows, h = lid / Rows, slot = g.pairs[min(r, g.used - 1)];
      const int8_t *ap = Down ? rows[slot / 8].qm + (slot % 8) * K : rows[slot / 8].qx;
      auto src = reinterpret_cast<const uint4 *>(ap + 32 * (block + h));
      uint4 a = src[0], b = src[1];
      uint32_t values[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int j = 0; j < 8; j++)
        x[h][j][r] = values[j];
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 4; h++) {
      int partial[mr][nr] = {};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        uint32_t activations[mr];
#pragma unroll
        for (int r = 0; r < mr; r++)
          activations[r] = x[h][j][t + r * rowLanes];
#pragma unroll
        for (int off = 0; off < nr; off += 4) {
          uint4 v = *reinterpret_cast<const uint4 *>(&w[h][j][col + off]);
#pragma unroll
          for (int r = 0; r < mr; r++) {
            int *dst = partial[r] + off;
            auto a = activations[r];
            dst[0] = __builtin_amdgcn_sdot4(a, v.x, dst[0], false);
            dst[1] = __builtin_amdgcn_sdot4(a, v.y, dst[1], false);
            dst[2] = __builtin_amdgcn_sdot4(a, v.z, dst[2], false);
            dst[3] = __builtin_amdgcn_sdot4(a, v.w, dst[3], false);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < mr; r++)
#pragma unroll
        for (int c = 0; c < nr; c++)
          accum[r][c] = fmaf(float(partial[r][c]), scale[h][col + c], accum[r][c]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < mr; r++)
    if (t + r * rowLanes < g.used) {
      int pair = g.pairs[t + r * rowLanes], slot = pair % 8;
      Row &dst = rows[pair / 8];
      auto *out = (Down ? dst.expert : dst.gu) + slot * N + panel * Cols + col;
      float sc = (Down ? dst.midScale[slot] : dst.xScale) / 16.f;
#pragma unroll
      for (int c = 0; c < nr; c += 4)
        reinterpret_cast<float4 *>(out)[c / 4] =
            make_float4(fp16(accum[r][c] * sc), fp16(accum[r][c + 1] * sc), fp16(accum[r][c + 2] * sc),
                        fp16(accum[r][c + 3] * sc));
    }
}
template <bool Down, int Width, int Cols = 64>
__device__ __forceinline__ void wide_w4(const H *weights, Row *rows, const int *plan) {
  constexpr int panels = (Down ? D : 1024) / Cols;
  const auto *records = reinterpret_cast<const ExpertGroupT<Width> *>(plan + 1);
  for (int job = blockIdx.x; job < *plan * panels; job += gridDim.x) {
    const auto &g = records[job / panels];
    int panel = job % panels;
    // A sparse expert tail shares the same route record and output slots.
    if constexpr (Width == 64 && Down) {
      if (g.used <= 16) {
        w4_expert_tile<Down, 16, Cols>(weights, rows, g, panel);
        continue;
      }
      if (g.used <= 32) {
        w4_expert_tile<Down, 32, Cols>(weights, rows, g, panel);
        continue;
      }
    }
    w4_expert_tile<Down, Width, Cols>(weights, rows, g, panel);
  }
}

// Four lanes load four K stripes from each 16-channel FP16 weight panel.
// One block reuses these values for up to 64 routes and 128 output channels.
template <bool Down, int Rows>
__device__ __noinline__ void wide_fp16(const H *matrix, Row *rows, const int *plan) {
  constexpr int K = Down ? 512 : D, N = Down ? D : 1024, Columns = 128, panels = N / Columns;
  auto weights = reinterpret_cast<uint32_t (*)[Columns]>(workgroup_scratch());
  auto inputs = reinterpret_cast<uint32_t (*)[Rows]>(workgroup_scratch() + 16 * Columns);
  const auto records = reinterpret_cast<const ExpertGroupT<Rows> *>(plan + 1);
  int lid = threadIdx.x, firstColumn = (lid % 16) * 4, laneRow = lid / 16;
  int loadColumn = (lid / 64) * 16 + lid % 16, weightStripe = (lid / 16) % 4;
  int loadRow = lid / 4, inputStripe = lid % 4;
  for (int job = blockIdx.x; job < *plan * panels; job += gridDim.x) {
    const auto &g = records[job / panels];
    int column0 = (job % panels) * Columns;
    auto wp = fp16_panel(matrix, g.expert * N + column0 + loadColumn, K, 4) + weightStripe * 16;
    int pair = g.pairs[min(loadRow, g.used - 1)];
    const Row &src = rows[pair / 8];
    auto input = Down ? reinterpret_cast<const uint32_t *>(src.gu) + (pair % 8) * (K / 2) : src.panelInput;
    auto xp = reinterpret_cast<const uint4 *>(input) + inputStripe;
    float acc[Rows / 16][8] = {};
    uint4 weight0 = wp[0], weight1 = wp[8 * K], nextInput;
    if (loadRow < Rows)
      nextInput = *xp;
    for (int start = 0; start < K; start += 32) {
      stage_panel_vector(weights, 4 * weightStripe, loadColumn, weight0);
      stage_panel_vector(weights, 4 * weightStripe, loadColumn + 64, weight1);
      if (loadRow < Rows)
        stage_panel_vector(inputs, inputStripe * 4, loadRow, nextInput);
      __syncthreads();
      if (start + 32 < K) {
        wp += 64;
        xp += 4;
        weight0 = wp[0];
        weight1 = wp[8 * K];
        if (loadRow < Rows)
          nextInput = *xp;
        asm volatile("" ::"v"(weight0.x));
      }
#pragma unroll 4
      for (int k = 0; k < 16; k++) {
#pragma unroll
        for (int half = 0; half < 2; half++) {
          uint4 w = *reinterpret_cast<const uint4 *>(&weights[k][firstColumn + half * 64]);
#pragma unroll
          for (int r = 0; r < Rows / 16; r++) {
            uint32_t x = inputs[k][laneRow + r * 16];
            float *a = acc[r] + 4 * half;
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
    for (int r = 0; r < Rows / 16; r++) {
      int route = laneRow + r * 16;
      if (route < g.used) {
        int pair = g.pairs[route];
        Row &dst = rows[pair / 8];
        float *out = (Down ? dst.expert : dst.gu) + (pair % 8) * N + column0 + firstColumn;
#pragma unroll
        for (int half = 0; half < 2; half++) {
          const float *a = acc[r] + half * 4;
          *reinterpret_cast<float4 *>(out + half * 64) =
              make_float4(fp16(a[0]), fp16(a[1]), fp16(a[2]), fp16(a[3]));
        }
      }
    }
  }
}
} // namespace q4
