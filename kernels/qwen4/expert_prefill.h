#pragma once
#include "experts.h"
#include "w4_tile.h"
namespace q4 {
template <bool Down, int Width> struct ExpertOperands {
  Row *rows;
  const ExpertGroupT<Width> &group;
  int column;

  __device__ const int8_t *input(int i) const {
    int p = group.pairs[i];
    return Down ? rows[p / 8].qm + (p % 8) * 512 : rows[p / 8].denseInput;
  }
  __device__ float *output(int i) const {
    int p = group.pairs[i];
    return (Down ? rows[p / 8].expert + (p % 8) * D : rows[p / 8].gu + (p % 8) * 1024) + column;
  }
  __device__ float scale(int i) const {
    int p = group.pairs[i];
    return Down ? rows[p / 8].midScale[p % 8] : rows[p / 8].denseScale;
  }
};

template <bool Down, int Rows, int Cols, int Width>
__device__ __forceinline__ void w4_expert_tile(const H *weights, Row *rows, const ExpertGroupT<Width> &g,
                                               int panel) {
  constexpr int K = Down ? 512 : D, N = Down ? D : 1024;
  int col = panel * Cols;
  const auto *base =
      reinterpret_cast<const uint8_t *>(weights) + expert_panel_base((g.expert * N + col) / 64, K / 32, g.expert);
  w4_tile<Rows, Cols, false, false, true>(base, K, ExpertOperands<Down, Width>{rows, g, col}, g.used);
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
