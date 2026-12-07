#pragma once
#include "common.h"
namespace q4 {
__device__ __forceinline__ void store_w4(float *dst, float a, float b, float c, float d) {
  *reinterpret_cast<float4 *>(dst) = make_float4(fp16(a), fp16(b), fp16(c), fp16(d));
}
__device__ __forceinline__ void store_w4(H *dst, float a, float b, float c, float d) {
  // Match the round-to-nearest target projection before writing four halves.
  *reinterpret_cast<uint2 *>(dst) = make_uint2(__builtin_bit_cast(uint32_t, __floats2half2_rn(a, b)),
                                               __builtin_bit_cast(uint32_t, __floats2half2_rn(c, d)));
}
// Expand four G32 groups per tile. Dense and routed projections use the same
// integer dot products, FP32 group scaling, and FP16 rounding.
template <int Rows, int Cols, bool MixControls = false, bool PackRows = false, bool Routed = false, class Operands>
__device__ __forceinline__ void w4_tile(const uint8_t *base, int K, const Operands &operands, int used) {
  constexpr int columnLanes = Rows == 8 ? 32 : 16, rowLanes = 256 / columnLanes;
  constexpr int nr = Cols / columnLanes, mr = Rows / rowLanes;
  static_assert(!PackRows || mr == 4);
  static_assert((4 * 8 * (Cols + Rows) + 4 * Cols) * sizeof(uint32_t) <= 32768);
  auto data = workgroup_scratch();
  auto w = reinterpret_cast<uint32_t(*)[8][Cols]>(data);
  auto x = reinterpret_cast<uint32_t(*)[8][Rows]>(data + 4 * 8 * Cols);
  auto scale = reinterpret_cast<float(*)[Cols]>(data + 4 * 8 * (Cols + Rows));
  int lid = threadIdx.x, t = lid / columnLanes, col = (lid % columnLanes) * 4;
  float accum[mr][nr] = {};
  for (int block = 0; block < K / 32; block += 4) {
#pragma unroll
    for (int pp = 0; pp < Cols / 64; pp++) {
      int group = lid / 64, ch = lid % 64, lc = pp * 64 + ch;
      int panel = pp;
      if constexpr (MixControls) {
        static_assert(Rows == 64 && Cols == 128);
        // Each lane accumulates two adjacent features from each of four streams.
        int feature = operands.first + ch % 32;
        int stream = 2 * pp + ch / 32;
        panel = (stream * D + feature) / 64;
        lc = 64 * pp + (ch % 32 / 2) * 4 + (ch / 32) * 2 + ch % 2;
        ch = feature % 64;
      }
      static_assert(!Routed || (!MixControls && expertPanels % (Cols / 64) == 0));
      int offset = Routed ? panel + (block + group) * expertPanels : panel * (K / 32) + block + group;
      const uint8_t *src = base + offset * 1152;
      // Weight codes reside in VRAM. Keep their reads off the LDS wait counter.
      using GlobalPack = const uint32_t __attribute__((ext_vector_type(4), address_space(1)));
      auto codes = reinterpret_cast<GlobalPack *>(uintptr_t(src + 128));
      uint4 pack = __builtin_bit_cast(uint4, codes[ch]);
      scale[group][lc] = __half2float(__ushort_as_half(global_scales(src)[ch]));
      uint32_t words[] = {pack.x, pack.y, pack.z, pack.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        w[group][2 * j][lc] = (words[j] << 4) & 0xf0f0f0f0u;
        w[group][2 * j + 1][lc] = words[j] & 0xf0f0f0f0u;
      }
    }
    if (lid < Rows * 4) {
      int r = lid % Rows, h = lid / Rows;
      // Group the four rows owned by one projection lane into a single LDS vector.
      int slot = PackRows ? (r % rowLanes) * mr + r / rowLanes : r;
      const int8_t *ap = operands.input(min(r, used - 1));
      auto src = reinterpret_cast<const uint4 *>(ap + 32 * (block + h));
      uint4 a = src[0], b = src[1];
      uint32_t values[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int j = 0; j < 8; j++)
        x[h][j][slot] = values[j];
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 4; h++) {
      int partial[mr][nr] = {};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        uint32_t activations[mr];
        if constexpr (PackRows) {
          uint4 v = *reinterpret_cast<const uint4 *>(&x[h][j][4 * t]);
          activations[0] = v.x;
          activations[1] = v.y;
          activations[2] = v.z;
          activations[3] = v.w;
        } else {
#pragma unroll
          for (int r = 0; r < mr; r++)
            activations[r] = x[h][j][t + r * rowLanes];
        }
#pragma unroll
        for (int off = 0; off < nr; off += 4) {
          uint4 v = *reinterpret_cast<const uint4 *>(&w[h][j][col + (off / 4) * columnLanes * 4]);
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
          accum[r][c] = fmaf(float(partial[r][c]), scale[h][col + (c / 4) * columnLanes * 4 + c % 4], accum[r][c]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < mr; r++)
    if (t + r * rowLanes < used) {
      int i = t + r * rowLanes;
      float sc = operands.scale(i) / 16.f;
      if constexpr (MixControls) {
        operands.store(i, col / 2, accum[r], sc);
      } else {
        auto *out = operands.output(i) + col;
#pragma unroll
        for (int c = 0; c < nr; c += 4)
          store_w4(out + (c / 4) * columnLanes * 4, accum[r][c] * sc, accum[r][c + 1] * sc,
                   accum[r][c + 2] * sc, accum[r][c + 3] * sc);
      }
    }
}
} // namespace q4
