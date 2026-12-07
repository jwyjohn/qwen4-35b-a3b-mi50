#pragma once
#include "experts.h"
namespace q4 {
// Each block expands four G32 weight groups once for 16 or 32 routed pairs.
template <bool Down, int RowsPerGroup> __device__ void wide_w4(const H *weights, Row *rows, const int *plan) {
  constexpr int K = Down ? 512 : D, N = Down ? D : 1024, Tiles = N / 64;
  const auto *records = reinterpret_cast<const ExpertGroupT<RowsPerGroup> *>(plan + 1);
  auto data = workgroup_scratch();
  auto w = reinterpret_cast<uint32_t (*)[8][64]>(data);
  auto x = reinterpret_cast<uint32_t (*)[8][RowsPerGroup]>(data + 4 * 8 * 64);
  auto scale = reinterpret_cast<float (*)[64]>(data + 4 * 8 * (64 + RowsPerGroup));
  int lid = threadIdx.x, t = lid / 16, col = lid % 16 * 4;
  for (int job = blockIdx.x; job < *plan * Tiles; job += gridDim.x) {
    const auto &g = records[job / Tiles];
    int panel = job % Tiles;
    const uint8_t *base =
        reinterpret_cast<const uint8_t *>(weights) + (size_t(g.expert * Tiles + panel) * (K / 32)) * 1152;
    float accum[RowsPerGroup / 16][4] = {};
    for (int block = 0; block < K / 32; block += 4) {
      int group = lid / 64, channel = lid % 64;
      const uint8_t *src = base + (block + group) * 1152;
      uint4 packed = reinterpret_cast<const uint4 *>(src + 128)[channel];
      scale[group][channel] = __half2float(reinterpret_cast<const H *>(src)[channel]);
      uint32_t words[] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        w[group][2 * j][channel] = (words[j] << 4) & 0xf0f0f0f0u;
        w[group][2 * j + 1][channel] = words[j] & 0xf0f0f0f0u;
      }
      if (lid < RowsPerGroup * 4) {
        int r = lid % RowsPerGroup, h = lid / RowsPerGroup, slot = g.pairs[min(r, g.used - 1)];
        const int8_t *ap = Down ? rows[slot / 8].qm + (slot % 8) * K : rows[slot / 8].qx;
        auto v = reinterpret_cast<const uint4 *>(ap + 32 * (block + h));
        uint4 a = v[0], b = v[1];
        uint32_t values[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int j = 0; j < 8; j++)
          x[h][j][r] = values[j];
      }
      __syncthreads();
#pragma unroll
      for (int h = 0; h < 4; h++) {
        int d[RowsPerGroup / 16][4] = {};
#pragma unroll
        for (int j = 0; j < 8; j++) {
          uint4 v = *reinterpret_cast<uint4 *>(&w[h][j][col]);
#pragma unroll
          for (int r = 0; r < RowsPerGroup / 16; r++) {
            uint32_t a = x[h][j][t + r * 16];
            asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(d[r][0]) : "v"(a), "v"(v.x));
            asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(d[r][1]) : "v"(a), "v"(v.y));
            asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(d[r][2]) : "v"(a), "v"(v.z));
            asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(d[r][3]) : "v"(a), "v"(v.w));
          }
        }
        float4 f = *reinterpret_cast<float4 *>(&scale[h][col]);
#pragma unroll
        for (int r = 0; r < RowsPerGroup / 16; r++) {
          accum[r][0] = fmaf(f.x, float(d[r][0]), accum[r][0]);
          accum[r][1] = fmaf(f.y, float(d[r][1]), accum[r][1]);
          accum[r][2] = fmaf(f.z, float(d[r][2]), accum[r][2]);
          accum[r][3] = fmaf(f.w, float(d[r][3]), accum[r][3]);
        }
      }
      __syncthreads();
    }
    for (int i = 0; i < RowsPerGroup / 16; i++)
      if (t + i * 16 < g.used) {
        int pair = g.pairs[t + i * 16];
        int slot = pair % 8;
        Row &r = rows[pair / 8];
        float factor = (Down ? r.midScale[slot] : r.xScale) / 16.f;
        float *dst = (Down ? r.expert : r.gu) + slot * N + 64 * panel + col;
        *reinterpret_cast<float4 *>(dst) =
            make_float4(fp16(accum[i][0] * factor), fp16(accum[i][1] * factor), fp16(accum[i][2] * factor),
                        fp16(accum[i][3] * factor));
      }
  }
}
// The protected experts use the same routed records and FP32 accumulators.
// Their portable FP16 matrices are stored as 16-channel panels on the device.
template <bool Down> __device__ void wide_fp16(const H *weights, Row *rows, const int *plan) {
  constexpr int K = Down ? 512 : D, N = Down ? D : 1024, tiles = N / 64;
  const auto *records = reinterpret_cast<const ExpertGroupT<16> *>(plan + 1);
  auto b = reinterpret_cast<uint32_t (*)[64]>(workgroup_scratch());
  auto x = reinterpret_cast<uint32_t (*)[16]>(workgroup_scratch() + 16 * 64);
  int lid = threadIdx.x, t = lid / 16, c = (lid % 16) * 4;
  int channel = (lid / 64) * 16 + lid % 16, kblock = lid / 16 % 4;
  for (int job = blockIdx.x; job < *plan * tiles; job += gridDim.x) {
    const auto &g = records[job / tiles];
    int col = job % tiles * 64;
    auto w = fp16_panel(weights, g.expert * N + col + channel, K, 4);
    int source = g.pairs[min(lid / 4, g.used - 1)];
    const uint4 *input = reinterpret_cast<const uint4 *>(
        Down ? reinterpret_cast<const uint32_t *>(rows[source / 8].b) + (source % 8) * (K / 2)
             : rows[source / 8].panelInput);
    float acc[4] = {};
    for (int k = 0; k < K / 8; k += 4) {
      uint4 v = w[(k + kblock) * 16];
      b[kblock * 4][channel] = v.x;
      b[kblock * 4 + 1][channel] = v.y;
      b[kblock * 4 + 2][channel] = v.z;
      b[kblock * 4 + 3][channel] = v.w;
      if (lid < 64) {
        uint4 v = input[k + lid % 4];
        int i = (lid % 4) * 4, r = lid / 4;
        x[i][r] = v.x;
        x[i + 1][r] = v.y;
        x[i + 2][r] = v.z;
        x[i + 3][r] = v.w;
      }
      __syncthreads();
#pragma unroll 4
      for (int i = 0; i < 16; i++) {
        uint4 v = *reinterpret_cast<const uint4 *>(&b[i][c]);
        uint32_t a = x[i][t];
        acc[0] = dot2(v.x, a, acc[0]);
        acc[1] = dot2(v.y, a, acc[1]);
        acc[2] = dot2(v.z, a, acc[2]);
        acc[3] = dot2(v.w, a, acc[3]);
      }
      __syncthreads();
    }
    if (t < g.used) {
      int pair = g.pairs[t];
      Row &r = rows[pair / 8];
      float *out = (Down ? r.expert : r.gu) + (pair % 8) * N + col + c;
      *reinterpret_cast<float4 *>(out) = make_float4(fp16(acc[0]), fp16(acc[1]), fp16(acc[2]), fp16(acc[3]));
    }
  }
}
} // namespace q4
