#pragma once
#include "panels.h"
namespace q4 {
// A workgroup computes 16 queries against 64 compressed blocks. Four query
// heads share the same keys. Retain all 16 products per lane in registers.
__device__ void tiled_index_scores(Run &run, const H *keys, int groups) {
  auto kTile = reinterpret_cast<uint32_t (*)[64]>(workgroup_scratch());
  auto qTile = reinterpret_cast<uint32_t (*)[64]>(workgroup_scratch() + 16 * 64);
  int lid = threadIdx.x, qr = lid / 16, col = (lid % 16) * 4, blocks = (groups + 63) / 64;
  for (int tile = blockIdx.x; tile < blocks * ((run.count + 15) / 16); tile += gridDim.x) {
    int t0 = tile / blocks * 16, g0 = tile % blocks * 64;
    if (g0 >= (run.start + min(t0 + 16, run.count)) / 4)
      continue;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < 128; k0 += 32) {
      int b = lid / 4, k = (lid % 4) * 4;
      uint4 kv = g0 + b < groups ? reinterpret_cast<const uint4 *>(keys + size_t(g0 + b) * 128 + k0)[lid % 4]
                                 : make_uint4(0, 0, 0, 0);
      kTile[k][b] = kv.x;
      kTile[k + 1][b] = kv.y;
      kTile[k + 2][b] = kv.z;
      kTile[k + 3][b] = kv.w;
      int t = t0 + b / 4, h = b % 4;
      uint4 q =
          t < run.count ? read_activation8(run.r[t].idx + h * 128 + k0 + k * 2) : make_uint4(0, 0, 0, 0);
      qTile[k][b] = q.x;
      qTile[k + 1][b] = q.y;
      qTile[k + 2][b] = q.z;
      qTile[k + 3][b] = q.w;
      __syncthreads();
#pragma unroll 4
      for (int j = 0; j < 16; j++) {
        uint4 key = *reinterpret_cast<const uint4 *>(&kTile[j][col]);
#pragma unroll
        for (int h = 0; h < 4; h++) {
          auto q = qTile[j][qr * 4 + h];
          acc[h][0] = dot2(q, key.x, acc[h][0]);
          acc[h][1] = dot2(q, key.y, acc[h][1]);
          acc[h][2] = dot2(q, key.z, acc[h][2]);
          acc[h][3] = dot2(q, key.w, acc[h][3]);
        }
      }
      __syncthreads();
    }
    int t = t0 + qr;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int g = g0 + col + j;
      if (t < run.count && g < (run.start + t + 1) / 4) {
        float score = 0;
#pragma unroll
        for (int h = 0; h < 4; h++)
          score += fmaxf(0, acc[h][j]);
        run.scores[size_t(t) * run.scoreStride + g] = score;
      }
    }
  }
}
// Four lanes read the complete FP16 key. The verifier rows share that read.
__device__ void short_index_scores(Run &run, const H *keys, int groups) {
  auto queries = reinterpret_cast<uint4(*)[4][16]>(workgroup_scratch());
  for (int i = threadIdx.x; i < run.count * 4 * 16; i += 256) {
    int t = i / 64, h = i / 16 % 4, k = i % 16;
    queries[t][h][k] = read_activation8(run.r[t].idx + h * 128 + k * 8);
  }
  __syncthreads();
  int shard = lane() % 4;
  for (int g = tid() / 4; g < groups; g += nt() / 4) {
    const uint4 *p = reinterpret_cast<const uint4 *>(keys + size_t(g) * 128);
    uint4 key[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
      key[j] = p[j * 4 + shard];
    for (int t = 0; t < run.count; t++) {
      float value = 0;
#pragma unroll
      for (int h = 0; h < 4; h++) {
        float acc = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
          acc = packed_dot8(key[j], queries[t][h][4 * j + shard], acc);
        acc += __shfl_down(acc, 2);
        acc += __shfl_down(acc, 1);
        value += fmaxf(0, acc);
      }
      if (!shard && g < (run.start + t + 1) / 4)
        run.scores[size_t(t) * run.scoreStride + g] = value;
    }
  }
}
} // namespace q4
