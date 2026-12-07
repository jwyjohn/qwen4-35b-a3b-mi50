#pragma once
#include "panels.h"
namespace q4 {
// The expert workspace is idle while QSA scores its compressed keys.
// Each 32 KiB panel stores 128 keys as 64 planes of FP16 pairs.
__device__ uint32_t *index_key_panel(Row *rows, int panel) {
  constexpr int words = 128 * 64;
  static_assert(sizeof(Row::expert) == 2 * words * sizeof(uint32_t));
  return reinterpret_cast<uint32_t *>(rows[panel / 2].expert) + (panel % 2) * words;
}
__device__ __noinline__ void pack_index_keys(Row *rows, const H *keys, int count) {
  auto tile = reinterpret_cast<uint32_t (*)[33]>(workgroup_scratch());
  int x = threadIdx.x % 32, y = threadIdx.x / 32;
  for (int job = blockIdx.x; job < ((count + 127) / 128) * 8; job += gridDim.x) {
    int panel = job / 8, channel = (job % 2) * 32, first = (job / 2 % 4) * 32;
    for (int i = y; i < 32; i += 8) {
      int key = panel * 128 + first + i;
      tile[i][x] = key < count ? reinterpret_cast<const uint32_t *>(keys)[size_t(key) * 64 + channel + x] : 0;
    }
    __syncthreads();
    auto dst = index_key_panel(rows, panel);
    for (int i = y; i < 32; i += 8)
      dst[(channel + i) * 128 + first + x] = tile[x][i];
    __syncthreads();
  }
}

// Four query heads share the same compressed keys. Each lane accumulates
// a rectangle of scores in registers before applying the per-head ReLU.
template <int Queries, int Keys, int Depth, bool PackedKeys = false>
__device__ __noinline__ void tiled_index_scores(Run &run, const H *keys, int groups, Row *panels = nullptr) {
  constexpr int qr = Queries / 16, kc = Keys / 16;
  static_assert((Depth / 2) * (4 * Queries + Keys) * sizeof(uint32_t) <= 32768);
  auto kt = reinterpret_cast<uint32_t (*)[Keys]>(workgroup_scratch());
  auto qt = reinterpret_cast<uint32_t (*)[Queries * 4]>(workgroup_scratch() + (Depth / 2) * Keys);
  // Adjacent lanes read adjacent four-key vectors from the LDS banks.
  int lid = threadIdx.x, col = lid % 16 * 4, r0 = lid / 16 * qr, blocks = (groups + Keys - 1) / Keys;
  for (int tile = blockIdx.x; tile < blocks * ((run.count + Queries - 1) / Queries); tile += gridDim.x) {
    int t0 = tile / blocks * Queries, g0 = tile % blocks * Keys;
    if (g0 >= (run.start + min(t0 + Queries, run.count)) / 4)
      continue;
    float acc[qr][4][kc] = {};
    for (int k0 = 0; k0 < 128; k0 += Depth) {
      if constexpr (PackedKeys) {
        static_assert(Keys == 128);
        using Global4 = const uint32_t __attribute__((ext_vector_type(4), address_space(1)));
        auto block = index_key_panel(panels, g0 / Keys) + (k0 / 2) * Keys;
        auto src = reinterpret_cast<Global4 *>(uintptr_t(block));
#pragma unroll
        for (int v = lid; v < (Depth / 2) * (Keys / 4); v += 256)
          reinterpret_cast<uint4 *>(kt)[v] = __builtin_bit_cast(uint4, src[v]);
      } else {
#pragma unroll
        for (int i = lid; i < (Depth / 8) * Keys; i += 256) {
          int b = i / (Depth / 8), k = (i % (Depth / 8)) * 4;
          uint4 v = g0 + b < groups
                        ? reinterpret_cast<const uint4 *>(keys + size_t(g0 + b) * 128 + k0)[i % (Depth / 8)]
                        : make_uint4(0, 0, 0, 0);
          kt[k][b] = v.x;
          kt[k + 1][b] = v.y;
          kt[k + 2][b] = v.z;
          kt[k + 3][b] = v.w;
        }
      }
#pragma unroll
      for (int i = lid; i < Queries * 4 * (Depth / 8); i += 256) {
        int b = i / (Depth / 8), h = b % 4, t = t0 + b / 4, k = (i % (Depth / 8)) * 4;
        uint4 v =
            t < run.count ? read_activation8(run.r[t].idx + h * 128 + k0 + k * 2) : make_uint4(0, 0, 0, 0);
        qt[k][b] = v.x;
        qt[k + 1][b] = v.y;
        qt[k + 2][b] = v.z;
        qt[k + 3][b] = v.w;
      }
      __syncthreads();
#pragma unroll 4
      for (int k = 0; k < Depth / 2; k++) {
        uint4 keys[kc / 4];
#pragma unroll
        for (int j = 0; j < kc / 4; j++)
          keys[j] = *reinterpret_cast<uint4 *>(&kt[k][col + 64 * j]);
#pragma unroll
        for (int r = 0; r < qr; r++) {
          uint4 qs = *reinterpret_cast<uint4 *>(&qt[k][(r0 + r) * 4]);
          uint32_t q[4] = {qs.x, qs.y, qs.z, qs.w};
#pragma unroll
          for (int h = 0; h < 4; h++)
#pragma unroll
            for (int j = 0; j < kc / 4; j++) {
              acc[r][h][j * 4] = dot2(q[h], keys[j].x, acc[r][h][j * 4]);
              acc[r][h][j * 4 + 1] = dot2(q[h], keys[j].y, acc[r][h][j * 4 + 1]);
              acc[r][h][j * 4 + 2] = dot2(q[h], keys[j].z, acc[r][h][j * 4 + 2]);
              acc[r][h][j * 4 + 3] = dot2(q[h], keys[j].w, acc[r][h][j * 4 + 3]);
            }
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < qr; r++)
#pragma unroll
      for (int j = 0; j < kc; j++) {
        int t = t0 + r0 + r, g = g0 + col + (j / 4) * 64 + j % 4;
        if (t < run.count && g < (run.start + t + 1) / 4) {
          float d = 0;
#pragma unroll
          for (int h = 0; h < 4; h++)
            d += fmaxf(0, acc[r][h][j]);
          run.scores[size_t(t) * run.scoreStride + g] = d;
        }
      }
  }
}
// Four lanes read the complete FP16 key. The verifier rows share that read.
template <int Batch> __device__ __noinline__ void short_index_scores(Run &run, const H *keys, int groups) {
  verifier_rows(run.count);
  auto queries = reinterpret_cast<uint4(*)[4][16]>(workgroup_scratch());
  for (int i = threadIdx.x; i < run.count * 4 * 16; i += 256) {
    int t = i / 64, h = i / 16 % 4, k = i % 16;
    queries[t][h][k] = read_activation8(run.r[t].idx + h * 128 + k * 8);
  }
  __syncthreads();
  int shard = lane() % 4, stride = nt() / 4;
  // Interleave independent compressed keys. All verifier rows share the reads.
  for (int base = tid() / 4; base < groups; base += stride * Batch) {
    uint4 key[Batch][4];
#pragma unroll
    for (int b = 0; b < Batch; b++) {
      int g = min(base + b * stride, groups - 1);
      const auto *p = reinterpret_cast<const uint4 *>(keys + size_t(g) * 128);
#pragma unroll
      for (int j = 0; j < 4; j++)
        key[b][j] = p[j * 4 + shard];
    }
#pragma unroll 1
    for (int t = 0; t < run.count; t++) {
      float dots[4][Batch] = {};
#pragma unroll
      for (int h = 0; h < 4; h++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          uint4 q = queries[t][h ^ shard][4 * j + shard];
#pragma unroll
          for (int b = 0; b < Batch; b++)
            dots[h][b] = packed_dot8(key[b][j], q, dots[h][b]);
        }
      }
      // Each quad owns one key. After the exchanges lane h owns query
      // head h. Lane zero adds those four rectified scores in head order.
      float score[Batch];
#pragma unroll
      for (int b = 0; b < Batch; b++) {
        float even = dots[0][b] + lane_move<0x4e>(dots[2][b]);
        float odd = dots[1][b] + lane_move<0x4e>(dots[3][b]);
        float value = fmaxf(0.f, even + lane_move<0xb1>(odd));
        score[b] = ((value + lane_move<0x55>(value)) + lane_move<0xaa>(value)) + lane_move<0xff>(value);
      }
      if (!shard)
#pragma unroll
        for (int b = 0; b < Batch; b++) {
          int g = base + b * stride;
          if (g < (run.start + t + 1) / 4)
            run.scores[size_t(t) * run.scoreStride + g] = score[b];
        }
    }
  }
}
} // namespace q4
