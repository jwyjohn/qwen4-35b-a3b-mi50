#pragma once
#include "panels.h"
namespace q4 {
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
// Bias each signed byte by 128. Its bits form the mantissa of a half
// between 1024 and 1279. A packed subtraction recovers both signed values.
__device__ uint32_t unpack_i8_pair(uint32_t biased, uint32_t perm) {
  HalfPair h = __builtin_bit_cast(HalfPair, __builtin_amdgcn_perm(0x64646464u, biased, perm));
  return __builtin_bit_cast(uint32_t, h - HalfPair{1152, 1152});
}
// Eight lanes load one selected key for all eight GQA heads. Multiply by the
// trained G64 scale after each partial dot. This keeps FP16 queries and reads
// each INT8 value once. Neighboring queries can select different key sets.
template <int shards = 1> __device__ void grouped_attention(Run &run, QCache cache) {
  verifier_rows(run.count);
  auto sm = workgroup_scratch();
  auto val = reinterpret_cast<uint32_t (*)[256]>(sm);
  auto query = reinterpret_cast<uint32_t (*)[128]>(sm + 4096);
  auto scores = reinterpret_cast<float (*)[32]>(sm + 5120);
  auto prob = reinterpret_cast<uint32_t (*)[16]>(sm + 5376);
  float *peak = reinterpret_cast<float *>(sm + 5504), *den = peak + 8, *shrink = den + 8;
  int lid = threadIdx.x, key = lid / 8, part = lid % 8;
  for (int job = blockIdx.x; job < run.count * 2 * shards; job += gridDim.x) {
    int t = job / (2 * shards), kvHead = job / shards % 2, shard = job % shards, pos = run.start + t,
        groups = (pos + 1) / 4;
    int full = min(groups, 512) * 4, length = full + (pos + 1) % 4, first = length * shard / shards,
        end = length * (shard + 1) / shards;
    Row &r = run.r[t];
    float result[8] = {};
    for (int j = lid; j < 1024; j += 256) {
      int h = j / 128, k = j % 128;
      const float *p = r.a + (kvHead * 8 + h) * 512 + 2 * k;
      query[h][k] = halfPair(p[0], p[1]);
    }
    if (lid < 8) {
      peak[lid] = -INFINITY;
      den[lid] = 0;
    }
    __syncthreads();
    for (int start = first; start < end; start += 32) {
      int j = start + key;
      int p = j >= end        ? 0
              : j >= full     ? groups * 4 + j - full
              : groups <= 512 ? j
                              : 4 * run.selected[t * 512 + j / 4] + j % 4;
      size_t off = size_t(p) * 1024 + kvHead * 256 + part * 16;
      float sums[8] = {};
#pragma unroll
      for (int u = 0; u < 2; u++) {
        uint4 kp = *reinterpret_cast<const uint4 *>(cache.kv + off + 128 * u);
        uint4 vp = *reinterpret_cast<const uint4 *>(cache.kv + off + 512 + 128 * u);
        float sk = __half2float(cache.scales[off / 64 + 2 * u]);
        uint32_t sb = reinterpret_cast<const uint16_t *>(cache.scales)[off / 64 + 8 + 2 * u];
        HalfPair sv = __builtin_bit_cast(HalfPair, sb | (sb << 16));
        uint32_t kw[4] = {kp.x, kp.y, kp.z, kp.w}, vw[4] = {vp.x, vp.y, vp.z, vp.w};
        uint32_t keys[8];
#pragma unroll
        for (int c = 0; c < 8; c++) {
          uint32_t perm = c & 1 ? 0x04030402u : 0x04010400u;
          keys[c] = unpack_i8_pair(kw[c / 2] ^ 0x80808080u, perm);
          auto v = __builtin_bit_cast(HalfPair, unpack_i8_pair(vw[c / 2] ^ 0x80808080u, perm));
          uint32_t a = __builtin_bit_cast(uint32_t, v *sv),
                   b = __builtin_amdgcn_mov_dpp(a, 0x108, 15, 15, true);
          if (!(key & 1)) {
            int pos = u * 128 + part * 16 + c * 2;
            val[key / 2][pos] = __builtin_amdgcn_perm(b, a, 0x05040100u);
            val[key / 2][pos + 1] = __builtin_amdgcn_perm(b, a, 0x07060302u);
          }
        }
        uint4 k0 = make_uint4(keys[0], keys[1], keys[2], keys[3]);
        uint4 k1 = make_uint4(keys[4], keys[5], keys[6], keys[7]);
#pragma unroll
        for (int h = 0; h < 8; h++) {
          const uint4 *q = reinterpret_cast<const uint4 *>(query[h] + u * 64 + part * 8);
          float d = packed_dot8(k1, q[1], packed_dot8(k0, q[0], 0.f));
          sums[h] = fmaf(d, sk, sums[h]);
        }
      }
#pragma unroll
      for (int h = 0; h < 8; h++) {
        float d = sums[h];
        d += lane_move<0x104>(d);
        d += lane_move<0x102>(d);
        d += lane_move<0x101>(d);
        if (!part)
          scores[h][key] = j < end ? d / 16.f : -INFINITY;
      }
      __syncthreads();
      int h = lid / 32, c = lid % 32;
      float d = scores[h][c], mx = fmaxf(d, __shfl_xor(d, 16));
      mx = fmaxf(mx, lane_move<0x118>(mx));
      mx = fmaxf(mx, lane_move<0x114>(mx));
      mx = fmaxf(mx, lane_move<0x112>(mx));
      mx = fmaxf(mx, lane_move<0x111>(mx));
      mx = last_in_row(mx);
      float old = peak[h], m = fmaxf(old, mx), v = expf(d - m), total = v, next = lane_move<0x101>(v);
      total += __shfl_xor(total, 16);
      total += lane_move<0x108>(total);
      total += lane_move<0x104>(total);
      total += lane_move<0x102>(total);
      total += lane_move<0x101>(total);
      if (!(c & 1))
        prob[h][c / 2] = halfPair(v, next);
      if (!c) {
        float factor = expf(old - m);
        shrink[h] = factor;
        peak[h] = m;
        den[h] = den[h] * factor + total;
      }
      __syncthreads();
#pragma unroll
      for (int h = 0; h < 8; h++)
        result[h] *= shrink[h];
      for (int k = 0; k < min(32, end - start); k += 2) {
        uint32_t values = val[k / 2][lid];
#pragma unroll
        for (int h = 0; h < 8; h++)
          result[h] = dot2(values, prob[h][k / 2], result[h]);
      }
      __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 8; h++) {
      int head = kvHead * 8 + h;
      if constexpr (shards == 1)
        r.y[head * 256 + lid] = fp16(result[h] / den[h] * sig(r.a[head * 512 + 256 + lid]));
      else {
        float *p = r.partial + (head * shards + shard) * 258;
        p[lid] = result[h];
        if (!lid) {
          p[256] = peak[h];
          p[257] = den[h];
        }
      }
    }
    __syncthreads();
  }
}
} // namespace q4
