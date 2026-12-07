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
// QSA selects four consecutive positions. Keep a 64-channel group for all
// four positions together. Each row retains its own INT8 scale.
__device__ __forceinline__ size_t qsa_kv_group(int position, int head, int kind, int group) {
  return size_t(position / 4) * 4096 + head * 2048 + group * 512 + kind * 256 + (position % 4) * 64;
}
// Eight lanes load one selected key for all eight GQA heads. Multiply by the
// trained G64 scale after each partial dot. This keeps FP16 queries and reads
// each INT8 value once. Neighboring queries can select different key sets.
template <int shards = 1, int heads = 8> __device__ void grouped_attention(Run &run, QCache cache) {
  static_assert(heads == 1 || heads == 2 || heads == 4 || heads == 8);
  constexpr int packets = 16 / heads;
  verifier_rows(run.count);
  auto sm = workgroup_scratch();
  auto val = reinterpret_cast<uint32_t (*)[256]>(sm);
  auto query = reinterpret_cast<uint32_t (*)[128]>(sm + 4096);
  auto scores = reinterpret_cast<float (*)[32]>(sm + 5120);
  auto prob = reinterpret_cast<uint32_t (*)[16]>(sm + 5376);
  float *peak = reinterpret_cast<float *>(sm + 5504), *den = peak + 8, *shrink = den + 8;
  int lid = threadIdx.x, key = lid / 8, part = lid % 8;
  for (int job = blockIdx.x; job < run.count * packets * shards; job += gridDim.x) {
    int t = job / (packets * shards), packet = job / shards % packets;
    int kvHead = packet / (8 / heads), shard = job % shards;
    int pos = run.start + t, groups = (pos + 1) / 4;
    int full = min(groups, 512) * 4, length = full + (pos + 1) % 4, first = length * shard / shards,
        end = length * (shard + 1) / shards;
    Row &r = run.r[t];
    float result[heads] = {};
    for (int j = lid; j < heads * 128; j += 256) {
      int h = j / 128, k = j % 128;
      const float *p = r.a + (packet * heads + h) * 512 + 2 * k;
      query[h][k] = halfPair(p[0], p[1]);
    }
    if (lid < heads) {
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
      size_t keyOffset = qsa_kv_group(p, kvHead, 0, part / 4) + (part % 4) * 16;
      float sums[heads] = {};
#pragma unroll
      for (int u = 0; u < 2; u++) {
        uint4 kp = *reinterpret_cast<const uint4 *>(cache.kv + keyOffset + 1024 * u);
        uint4 vp = *reinterpret_cast<const uint4 *>(cache.kv + keyOffset + 256 + 1024 * u);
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
        for (int h = 0; h < heads; h++) {
          const uint4 *q = reinterpret_cast<const uint4 *>(query[h] + u * 64 + part * 8);
          float d = packed_dot8(k1, q[1], packed_dot8(k0, q[0], 0.f));
          sums[h] = fmaf(d, sk, sums[h]);
        }
      }
#pragma unroll
      for (int h = 0; h < heads; h++) {
        float d = sums[h];
        d += lane_move<0x104>(d);
        d += lane_move<0x102>(d);
        d += lane_move<0x101>(d);
        if (!part)
          scores[h][key] = j < end ? d / 16.f : -INFINITY;
      }
      __syncthreads();
      if (lid < heads * 32) {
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
      }
      __syncthreads();
#pragma unroll
      for (int h = 0; h < heads; h++)
        result[h] *= shrink[h];
      for (int k = 0; k < min(32, end - start); k += 2) {
        uint32_t values = val[k / 2][lid];
#pragma unroll
        for (int h = 0; h < heads; h++)
          result[h] = dot2(values, prob[h][k / 2], result[h]);
      }
      __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < heads; h++) {
      int head = packet * heads + h;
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
// Keep INT8 value bytes during the score pass. One pair conversion then
// supplies the same two FP16 values to all eight grouped query heads.
struct alignas(16) SparsePrefillTile {
  int8_t values[64][256];
  alignas(16) uint16_t valueScales[32][4][2];
  uint32_t query[8][128];
  float scores[8][64];
  uint32_t probabilities[8][32];
  float peak[8], denominator[8], rescale[8];
};
static_assert(sizeof(SparsePrefillTile) <= 32 * 1024);

__device__ __forceinline__ uint32_t sparse_value_pair(const SparsePrefillTile &tile, int k, int column) {
  uint32_t values = halfPair(float(tile.values[k][column]), float(tile.values[k + 1][column]));
  uint32_t scales = *reinterpret_cast<const uint32_t *>(tile.valueScales[k / 2][column / 64]);
  return __builtin_bit_cast(uint32_t, __builtin_bit_cast(HalfPair, values) * __builtin_bit_cast(HalfPair, scales));
}

__device__ __forceinline__ void sparse_prefill_jobs(Run &run, QCache cache) {
  constexpr int T = 64, CachedHeads = 2;
  auto &tile = *reinterpret_cast<SparsePrefillTile *>(workgroup_scratch());
  // These scales reside in device memory. Use gfx906 global half-word loads.
  using GlobalScale = const uint16_t __attribute__((address_space(1)));
  auto scales = reinterpret_cast<GlobalScale *>(uintptr_t(cache.scales));
  int lid = threadIdx.x, key = lid / 8, part = lid % 8;
  for (int job = blockIdx.x; job < run.count * 2; job += gridDim.x) {
    int t = job / 2, kvHead = job % 2, pos = run.start + t, groups = (pos + 1) / 4,
        full = min(groups, 512) * 4, end = full + (pos + 1) % 4;
    Row &r = run.r[t];
    float result[8] = {};
    for (int i = lid; i < 1024; i += 256) {
      int h = i / 128, k = i % 128;
      const float *p = r.a + (kvHead * 8 + h) * 512 + 2 * k;
      // Permute the head before staging. Adjacent eight-lane groups own one key.
      // Swap the two four-word query vectors to distribute LDS bank accesses.
      int partForWord = (k / 8) % 8;
      int word = k ^ (((k >> 2) ^ (k >> 3)) & 4);
      tile.query[h ^ partForWord][word] = halfPair(p[0], p[1]);
    }
    if (lid < 8) {
      tile.peak[lid] = -INFINITY;
      tile.denominator[lid] = 0;
    }
    __syncthreads();
    int vectorOrder = ((part >> 1) ^ (part >> 2)) & 1;
    uint4 cachedQuery[CachedHeads][2][2];
#pragma unroll
    for (int h = 0; h < CachedHeads; h++)
#pragma unroll
      for (int u = 0; u < 2; u++) {
        auto p = reinterpret_cast<const uint4 *>(tile.query[h] + u * 64 + part * 8);
        cachedQuery[h][u][0] = p[vectorOrder];
        cachedQuery[h][u][1] = p[vectorOrder ^ 1];
      }
    for (int start = 0; start < end; start += T) {
#pragma unroll
      for (int step = 0; step < T; step += 32) {
        int slot = step + key, j = start + slot;
        int p = j >= end        ? 0
                : j >= full     ? groups * 4 + j - full
                : groups <= 512 ? j
                                : 4 * run.selected[t * 512 + j / 4] + j % 4;
        size_t off = size_t(p) * 1024 + kvHead * 256 + part * 16;
        size_t keyOffset = qsa_kv_group(p, kvHead, 0, part / 4) + (part % 4) * 16;
        float dots[8] = {};
#pragma unroll
        for (int u = 0; u < 2; u++) {
          uint4 kp = *reinterpret_cast<const uint4 *>(cache.kv + keyOffset + 1024 * u);
          reinterpret_cast<uint4 *>(tile.values[slot])[8 * u + part] =
              *reinterpret_cast<const uint4 *>(cache.kv + keyOffset + 256 + 1024 * u);
          float keyScale = __half2float(__ushort_as_half(scales[off / 64 + 2 * u]));
          if (!(part % 4))
            tile.valueScales[slot / 2][2 * u + part / 4][slot % 2] =
                scales[off / 64 + 8 + 2 * u];
          uint32_t kw[] = {kp.x, kp.y, kp.z, kp.w}, keys[8];
#pragma unroll
          for (int c = 0; c < 8; c++)
            keys[c] = unpack_i8_pair(kw[c / 2] ^ 0x80808080u, c & 1 ? 0x04030402u : 0x04010400u);
          uint4 k0 = make_uint4(keys[0], keys[1], keys[2], keys[3]),
                k1 = make_uint4(keys[4], keys[5], keys[6], keys[7]);
#pragma unroll
          for (int h = 0; h < 8; h++) {
            const uint4 *q = reinterpret_cast<const uint4 *>(tile.query[h] + u * 64 + part * 8);
            uint4 q0 = h < CachedHeads ? cachedQuery[h][u][0] : q[vectorOrder],
                  q1 = h < CachedHeads ? cachedQuery[h][u][1] : q[vectorOrder ^ 1];
            float d = packed_dot8(k1, q1, packed_dot8(k0, q0, 0.f));
            dots[h] = fmaf(d, keyScale, dots[h]);
          }
        }
        // Lane p holds head h XOR p in slot h. At each exchange the partner
        // supplies the matching head. Reversing eight lanes and then four
        // exchanges the two four-lane halves. The quad permutations exchange
        // pairs and adjacent lanes in the two remaining steps.
#pragma unroll
        for (int h = 0; h < 4; h++)
          dots[h] += lane_move<0x1b>(lane_move<0x141>(dots[h + 4]));
#pragma unroll
        for (int h = 0; h < 2; h++)
          dots[h] += lane_move<0x4e>(dots[h + 2]);
        float score = dots[0] + lane_move<0xb1>(dots[1]);
        tile.scores[part][slot] = j < end ? score / 16.f : -INFINITY;
      }
      __syncthreads();
      for (int h = lid / 64; h < 8; h += 4) {
        int c = lane();
        float d = tile.scores[h][c];
        float old = tile.peak[h], m = fmaxf(old, maxval(d));
        float v = expf(d - m), total = sum(v), next = lane_move<0x101>(v);
        if (!(c & 1))
          tile.probabilities[h][c / 2] = halfPair(v, next);
        if (!c) {
          float factor = expf(old - m);
          tile.peak[h] = m;
          tile.rescale[h] = factor;
          tile.denominator[h] = tile.denominator[h] * factor + total;
        }
      }
      __syncthreads();
#pragma unroll
      for (int h = 0; h < 8; h++)
        result[h] *= tile.rescale[h];
      // Four selected positions share one aligned probability load per head.
      int used = min(T, end - start), k = 0;
      for (; k + 4 <= used; k += 4) {
        uint32_t first = sparse_value_pair(tile, k, lid);
        uint32_t second = sparse_value_pair(tile, k + 2, lid);
#pragma unroll
        for (int h = 0; h < 8; h++) {
          auto p = *reinterpret_cast<const uint2 *>(tile.probabilities[h] + k / 2);
          result[h] = dot2(second, p.y, dot2(first, p.x, result[h]));
        }
      }
      for (; k < used; k += 2) {
        uint32_t v = sparse_value_pair(tile, k, lid);
#pragma unroll
        for (int h = 0; h < 8; h++)
          result[h] = dot2(v, tile.probabilities[h][k / 2], result[h]);
      }
      __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 8; h++) {
      int head = kvHead * 8 + h;
      r.y[head * 256 + lid] = fp16(result[h] / tile.denominator[h] * sig(r.a[head * 512 + 256 + lid]));
    }
    __syncthreads();
  }
}
// The resident target also calls this loop. Keep its register allocation local.
__device__ __noinline__ void prefill_attention(Run &run, QCache cache) { sparse_prefill_jobs(run, cache); }
} // namespace q4
