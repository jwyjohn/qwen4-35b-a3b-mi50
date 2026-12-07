#pragma once
#include "gdn_state.h"

namespace q4 {
// A 32-token chunk uses the expert workspace until the layer starts its MoE.
// Each key head shares its two Gram matrices across two independent value heads.
struct alignas(16) GDNChunk {
  H w[32][128], key[128][32], u[32][128], query[32][128], qk[32][32];
  float finalDecay;
};
static_assert(sizeof(GDNChunk) <= sizeof(Row::expert));

__device__ GDNChunk &gdn_chunk(const Run &run, int chunk, int valueHead) {
  return *reinterpret_cast<GDNChunk *>(run.r[chunk * 32 + valueHead].expert);
}
__device__ uint32_t gdn_half_pair(float lo, float hi) {
  return __builtin_bit_cast(uint32_t, __floats2half2_rn(lo, hi));
}

template <bool Projected> __device__ __forceinline__ void gdn_factors(Run run) {
  constexpr int length = 32;
  int chunks = run.count / length, head = blockIdx.x / chunks, chunk = blockIdx.x % chunks;
  int lid = threadIdx.x;
  const auto *rows = reinterpret_cast<const GDNBlock *>(run.scores) + head * run.count + chunk * length;
  __shared__ uint32_t keys[length][64], queries[length][64];
  __shared__ float coeff[2][length][length], decay[2][length][length], prefix[2][length];

  if constexpr (Projected) {
    const auto &layer = run.target->layers[run.first];
    auto history = run.cache->conv + (run.first - run.first / 4) * 3 * 8192;
    // Each workgroup owns its complete input chunk. All other chunks only read the history ring.
    mark_stage(run, run.first, 0);
    mark_stage(run, run.first, 1);
    for (int task = lid / 64; task < 32; task += 8) {
      int side = task % 4;
      int channelHead = side == 0 ? head : side == 1 ? head + 16 : 32 + 2 * head + side - 2;
      pack_gdn_head<true, false, true>(layer, run, history, chunk * length + task / 4 * 4, channelHead);
    }
    if (lid < 2 * length) {
      int t = chunk * length + lid / 2, v = lid % 2, h = head * 2 + v;
      auto &b = reinterpret_cast<GDNBlock *>(run.scores)[head * run.count + t];
      b.alpha[v] = gdn_decay(layer, run.r[t].alpha[h], h);
      b.beta[v] = sig(run.r[t].beta[h]);
    }
    __syncthreads();
  }
  if (lid < 2 * length) {
    int v = lid / length, first = lid % length;
    float product = 1.f;
    for (int t = first; t < length; t++) {
      if (t > first)
        product *= rows[t].alpha[v];
      decay[v][t][first] = product;
    }
  }
  for (int i = lid; i < length * 64; i += 512) {
    int t = i / 64, k = i % 64 * 2;
    keys[t][k / 2] = gdn_half_pair(rows[t].k[k], rows[t].k[k + 1]);
    queries[t][k / 2] = gdn_half_pair(rows[t].q[k], rows[t].q[k + 1]);
  }
  __syncthreads();
  if (lid < 2 * length) {
    int v = lid / length, t = lid % length;
    prefix[v][t] = decay[v][t][0] * rows[0].alpha[v];
    if (t == length - 1)
      gdn_chunk(run, chunk, head * 2 + v).finalDecay = prefix[v][t];
  }
  for (int pair = lid / 4; pair < length * length; pair += 128) {
    int t = pair / length, j = pair % length, laneInDot = lid % 4;
    float kk = 0, qk = 0;
    if (j <= t) {
#pragma unroll
      for (int z = 0; z < 16; z++) {
        int k = laneInDot + 4 * z;
        kk = dot2(keys[t][k], keys[j][k], kk);
        qk = dot2(queries[t][k], keys[j][k], qk);
      }
#pragma unroll
      for (int off = 2; off; off /= 2) {
        kk += __shfl_down(kk, off, 4);
        qk += __shfl_down(qk, off, 4);
      }
    }
    if (!laneInDot)
      for (int v = 0; v < 2; v++) {
        coeff[v][t][j] = j < t ? rows[t].beta[v] * decay[v][t][j] * kk : 0.f;
        gdn_chunk(run, chunk, head * 2 + v).qk[t][j] = H(j <= t ? decay[v][t][j] * qk : 0.f);
      }
  }
  __syncthreads();

  // Solve two lower-triangular systems. W multiplies the incoming state.
  // U supplies the value contribution from this chunk.
  int v = lid / 256, k = lid % 128;
  bool solveW = lid % 256 < 128;
  GDNChunk &f = gdn_chunk(run, chunk, head * 2 + v);
  float previous[length];
#pragma unroll
  for (int t = 0; t < length; t++) {
    float x = (solveW ? rows[t].k[k] * prefix[v][t] : rows[t].v[v * 128 + k]) * rows[t].beta[v];
#pragma unroll
    for (int j = 0; j < t; j++)
      x = fmaf(-coeff[v][t][j], previous[j], x);
    previous[t] = x;
    if (solveW) {
      f.w[t][k] = H(x);
      f.query[t][k] = H(rows[t].q[k] * prefix[v][t]);
    } else {
      f.u[t][k] = H(x);
      reinterpret_cast<H *>(v ? queries : keys)[t * 128 + k] = H(rows[t].k[k] * decay[v][length - 1][t]);
    }
  }
  __syncthreads();
  for (int job = lid; job < 2 * 128 * length / 2; job += 512) {
    int which = job / (128 * 16), channel = job / 16 % 128, t = job % 16 * 2;
    const H *transposed = reinterpret_cast<const H *>(which ? queries : keys);
    uint32_t pair = __half_as_ushort(transposed[t * 128 + channel]) |
                    (uint32_t(__half_as_ushort(transposed[(t + 1) * 128 + channel])) << 16);
    reinterpret_cast<uint32_t *>(gdn_chunk(run, chunk, head * 2 + which).key[channel])[t / 2] = pair;
  }
}

extern "C" __global__ __launch_bounds__(512) void qwen4_gdn_factors(Run run) { gdn_factors<false>(run); }
extern "C" __global__ __launch_bounds__(512) void qwen4_projected_gdn_factors(Run run) { gdn_factors<true>(run); }

// Each block keeps 32 of the 128 value columns across all chunks. Four
// consecutive columns belong to one lane. State and deltas use paired FP16.
extern "C" __global__ __launch_bounds__(256) void qwen4_gdn_propagate(Run run) {
  constexpr int values = 4;
  int head = blockIdx.x / 4, first = blockIdx.x % 4 * 32;
  int col = threadIdx.x % 8 * values, t = threadIdx.x / 8;
  H *state = run.cache->gdn + size_t(run.first - run.first / 4) * 32 * 128 * 128;
  __shared__ uint32_t entry[64][32], delta[16][32];
  uint32_t cells[2][values];
#pragma unroll
  for (int i = 0; i < 2; i++)
    for (int u = 0; u < values; u++) {
      auto src = state + (head * 128 + first + col + u) * 128 + t * 4 + 2 * i;
      cells[i][u] = run.start ? *reinterpret_cast<const uint32_t *>(src) : 0u;
    }
  for (int chunk = 0; chunk < run.count / 32; chunk++) {
    const auto &f = gdn_chunk(run, chunk, head);
    auto *rows = reinterpret_cast<GDNBlock *>(run.scores) + (head / 2) * run.count + chunk * 32;
#pragma unroll
    for (int i = 0; i < 2; i++)
      for (int u = 0; u < values; u++)
        entry[t * 2 + i][col + u] = cells[i][u];
    __syncthreads();
    float predicted[values] = {}, output[values] = {};
    // Prediction and readout use the same incoming state columns.
#pragma unroll 4
    for (int k = 0; k < 64; k++) {
      uint32_t w = reinterpret_cast<const uint32_t *>(f.w[t])[k];
      uint32_t q = reinterpret_cast<const uint32_t *>(f.query[t])[k];
#pragma unroll
      for (int u = 0; u < values; u++) {
        uint32_t column = entry[k][col + u];
        predicted[u] = dot2(w, column, predicted[u]);
        output[u] = dot2(q, column, output[u]);
      }
    }
#pragma unroll
    for (int u = 0; u < values; u++)
      reinterpret_cast<H *>(&delta[t / 2][col + u])[t % 2] = H(__half2float(f.u[t][first + col + u]) - predicted[u]);
    __syncthreads();
#pragma unroll 4
    for (int k = 0; k < (t + 2) / 2; k++) {
      uint32_t qk = reinterpret_cast<const uint32_t *>(f.qk[t])[k];
#pragma unroll
      for (int u = 0; u < values; u++)
        output[u] = dot2(qk, delta[k][col + u], output[u]);
    }
#pragma unroll
    for (int u = 0; u < values; u++)
      rows[t].v[(head % 2) * 128 + first + col + u] = fp16(output[u] * rsqrtf(128.f));
#pragma unroll
    for (int i = 0; i < 2; i++) {
      float lo[values], hi[values];
      int key = t * 4 + 2 * i;
#pragma unroll
      for (int u = 0; u < values; u++) {
        auto p = reinterpret_cast<const H *>(&cells[i][u]);
        lo[u] = __half2float(p[0]) * f.finalDecay;
        hi[u] = __half2float(p[1]) * f.finalDecay;
      }
#pragma unroll 4
      for (int j = 0; j < 16; j++) {
        uint32_t a = reinterpret_cast<const uint32_t *>(f.key[key])[j];
        uint32_t b = reinterpret_cast<const uint32_t *>(f.key[key + 1])[j];
#pragma unroll
        for (int u = 0; u < values; u++) {
          lo[u] = dot2(a, delta[j][col + u], lo[u]);
          hi[u] = dot2(b, delta[j][col + u], hi[u]);
        }
      }
#pragma unroll
      for (int u = 0; u < values; u++)
        cells[i][u] = gdn_half_pair(lo[u], hi[u]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 2; i++)
    for (int u = 0; u < values; u++)
      *reinterpret_cast<uint32_t *>(state + (head * 128 + first + col + u) * 128 + t * 4 + 2 * i) = cells[i][u];
}
} // namespace q4
