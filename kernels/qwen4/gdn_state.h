#pragma once
#include "common.h"
namespace q4 {
// A key head shares queries and keys across two value heads. Store the time
// axis contiguously and transpose the 16 lane slices for vector loads.
struct alignas(16) GDNBlock {
  float q[128], k[128], v[256], alpha[2], beta[2];
};
template <bool Projected>
__device__ __forceinline__ float gdn_input(const Row &row, int channel) {
  if constexpr (Projected)
    return __half2float(row.projectedGDN[channel]);
  return row.a[channel];
}
__device__ float gdn_decay(const Layer &layer, float input, int head) {
  float x = input + __half2float(layer.w[GDT][head]);
  return expf(-expf(__half2float(layer.w[GALOG][head])) * (fmaxf(x, 0.f) + log1pf(expf(-fabsf(x)))));
}
// A wave keeps a four-position convolution window for one head.
template <bool Projected, bool InTile = false, bool Chunked = false>
__device__ __forceinline__ void pack_gdn_head(const Layer &layer, Run &run, const H *history, int t0, int head,
                                              const H *tile = nullptr, int first = 0) {
  constexpr int Steps = 4;
  auto blocks = reinterpret_cast<GDNBlock *>(run.scores);
  int n = run.count;
  int ch = head * 128 + lane();
  float weights[2][4], window[2][3];
#pragma unroll
  for (int half = 0; half < 2; half++) {
    int channel = ch + 64 * half;
    uint2 raw = reinterpret_cast<const uint2 *>(layer.w[GCONV])[channel];
    const H *encoded = reinterpret_cast<const H *>(&raw);
#pragma unroll
    for (int k = 0; k < 4; k++)
      weights[half][k] = __half2float(encoded[k]);
#pragma unroll
    for (int k = 0; k < 3; k++) {
      int prior = t0 - 3 + k, pos = run.start + prior;
      if constexpr (InTile)
        window[half][k] = __half2float(tile[(prior - first) * 128 + channel % 128]);
      else
        window[half][k] = prior >= 0 ? gdn_input<Projected>(run.r[prior], channel)
                        : pos >= 0 ? __half2float(history[(pos % 3) * 8192 + channel])
                                   : 0.f;
    }
  }
  for (int t = t0; t < min(t0 + Steps, n); t++) {
    float pair[2];
#pragma unroll
    for (int half = 0; half < 2; half++) {
      float x;
      if constexpr (InTile)
        x = __half2float(tile[(t - first) * 128 + lane() + 64 * half]);
      else
        x = gdn_input<Projected>(run.r[t], ch + 64 * half);
      float v = x * weights[half][3];
#pragma unroll
      for (int k = 0; k < 3; k++)
        v += window[half][k] * weights[half][k];
      pair[half] = fp16(silu(v));
      window[half][0] = window[half][1];
      window[half][1] = window[half][2];
      window[half][2] = x;
    }
    if (head < 32) {
      auto &block = blocks[(head % 16) * n + t];
      float *dst = head < 16 ? block.q : block.k;
      float norm = fmaf(pair[1], pair[1], pair[0] * pair[0]);
      float scale = rsqrtf(sum(norm) + 1e-6f);
#pragma unroll
      for (int half = 0; half < 2; half++) {
        int j = 64 * half + lane();
        // Each recurrent lane loads four consecutive FP32 keys at a time.
        int slot = Chunked ? (j % 16) * 8 + j / 16 : 64 * half + (j % 16) * 4 + lane() / 16;
        dst[slot] = pair[half] * scale;
      }
    } else {
      int valueHead = head - 32;
      auto &block = blocks[(valueHead / 2) * n + t];
#pragma unroll
      for (int half = 0; half < 2; half++)
        block.v[(valueHead % 2) * 128 + 64 * half + lane()] = pair[half];
    }
  }
}
template <bool Projected, bool Chunked>
__device__ __noinline__ void pack_gdn_convolution(const Layer &layer, Run &run, const H *history) {
  for (int task = wave(); task < ((run.count + 3) / 4) * 64; task += waves())
    pack_gdn_head<Projected, false, Chunked>(layer, run, history, task / 64 * 4, task % 64);
}

// A wave convolves one head at one position. Normalize its query or key
// before publishing the value. Save the raw input for speculative rollback.
__device__ __forceinline__ void short_gdn_convolution(const Layer &l, Run &run, const H *history, int idx) {
  verifier_rows(run.count);
  for (int task = wave(); task < run.count * 64; task += waves()) {
    int t = task / 64, head = task % 64, base = head * 128 + lane();
    float result[2];
#pragma unroll
    for (int part = 0; part < 2; part++) {
      int ch = base + 64 * part;
      uint2 encoded = reinterpret_cast<const uint2 *>(l.w[GCONV])[ch];
      auto w = reinterpret_cast<const H *>(&encoded);
      float current = run.r[t].a[ch];
      float out = current * __half2float(w[3]);
#pragma unroll
      for (int k = 0; k < 3; k++) {
        int prior = t - 3 + k, pos = run.start + prior;
        if (pos >= 0) {
          float in = prior >= 0 ? run.r[prior].a[ch] : __half2float(history[(pos % 3) * 8192 + ch]);
          out += in * __half2float(w[k]);
        }
      }
      result[part] = fp16(silu(out));
      if (run.verify)
        run.verify[t].conv[idx][ch] = H(current);
    }
    if (head < 32) {
      float norm = fmaf(result[1], result[1], result[0] * result[0]);
      float scale = rsqrtf(sum(norm) + 1e-6f);
      result[0] *= scale;
      result[1] *= scale;
    }
#pragma unroll
    for (int part = 0; part < 2; part++) {
      int ch = base + 64 * part;
      run.r[t].gu[ch] = result[part];
      if (run.verify && head >= 16 && head < 32)
        run.verify[t].key[idx][ch - 2048] = result[part];
    }
  }
}

// Each subgroup retains its FP16 state over the input tile.
template <int cols, bool Packed>
__device__ __forceinline__ void gdn_columns(Run &run, H *state, int idx, int col, int h) {
  verifier_rows(run.count);
  constexpr int lanes = 16, keys = 128 / lanes;
  int sub = lane() % lanes;
  float st[cols][keys];
  const H *initial = state;
  if constexpr (!Packed)
    if (run.priorState)
      initial = run.priorState + size_t(idx) * 32 * 128 * 128;
#pragma unroll
  for (int c = 0; c < cols; c++) {
    // Each lane owns eight key positions. Store them together to read the
    // state with one aligned vector transaction per lane and value column.
    const auto *src = reinterpret_cast<const uint4 *>(initial + (col + c) * 128);
    uint4 packed = run.start ? src[sub] : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < keys; j++)
      st[c][j] = __half2float(reinterpret_cast<const H *>(&packed)[j]);
  }
  // Packed Q, K, and V live in VRAM. A global pointer lets gfx906 use
  // global loads and stores for these rows inside the sequential loop.
  using GlobalBlock = GDNBlock __attribute__((address_space(1)));
  using Float4 = float __attribute__((ext_vector_type(4)));
  using Global4 = const Float4 __attribute__((address_space(1)));
  auto blocks = reinterpret_cast<GlobalBlock *>(uintptr_t(run.scores)) + size_t(h / 2) * run.count;
  for (int t = 0; t < run.count; t++) {
    Row &r = run.r[t];
    auto &b = blocks[t];
    const float *q = r.gu + (h / 2) * 128, *k = q + 2048;
    float kv[keys], qv[keys];
    if constexpr (Packed) {
      auto destQ = reinterpret_cast<float4 *>(qv), destK = reinterpret_cast<float4 *>(kv);
#pragma unroll
      for (int j = 0; j < 2; j++) {
        destQ[j] = __builtin_bit_cast(float4, reinterpret_cast<Global4 *>(b.q)[j * 16 + sub]);
        destK[j] = __builtin_bit_cast(float4, reinterpret_cast<Global4 *>(b.k)[j * 16 + sub]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < keys; j++) {
        kv[j] = k[sub + lanes * j];
        qv[j] = q[sub + lanes * j];
      }
    }
    float alpha = Packed ? b.alpha[h % 2] : r.alpha[h], beta = Packed ? b.beta[h % 2] : r.beta[h];
    // Interleave independent value columns to hide the FP32 FMA dependency.
    float delta[cols] = {}, out[cols] = {};
#pragma unroll
    for (int j = 0; j < keys; j++)
#pragma unroll
      for (int c = 0; c < cols; c++) {
        st[c][j] *= alpha;
        delta[c] = fmaf(st[c][j], kv[j], delta[c]);
      }
#pragma unroll
    for (int c = 0; c < cols; c++)
      delta[c] = ((Packed ? b.v[col % 256 + c] : r.gu[4096 + col + c]) - row_sum(delta[c])) * beta;
#pragma unroll
    for (int j = 0; j < keys; j++)
#pragma unroll
      for (int c = 0; c < cols; c++) {
        st[c][j] = fp16(fmaf(delta[c], kv[j], st[c][j]));
        out[c] = fmaf(st[c][j], qv[j], out[c]);
      }
#pragma unroll
    for (int c = 0; c < cols; c++) {
      float value = row_sum(out[c]);
      if (!sub) {
        // The subgroup owns these value columns. After the update, reuse
        // their contiguous input slots for the head normalization pass.
        if constexpr (Packed)
          b.v[col % 256 + c] = fp16(value * rsqrtf(128.f));
        else
          r.c[col + c] = fp16(value * rsqrtf(128.f));
        if constexpr (!Packed)
          if (run.verify)
            run.verify[t].delta[idx][col + c] = delta[c];
      }
    }
  }
#pragma unroll
  for (int c = 0; c < cols; c++) {
    uint4 packed;
#pragma unroll
    for (int j = 0; j < keys; j++)
      reinterpret_cast<H *>(&packed)[j] = H(st[c][j]);
    reinterpret_cast<uint4 *>(state + (col + c) * 128)[sub] = packed;
  }
}
__device__ bool packed_gdn_input(const Run &run) {
  verifier_rows(run.count);
  return !run.verify && run.count >= 32 && waves() == 480 &&
         size_t(min(run.count, 256)) * run.scoreStride * sizeof(float) >=
             size_t(run.count) * 16 * sizeof(GDNBlock);
}
// Keep the two-column verifier loop small enough to share the target's
// registers. Eight-row blocks also use the tail waves of each value head.
#ifndef QWEN4_VERIFY_ROWS
__attribute__((noinline))
#endif
__device__ void gdn_recurrent(Run &run, H *state, int idx) {
  verifier_rows(run.count);
  bool packed = packed_gdn_input(run);
  if (packed || (run.count == 8 && waves() == 480)) {
    // Fifteen waves cover one value head. Two waves compute three columns
    // per subgroup. The other thirteen compute two.
    int w = wave(), h = w / 15, worker = w % 15;
    int first = worker * 32 / 15, columns = (worker + 1) * 32 / 15 - first;
    int col = h * 128 + first * 4 + (lane() / 16) * columns;
    if (packed) {
      if (columns == 2)
        gdn_columns<2, true>(run, state, idx, col, h);
      else
        gdn_columns<3, true>(run, state, idx, col, h);
    } else {
      if (columns == 2)
        gdn_columns<2, false>(run, state, idx, col, h);
      else
        gdn_columns<3, false>(run, state, idx, col, h);
    }
  } else {
    for (int base = wave() * 8; base < 4096; base += waves() * 8) {
      int col = base + (lane() / 16) * 2;
      gdn_columns<2, false>(run, state, idx, col, col / 128);
    }
  }
}
} // namespace q4
