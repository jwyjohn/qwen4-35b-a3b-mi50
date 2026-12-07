#pragma once
#include "expert_prefill.h"
#include "dense.h"
namespace q4 {
// Four waves normalize one residual stream. Keep each input in registers
// until its RMS is available. The short verifier has at most 60 streams.
#if QWEN4_VERIFY_ROWS == 2 || QWEN4_VERIFY_ROWS == 3
#define Q4_SHORT_NORM __noinline__
#define Q4_SHORT_HC __forceinline__
#elif QWEN4_VERIFY_ROWS == 4
#define Q4_SHORT_NORM
#define Q4_SHORT_HC __forceinline__
#else
#define Q4_SHORT_NORM
#define Q4_SHORT_HC
#endif
template <bool Update = false>
__device__ Q4_SHORT_NORM void norm_control(Row *rows, const H *weights, int count) {
  int lid = threadIdx.x;
  auto partial = reinterpret_cast<float *>(workgroup_scratch());
  for (int job = blockIdx.x; job < count * 4; job += gridDim.x) {
    Row &r = rows[job / 4];
    int base = (job % 4) * D;
    auto src = reinterpret_cast<const uint2 *>(r.res + base);
    auto w = reinterpret_cast<const uint2 *>(weights + base);
    float4 input[2];
    float norm2 = 0;
#pragma unroll
    for (int k = 0; k < 2; k++) {
      uint2 packed = src[k * 256 + lid];
      auto lo = __half22float2(*reinterpret_cast<const __half2 *>(&packed.x));
      auto hi = __half22float2(*reinterpret_cast<const __half2 *>(&packed.y));
      float4 v = make_float4(lo.x, lo.y, hi.x, hi.y);
      if constexpr (Update) {
        int at = k * 256 + lid;
        float4 u = reinterpret_cast<const float4 *>(r.result)[at];
        float factor = r.inject[job % 4];
        v.x = fp16(v.x + factor * u.x);
        v.y = fp16(v.y + factor * u.y);
        v.z = fp16(v.z + factor * u.z);
        v.w = fp16(v.w + factor * u.w);
        reinterpret_cast<uint2 *>(r.res + base)[at] = make_uint2(halfPair(v.x, v.y), halfPair(v.z, v.w));
      }
      input[k] = v;
      norm2 = fmaf(v.x, v.x, norm2);
      norm2 = fmaf(v.y, v.y, norm2);
      norm2 = fmaf(v.z, v.z, norm2);
      norm2 = fmaf(v.w, v.w, norm2);
    }
    norm2 = sum(norm2);
    if (!lane())
      partial[lid / 64] = norm2;
    __syncthreads();
    float scale = rsqrtf((partial[0] + partial[1] + partial[2] + partial[3]) / float(D) + 1e-6f);
#pragma unroll
    for (int k = 0; k < 2; k++) {
      int at = k * 256 + lid;
      uint2 encoded = w[at];
      auto wt = reinterpret_cast<const H *>(&encoded);
      float4 v = input[k];
      v.x = fp16(v.x * scale * (1.f + __half2float(wt[0])));
      v.y = fp16(v.y * scale * (1.f + __half2float(wt[1])));
      v.z = fp16(v.z * scale * (1.f + __half2float(wt[2])));
      v.w = fp16(v.w * scale * (1.f + __half2float(wt[3])));
      reinterpret_cast<uint2 *>(r.controlNorm + base)[at] =
          make_uint2(halfPair(v.x, v.y), halfPair(v.z, v.w));
    }
    __syncthreads();
  }
}
// Four waves project the same eight feature indices in four residual streams.
template <int Width, bool W4 = false>
__device__ __noinline__ void verifier_control_up(const H *w, Row *rows, int count) {
  verifier_rows(count);
#if QWEN4_VERIFY_ROWS == 3 || QWEN4_VERIFY_ROWS == 4
  constexpr int cols = W4 ? 16 : 8;
#else
  constexpr int cols = 8;
#endif
  constexpr int chunks = W4 ? 16 : 32, groupsPerLane = cols / 8;
  int lid = threadIdx.x, ch = lane() % cols, shard = lane() / cols, stream = lid / 64;
  auto inputs = reinterpret_cast<uint4(*)[chunks]>(workgroup_scratch());
  auto gate = reinterpret_cast<float(*)[Width][cols]>(inputs + Width);
  auto scales = reinterpret_cast<float *>(gate + 4);
  if constexpr (W4) {
    // Each wave quantizes a complete 256-channel input in its own workgroup.
    // All four residual streams then read the same codes and scale from LDS.
    for (int t = stream; t < count; t += 4) {
      // Other workgroups can already be writing the projected panelInput.
      uint2 raw = reinterpret_cast<const uint2 *>(rows[t].mix)[lane()];
      auto lo = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
      auto hi = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
      float peak = fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(hi.x), fabsf(hi.y)));
      float scale = maxval(peak) / 127.f, inv = scale ? 1.f / scale : 0.f;
      if (!lane())
        scales[t] = scale;
      reinterpret_cast<uint32_t *>(inputs[t])[lane()] =
          quantized_byte(lo.x, inv) | (uint32_t(quantized_byte(lo.y, inv)) << 8) |
          (uint32_t(quantized_byte(hi.x, inv)) << 16) | (uint32_t(quantized_byte(hi.y, inv)) << 24);
    }
  } else {
    for (int j = lid; j < count * chunks; j += 256)
      inputs[j / chunks][j % chunks] = reinterpret_cast<const uint4 *>(rows[j / chunks].mix)[j % chunks];
  }
  __syncthreads();
  for (int tile = blockIdx.x; tile < D / cols; tile += gridDim.x) {
    int feature = tile * cols + ch;
    uint4 wt[4];
    float groupScale[groupsPerLane];
    if constexpr (W4) {
      int c = stream * D + feature;
#pragma unroll
      for (int g = 0; g < groupsPerLane; g++) {
        auto panel = dense_bytes(w) + (size_t(c / 64) * 8 + shard * groupsPerLane + g) * 1152;
        wt[g] = reinterpret_cast<const uint4 *>(panel + 128)[c % 64];
        if constexpr (groupsPerLane == 2)
          groupScale[g] = __half2float(__ushort_as_half(global_scales(panel)[c % 64]));
        else
          groupScale[g] = __half2float(reinterpret_cast<const H *>(panel)[c % 64]);
      }
    } else {
      auto weights = fp16_panel(w, stream * D + feature, 256, 3);
#pragma unroll
      for (int k = 0; k < 4; k++)
        wt[k] = weights[(shard + 8 * k) * cols];
    }
#pragma unroll
    for (int t = 0; t < Width; t++) {
      if (t >= count)
        break;
      float acc = 0;
      if constexpr (W4) {
        float parts[groupsPerLane];
#pragma unroll
        for (int g = 0; g < groupsPerLane; g++) {
          int group = shard * groupsPerLane + g;
          uint4 a = inputs[t][2 * group], b = inputs[t][2 * group + 1];
          uint32_t x[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
          uint32_t codes[] = {wt[g].x, wt[g].y, wt[g].z, wt[g].w};
          int dot = 0;
#pragma unroll
          for (int k = 0; k < 4; k++) {
            dot = __builtin_amdgcn_sdot4((codes[k] << 4) & 0xf0f0f0f0u, x[2 * k], dot, false);
            dot = __builtin_amdgcn_sdot4(codes[k] & 0xf0f0f0f0u, x[2 * k + 1], dot, false);
          }
          parts[g] = __fmul_rn(float(dot), groupScale[g]);
        }
        // Adjacent groups form the same first pair as in the eight-column wave reduction.
        acc = parts[0];
        if constexpr (groupsPerLane == 2)
          acc += parts[1];
#pragma unroll
        for (int shift = cols; shift < 64; shift *= 2)
          acc += __shfl_down(acc, shift);
        acc *= scales[t] / 16.f;
      } else {
#pragma unroll
        for (int k = 0; k < 4; k++)
          acc = packed_dot8(wt[k], inputs[t][shard + 8 * k], acc);
#pragma unroll
        for (int shift = 32; shift >= cols; shift /= 2)
          acc += __shfl_down(acc, shift);
      }
      if (lane() < cols)
        gate[stream][t][ch] = sig(fp16(acc));
    }
    __syncthreads();
    if (lid < count * (cols / 2)) {
      int t = lid / (cols / 2), k = lid % (cols / 2) * 2, f = tile * cols + k;
      float a = 0, b = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        auto norm = __half22float2(*reinterpret_cast<const __half2 *>(rows[t].controlNorm + i * D + f));
        a = fmaf(norm.x, gate[i][t][k], a);
        b = fmaf(norm.y, gate[i][t][k + 1], b);
      }
      float x = fp16(a * .25f), y = fp16(b * .25f);
      *reinterpret_cast<float2 *>(rows[t].x + f) = make_float2(x, y);
      rows[t].panelInput[f / 2] = halfPair(x, y);
    }
    __syncthreads();
  }
}
template <bool W4> __device__ void short_control_up(const H *w, Row *r, int n) {
  if (n == 1)
    verifier_control_up<1, W4>(w, r, n);
  else if (n <= 4)
    verifier_control_up<verifier_width(4), W4>(w, r, n);
  else
    verifier_control_up<verifier_width(8), W4>(w, r, n);
}
// One wave updates a complete residual stream. Each lane keeps its 32
// channels until all lanes have the reciprocal RMS.
__device__ __noinline__ void inject_norm(Row *r, int n, const H *weight) {
  for (int job = wave(); job < n * 4; job += waves()) {
    Row &a = r[job / 4];
    int stream = job % 4, off = stream * D;
    float factor = a.inject[stream], sum2 = 0, value[D / 64];
#pragma unroll 4
    for (int k = 0; k < D / 64; k++) {
      int j = k * 64 + lane();
      float v = fp16(float(a.res[off + j]) + factor * a.result[j]);
      value[k] = v;
      a.res[off + j] = v;
      sum2 = fmaf(v, v, sum2);
    }
    float scale = rsqrtf(sum(sum2) / D + 1e-6f);
#pragma unroll 4
    for (int k = 0; k < D / 64; k++) {
      int j = off + k * 64 + lane();
      a.controlNorm[j] = __float2half(value[k] * scale * (1.f + __half2float(weight[j])));
    }
  }
}
template <bool FuseUpdate = false>
__device__ Q4_SHORT_HC void hc(const Layer &l, Row *r, int n, int base, bool inject, uint32_t *f, uint32_t &e,
                   bool updateResidual = false, bool compactFirst = false) {
  verifier_rows(n);
#if QWEN4_VERIFY_ROWS == 2 || QWEN4_VERIFY_ROWS == 3
  if (updateResidual && n <= 8)
    norm_control<true>(r, l.w[base], n);
  else
#endif
  if (FuseUpdate && updateResidual)
    inject_norm(r, n, l.w[base]);
  else if (n < 16)
    norm_control(r, l.w[base], n);
  else
    norm(r->res, nullptr, l.w[base], D, 4, n, true, reinterpret_cast<uint32_t *>(r->controlNorm));
  sync(f, e);
  const bool quantized = dense_w4(l.w[base + 1]);
  auto control = reinterpret_cast<const uint32_t *>(r->controlNorm);
  // The 256-channel down projection uses four outputs per workgroup at short widths.
  // Let the remaining workgroups compute the four injection coefficients concurrently.
  constexpr int downGroups = 256 / 4;
#ifdef QWEN4_VERIFY_ROWS
  bool splitControls = n <= 8 && quantized && inject && dense_w4(l.w[base + 3]) && gridDim.x >= downGroups + n;
#else
  constexpr bool splitControls = false;
#endif
  if (quantized) {
    prepare_dense<4 * D>(r, control, n, f, e);
    if (!splitControls || blockIdx.x < downGroups) {
#if QWEN4_VERIFY_ROWS >= 2 && QWEN4_VERIFY_ROWS <= 4
      dense_short<QWEN4_VERIFY_ROWS, 4, false, DenseOutput::ControlActivation>(
          dense_bytes(l.w[base + 1]), r, nullptr, 4 * D, 256, n, 0);
#else
      dense_project(l.w[base + 1], r, r->a, 4 * D, 256, n);
#endif
    }
  } else {
    control_down(l.w[base + 1], r, n, compactFirst);
  }
  if (splitControls) {
    if (blockIdx.x >= downGroups)
      dense_narrow(dense_bytes(l.w[base + 3]), r, r->inject, 4 * D, 4, n, downGroups * NW);
  } else if (inject) {
    target_projection<4 * D, 4>(l.w[base + 3], r, control, r->inject, n);
  }
  sync(f, e);
#if QWEN4_VERIFY_ROWS >= 2 && QWEN4_VERIFY_ROWS <= 4
  const bool activated = quantized;
#else
  constexpr bool activated = false;
#endif
  if (!activated) {
    for (int i = tid(); i < n * 128; i += nt()) {
      Row &v = r[i / 128];
      int j = 2 * (i % 128);
      float lo = 0, hi = 0;
#pragma unroll
      for (int p = 0; p < (quantized ? 1 : control_splits(n)); p++) {
        lo += v.a[p * 256 + j];
        hi += v.a[p * 256 + j + 1];
      }
      float x = fp16(silu(.25f * fp16(lo))), y = fp16(silu(.25f * fp16(hi)));
      if (n <= 8 || (!quantized && (n >= 1024 || compactFirst)))
        reinterpret_cast<uint32_t *>(v.mix)[j / 2] = halfPair(x, y);
      else
        v.panelInput[j / 2] = halfPair(x, y);
    }
  }
  if (inject)
    for (int i = tid(); i < n * 4; i += nt())
      r[i / 4].inject[i % 4] = fp16(2 * sig(.25f * r[i / 4].inject[i % 4]));
  // The down projection publishes its packed activation at the preceding
  // grid barrier. Injection weights are consumed after the up projection.
  if (!activated)
    sync(f, e);
  if (n <= 8) {
    if (quantized)
      short_control_up<true>(l.w[base + 2], r, n);
    else
      short_control_up<false>(l.w[base + 2], r, n);
    sync(f, e);
    return;
  }
  if (quantized && n >= 1024) {
    prepare_dense<256>(r, r->panelInput, n, f, e);
    w4_control_mix(l.w[base + 2], r, n);
    sync(f, e);
    return;
  }
  if (!quantized && (n >= 1024 || compactFirst)) {
    large_panel<3, 8, 4, 1, PanelUse::ResidualMix>(l.w[base + 2], reinterpret_cast<const uint32_t *>(r->mix),
                                                   r->x, 256, 4 * D, n, r);
    sync(f, e);
    return;
  }
  if (quantized)
    prepare_dense<256>(r, r->panelInput, n, f, e);
  target_projection<256, 4 * D>(l.w[base + 2], r, r->panelInput, r->mix, n);
  sync(f, e);
  for (int i = tid(); i < n * (D / 2); i += nt()) {
    Row &a = r[i / (D / 2)];
    int k = 2 * (i % (D / 2));
    float x = 0, y = 0;
#pragma unroll
    for (int stream = 0; stream < 4; stream++) {
      int j = stream * D + k;
      auto v = __half22float2(*reinterpret_cast<const __half2 *>(a.controlNorm + j));
      x += v.x * sig(a.mix[j]);
      y += v.y * sig(a.mix[j + 1]);
    }
    a.x[k] = fp16(x * .25f);
    a.x[k + 1] = fp16(y * .25f);
    a.panelInput[k / 2] = halfPair(a.x[k], a.x[k + 1]);
  }
  sync(f, e);
}
__device__ void inject(Row *r, int n, uint32_t *f, uint32_t &e) {
  verifier_rows(n);
  for (int i = tid(); i < n * 4 * D; i += nt()) {
    Row &a = r[i / (4 * D)];
    int j = i % (4 * D);
    a.res[j] = fp16(float(a.res[j]) + a.inject[j / D] * a.result[j % D]);
  }
  sync(f, e);
}
__device__ void engram(const Layer &l, Run &run, uint32_t &e) {
  verifier_rows(run.count);
  Row *r = run.r;
  int n = run.count;
  auto f = run.barrier;
  for (int i = tid(); i < n * D; i += nt())
    r[i / D].x[i % D] = __uint_as_float(uint32_t(run.pleRows[i]) << 16);
  sync(f, e);
  pack_input(r->x, r->panelInput, D, n, f, e);
  if (dense_w4(l.w[PK]))
    prepare_dense<D>(r, r->panelInput, n, f, e);
  target_projection<D, 4 * D>(l.w[PK], r, r->panelInput, r->a, n);
  target_projection<D, D>(l.w[PV], r, r->panelInput, r->result, n);
  norm(r->res, r->norm, l.w[PQN], D, 4, n);
  sync(f, e);
  norm(r->a, r->mix, l.w[PKN], D, 4, n);
  sync(f, e);
  for (int i = wave(); i < n * 4; i += waves()) {
    Row &a = r[i / 4];
    int off = (i % 4) * D;
    float d = 0;
    for (int j = lane(); j < D; j += 64)
      d = fmaf(a.mix[off + j], a.norm[off + j], d);
    d = sum(d) * rsqrtf(float(D));
    d = sig(copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d));
    for (int j = lane(); j < D; j += 64)
      a.a[off + j] = fp16(d * a.result[j]);
  }
  sync(f, e);
  norm(r->a, r->mix, l.w[PCN], D, 4, n);
  sync(f, e);
  for (int j = tid(); j < 4 * D; j += nt()) {
    for (int t = 0; t < n; t++) {
      int pos = run.start + t;
      float v = r[t].mix[j] * __half2float(l.w[PC][4 * j + 3]);
      for (int k = 0; k < 3; k++) {
        int h = pos - 9 + k * 3;
        if (h >= 0)
          v += __half2float(run.cache->ple[(h % 9) * 4 * D + j]) * __half2float(l.w[PC][4 * j + k]);
      }
      run.cache->ple[(pos % 9) * 4 * D + j] = H(r[t].mix[j]);
      if (run.verify)
        run.verify[t].ple[j] = H(r[t].mix[j]);
      r[t].res[j] = fp16(float(r[t].res[j]) + r[t].a[j] + silu(v));
    }
  }
  sync(f, e);
}
__device__ void quantize_verifier_input(Row *r, int n) {
  for (int t = blockIdx.x; t < n; t += gridDim.x) {
    int lid = threadIdx.x;
    float4 x[2];
    float peak = 0;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      x[i] = reinterpret_cast<const float4 *>(r[t].x)[lid + 256 * i];
      auto v = x[i];
      peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    float scale = block_maximum(peak) / 127.f, inv = scale ? 1.f / scale : 0.f;
    if (!lid)
      r[t].denseScale = scale;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      auto v = x[i];
      uint32_t q = quantized_byte(v.x, inv) | (uint32_t(quantized_byte(v.y, inv)) << 8) |
                   (uint32_t(quantized_byte(v.z, inv)) << 16) | (uint32_t(quantized_byte(v.w, inv)) << 24);
      reinterpret_cast<uint32_t *>(r[t].denseInput)[lid + 256 * i] = q;
    }
    __syncthreads();
  }
}
__device__ void quantize_expert_activation(Row *r, int n) {
  for (int job = blockIdx.x; job < n * 8; job += gridDim.x) {
    int slot = job % 8, lid = threadIdx.x;
    Row &a = r[job / 8];
    auto src = reinterpret_cast<const float2 *>(a.gu + slot * 1024);
    float2 gate = src[lid], up = src[256 + lid];
    float x = fp16(silu(gate.x) * up.x), y = fp16(silu(gate.y) * up.y);
    float scale = block_maximum(fmaxf(fabsf(x), fabsf(y))) / 127.f, inv = scale ? 1.f / scale : 0.f;
    if (!lid)
      a.midScale[slot] = scale;
    reinterpret_cast<uint16_t *>(a.qm + slot * 512)[lid] =
        uint16_t(quantized_byte(x, inv)) | (uint16_t(quantized_byte(y, inv)) << 8);
    __syncthreads();
  }
}
// One wave keeps the 512 intermediate activations in registers through INT8 packing.
__device__ void quantize_prompt_experts(Row *rows, int n) {
  for (int route = wave(); route < n * 8; route += waves()) {
    int slot = route % 8;
    Row &r = rows[route / 8];
    auto gate = reinterpret_cast<const float4 *>(r.gu + slot * 1024);
    auto output = reinterpret_cast<uint32_t *>(r.qm + slot * 512);
    float value[2][4], peak = 0.f;
#pragma unroll
    for (int part = 0; part < 2; part++) {
      int pos = part * 64 + lane();
      float4 a = gate[pos], b = gate[128 + pos];
      float x[4] = {a.x, a.y, a.z, a.w}, y[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        value[part][j] = fp16(silu(x[j]) * y[j]);
        peak = fmaxf(peak, fabsf(value[part][j]));
      }
    }
    float scale = maxval(peak) / 127.f, inv = scale ? 1.f / scale : 0.f;
    if (!lane())
      r.midScale[slot] = scale;
#pragma unroll
    for (int part = 0; part < 2; part++) {
      uint32_t bytes = 0;
#pragma unroll
      for (int j = 0; j < 4; j++)
        bytes |= uint32_t(quantized_byte(value[part][j], inv)) << (j * 8);
      output[part * 64 + lane()] = bytes;
    }
  }
}
// A 16-bit ordered score and an inverted 8-bit expert ID fit exactly
// in the FP32 wave reduction. Equal scores select the smaller expert ID.
__device__ unsigned ranked_router_score(float score, int id) {
  uint16_t h = __half_as_ushort(H(score == 0 ? 0.f : score));
  unsigned ordered = uint16_t(h & 0x8000 ? ~h : h ^ 0x8000);
  return (ordered << 8) | (255 - id);
}
__device__ void select_verifier_experts(Row &a) {
  unsigned scores[4];
  for (int j = 0; j < 4; j++) {
    int id = 64 * j + lane();
    scores[j] = ranked_router_score(a.route[id], id);
  }
  // Keep the rank in its output lane. Publish all eight weights together.
  unsigned winner = scores[0];
#pragma unroll
  for (int k = 0; k < 8; k++) {
    unsigned best = max(max(scores[0], scores[1]), max(scores[2], scores[3]));
    best = unsigned(maxval(float(best)));
    if (lane() == k)
      winner = best;
    if (k != 7)
#pragma unroll
      for (int j = 0; j < 4; j++)
        if (scores[j] == best)
          scores[j] = 0;
  }
  unsigned ord = winner >> 8;
  float score = __half2float(__ushort_as_half(uint16_t(ord & 0x8000 ? ord ^ 0x8000 : ~ord)));
  float top = __shfl(score, 0);
  float weight = expf(score - top), z = 0;
#pragma unroll
  for (int k = 0; k < 8; k++)
    z += __shfl(weight, k);
  if (lane() < 8) {
    a.ids[lane()] = 255 - (winner & 255);
    a.ew[lane()] = fp16(weight / z);
  }
  if (!lane())
    a.sharedGate = sig(a.sharedGate);
}
// The short verifier reads each group of A8 inputs once for both projections.
// Keep the four-wave reduction and both FP16 rounding points of dense_short.
__device__ __noinline__ bool shared_verifier_product(const Layer &l, Row *r) {
#if QWEN4_VERIFY_ROWS >= 2 && QWEN4_VERIFY_ROWS <= 8
  if (dense_w4(l.w[SG])) {
    constexpr int rows = QWEN4_VERIFY_ROWS, columns = 4, groups = D / 32;
    const uint8_t *gate = dense_bytes(l.w[SG]), *up = dense_bytes(l.w[SU]);
    auto partial = reinterpret_cast<float(*)[rows][2 * columns]>(workgroup_scratch());
    int lid = threadIdx.x, group = lid / columns, ch = lid % columns;
    int first = blockIdx.x;
    // The router uses groups 0..63. Give the extra shared panels to groups 64..71.
    if constexpr (rows == 2 || rows == 3)
      if (gridDim.x == 120)
        first = (first + 56) % 120;
    for (int panel = first; panel < 512 / columns; panel += gridDim.x) {
      int col = panel * columns + ch;
      size_t off = (size_t(col / 64) * groups + group) * 1152;
      const auto *g = gate + off, *u = up + off;
      uint4 gw = reinterpret_cast<const uint4 *>(g + 128)[col % 64];
      uint4 uw = reinterpret_cast<const uint4 *>(u + 128)[col % 64];
      uint32_t gc[] = {gw.x, gw.y, gw.z, gw.w}, uc[] = {uw.x, uw.y, uw.z, uw.w};
      float gs = __half2float(reinterpret_cast<const H *>(g)[col % 64]);
      float us = __half2float(reinterpret_cast<const H *>(u)[col % 64]);
#pragma unroll
      for (int t = 0; t < rows; t++) {
        auto x = reinterpret_cast<const uint4 *>(r[t].denseInput + group * 32);
        uint4 lo = x[0], hi = x[1];
        uint32_t act[] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        int a = 0, b = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          a = dot8nibbles(gc[j], act[2 * j], act[2 * j + 1], a, j == 0);
          b = dot8nibbles(uc[j], act[2 * j], act[2 * j + 1], b, j == 0);
        }
        float pg = fmaf(float(a), gs, 0.f), pu = fmaf(float(b), us, 0.f);
#pragma unroll
        for (int shift = 32; shift >= columns; shift /= 2) {
          pg += __shfl_down(pg, shift);
          pu += __shfl_down(pu, shift);
        }
        if (lane() < columns) {
          partial[lid / 64][t][ch] = pg;
          partial[lid / 64][t][columns + ch] = pu;
        }
      }
      __syncthreads();
      if (lid < rows * columns) {
        int t = lid / columns, j = lid % columns;
        float scale = r[t].denseScale / 16.f;
        float sums[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
          int k = i * columns + j;
          sums[i] = fp16(((partial[0][t][k] + partial[1][t][k]) +
                          (partial[2][t][k] + partial[3][t][k])) * scale);
        }
        reinterpret_cast<H *>(r[t].b)[panel * columns + j] = H(silu(sums[0]) * sums[1]);
      }
      __syncthreads();
    }
    return true;
  }
#endif
  return false;
}
// Group zero selects the routed experts. The other groups can finish the shared
// expert in parallel. Its 512 inputs fit in LDS and contain sixteen G32 groups.
template <int Rows>
__device__ __noinline__ void shared_down_waves(const H *weight, Row *rows) {
  static_assert(Rows >= 2 && Rows <= 6);
  constexpr int columns = 16, groups = 512 / 32;
  int waveID = threadIdx.x / 64, laneID = lane();
  int firstPanel = (int(blockIdx.x) - 1) * 4;
  if (firstPanel >= D / columns)
    return;
  auto input = reinterpret_cast<uint32_t(*)[512 / 4]>(workgroup_scratch());
  auto scales = reinterpret_cast<float *>(input + Rows);
  for (int rowID = waveID; rowID < Rows; rowID += 4) {
    auto source = reinterpret_cast<const uint4 *>(rows[rowID].b);
    uint4 packed = source[laneID];
    float values[8], peak = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      values[j] = __half2float(reinterpret_cast<const H *>(&packed)[j]);
      peak = fmaxf(peak, fabsf(values[j]));
    }
    float scale = maxval(peak) / 127.f, inv = scale ? 1.f / scale : 0.f;
    if (!laneID)
      scales[rowID] = scale;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      uint32_t word = 0;
#pragma unroll
      for (int k = 0; k < 4; k++)
        word |= uint32_t(quantized_byte(values[4 * j + k], inv)) << (8 * k);
      input[rowID][laneID * 2 + j] = word;
    }
  }
  __syncthreads();
  for (int panel = firstPanel + waveID; panel < D / columns; panel += (gridDim.x - 1) * 4) {
    int col = panel * columns + laneID % columns, part = laneID / columns;
    float sums[4][Rows];
#pragma unroll
    for (int g = 0; g < 4; g++) {
      int group = 4 * g + part;
      auto block = dense_bytes(weight) + (size_t(col / 64) * groups + group) * 1152;
      uint4 w = reinterpret_cast<const uint4 *>(block + 128)[col % 64];
      float scale = __half2float(reinterpret_cast<const H *>(block)[col % 64]);
      uint32_t codes[] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int t = 0; t < Rows; t++) {
        auto x = reinterpret_cast<const uint4 *>(&input[t][8 * group]);
        uint4 lo = x[0], hi = x[1];
        uint32_t act[] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        int dot = 0;
#pragma unroll
        for (int k = 0; k < 4; k++)
          dot = dot8nibbles(codes[k], act[2 * k], act[2 * k + 1], dot, k == 0);
        float v = fmaf(float(dot), scale, 0.f);
        v += __shfl_down(v, 32);
        v += __shfl_down(v, 16);
        sums[g][t] = v;
      }
    }
    // Preserve the dense_short reduction order and its final FP16 rounding.
    if (!part)
#pragma unroll
      for (int t = 0; t < Rows; t++)
        rows[t].so[col] = scaled_half((sums[0][t] + sums[1][t]) + (sums[2][t] + sums[3][t]), scales[t] / 16.f);
  }
}
__device__ void moe(const Layer &l, Run &run, int layer, uint32_t &e) {
  verifier_rows(run.count);
  Row *r = run.r;
  int n = run.count, *plan = run.selected;
  uint32_t *f = run.barrier;
  bool high = layer == 0 || layer == 6 || layer == 7 || layer == 22;
  bool sharedProduct = false;
  if (dense_w4(l.w[SG]))
    prepare_dense<D>(r, r->panelInput, n, f, e);
  if (n >= 256 && !dense_w4(l.w[SG])) {
    target_projection<D, 1>(l.w[SMIX], r, r->panelInput, &r->sharedGate, n);
    large_panel<0, 4, 4, 1, PanelUse::SharedRouter>(l.w[SG], r->panelInput, r->sg, D, 1280, n, r, &l);
  } else {
    target_projection<D, 256>(l.w[ROUTER], r, r->panelInput, r->route, n);
    target_projection<D, 1>(l.w[SMIX], r, r->panelInput, &r->sharedGate, n);
    sharedProduct = shared_verifier_product(l, r);
    if (!sharedProduct) {
      target_projection<D, 512>(l.w[SG], r, r->panelInput, r->sg, n);
      target_projection<D, 512>(l.w[SU], r, r->panelInput, r->su, n);
    }
  }
  if (!high && !dense_w4(l.w[SG])) {
    if (n <= 8)
      quantize_verifier_input(r, n);
    else
      for (int t = wave(); t < n; t += waves())
        quant(r[t].x, r[t].denseInput, &r[t].denseScale, D);
  }
  sync(f, e);
#if QWEN4_VERIFY_ROWS >= 2 && QWEN4_VERIFY_ROWS <= 6
  bool overlapShared = sharedProduct && !high && dense_w4(l.w[SD]) && gridDim.x > 1;
  if (overlapShared && blockIdx.x > 0)
    shared_down_waves<QWEN4_VERIFY_ROWS>(l.w[SD], r);
#else
  constexpr bool overlapShared = false;
#endif
  if (n <= 8) {
    if (blockIdx.x == 0) {
      for (int t = threadIdx.x / 64; t < n; t += 4)
        select_verifier_experts(r[t]);
      __syncthreads();
      if (n >= 4)
        group_verifier(r, n, plan);
    }
  } else
    for (int t = wave(); t < n; t += waves()) {
      Row &a = r[t];
      float z = 0, m = 0;
      float values[4];
      for (int j = 0; j < 4; j++)
        values[j] = a.route[lane() + 64 * j];
      for (int k = 0; k < 8; k++) {
        float top = -INFINITY;
        for (int j = 0; j < 4; j++)
          top = fmaxf(top, values[j]);
        top = maxval(top);
        int id = 256;
        for (int j = 0; j < 4; j++)
          if (values[j] == top)
            id = min(id, lane() + 64 * j);
        for (int s = 32; s; s /= 2)
          id = min(id, __shfl_down(id, s));
        id = __shfl(id, 0);
        if (lane() == id % 64)
          values[id / 64] = -INFINITY;
        if (k == 0)
          m = top;
        float v = expf(top - m);
        z += v;
        if (!lane()) {
          a.ids[k] = id;
          a.ew[k] = v;
        }
      }
      if (!lane()) {
        for (int j = 0; j < 8; j++)
          a.ew[j] = fp16(a.ew[j] / z);
        a.sharedGate = sig(a.sharedGate);
      }
    }
  auto sharedInput = reinterpret_cast<uint32_t *>(r->b);
  if (!sharedProduct)
    for (int i = tid(); i < n * 256; i += nt()) {
      int t = i / 256, k = (i % 256) * 2;
      Row &v = r[t];
      float x = fp16(silu(v.sg[k]) * v.su[k]), y = fp16(silu(v.sg[k + 1]) * v.su[k + 1]);
      row(sharedInput, t)[k / 2] = halfPair(x, y);
    }
  sync(f, e);
  if (run.routes)
    for (int i = tid(); i < n * 8; i += nt())
      run.routes[layer * n * 8 + i] = uint8_t(r[i / 8].ids[i % 8]);
  if (!dense_w4(l.w[SD]))
    target_projection<512, D>(l.w[SD], r, sharedInput, r->so, n);
  bool wide = n >= 192;
  // These prompts route only a few token/slot pairs to most experts.
  bool smallGroups = !high && n >= 32 && n < 512;
  if (n > 8) {
    if (n >= 2048)
      parallel_experts<64>(r, n, plan, f, e);
    else if (n >= 1024)
      parallel_experts<32>(r, n, plan, f, e);
    else if (n >= 512)
      parallel_experts<16>(r, n, plan, f, e);
    else if (smallGroups)
      group_experts<8>(r, n, plan);
    else if (wide)
      group_experts<16>(r, n, plan);
    else
      group_experts<4>(r, n, plan);
    sync(f, e);
  }
  if (run.ticks && !tid())
    run.ticks[440 + layer * 4] = __builtin_amdgcn_s_memrealtime();
  if (wide && high) {
    if (n >= 2048)
      wide_fp16<false, 64>(l.w[GATEUP], r, plan);
    else if (n >= 1024)
      wide_fp16<false, 32>(l.w[GATEUP], r, plan);
    else
      wide_fp16<false, 16>(l.w[GATEUP], r, plan);
  } else if (n >= 2048)
    wide_w4<false, 64, 128>(l.w[GATEUP], r, plan);
  else if (n >= 1024)
    wide_w4<false, 32>(l.w[GATEUP], r, plan);
  else if (smallGroups)
    wide_w4<false, 8, 128>(l.w[GATEUP], r, plan);
  else if (wide)
    wide_w4<false, 16>(l.w[GATEUP], r, plan);
  else if (!high && n <= 8)
    panel_projection<false, false, true>(l, r, n, plan);
  else if (!high)
    panel_projection<false>(l, r, n, plan);
  else if (n <= 8)
    panel_projection<false, true, true>(l, r, n, plan);
  else
    panel_projection<false, true>(l, r, n, plan);
  sync(f, e);
  if (run.ticks && !tid())
    run.ticks[440 + layer * 4 + 1] = __builtin_amdgcn_s_memrealtime();
  // The routed gate/up projection has consumed the original A8 input.
  // The shared down projection can now use the same storage.
#if QWEN4_VERIFY_ROWS == 2 || QWEN4_VERIFY_ROWS == 3
  // The routed product and the shared input occupy separate buffers. Publish
  // both at the barrier inside prepare_dense before either down projection.
  if (!high)
    quantize_expert_activation(r, n);
#endif
  if (!overlapShared && dense_w4(l.w[SD])) {
    prepare_dense<512>(r, sharedInput, n, f, e);
    target_projection<512, D>(l.w[SD], r, sharedInput, r->so, n);
  }
  if (!high) {
#if QWEN4_VERIFY_ROWS == 2 || QWEN4_VERIFY_ROWS == 3
    if (overlapShared || !dense_w4(l.w[SD]))
      sync(f, e);
#else
    if (n <= 8)
      quantize_expert_activation(r, n);
    else
      quantize_prompt_experts(r, n);
    sync(f, e);
#endif
  } else {
    for (int i = tid(); i < n * 8 * 512; i += nt()) {
      Row &a = r[i / (8 * 512)];
      int k = (i / 512) % 8, j = i % 512;
      a.mid[k * 512 + j] = fp16(silu(a.gu[k * 1024 + j]) * a.gu[k * 1024 + 512 + j]);
    }
    sync(f, e);
  }
  if (run.ticks && !tid())
    run.ticks[440 + layer * 4 + 2] = __builtin_amdgcn_s_memrealtime();
  if (wide && high) {
    pack_input(r->mid, reinterpret_cast<uint32_t *>(r->gu), 8 * 512, n, f, e);
    if (n >= 2048)
      wide_fp16<true, 64>(l.w[DOWN], r, plan);
    else if (n >= 1024)
      wide_fp16<true, 32>(l.w[DOWN], r, plan);
    else
      wide_fp16<true, 16>(l.w[DOWN], r, plan);
  } else if (n >= 2048)
    wide_w4<true, 64, 128>(l.w[DOWN], r, plan);
  else if (n >= 1024)
    wide_w4<true, 32>(l.w[DOWN], r, plan);
  else if (smallGroups)
    wide_w4<true, 8, 128>(l.w[DOWN], r, plan);
  else if (wide)
    wide_w4<true, 16>(l.w[DOWN], r, plan);
  else if (!high && n <= 8)
    panel_projection<true, false, true>(l, r, n, plan);
  else if (!high)
    panel_projection<true>(l, r, n, plan);
  else {
    pack_input(r->mid, reinterpret_cast<uint32_t *>(r->gu), 8 * 512, n, f, e);
    if (n <= 4)
      panel_projection<true, true, true>(l, r, n, plan);
    else
      panel_projection<true, true>(l, r, n, plan);
  }
  sync(f, e);
  for (int i = tid(); i < n * D; i += nt()) {
    Row &a = r[i / D];
    int j = i % D;
    float v = a.sharedGate * a.so[j];
    for (int k = 0; k < 8; k++)
      v = fmaf(a.ew[k], a.expert[k * D + j], v);
    a.result[j] = fp16(v);
  }
  sync(f, e);
}
// The FP16 GEMM consumes column-major [output, input] weights and one
// compact activation column per token. Both operands fit in the QSA score buffer.
__device__ __noinline__ void stage_gdn_projection(const Layer &layer, Run &run, const int *firstRowMap) {
  constexpr int qkv = 8192, outputs = qkv + 4096;
  auto tile = reinterpret_cast<H (*)[33]>(workgroup_scratch());
  auto weights = reinterpret_cast<H *>(run.scores);
  for (int job = blockIdx.x; job < (D / 32) * (outputs / 64); job += gridDim.x) {
    int k0 = job % (D / 32) * 32, c0 = job / (D / 32) * 64;
    const auto *panel = reinterpret_cast<const uint4 *>(layer.w[c0 < qkv ? GQKV : GZ]);
    int panelIndex = (c0 < qkv ? c0 : c0 - qkv) / 64;
    int channel = threadIdx.x % 64, group = threadIdx.x / 64;
    uint4 v = panel[((panelIndex * (D / 8) + k0 / 8) + group) * 64 + channel];
    auto values = reinterpret_cast<const H *>(&v);
#pragma unroll
    for (int j = 0; j < 8; j++)
      tile[channel][group * 8 + j] = values[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int pos = threadIdx.x + 256 * j;
      weights[(k0 + pos / 64) * outputs + c0 + pos % 64] = tile[pos % 64][pos / 64];
    }
    __syncthreads();
  }
  auto compact = reinterpret_cast<uint4 *>(weights + outputs * D);
  int count = firstRowMap ? firstRowMap[0] : run.count;
  for (int i = tid(); i < (D / 8) * count; i += nt()) {
    int t = i / (D / 8);
    compact[i] = reinterpret_cast<const uint4 *>(run.r[t].panelInput)[i % (D / 8)];
  }
  float *alpha = run.r->alpha, *beta = run.r->beta;
  if (firstRowMap) {
    for (int t = tid(); t < count; t += nt())
      *reinterpret_cast<float4 *>(run.r[t].idx) = *reinterpret_cast<const float4 *>(run.r[t].inject);
    alpha = run.r->idx + 4;
    beta = alpha + 32;
  }
  small_projection<D, 32>(layer.w[GA], run.r->panelInput, alpha, count);
  small_projection<D, 32>(layer.w[GB], run.r->panelInput, beta, count);
}

// One block gates and quantizes one row. Keep the FP16 values in registers
// until all four waves have contributed to the row scale.
__device__ __noinline__ void quantize_gdn_output(const Layer &layer, Run &run) {
  constexpr int perWave = 32 / NW;
  const int waveId = threadIdx.x / 64, laneId = lane(), k = laneId * 2;
  float2 norm = __half22float2(*reinterpret_cast<const __half2 *>(layer.w[GN] + k));
  for (int t = blockIdx.x; t < run.count; t += gridDim.x) {
    Row &row = run.r[t];
    uint32_t packed[perWave];
    float peak = 0;
#pragma unroll 2
    for (int group = 0; group < perWave; group++) {
      int head = group * NW + waveId;
      const auto &block = reinterpret_cast<const GDNBlock *>(run.scores)[(head / 2) * run.count + t];
      const float *values = block.v + (head % 2) * 128;
      float rms = fmaf(values[laneId], values[laneId], 0.f);
      rms = fmaf(values[laneId + 64], values[laneId + 64], rms);
      float inv = rsqrtf(sum(rms) / 128 + 1e-6f);
      float2 z = __half22float2(*reinterpret_cast<const __half2 *>(row.projectedGDN + 8192 + head * 128 + k));
      float2 v = *reinterpret_cast<const float2 *>(values + k);
      float a = fp16(v.x * inv * norm.x * sig(z.x)), b = fp16(v.y * inv * norm.y * sig(z.y));
      peak = fmaxf(peak, fmaxf(fabsf(a), fabsf(b)));
      packed[group] = halfPair(a, b);
    }
    float scale = block_maximum(peak) / 127.f, inv = scale ? 1.f / scale : 0.f;
    if (!threadIdx.x)
      row.denseScale = scale;
#pragma unroll
    for (int group = 0; group < perWave; group++) {
      int head = group * NW + waveId;
      float2 v = __half22float2(*reinterpret_cast<const __half2 *>(&packed[group]));
      reinterpret_cast<uint16_t *>(row.denseInput + head * 128)[laneId] =
          quantized_byte(v.x, inv) | (uint16_t(quantized_byte(v.y, inv)) << 8);
    }
    __syncthreads();
  }
}
template <bool Pause = false, bool Resume = false, bool ProjectionReady = false>
__device__ void gdn(const Layer &l, Run &run, int layer, uint32_t &e, bool convolved = false) {
  verifier_rows(run.count);
  Row *r = run.r;
  int n = run.count;
  auto f = run.barrier;
  int idx = layer - layer / 4;
  H *conv = run.cache->conv + idx * 3 * 8192;
  H *state = run.cache->gdn + size_t(idx) * 32 * 128 * 128;
  bool packed = packed_gdn_input(run);
  if constexpr (!Resume) {
    if constexpr (!ProjectionReady) {
      if (dense_w4(l.w[GQKV]))
        prepare_dense<D>(r, r->panelInput, n, f, e);
#if QWEN4_VERIFY_ROWS == 2
      if (dense_w4(l.w[GQKV])) {
        // QKV and Z each have 128 panels. Place their final eight panels on separate workgroups.
        dense_short<2, 64, false, DenseOutput::Projection, 8>(dense_bytes(l.w[GQKV]), r, r->a, D, 8192, n, 0);
        dense_short<2, 32, false, DenseOutput::Projection, 24, 2>(dense_bytes(l.w[GZ]), r, r->b, D, 4096, n, 0);
      } else
#elif QWEN4_VERIFY_ROWS >= 3
      if (dense_w4(l.w[GQKV]))
        gdn_verify_input<QWEN4_VERIFY_ROWS>(l, r);
      else
#endif
      {
        target_projection<D, 8192>(l.w[GQKV], r, r->panelInput, r->a, n);
        target_projection<D, 4096>(l.w[GZ], r, r->panelInput, r->b, n);
      }
      if (dense_w4(l.w[GQKV]))
        gdn_gates<1>(l, r, n);
      else {
        small_projection<D, 32>(l.w[GA], r->panelInput, r->alpha, n);
        small_projection<D, 32>(l.w[GB], r->panelInput, r->beta, n);
      }
      sync(f, e);
    }
    mark_stage(run, layer, 0);
    // All original QKV rows remain available until the tile finishes. Process
    // time and channels together. Save the most recent three inputs afterwards.
    if (n <= 8)
      short_gdn_convolution(l, run, conv, idx);
    else if (packed) {
      if (ProjectionReady && convolved) {
        for (int job = wave(); job < (n / 64) * 64; job += waves())
          pack_gdn_head<true>(l, run, conv, (job / 64) * 64, job % 64);
      } else {
        pack_gdn_convolution<ProjectionReady, Pause>(l, run, conv);
      }
    }
    else
      for (int i = tid(); i < n * 8192; i += nt()) {
        int t = i / 8192, ch = i % 8192;
        float in = gdn_input<ProjectionReady>(r[t], ch);
        const H *w = l.w[GCONV] + ch * 4;
        float v = in * __half2float(w[3]);
#pragma unroll
        for (int k = 0; k < 3; k++) {
          int prior = t - 3 + k, pos = run.start + prior;
          if (pos >= 0) {
            float x = prior >= 0 ? gdn_input<ProjectionReady>(r[prior], ch) : __half2float(conv[(pos % 3) * 8192 + ch]);
            v += x * __half2float(w[k]);
          }
        }
        r[t].gu[ch] = fp16(silu(v));
        if (run.verify)
          run.verify[t].conv[idx][ch] = H(in);
      }
    for (int i = tid(); i < n * 32; i += nt()) {
      Row &a = r[i / 32];
      int h = i % 32;
      a.alpha[h] = gdn_decay(l, a.alpha[h], h);
      a.beta[h] = sig(a.beta[h]);
      if (packed) {
        auto &block = reinterpret_cast<GDNBlock *>(run.scores)[(h / 2) * n + i / 32];
        block.alpha[h % 2] = a.alpha[h];
        block.beta[h % 2] = a.beta[h];
      }
      if (run.verify)
        run.verify[i / 32].alpha[idx][h] = a.alpha[h];
    }
    sync(f, e);
    for (int i = tid(); i < min(n, 3) * 8192; i += nt()) {
      int t = n - min(n, 3) + i / 8192, ch = i % 8192;
      conv[((run.start + t) % 3) * 8192 + ch] = H(gdn_input<ProjectionReady>(r[t], ch));
    }
    if (!packed && n > 8)
      for (int i = wave(); i < n * 32; i += waves()) {
        int t = i / 32, stream = i % 32;
        float *p = r[t].gu + stream * 128;
        float v = 0;
        for (int j = lane(); j < 128; j += 64)
          v = fmaf(p[j], p[j], v);
        float scale = rsqrtf(sum(v) + 1e-6f);
        for (int j = lane(); j < 128; j += 64) {
          p[j] *= scale;
          if (run.verify && stream >= 16)
            run.verify[t].key[idx][(stream - 16) * 128 + j] = p[j];
        }
      }
    if (n > 8)
      sync(f, e);
    mark_stage(run, layer, 1);
    if constexpr (Pause)
      return;
    gdn_recurrent(run, state, idx);
    sync(f, e);
  }
  mark_stage(run, layer, 2);
  if (ProjectionReady && packed && n >= 512 && dense_w4(l.w[GOUT])) {
    quantize_gdn_output(l, run);
    sync(f, e);
    mark_stage(run, layer, 3);
  } else {
    for (int i = wave(); i < n * 32; i += waves()) {
      Row &a = r[i / 32];
      int head = (i % 32) * 128;
      const float *values = a.c + head;
      if (packed)
        values = reinterpret_cast<const GDNBlock *>(run.scores)[(i % 32 / 2) * n + i / 32].v + (i % 2) * 128;
      float v = 0;
      for (int k = lane(); k < 128; k += 64)
        v = fmaf(values[k], values[k], v);
      float inv = rsqrtf(sum(v) / 128 + 1e-6f);
      int k = lane() * 2;
      float z0 = ProjectionReady ? __half2float(a.projectedGDN[8192 + head + k]) : a.b[head + k];
      float z1 = ProjectionReady ? __half2float(a.projectedGDN[8192 + head + k + 1]) : a.b[head + k + 1];
      float x = fp16(values[k] * inv * __half2float(l.w[GN][k]) * sig(z0));
      float y = fp16(values[k + 1] * inv * __half2float(l.w[GN][k + 1]) * sig(z1));
      a.panelInput[(head + k) / 2] = halfPair(x, y);
    }
    sync(f, e);
    mark_stage(run, layer, 3);
    if (dense_w4(l.w[GOUT]))
      prepare_dense<4096>(r, r->panelInput, n, f, e);
  }
#if QWEN4_VERIFY_ROWS >= 2
  if (dense_w4(l.w[GOUT]))
    verifier_output_projection<QWEN4_VERIFY_ROWS>(l.w[GOUT], r);
  else
#endif
    target_projection<4096, D>(l.w[GOUT], r, r->panelInput, r->result, n);
  sync(f, e);
}
} // namespace q4
