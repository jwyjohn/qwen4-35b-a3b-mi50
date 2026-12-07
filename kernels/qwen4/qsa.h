#pragma once
#include "dense.h"
#include "index_scores.h"
#include "sparse_attention.h"
#include "verify_select.h"
namespace q4 {
__device__ void rope(float *p, int dim, int pos) {
  for (int i = lane(); i < dim / 2; i += 64) {
    float s, c;
    sincosf(float(pos) * powf(10000000.f, -2.f * i / dim), &s, &c);
    float a = p[i], b = p[i + dim / 2];
    p[i] = fp16(a * c - b * s);
    p[i + dim / 2] = fp16(a * s + b * c);
  }
}
__device__ void norm_head(float *p, const H *w, int d) {
  float a = 0;
  for (int j = lane(); j < d; j += 64)
    a = fmaf(p[j], p[j], a);
  float inv = rsqrtf(sum(a) / d + 1e-6f);
  for (int j = lane(); j < d; j += 64)
    p[j] = fp16(p[j] * inv * (1.f + __half2float(w[j])));
}
__device__ void select_blocks(Run &run) {
  verifier_rows(run.count);
  int *histogram = reinterpret_cast<int *>(workgroup_scratch()), *equalPrefix = histogram + 256;
  int &rank = equalPrefix[256];
  unsigned &prefix = workgroup_scratch()[513];
  for (int t = blockIdx.x; t < run.count; t += gridDim.x) {
    int groups = (run.start + t + 1) / 4;
    if (groups <= 512)
      continue;
    float *scores = run.scores + size_t(t) * run.scoreStride;
    int *selected = run.selected + t * 512;
    if (threadIdx.x == 0) {
      rank = 512;
      prefix = 0;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
      histogram[threadIdx.x] = 0;
      __syncthreads();
      unsigned mask = shift == 24 ? 0u : ~0u << (shift + 8);
      for (int b = threadIdx.x; b < groups; b += blockDim.x) {
        unsigned bits = __float_as_uint(scores[b]);
        if ((bits & mask) == prefix)
          atomicAdd(histogram + ((bits >> shift) & 255), 1);
      }
      __syncthreads();
      if (!threadIdx.x) {
        int bucket = 255;
        while (bucket > 0 && rank > histogram[bucket])
          rank -= histogram[bucket--];
        prefix |= unsigned(bucket) << shift;
      }
      __syncthreads();
    }
    int lid = threadIdx.x;
    int begin = groups * lid / 256, end = groups * (lid + 1) / 256, larger = 0, equal = 0;
    for (int b = begin; b < end; b++) {
      unsigned score = __float_as_uint(scores[b]);
      larger += score > prefix;
      equal += score == prefix;
    }
    histogram[lid] = larger;
    equalPrefix[lid] = equal;
    __syncthreads();
    if (!lid) {
      int g = 0, h = 0;
      for (int j = 0; j < 256; j++) {
        int a = histogram[j], b = equalPrefix[j];
        histogram[j] = g;
        equalPrefix[j] = h;
        g += a;
        h += b;
      }
    }
    __syncthreads();
    larger = histogram[lid];
    equal = equalPrefix[lid];
    for (int b = begin; b < end; b++) {
      unsigned score = __float_as_uint(scores[b]);
      if (score > prefix)
        selected[larger++] = b;
      else if (score == prefix && equal < rank)
        selected[512 - rank + equal++] = b;
    }
    __syncthreads();
  }
}
// One wave owns eight query channels or one channel of a narrow matrix.
// Each case preserves the existing projection's G32 reduction order.
template <int Width>
__device__ __noinline__ void qsa_verifier_input(const Layer &layer, Row *rows, bool select, bool cacheOnly) {
  auto groups = reinterpret_cast<uint4 *>(workgroup_scratch());
  stage_dense_rows<Width, D>(groups, rows, Width);
  int queries = cacheOnly ? 0 : 8192 / 8;
  int indexStart = select ? 0 : 512;
  for (int job = wave(); job < queries + 1024 + 640 - indexStart; job += waves()) {
    int channel = job - queries;
    if (channel < 0)
      dense_wave_columns<Width, 8>(layer.w[AQ], groups, rows, rows->a, job);
    else if (channel < 512)
      dense_wave_columns<Width, 1>(layer.w[AK], groups, rows, rows->b, channel);
    else if (channel < 1024)
      dense_wave_columns<Width, 1>(layer.w[AV], groups, rows, rows->c, channel - 512);
    else
      dense_wave_columns<Width, 1>(layer.w[IDX], groups, rows, rows->idx, channel - 1024 + indexStart);
  }
}
__device__ void qsa_prepare(const Layer &l, Run &run, int layer, uint32_t &epoch, bool cacheOnly) {
  verifier_rows(run.count);
  int n = run.count;
  Row *r = run.r;
  auto f = run.barrier;
  QCache cache = run.cache->q[layer / 4];
  const bool select = !cacheOnly && (run.start + n) / 4 > 512;
  if (dense_w4(l.w[AQ]))
    prepare_dense<D>(r, r->panelInput, n, f, epoch);
#if QWEN4_VERIFY_ROWS >= 3
  if (dense_w4(l.w[AQ]))
    qsa_verifier_input<QWEN4_VERIFY_ROWS>(l, r, select, cacheOnly);
  else
#endif
  {
    if (!cacheOnly)
      target_projection<D, 8192>(l.w[AQ], r, r->panelInput, r->a, n);
    if (n >= 256 && !dense_w4(l.w[AK])) {
      large_panel<0, 4, 4, 1, PanelUse::QsaKVIndex>(l.w[AK], r->panelInput, r->b, D, 1664, n, r, &l);
    } else {
      target_projection<D, 512>(l.w[AK], r, r->panelInput, r->b, n);
      target_projection<D, 512>(l.w[AV], r, r->panelInput, r->c, n);
      if (!select && dense_w4(l.w[IDX])) {
        // The last 128 channels form the compressed key for future queries.
        dense_project(l.w[IDX], r, r->idx + 512, D, 128, n, 0, 512 / 64);
      } else {
        target_projection<D, 640>(l.w[IDX], r, r->panelInput, r->idx, n);
      }
    }
  }
  sync(f, epoch);
  mark_stage(run, layer, 0);
  if (!cacheOnly) {
    for (int i = wave(); i < n * 16; i += waves()) {
      int t = i / 16;
      float *q = r[t].a + (i % 16) * 512;
      norm_head(q, l.w[AQN], 256);
      rope(q, 64, run.start + t);
    }
  }
  for (int i = wave(); i < n * 2; i += waves()) {
    int t = i / 2;
    float *k = r[t].b + (i % 2) * 256;
    norm_head(k, l.w[AKN], 256);
    rope(k, 64, run.start + t);
  }
  if (select) {
    for (int i = wave(); i < n * 4; i += waves()) {
      float *q = r[i / 4].idx + (i % 4) * 128;
      norm_head(q, l.w[IQN], 128);
      rope(q, 64, run.start + i / 4);
    }
  }
  sync(f, epoch);
  for (int i = wave(); i < n * 16; i += waves()) {
    int t = i / 16, chunk = i % 16, k = chunk % 8;
    float *v = (chunk < 8 ? r[t].b : r[t].c) + 64 * k;
    size_t tile = size_t(run.start + t) * 16 + chunk;
    int j = lane();
    float s = fp16(maxval(fabsf(v[j])) / 127.f);
    if (!j)
      cache.scales[tile] = H(s);
    size_t offset = qsa_kv_group(run.start + t, k / 4, chunk / 8, k % 4);
    cache.kv[offset + j] = s ? int8_t(rintf(fminf(127.f, fmaxf(-127.f, v[j] / s)))) : 0;
  }
  int firstGroup = run.start / 4, endGroup = (run.start + n) / 4;
  for (int g = firstGroup + wave(); g < endGroup; g += waves()) {
    float vals[2];
    for (int k = 0; k < 2; k++) {
      int j = lane() + 64 * k;
      float v = 0;
      for (int u = 0; u < 4; u++) {
        int p = g * 4 + u;
        v += p < run.start ? cache.tail[(p % 4) * 128 + j] : r[p - run.start].idx[512 + j];
      }
      vals[k] = fp16(v * .25f);
    }
    float inv = rsqrtf(sum(vals[0] * vals[0] + vals[1] * vals[1]) / 128 + 1e-6f);
    for (int k = 0; k < 2; k++) {
      int j = lane() + 64 * k;
      float v = fp16(vals[k] * inv * (1 + __half2float(l.w[IKN][j])));
      if (k == 0) {
        int partner = (j + 32) % 64;
        float other = __shfl(v, partner);
        float s, c;
        sincosf(float(4 * g) * powf(10000000.f, -float(j % 32) / 32), &s, &c);
        v = v * c + (j < 32 ? -other : other) * s;
      }
      cache.index[size_t(g) * 128 + j] = H(v);
    }
  }
  sync(f, epoch);
  for (int i = tid(); i < min(n, 4) * 128; i += nt()) {
    int t = n - min(n, 4) + i / 128, j = i % 128;
    cache.tail[((run.start + t) % 4) * 128 + j] = r[t].idx[512 + j];
  }
  if (run.verify) {
    for (int i = tid(); i < n * 128; i += nt())
      run.verify[i / 128].tail[layer / 4][i % 128] = r[i / 128].idx[512 + i % 128];
  }
  mark_stage(run, layer, 1);
  if (cacheOnly)
    return;
  // Reuse the score buffer across windows. Each row keeps its selected keys.
#ifdef QWEN4_VERIFY_ROWS
  constexpr int slots = 256;
#else
  int slots = 256, stride = run.scoreStride;
  if (n >= 1024 && n % 256 == 0 && run.start >= 32768) {
    // A long GDN tile has room for more index queries. Keep each score row
    // aligned and fill complete waves of 120 selection workgroups.
    int columns = ((run.start + n) / 4 + 127) / 128 * 128;
    int capacity = 256 * run.scoreStride / columns;
    if (capacity >= 960) {
      int width = min(1920, capacity / 960 * 960), tail = n % width;
      if (n <= width || tail == 0 || tail >= 256) {
        slots = width;
        stride = columns;
      }
    }
  }
#endif
#ifdef QWEN4_VERIFY_ROWS
  constexpr bool packedIndex = false;
#else
  int lastGroups = (run.start + n) / 4;
  bool packedIndex = run.start >= 131072 && n >= 1024 && (lastGroups + 127) / 128 <= n * 2;
  if (packedIndex) {
    pack_index_keys(r, cache.index, lastGroups);
    pack_index_queries(r, n);
    sync(f, epoch);
  }
#endif
  for (int offset = 0; offset < n; offset += slots) {
    Run window = run;
    window.r += offset;
    window.start += offset;
    window.count = min(slots, n - offset);
#ifndef QWEN4_VERIFY_ROWS
    window.scoreStride = stride;
#endif
    window.selected += offset * 512;
    int groups = (window.start + window.count) / 4;
    if (groups <= 512)
      continue;
    if (packedIndex && window.count >= 128)
      tiled_index_scores<32, 128, 64, true>(window, cache.index, groups, r);
    else if (window.count >= 128 && groups >= 8192)
      tiled_index_scores<32, 128, 64>(window, cache.index, groups);
    else if (window.count >= 16)
      tiled_index_scores<16, 64, 32>(window, cache.index, groups);
    else if (window.count >= 4 && groups >= nt() / 2)
      short_index_scores<2>(window, cache.index, groups);
    else
      short_index_scores<1>(window, cache.index, groups);
    sync(f, epoch);
    if (run.ticks && !tid())
      run.ticks[400 + layer] = __builtin_amdgcn_s_memrealtime();
    if (window.count >= 128 && groups >= 4096)
      prefill_topk(window);
    else if (window.count <= 4 && groups >= 16384)
      verify_topk(window, epoch);
    else if (groups >= 4096)
      distributed_topk(window, epoch);
    else
      select_blocks(window);
    sync(f, epoch);
  }
  mark_stage(run, layer, 2);
}
__device__ void qsa_attention(Run &run, int layer, uint32_t &epoch) {
  verifier_rows(run.count);
  int n = run.count;
  Row *r = run.r;
  auto f = run.barrier;
  QCache cache = run.cache->q[layer / 4];
  // Keep the same six partials for the serial target and for every verifier width.
  int shards = n < 16 ? 6 : 1;
  if (shards == 6) {
#if QWEN4_VERIFY_ROWS >= 1 && QWEN4_VERIFY_ROWS <= 5
    // At long context, spread a narrow verifier across more CUs. Each head
    // still reduces the same six key shards in the same order.
    constexpr int heads = QWEN4_VERIFY_ROWS <= 2 ? QWEN4_VERIFY_ROWS : 4;
    if (run.start >= 2048)
      grouped_attention<6, heads>(run, cache);
    else
#endif
      grouped_attention<6>(run, cache);
  } else if (n >= 128)
    prefill_attention(run, cache);
  else
    grouped_attention<1>(run, cache);
  if (shards != 1) {
    sync(f, epoch);
    for (int i = wave(); i < n * 16; i += waves()) {
      Row &v = r[i / 16];
      int h = i % 16;
      float *p = v.partial + h * 6 * 258;
      float best = -INFINITY, den = 0, acc[4] = {};
      for (int j = 0; j < 6; j++)
        best = fmaxf(best, p[j * 258 + 256]);
      for (int j = 0; j < 6; j++) {
        float f = expf(p[j * 258 + 256] - best);
        den += f * p[j * 258 + 257];
        for (int c = 0; c < 4; c++)
          acc[c] += f * p[j * 258 + lane() + 64 * c];
      }
      for (int j = 0; j < 4; j++) {
        int c = lane() + 64 * j;
        v.y[h * 256 + c] = fp16(acc[j] / den * sig(v.a[h * 512 + 256 + c]));
      }
    }
  }

  sync(f, epoch);
}
__device__ void qsa_output(const Layer &l, Run &run, int layer, uint32_t &epoch) {
  verifier_rows(run.count);
  Row *r = run.r;
  int n = run.count;
  auto f = run.barrier;
  mark_stage(run, layer, 3);
  pack_input(r->y, r->panelInput, 4096, n, f, epoch);
  if (dense_w4(l.w[AO]))
    prepare_dense<4096>(r, r->panelInput, n, f, epoch);
#if QWEN4_VERIFY_ROWS >= 3
  if (dense_w4(l.w[AO]))
    verifier_output_projection<QWEN4_VERIFY_ROWS>(l.w[AO], r);
  else
#endif
    target_projection<4096, D>(l.w[AO], r, r->panelInput, r->result, n);
  sync(f, epoch);
}
} // namespace q4
