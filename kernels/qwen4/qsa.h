#pragma once
#include "common.h"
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
  __shared__ int histogram[256], equalPrefix[256], rank;
  __shared__ unsigned prefix;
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
// Tile queries and compressed keys together. Four dot products share one key
// load. Causal visibility is checked before the corresponding score is stored.
__device__ void tiled_index_scores(Run &run, const H *keys, int groups) {
  __shared__ uint32_t keyTile[16][65], queryTile[16][4][65];
  int lid = threadIdx.x, q = lid / 16, g = lid % 16, blocks = (groups + 15) / 16;
  for (int tile = blockIdx.x; tile < blocks * ((run.count + 15) / 16); tile += gridDim.x) {
    int t0 = tile / blocks * 16, g0 = tile % blocks * 16;
    if (g0 >= (run.start + min(t0 + 16, run.count)) / 4)
      continue;
    for (int j = lid; j < 16 * 64; j += 256) {
      int b = j / 64, k = j % 64;
      keyTile[b][k] =
          g0 + b < groups ? reinterpret_cast<const uint32_t *>(keys + size_t(g0 + b) * 128)[k] : 0;
    }
    for (int j = lid; j < 16 * 4 * 64; j += 256) {
      int t = j / 256, h = (j / 64) % 4, k = j % 64;
      if (t0 + t < run.count) {
        float *p = run.r[t0 + t].idx + h * 128 + 2 * k;
        queryTile[t][h][k] = halfPair(p[0], p[1]);
      } else
        queryTile[t][h][k] = 0;
    }
    __syncthreads();
    if (t0 + q < run.count && g0 + g < (run.start + t0 + q + 1) / 4) {
      float acc[4] = {};
#pragma unroll 8
      for (int k = 0; k < 64; k++) {
        uint32_t b = keyTile[g][k];
#pragma unroll
        for (int h = 0; h < 4; h++)
          acc[h] = dot2(b, queryTile[q][h][k], acc[h]);
      }
      float v = 0;
      for (int h = 0; h < 4; h++)
        v += fmaxf(0, acc[h]);
      run.scores[size_t(t0 + q) * run.scoreStride + g0 + g] = v;
    }
    __syncthreads();
  }
}
__device__ void qsa(const Layer &l, Run &run, int layer, uint32_t &epoch) {
  int n = run.count;
  Row *r = run.r;
  auto f = run.barrier;
  QCache cache = run.cache->q[layer / 4];
  linear(l.w[AQ], r->x, r->a, D, 8192, n);
  linear(l.w[AK], r->x, r->b, D, 512, n);
  linear(l.w[AV], r->x, r->c, D, 512, n);
  linear(l.w[IDX], r->x, r->idx, D, 640, n);
  sync(f, epoch);
  for (int i = wave(); i < n * 16; i += waves()) {
    int t = i / 16;
    float *q = r[t].a + (i % 16) * 512;
    norm_head(q, l.w[AQN], 256);
    rope(q, 64, run.start + t);
  }
  for (int i = wave(); i < n * 2; i += waves()) {
    int t = i / 2;
    float *k = r[t].b + (i % 2) * 256;
    norm_head(k, l.w[AKN], 256);
    rope(k, 64, run.start + t);
  }
  for (int i = wave(); i < n * 4; i += waves()) {
    float *q = r[i / 4].idx + (i % 4) * 128;
    norm_head(q, l.w[IQN], 128);
    rope(q, 64, run.start + i / 4);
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
    cache.kv[tile * 64 + j] = s ? int8_t(rintf(fminf(127.f, fmaxf(-127.f, v[j] / s)))) : 0;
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
  if (endGroup > 512) {
    if (n >= 16)
      tiled_index_scores(run, cache.index, endGroup);
    else
      for (int64_t i = wave(); i < int64_t(n) * endGroup; i += waves()) {
        int t = i / endGroup, g = i % endGroup;
        if (g >= (run.start + t + 1) / 4)
          continue;
        const H *k = cache.index + size_t(g) * 128;
        float v = 0;
        for (int h = 0; h < 4; h++)
          v += fmaxf(0, dot(k, r[t].idx + h * 128, 128));
        if (!lane())
          run.scores[size_t(t) * run.scoreStride + g] = v;
      }
    sync(f, epoch);
    select_blocks(run);
    sync(f, epoch);
  }
  int shards = n < 16 && run.start + n > 32 ? 6 : 1;
  for (int i = wave(); i < n * 16 * shards; i += waves()) {
    int t = i / (16 * shards), h = (i / shards) % 16, part = i % shards, pos = run.start + t,
        groups = (pos + 1) / 4;
    int full = min(groups, 512) * 4, len = full + (pos + 1) % 4, off = (h / 8) * 256 + lane();
    float acc[4] = {}, q[4];
    float best = -INFINITY, total = 0;
    for (int j = 0; j < 4; j++)
      q[j] = r[t].a[h * 512 + lane() + 64 * j];
    for (int j = len * part / shards; j < len * (part + 1) / shards; j++) {
      int k =
          j >= full ? groups * 4 + j - full : (groups <= 512 ? j : 4 * run.selected[t * 512 + j / 4] + j % 4);
      size_t base = size_t(k) * 1024 + off;
      float d = 0;
      for (int c = 0; c < 4; c++)
        d += q[c] * float(cache.kv[base + c * 64]) * __half2float(cache.scales[(base + c * 64) / 64]);
      d = sum(d) / 16;
      float m = fmaxf(best, d), old = expf(best - m), add = expf(d - m);
      total = total * old + add;
      best = m;
      for (int c = 0; c < 4; c++)
        acc[c] = acc[c] * old + add * float(cache.kv[base + 512 + c * 64]) *
                                    __half2float(cache.scales[(base + 512 + c * 64) / 64]);
    }
    if (shards == 1) {
      for (int j = 0; j < 4; j++) {
        int c = lane() + 64 * j;
        r[t].y[h * 256 + c] = fp16(acc[j] / total * sig(r[t].a[h * 512 + 256 + c]));
      }
    } else {
      float *p = r[t].partial + (h * 6 + part) * 258;
      for (int j = 0; j < 4; j++)
        p[lane() + 64 * j] = acc[j];
      if (!lane()) {
        p[256] = best;
        p[257] = total;
      }
    }
  }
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
  linear(l.w[AO], r->y, r->result, 4096, D, n);
  sync(f, epoch);
}
} // namespace q4
