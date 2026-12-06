#pragma once
#include "experts.h"
namespace q4 {
__device__ void hc(const Layer &l, Row *r, int n, int base, bool inject, uint32_t *f, uint32_t &e) {
  norm(r->res, r->norm, l.w[base], D, 4, n);
  sync(f, e);
  linear(l.w[base + 1], r->norm, r->lo, 4 * D, 256, n);
  if (inject)
    linear(l.w[base + 3], r->norm, r->inject, 4 * D, 4, n);
  sync(f, e);
  for (int i = tid(); i < n * 256; i += nt())
    r[i / 256].lo[i % 256] = fp16(silu(.25f * r[i / 256].lo[i % 256]));
  if (inject)
    for (int i = tid(); i < n * 4; i += nt())
      r[i / 4].inject[i % 4] = fp16(2 * sig(.25f * r[i / 4].inject[i % 4]));
  sync(f, e);
  linear(l.w[base + 2], r->lo, r->mix, 256, 4 * D, n);
  sync(f, e);
  for (int i = tid(); i < n * D; i += nt()) {
    Row &a = r[i / D];
    int k = i % D;
    float v = 0;
    for (int s = 0; s < 4; s++)
      v += a.norm[s * D + k] * sig(a.mix[s * D + k]);
    a.x[k] = fp16(v * .25f);
  }
  sync(f, e);
}
__device__ void inject(Row *r, int n, uint32_t *f, uint32_t &e) {
  for (int i = tid(); i < n * 4 * D; i += nt()) {
    Row &a = r[i / (4 * D)];
    int j = i % (4 * D);
    a.res[j] = fp16(a.res[j] + a.inject[j / D] * a.result[j % D]);
  }
  sync(f, e);
}
__device__ void engram(const Layer &l, Run &run, uint32_t &e) {
  Row *r = run.r;
  int n = run.count;
  auto f = run.barrier;
  for (int i = tid(); i < n * D; i += nt())
    r[i / D].x[i % D] = __uint_as_float(uint32_t(run.pleRows[i]) << 16);
  sync(f, e);
  linear(l.w[PK], r->x, r->a, D, 4 * D, n);
  linear(l.w[PV], r->x, r->result, D, D, n);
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
      r[t].res[j] = fp16(r[t].res[j] + r[t].a[j] + silu(v));
    }
  }
  sync(f, e);
}
__device__ void moe(const Layer &l, Row *r, int n, bool high, int *plan, uint32_t *f, uint32_t &e) {
  linear(l.w[ROUTER], r->x, r->route, D, 256, n);
  linear(l.w[SMIX], r->x, &r->sharedGate, D, 1, n);
  linear(l.w[SG], r->x, r->sg, D, 512, n);
  linear(l.w[SU], r->x, r->su, D, 512, n);
  if (!high)
    for (int t = wave(); t < n; t += waves())
      quant(r[t].x, r[t].qx, &r[t].xScale, D);
  sync(f, e);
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
  for (int i = tid(); i < n * 512; i += nt())
    r[i / 512].sg[i % 512] = fp16(silu(r[i / 512].sg[i % 512]) * r[i / 512].su[i % 512]);
  sync(f, e);
  linear(l.w[SD], r->sg, r->so, 512, D, n);
  if (n >= 32) {
    group_experts(r, n, plan);
    sync(f, e);
    if (high)
      grouped_projection<false, true>(l, r, plan);
    else
      grouped_projection<false, false>(l, r, plan);
  } else
    for (int i = wave(); i < n * 8 * 1024; i += waves()) {
      Row &a = r[i / (8 * 1024)];
      int k = (i / 1024) % 8, j = i % 1024, id = a.ids[k];
      size_t index = (size_t(id) * 1024 + j) * D;
      float v = high ? dot(l.w[GATEUP] + index, a.x, D)
                     : w4dot((const uint8_t *)l.w[GATEUP] + index / 32 * 18, a.qx, a.xScale, D);
      if (!lane())
        a.gu[k * 1024 + j] = fp16(v);
    }
  sync(f, e);
  for (int i = tid(); i < n * 8 * 512; i += nt()) {
    Row &a = r[i / (8 * 512)];
    int k = (i / 512) % 8, j = i % 512;
    a.mid[k * 512 + j] = fp16(silu(a.gu[k * 1024 + j]) * a.gu[k * 1024 + 512 + j]);
  }
  sync(f, e);
  if (!high) {
    for (int i = wave(); i < n * 8; i += waves()) {
      Row &a = r[i / 8];
      int k = i % 8;
      quant(a.mid + k * 512, a.qm + k * 512, &a.midScale[k], 512);
    }
    sync(f, e);
  }
  if (n >= 32) {
    if (high)
      grouped_projection<true, true>(l, r, plan);
    else
      grouped_projection<true, false>(l, r, plan);
  } else
    for (int i = wave(); i < n * 8 * D; i += waves()) {
      Row &a = r[i / (8 * D)];
      int k = (i / D) % 8, j = i % D, id = a.ids[k];
      size_t index = (size_t(id) * D + j) * 512;
      float v = high
                    ? dot(l.w[DOWN] + index, a.mid + k * 512, 512)
                    : w4dot((const uint8_t *)l.w[DOWN] + index / 32 * 18, a.qm + k * 512, a.midScale[k], 512);
      if (!lane())
        a.expert[k * D + j] = fp16(v);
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
__device__ void gdn(const Layer &l, Run &run, int layer, uint32_t &e) {
  Row *r = run.r;
  int n = run.count;
  auto f = run.barrier;
  int idx = layer - layer / 4;
  H *conv = run.cache->conv + idx * 3 * 8192;
  H *state = run.cache->gdn + size_t(idx) * 32 * 128 * 128;
  linear(l.w[GQKV], r->x, r->a, D, 8192, n);
  linear(l.w[GZ], r->x, r->b, D, 4096, n);
  linear(l.w[GA], r->x, r->alpha, D, 32, n);
  linear(l.w[GB], r->x, r->beta, D, 32, n);
  sync(f, e);
  for (int ch = tid(); ch < 8192; ch += nt()) {
    for (int t = 0; t < n; t++) {
      int pos = run.start + t;
      float in = r[t].a[ch], v = in * __half2float(l.w[GCONV][ch * 4 + 3]);
      for (int k = 0; k < 3; k++) {
        int p = pos - 3 + k;
        if (p >= 0)
          v += __half2float(conv[(p % 3) * 8192 + ch]) * __half2float(l.w[GCONV][ch * 4 + k]);
      }
      if (run.verify)
        run.verify[t].conv[idx][ch] = H(in);
      conv[(pos % 3) * 8192 + ch] = H(in);
      r[t].a[ch] = fp16(silu(v));
    }
  }
  for (int i = tid(); i < n * 32; i += nt()) {
    Row &a = r[i / 32];
    int h = i % 32;
    float x = a.alpha[h] + __half2float(l.w[GDT][h]);
    a.alpha[h] = expf(-expf(__half2float(l.w[GALOG][h])) * (fmaxf(x, 0.f) + log1pf(expf(-fabsf(x)))));
    a.beta[h] = sig(a.beta[h]);
    if (run.verify)
      run.verify[i / 32].alpha[idx][h] = a.alpha[h];
  }
  sync(f, e);
  for (int i = wave(); i < n * 32; i += waves()) {
    float *p = r[i / 32].a + (i % 32) * 128;
    float v = 0;
    for (int j = lane(); j < 128; j += 64)
      v = fmaf(p[j], p[j], v);
    float s = rsqrtf(sum(v) + 1e-6f);
    for (int j = lane(); j < 128; j += 64) {
      p[j] *= s;
      if (run.verify && i % 32 >= 16)
        run.verify[i / 32].key[idx][(i % 32 - 16) * 128 + j] = p[j];
    }
  }
  sync(f, e);
  // One wave owns one column of the recurrent matrix. All tokens reuse that state.
  for (int col = wave(); col < 32 * 128; col += waves()) {
    int h = col / 128, c = col % 128, j = lane();
    H *s = state + size_t(h * 128 + c) * 128;
    float x = run.start ? __half2float(s[j]) : 0, y = run.start ? __half2float(s[j + 64]) : 0;
    for (int t = 0; t < n; t++) {
      Row &a = r[t];
      float *k = a.a + 2048 + (h / 2) * 128, *q = a.a + (h / 2) * 128;
      x *= a.alpha[h];
      y *= a.alpha[h];
      float pred = sum(x * k[j] + y * k[j + 64]);
      float d = (a.a[4096 + col] - pred) * a.beta[h];
      if (run.verify && !j)
        run.verify[t].delta[idx][col] = d;
      x = fp16(fmaf(d, k[j], x));
      y = fp16(fmaf(d, k[j + 64], y));
      float out = sum(x * q[j] + y * q[j + 64]) * rsqrtf(128.f);
      if (!j)
        a.c[col] = fp16(out);
    }
    s[j] = H(x);
    s[j + 64] = H(y);
  }
  sync(f, e);
  for (int i = wave(); i < n * 32; i += waves()) {
    Row &a = r[i / 32];
    int head = (i % 32) * 128;
    float v = 0;
    for (int k = lane(); k < 128; k += 64)
      v = fmaf(a.c[head + k], a.c[head + k], v);
    float inv = rsqrtf(sum(v) / 128 + 1e-6f);
    for (int k = lane(); k < 128; k += 64)
      a.y[head + k] = fp16(a.c[head + k] * inv * __half2float(l.w[GN][k]) * sig(a.b[head + k]));
  }
  sync(f, e);
  linear(l.w[GOUT], r->y, r->result, 4096, D, n);
  sync(f, e);
}
} // namespace q4
