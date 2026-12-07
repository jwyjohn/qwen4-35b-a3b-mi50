#pragma once
#include "qsa.h"
#include "head.h"
namespace q4 {
enum DraftField {
#define W(sym, name) sym,
#include "draft.def"
#undef W
  DraftFields
};
struct DraftModel {
  const H *w[5][DraftFields];
  const H *fc, *hiddenNorm, *finalNorm, *project, *pred, *succ, *head;
};
struct DraftRun {
  DraftModel *model;
  Row *r;
  uint32_t *flags;
  int8_t *kv;
  H *scales;
  const H *emb;
  float *logits;
  int *ids;
  int start, count, anchor;
};
// Record a compact numeric trace for diagnosing an invalid proposal.
__device__ void draft_probe(DraftRun &a, float *v, int n, int stage) {
  if (wave() != 0 || !a.ids[16])
    return;
  float bad = 0, largest = 0, smallest = INFINITY;
  for (int k = lane(); k < n; k += 64) {
    float x = v[k];
    bad += !isfinite(x);
    largest = fmaxf(largest, fabsf(x));
    smallest = fminf(smallest, x);
  }
  bad = sum(bad);
  largest = maxval(largest);
  smallest = -maxval(-smallest);
  if (!lane()) {
    float *p = reinterpret_cast<float *>(a.ids + 32) + stage * 4;
    p[0] = bad;
    p[1] = largest;
    p[2] = smallest;
    p[3] = v[0];
  }
}
__device__ void draft_norm_head(float *x, const H *w) {
  float m = 0;
  for (int j = lane(); j < 128; j += 64)
    m = fmaf(x[j], x[j], m);
  float inv = rsqrtf(sum(m) / 128 + 1e-6f);
  for (int j = lane(); j < 128; j += 64)
    x[j] = fp16(x[j] * inv * __half2float(w[j]));
}
__device__ void draft_kv(DraftRun &a, int layer, bool persist, uint32_t &e) {
  Row *r = a.r;
  const H *const *w = a.model->w[layer];
  linear(w[DK], r->x, r->b, D, 256, a.count);
  linear(w[DV], r->x, r->c, D, 256, a.count);
  sync(a.flags, e);
  for (int i = wave(); i < a.count * 2; i += waves()) {
    float *v = r[i / 2].b + (i % 2) * 128;
    draft_norm_head(v, w[DKN]);
    rope(v, 128, a.start + i / 2);
  }
  sync(a.flags, e);
  for (int i = wave(); i < a.count * 8; i += waves()) {
    int t = i / 8, k = i % 8, j = lane();
    float *v = (k < 4 ? r[t].b : r[t].c) + (k % 4) * 64;
    float s = fp16(maxval(fabsf(v[j])) / 127.f);
    int8_t code = s ? int8_t(rintf(fminf(127.f, fmaxf(-127.f, v[j] / s)))) : 0;
    if (persist) {
      int segment = (layer * 2048 + (a.start + t) % 2048) * 8 + k;
      if (!j)
        a.scales[segment] = H(s);
      a.kv[segment * 64 + j] = code;
    } else
      v[j] = s * code;
  }
  sync(a.flags, e);
}
__device__ void conv_side(Row *r, int n, float *src, float *dst, const H *base, int side) {
  for (int i = tid(); i < n * D; i += nt()) {
    int t = i / D, j = i % D;
    float *delta = r[t].idx + side * 256;
    float v = row(src, t)[j] * fp16(__half2float(base[side * 2 * D + j]) + delta[j / 16]);
    if (t)
      v += row(src, t - 1)[j] * fp16(__half2float(base[(side * 2 + 1) * D + j]) + delta[128 + j / 16]);
    row(dst, t)[j] = side == 1 ? v : fp16(v);
  }
}
// Keep the residual and output convolution in FP32. The trained draft grows
// past 65504 in its fourth layer. Its GEMMs still use packed FP16 operands.
__device__ void draft_output(const H *w, Row *r, float *input, int k, int n, bool scaled) {
  for (int i = wave(); i < n * D; i += waves()) {
    int t = i / D, j = i % D;
    float v = dot(w + size_t(j) * k, row(input, t), k);
    if (!lane())
      r[t].result[j] = scaled ? v * r[t].sharedGate : v;
  }
}
__device__ void draft_layer(DraftRun &a, int layer, uint32_t &e) {
  Row *r = a.r;
  auto f = a.flags;
  int n = a.count;
  const H *const *w = a.model->w[layer];
  for (int side = 0; side < 2; side++) {
    norm(r->res, r->norm, w[side ? DPOST : DIN], D, 1, n, false);
    sync(f, e);
    linear(w[side ? DMPROJ : DAPROJ], r->norm, r->idx, D, 512, n);
    sync(f, e);
    const H *base = w[side ? DMBASE : DABASE];
    conv_side(r, n, r->norm, r->x, base, 0);
    sync(f, e);
    if (side == 0) {
      linear(w[DQ], r->x, r->a, D, D, n);
      draft_kv(a, layer, false, e);
      for (int i = wave(); i < n * 16; i += waves()) {
        float *q = r[i / 16].a + (i % 16) * 128;
        draft_norm_head(q, w[DQN]);
        rope(q, 128, a.start + i / 16);
      }
      sync(f, e);
      for (int i = wave(); i < n * 16; i += waves()) {
        int t = i / 16, h = i % 16, off = (h / 8) * 128 + lane(), pos = a.start + t;
        float *q = r[t].a + h * 128;
        float out[2] = {}, best = -INFINITY, den = 0;
        for (int p = max(0, pos - 2047); p <= pos; p++) {
          float k[2], v[2];
          for (int j = 0; j < 2; j++) {
            int c = off + j * 64;
            if (p < a.start) {
              int ix = (layer * 2048 + p % 2048) * 512 + c;
              k[j] = float(a.kv[ix]) * __half2float(a.scales[ix / 64]);
              v[j] = float(a.kv[ix + 256]) * __half2float(a.scales[(ix + 256) / 64]);
            } else {
              k[j] = r[p - a.start].b[c];
              v[j] = r[p - a.start].c[c];
            }
          }
          float d = sum(q[lane()] * k[0] + q[lane() + 64] * k[1]) * rsqrtf(128.f);
          float m = fmaxf(best, d), old = expf(best - m), add = expf(d - m);
          den = den * old + add;
          best = m;
          for (int j = 0; j < 2; j++)
            out[j] = out[j] * old + v[j] * add;
        }
        for (int j = 0; j < 2; j++)
          r[t].y[h * 128 + lane() + 64 * j] = fp16(out[j] / den);
      }
      sync(f, e);
      draft_output(w[DO], r, r->y, D, n, false);
    } else {
      linear(w[DGATE], r->x, r->a, D, 6144, n);
      linear(w[DUP], r->x, r->mix, D, 6144, n);
      sync(f, e);
      for (int i = tid(); i < n * 6144; i += nt()) {
        int j = i % 6144;
        Row &v = r[i / 6144];
        v.a[j] = silu(v.a[j]) * v.mix[j];
      }
      sync(f, e);
      for (int t = wave(); t < n; t += waves()) {
        float m = 0;
        for (int k = lane(); k < 6144; k += 64)
          m = fmaxf(m, fabsf(r[t].a[k]));
        m = maxval(m);
        float scale = m > 32768 ? exp2f(ceilf(log2f(m / 32768.f))) : 1;
        if (!lane())
          r[t].sharedGate = scale;
        for (int k = lane(); k < 6144; k += 64)
          r[t].a[k] = fp16(r[t].a[k] / scale);
      }
      sync(f, e);
      draft_output(w[DDOWN], r, r->a, 6144, n, true);
    }
    sync(f, e);
    conv_side(r, n, r->result, r->x, base, 1);
    sync(f, e);
    for (int i = tid(); i < n * D; i += nt())
      r[i / D].res[i % D] += r[i / D].x[i % D];
    sync(f, e);
  }
}
// Select each row's global top sixteen. Each thread holds its own sorted list.
__device__ void candidates(DraftRun &a) {
  __shared__ float vals[256];
  __shared__ int ids[256], winner;
  for (int t = blockIdx.x; t < a.count - 1; t += gridDim.x) {
    int lane = threadIdx.x;
    float score[16];
    int id[16];
    for (int k = 0; k < 16; k++) {
      score[k] = -INFINITY;
      id[k] = Vocab;
    }
    for (int i = lane; i < Vocab; i += 256) {
      float s = a.logits[t * Vocab + i];
      if (s <= score[15])
        continue;
      int j = 15;
      while (j && s > score[j - 1]) {
        score[j] = score[j - 1];
        id[j] = id[j - 1];
        j--;
      }
      score[j] = s;
      id[j] = i;
    }
    int ptr = 0;
    for (int k = 0; k < 16; k++) {
      vals[lane] = score[ptr];
      ids[lane] = id[ptr];
      __syncthreads();
      for (int offset = 128; offset; offset /= 2) {
        if (lane < offset && (vals[lane + offset] > vals[lane] ||
                              (vals[lane + offset] == vals[lane] && ids[lane + offset] < ids[lane]))) {
          vals[lane] = vals[lane + offset];
          ids[lane] = ids[lane + offset];
        }
        __syncthreads();
      }
      if (!lane) {
        winner = ids[0];

        a.r[t + 1].route[k] = vals[0];
        a.r[t + 1].mid[k] = float(winner);
      }
      __syncthreads();
      if (id[ptr] == winner && k < 15)
        ptr++;
      __syncthreads();
    }
  }
}
} // namespace q4
extern "C" __global__ __launch_bounds__(256, 1) void qwen4_draft_context(DraftRun a) {
  uint32_t e = __hip_atomic_load(a.flags + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  linear(a.model->fc, a.r->aux, a.r->result, 5 * D, D, a.count);
  sync(a.flags, e);
  norm(a.r->result, a.r->x, a.model->hiddenNorm, D, 1, a.count, false);
  sync(a.flags, e);
  for (int i = 0; i < 5; i++)
    draft_kv(a, i, true, e);
}
extern "C" __global__ __launch_bounds__(256, 1) void qwen4_draft_propose(DraftRun a) {
  uint32_t e = __hip_atomic_load(a.flags + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  for (int i = tid(); i < a.count * D; i += nt())
    a.r[i / D].res[i % D] = __half2float(a.emb[i]);
  sync(a.flags, e);
  draft_probe(a, a.r[1].res, D, 0);
  for (int i = 0; i < 5; i++) {
    draft_layer(a, i, e);
    draft_probe(a, a.r[1].res, D, i + 1);
  }
  norm(a.r->res, a.r->x, a.model->finalNorm, D, 1, a.count, false);
  sync(a.flags, e);
  linear(a.model->project, a.r[1].x, a.r[1].lo, D, 256, a.count - 1);
  head(a.model->head, a.r + 1, a.count - 1, a.logits, nullptr, a.flags, e);
  sync(a.flags, e);
  draft_probe(a, a.r[1].x, D, 6);
  draft_probe(a, a.logits, Vocab, 7);
  candidates(a);
  sync(a.flags, e);
  draft_probe(a, a.r[1].mid, 16, 8);
  draft_probe(a, a.r[1].route, 16, 9);
  int prev = a.anchor;
  for (int t = 1; t < a.count; t++) {
    if (wave() < 16) {
      int k = wave(), id = int(a.r[t].mid[k]);
      float d = 0;
      if (id >= 0 && id < Vocab && prev >= 0 && prev < Vocab)
        for (int j = lane(); j < 256; j += 64)
          d = fmaf(__half2float(a.model->pred[size_t(prev) * 256 + j]) * a.r[t].lo[j],
                   __half2float(a.model->succ[size_t(id) * 256 + j]), d);
      d = sum(d);
      if (!lane())
        a.r[t].route[k] += d;
    }
    sync(a.flags, e);
    int best = 0;
    for (int k = 1; k < 16; k++)
      if (a.r[t].route[k] > a.r[t].route[best])
        best = k;
    prev = int(a.r[t].mid[best]);
    if (!tid())
      a.ids[t] = prev;
  }
  if (!tid())
    a.ids[0] = a.anchor;
}
