#pragma once
#include "head.h"
#include "qsa.h"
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
  int start, count, anchor, vocabPanels;
};
constexpr int draftPanelSize = 512;
constexpr int draftPanelOffset = 80 + 4 * 7 * 16;
static_assert(Vocab % draftPanelSize == 0 && draftPanelOffset + Vocab / draftPanelSize <= 1024);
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
  linear_panel<D, 256>(w[DK], r->panelInput, r->draftKey, a.count);
  linear_panel<D, 256>(w[DV], r->panelInput, r->draftValue, a.count);
  sync(a.flags, e);
  for (int i = wave(); i < a.count * 2; i += waves()) {
    float *v = r[i / 2].draftKey + (i % 2) * 128;
    draft_norm_head(v, w[DKN]);
    rope(v, 128, a.start + i / 2);
  }
  sync(a.flags, e);
  for (int i = wave(); i < a.count * 8; i += waves()) {
    int t = i / 8, k = i % 8, j = lane();
    float *v = (k < 4 ? r[t].draftKey : r[t].draftValue) + (k % 4) * 64;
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
__device__ void draft_output(const H *w, Row *r, float *input, int k, int n, bool scaled, uint32_t *f,
                             uint32_t &e) {
  pack_input(input, r->panelInput, k, n, f, e);
  if (k == D)
    short_projection<8, true, true>(w, r->panelInput, r->result, k, D, n);
  else
    short_projection<8, true>(w, r->panelInput, r->result, k, D, n, scaled ? &r->sharedGate : nullptr);
}
// A block handles one head and one interval of the 2048-position ring.
// Use eight lanes per key and update the softmax after 32 positions.
__device__ void tiled_draft_attention(DraftRun &a, int layer) {
  constexpr int Lanes = 8, splits = 8, stride = 130, tile = 256 / Lanes;
  auto val = reinterpret_cast<float (*)[128]>(workgroup_scratch());
  float *score = reinterpret_cast<float *>(workgroup_scratch() + tile * 128);
  float *stats = score + tile;
  int lid = threadIdx.x, c = lane(), w = lid / 64;
  for (int job = blockIdx.x; job < a.count * 16 * splits; job += gridDim.x) {
    int t = job / (16 * splits), h = job / splits % 16, shard = job % splits, pos = a.start + t;
    int begin = max(0, pos - 2047), length = pos + 1 - begin;
    int first = begin + length * shard / splits, end = begin + length * (shard + 1) / splits;

    float *query = a.r[t].a + h * 128;
    constexpr int width = 128 / Lanes;
    int dim = (lid % Lanes) * width, headBase = h / 8 * 128;
    float q[width];
#pragma unroll
    for (int k = 0; k < width; k++)
      q[k] = query[dim + k];
    float out = 0;
    if (lid == 0) {
      stats[0] = -INFINITY;
      stats[1] = 0;
    }
    __syncthreads();
    for (int start = first; start < end; start += tile) {
      int key = lid / Lanes, p = start + key;
      float d = 0;
      if (p < end && p < a.start) {
        int ix = (layer * 2048 + p % 2048) * 512 + headBase + dim;
        float ks = __half2float(a.scales[ix / 64]), vs = __half2float(a.scales[ix / 64 + 4]);
#pragma unroll
        for (int k = 0; k < width; k += 4) {
          uint32_t keyBytes = *reinterpret_cast<const uint32_t *>(a.kv + ix + k);
          uint32_t valueBytes = *reinterpret_cast<const uint32_t *>(a.kv + ix + 256 + k);
#pragma unroll
          for (int j = 0; j < 4; j++) {
            int8_t kb = int8_t(keyBytes >> (8 * j)), vb = int8_t(valueBytes >> (8 * j));
            d = fmaf(q[k + j], float(kb), d);
            val[key][dim + k + j] = vs * float(vb);
          }
        }
        d *= ks;
      } else if (p < end) {
        auto &r = a.r[p - a.start];
#pragma unroll
        for (int j = 0; j < width; j++) {
          d = fmaf(q[j], r.draftKey[headBase + dim + j], d);
          val[key][dim + j] = r.draftValue[headBase + dim + j];
        }
      } else {
#pragma unroll
        for (int j = 0; j < width; j++)
          val[key][dim + j] = 0;
      }
#pragma unroll
      for (int off = Lanes / 2; off; off /= 2)
        d += __shfl_down(d, off);
      if (!(lid % Lanes))
        score[key] = p < end ? d * rsqrtf(128.f) : -INFINITY;
      __syncthreads();
      if (!w) {
        float d = c < tile ? score[c] : -INFINITY;
        float m = fmaxf(stats[0], maxval(d)), s = expf(d - m), den = sum(s);
        if (c < tile)
          score[c] = s;
        if (!c) {
          float shrink = expf(stats[0] - m);
          stats[0] = m;
          stats[1] = stats[1] * shrink + den;
          stats[2] = shrink;
        }
      }
      __syncthreads();
      out *= stats[2];
#pragma unroll
      for (int j = 0; j < tile / 2; j++)
        out = fmaf(val[(lid / 128) * (tile / 2) + j][lid % 128], score[lid / 128 * (tile / 2) + j], out);
      __syncthreads();
    }
    if (lid >= 128)
      val[0][lid - 128] = out;
    __syncthreads();
    float *dst = a.r[t].partial + (h * splits + shard) * stride;
    if (lid < 128)
      dst[lid] = out + val[0][lid];
    if (!lid) {
      dst[128] = stats[0];
      dst[129] = stats[1];
    }
    __syncthreads();
  }
}
__device__ void draft_layer(DraftRun &a, int layer, uint32_t &e) {
  Row *r = a.r;
  auto f = a.flags;
  int n = a.count;
  const H *const *w = a.model->w[layer];
  for (int side = 0; side < 2; side++) {
    norm(r->draftResidual, r->norm, w[side ? DPOST : DIN], D, 1, n, false);
    sync(f, e);
    pack_input(r->norm, r->panelInput, D, n, f, e);
    linear_panel<D, 512>(w[side ? DMPROJ : DAPROJ], r->panelInput, r->idx, n);
    sync(f, e);
    const H *base = w[side ? DMBASE : DABASE];
    conv_side(r, n, r->norm, r->x, base, 0);
    sync(f, e);
    pack_input(r->x, r->panelInput, D, n, f, e);
    if (side == 0) {
      linear_panel<D, D>(w[DQ], r->panelInput, r->a, n);
      draft_kv(a, layer, false, e);
      for (int i = wave(); i < n * 16; i += waves()) {
        float *q = r[i / 16].a + (i % 16) * 128;
        draft_norm_head(q, w[DQN]);
        rope(q, 128, a.start + i / 16);
      }
      sync(f, e);
      // Parallelize the 2048-position window across eight waves per query.
      // Keep candidate KV in the block and committed KV in the INT8 ring.
      constexpr int splits = 8, stride = 130;
      if (a.start >= 256) {
        tiled_draft_attention(a, layer);
      } else {
        for (int i = wave(); i < n * 16 * splits; i += waves()) {
          int t = i / (16 * splits), h = i / splits % 16, shard = i % splits, off = (h / 8) * 128 + lane(),
              pos = a.start + t;
          int first = max(0, pos - 2047), length = pos + 1 - first;
          float *q = r[t].a + h * 128;
          float q0 = q[lane()], q1 = q[lane() + 64];
          float out[2] = {}, best = -INFINITY, den = 0;
          for (int p = first + length * shard / splits; p < first + length * (shard + 1) / splits; p++) {
            float k[2], v[2];
#pragma unroll
            for (int j = 0; j < 2; j++) {
              int c = off + 64 * j;
              if (p < a.start) {
                int ix = (layer * 2048 + p % 2048) * 512 + c;
                k[j] = float(a.kv[ix]) * __half2float(a.scales[ix / 64]);
                v[j] = float(a.kv[ix + 256]) * __half2float(a.scales[(ix + 256) / 64]);
              } else {
                k[j] = r[p - a.start].draftKey[c];
                v[j] = r[p - a.start].draftValue[c];
              }
            }
            float d = sum(q0 * k[0] + q1 * k[1]) * rsqrtf(128.f);
            float m = fmaxf(best, d), old = expf(best - m), add = expf(d - m);
            den = den * old + add;
            best = m;
            out[0] = out[0] * old + v[0] * add;
            out[1] = out[1] * old + v[1] * add;
          }
          float *part = r[t].partial + (h * splits + shard) * stride;
          part[lane()] = out[0];
          part[64 + lane()] = out[1];
          if (!lane()) {
            part[128] = best;
            part[129] = den;
          }
        }
      }
      sync(f, e);
      for (int i = wave(); i < n * 16; i += waves()) {
        int t = i / 16, h = i % 16;
        float *part = r[t].partial + h * splits * stride;
        float best = -INFINITY, den = 0, v0 = 0, v1 = 0;
#pragma unroll
        for (int j = 0; j < splits; j++)
          best = fmaxf(best, part[j * stride + 128]);
#pragma unroll
        for (int j = 0; j < splits; j++) {
          float *v = part + j * stride, w = expf(v[128] - best);
          den += w * v[129];
          v0 += w * v[lane()];
          v1 += w * v[64 + lane()];
        }
        r[t].y[h * 128 + lane()] = fp16(v0 / den);
        r[t].y[h * 128 + 64 + lane()] = fp16(v1 / den);
      }
      sync(f, e);
      draft_output(w[DO], r, r->y, D, n, false, f, e);
    } else {
      linear_panel<D, 6144>(w[DGATE], r->panelInput, r->a, n);
      linear_panel<D, 6144>(w[DUP], r->panelInput, r->mix, n);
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
      draft_output(w[DDOWN], r, r->a, 6144, n, true, f, e);
    }
    sync(f, e);
    conv_side(r, n, r->result, r->x, base, 1);
    sync(f, e);
    for (int i = tid(); i < n * D; i += nt())
      r[i / D].draftResidual[i % D] += r[i / D].x[i % D];
    sync(f, e);
  }
}
// Keep each stripe's sixteen largest original vocabulary scores. A second
// workgroup merge preserves the token-ID tie break over the whole vocabulary.
template <int Local>
__device__ void top_sixteen(const float *scores, const float *tokens, int start, int count, float *values,
                            float *ids, const int *panels = nullptr) {
  auto ws = reinterpret_cast<float *>(workgroup_scratch());
  auto wi = reinterpret_cast<int *>(ws + 4);
  float local[Local];
  int token[Local];
#pragma unroll
  for (int j = 0; j < Local; j++) {
    local[j] = -INFINITY;
    token[j] = Vocab;
  }
  for (int i = threadIdx.x; i < count; i += 256) {
    float v = scores[start + i];
    int id = tokens ? int(tokens[start + i]) : start + i;
    if (v < local[Local - 1] || (v == local[Local - 1] && id >= token[Local - 1]))
      continue;
    int j = Local - 1;
    while (j && (v > local[j - 1] || (v == local[j - 1] && id < token[j - 1]))) {
      local[j] = local[j - 1];
      token[j] = token[j - 1];
      j--;
    }
    local[j] = v;
    token[j] = id;
  }
  int ptr = 0;
  for (int j = 0; j < 16; j++) {
    float score = ptr < Local ? local[ptr] : -INFINITY;
    int id = ptr < Local ? token[ptr] : Vocab;
    float m = maxval(score);
    int winner = score == m ? id : Vocab;
    for (int k = 32; k; k /= 2)
      winner = min(winner, __shfl_down(winner, k));
    if (!lane()) {
      ws[threadIdx.x / 64] = m;
      wi[threadIdx.x / 64] = winner;
    }
    __syncthreads();
    float best = ws[lane() % 4];
    best = fmaxf(best, __shfl_xor(best, 2));
    best = fmaxf(best, __shfl_xor(best, 1));
    winner = ws[lane() % 4] == best ? wi[lane() % 4] : Vocab;
    winner = min(winner, __shfl_xor(winner, 2));
    winner = min(winner, __shfl_xor(winner, 1));
    if (!threadIdx.x) {
      values[j] = best;
      ids[j] = float(panels ? panels[winner / draftPanelSize] * draftPanelSize + winner % draftPanelSize : winner);
    }
    if (id == winner)
      ptr++;
    __syncthreads();
  }
}
__device__ void candidates(DraftRun &a, uint32_t &epoch) {
  constexpr int stripes = 32;
  int scored = a.vocabPanels ? a.vocabPanels * draftPanelSize : Vocab;
  const int *panels = a.vocabPanels ? a.ids + draftPanelOffset : nullptr;
  for (int job = blockIdx.x; job < (a.count - 1) * stripes; job += gridDim.x) {
    int t = job / stripes, p = job % stripes, first = scored * p / stripes, end = scored * (p + 1) / stripes;
    Row &r = a.r[t + 1];
    top_sixteen<16>(a.logits + t * Vocab, nullptr, first, end - first, r.gu + 16 * p, r.expert + 16 * p, panels);
  }
  sync(a.flags, epoch);
  for (int t = blockIdx.x + 1; t < a.count; t += gridDim.x) {
    Row &r = a.r[t];
    top_sixteen<2>(r.gu, r.expert, 0, stripes * 16, r.route, r.mid);
  }
}
} // namespace q4
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_draft_context(DraftRun a) {
  uint32_t e = initial_epoch(a.flags);
  linear_panel<5 * D, D>(a.model->fc, a.r->aux, a.r->result, a.count);
  sync(a.flags, e);
  norm(a.r->result, a.r->x, a.model->hiddenNorm, D, 1, a.count, false);
  sync(a.flags, e);
  pack_input(a.r->x, a.r->panelInput, D, a.count, a.flags, e);
  for (int i = 0; i < 5; i++)
    draft_kv(a, i, true, e);
}
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_draft_propose(DraftRun a) {
  uint32_t e = initial_epoch(a.flags);
  for (int i = tid(); i < a.count * D; i += nt())
    a.r[i / D].draftResidual[i % D] = __half2float(a.emb[i]);
  sync(a.flags, e);
  draft_probe(a, a.r[1].draftResidual, D, 0);
  for (int i = 0; i < 5; i++) {
    draft_layer(a, i, e);
    draft_probe(a, a.r[1].draftResidual, D, i + 1);
  }
  norm(a.r->draftResidual, a.r->x, a.model->finalNorm, D, 1, a.count, false);
  sync(a.flags, e);
  pack_input(a.r[1].x, a.r[1].panelInput, D, a.count - 1, a.flags, e);
  linear_panel<D, 256>(a.model->project, a.r[1].panelInput, a.r[1].lo, a.count - 1);
  if (dense_w4(a.model->head)) {
    Row *proposal = a.r + 1;
    prepare_dense<D>(proposal, proposal->panelInput, a.count - 1, a.flags, e);
    const auto *weights = dense_bytes(a.model->head);
    if (a.vocabPanels)
      dense_short<7, 32, true>(weights, proposal, a.logits, D, a.vocabPanels * draftPanelSize,
                               a.count - 1, Vocab, a.ids + draftPanelOffset);
    else
      dense_short<7, 32>(weights, proposal, a.logits, D, Vocab, a.count - 1, Vocab);
  } else if (a.vocabPanels)
    head_rows<7, false, true>(a.model->head, a.r + 1, a.count - 1, a.logits, nullptr, a.flags, e,
                              a.ids + draftPanelOffset, a.vocabPanels * draftPanelSize);
  else
    head(a.model->head, a.r + 1, a.count - 1, a.logits, nullptr, a.flags, e);
  sync(a.flags, e);
  draft_probe(a, a.r[1].x, D, 6);
  draft_probe(a, a.logits, Vocab, 7);
  candidates(a, e);
  sync(a.flags, e);
  draft_probe(a, a.r[1].mid, 16, 8);
  draft_probe(a, a.r[1].route, 16, 9);
  // Score all predecessor/successor pairs before walking the greedy path.
  // This also retains the remaining proposals after a target correction.
  constexpr int candidatesPerRow = 16;
  for (int edge = wave(); edge < 16 + (a.count - 2) * 256; edge += waves()) {
    int t = edge < 16 ? 1 : 2 + (edge - 16) / 256;
    int rank = edge < 16 ? 0 : ((edge - 16) / 16) % 16, next = edge % 16;
    int prev = t == 1 ? a.anchor : int(a.r[t - 1].mid[rank]);
    int id = int(a.r[t].mid[next]);
    float d = 0;
    if (id >= 0 && id < Vocab && prev >= 0 && prev < Vocab)
      for (int j = lane(); j < 256; j += 64)
        d = fmaf(__half2float(a.model->pred[size_t(prev) * 256 + j]) * a.r[t].lo[j],
                 __half2float(a.model->succ[size_t(id) * 256 + j]), d);
    d = sum(d);
    if (!lane())
      a.r[t].gu[rank * 16 + next] = a.r[t].route[next] + d;
  }
  sync(a.flags, e);
  int *tokens = a.ids + 80, *edges = tokens + 7 * candidatesPerRow;
  float *confidence = reinterpret_cast<float *>(edges + 7 * candidatesPerRow);
  for (int job = wave(); job < (a.count - 1) * 16; job += waves()) {
    int t = 1 + job / 16, prev = job % 16;
    if (!lane())
      tokens[job] = int(a.r[t].mid[prev]);
    if (t == 1 && prev)
      continue;
    float score = lane() < 16 ? a.r[t].gu[prev * 16 + lane()] : -INFINITY;
    float best = maxval(score);
    auto winners = __ballot(lane() < 16 && score == best);
    int first = winners ? __ffsll(winners) - 1 : 0;
    float runnerUp = maxval(lane() != first ? score : -INFINITY);
    auto alternatives = __ballot(lane() < 16 && lane() != first && score == runnerUp);
    float mass = sum(lane() < 16 ? expf(score - best) : 0.f);
    if (!lane()) {
      edges[job] = first;
      reinterpret_cast<int *>(confidence + 7 * candidatesPerRow)[job] =
          alternatives ? __ffsll(alternatives) - 1 : first;
      confidence[job] = mass > 0 ? 1.f / mass : 0.f;
    }
  }
  sync(a.flags, e);
  if (!tid()) {
    int rank = 0;
    a.ids[0] = a.anchor;
    for (int t = 0; t < a.count - 1; t++) {
      rank = edges[t * 16 + rank];
      a.ids[t + 1] = tokens[t * 16 + rank];
    }
  }
}
