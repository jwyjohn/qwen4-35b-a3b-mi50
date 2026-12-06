#pragma once
#include "common.h"
namespace q4 {
// Keep seven draft or eight verifier rows in registers while reading a single
// vocabulary row. Each wave returns its local greedy winner if requested.
template <int Width>
__device__ void head_rows(const H *w, Row *r, int rows, float *logits, int *winners, uint32_t *f,
                          uint32_t &e) {
  for (int i = tid(); i < rows * D / 2; i += nt()) {
    int t = i / (D / 2), k = i % (D / 2);
    reinterpret_cast<uint32_t *>(r[t].mix)[k] = halfPair(r[t].x[k * 2], r[t].x[k * 2 + 1]);
  }
  sync(f, e);
  float best[Width];
  int ids[Width];
  for (int t = 0; t < Width; t++) {
    best[t] = -INFINITY;
    ids[t] = Vocab;
  }
  for (int id = wave(); id < Vocab; id += waves()) {
    float a[Width] = {};
    for (int k = lane(); k < D / 8; k += 64) {
      uint4 wa = reinterpret_cast<const uint4 *>(w + size_t(id) * D)[k];
#pragma unroll
      for (int t = 0; t < Width; t++)
        if (t < rows) {
          uint4 x = reinterpret_cast<const uint4 *>(r[t].mix)[k];
          float s = dot2(wa.x, x.x, a[t]);
          s = dot2(wa.y, x.y, s);
          s = dot2(wa.z, x.z, s);
          a[t] = dot2(wa.w, x.w, s);
        }
    }
#pragma unroll
    for (int t = 0; t < Width; t++)
      if (t < rows) {
        float value = sum(a[t]);
        if (!lane()) {
          if (winners) {
            if (value > best[t]) {
              best[t] = value;
              ids[t] = id;
            }
          } else
            logits[t * Vocab + id] = value;
        }
      }
  }
  if (winners) {
    if (!lane())
      for (int t = 0; t < rows; t++) {
        r[t].a[wave()] = best[t];
        r[t].b[wave()] = float(ids[t]);
      }
    sync(f, e);
    for (int t = wave(); t < rows; t += waves()) {
      float v = -INFINITY;
      int id = Vocab;
      for (int k = lane(); k < waves(); k += 64) {
        float score = r[t].a[k];
        int token = int(r[t].b[k]);
        if (score > v || (score == v && token < id)) {
          v = score;
          id = token;
        }
      }
      float maxScore = maxval(v);
      if (v != maxScore)
        id = Vocab;
      for (int s = 32; s; s /= 2)
        id = min(id, __shfl_down(id, s));
      if (!lane())
        winners[t] = id;
    }
  }
}
__device__ void head(const H *w, Row *r, int n, float *logits, int *winners, uint32_t *f, uint32_t &e) {
  if (n == 1)
    head_rows<1>(w, r, n, logits, winners, f, e);
  else if (n == 7)
    head_rows<7>(w, r, n, logits, winners, f, e);
  else
    head_rows<8>(w, r, n, logits, winners, f, e);
}
} // namespace q4
