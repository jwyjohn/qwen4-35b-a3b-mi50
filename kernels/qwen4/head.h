#pragma once
#include "dense.h"
namespace q4 {
// Reduce the winners from the vocabulary partitions. Token ID breaks ties.
__device__ void reduce_head_winners(Row *r, int rows, int partitions, int *winners) {
  for (int t = wave(); t < rows; t += waves()) {
    float v = -INFINITY;
    int id = Vocab;
    for (int k = lane(); k < partitions; k += 64) {
      float score = r[t].a[k];
      int token = int(r[t].b[k]);
      if (score > v || (score == v && token < id)) {
        v = score;
        id = token;
      }
    }
    if (v != maxval(v))
      id = Vocab;
    for (int k = 32; k; k /= 2)
      id = min(id, __shfl_down(id, k));
    if (!lane())
      winners[t] = id;
  }
}
// Read the shared vocabulary matrix once for a target or draft block. Four
// vocabulary rows share one wave. The greedy path reduces the scores in VRAM.
template <int Width, bool Greedy, bool Listed = false>
__device__ void head_rows(const H *w, Row *r, int rows, float *logits, int *winners, uint32_t *f,
                          uint32_t &e, const int *panels = nullptr, int scored = Vocab) {
  verifier_rows(rows);
  constexpr int cols = 4;
  const uint4 *x[Width];
  auto cached = reinterpret_cast<uint4(*)[D / 8]>(workgroup_scratch());
  if constexpr (Width > 1) {
    // The complete verifier and draft blocks fit in 32 KiB. Every vocabulary
    // panel on this workgroup consumes the same staged input.
    for (int i = threadIdx.x; i < Width * (D / 8); i += 256) {
      int t = i / (D / 8), k = i % (D / 8);
      cached[t][k] = reinterpret_cast<const uint4 *>(r[min(t, rows - 1)].panelInput)[k];
    }
    __syncthreads();
  }
  float best[Width];
  int ids[Width];
#pragma unroll
  for (int t = 0; t < Width; t++) {
    if constexpr (Width > 1)
      x[t] = cached[t];
    else
      x[t] = reinterpret_cast<const uint4 *>(r[min(t, rows - 1)].panelInput);
    best[t] = -INFINITY;
    ids[t] = Vocab;
  }
  for (int group = wave(); group < (Listed ? scored : Vocab) / cols; group += waves()) {
    int slot = group * cols + lane() % cols;
    int id = Listed ? panels[slot / draftPanelSize] * draftPanelSize + slot % draftPanelSize : slot;
    const uint4 *weights = fp16_panel(w, id, D, 2);
    float acc[Width] = {};
    constexpr int stripes = 64 / cols, burst = 4;
    for (int k = lane() / cols; k < D / 8; k += stripes * burst) {
      uint4 wt[burst];
#pragma unroll
      for (int j = 0; j < burst; j++)
        wt[j] = weights[(k + j * stripes) * cols];
#pragma unroll
      for (int t = 0; t < Width; t++) {
        uint4 inputs[burst];
#pragma unroll
        for (int j = 0; j < burst; j++)
          inputs[j] = x[t][k + j * stripes];
#pragma unroll
        for (int j = 0; j < burst; j++)
          acc[t] = packed_dot8(wt[j], inputs[j], acc[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < Width; t++) {
      float v = acc[t];
#pragma unroll
      for (int shift = 32; shift >= cols; shift /= 2)
        v += __shfl_down(v, shift);
      if (lane() < cols) {
        if constexpr (Greedy) {
          if (v > best[t]) {
            best[t] = v;
            ids[t] = id;
          }
        } else if (t < rows)
          logits[t * Vocab + slot] = v;
      }
    }
  }
  if constexpr (Greedy) {
#pragma unroll
    for (int t = 0; t < Width; t++) {
      float v = best[t];
      int id = ids[t];
      for (int k = cols / 2; k; k /= 2) {
        float v2 = __shfl_down(v, k);
        int id2 = __shfl_down(id, k);
        if (v2 > v || (v2 == v && id2 < id)) {
          v = v2;
          id = id2;
        }
      }
      if (!lane() && t < rows) {
        r[t].a[wave()] = v;
        r[t].b[wave()] = float(id);
      }
    }
    sync(f, e);
    reduce_head_winners(r, rows, waves(), winners);
  }
}
template <int Width>
__device__ void head_dispatch(const H *w, Row *r, int n, float *logits, int *winners, uint32_t *f,
                              uint32_t &e) {
  verifier_rows(n);
  if (winners)
    head_rows<Width, true>(w, r, n, logits, winners, f, e);
  else
    head_rows<Width, false>(w, r, n, logits, nullptr, f, e);
}
__device__ void head(const H *w, Row *r, int n, float *logits, int *winners, uint32_t *f, uint32_t &e) {
  if (dense_w4(w)) {
    prepare_dense<D>(r, r->panelInput, n, f, e);
    if (winners) {
      const auto *weights = dense_bytes(w);
      if (n == 1)
        dense_short<1, 32, false, DenseOutput::Winner>(weights, r, logits, D, Vocab, n, Vocab);
      else if (n <= 4)
        dense_short<verifier_width(4), verifier_width(4) == 2 ? 64 : 32, false, DenseOutput::Winner>(weights, r, logits, D, Vocab, n, Vocab);
      else
        dense_short<verifier_width(8), 32, false, DenseOutput::Winner>(weights, r, logits, D, Vocab, n, Vocab);
      sync(f, e);
      reduce_head_winners(r, n, gridDim.x, winners);
    } else {
      if constexpr (verifier_width(4) == 2)
        dense_short<2, 64>(dense_bytes(w), r, logits, D, Vocab, n, Vocab);
      else
        dense_project(w, r, logits, D, Vocab, n, Vocab);
    }
    return;
  }
  verifier_rows(n);
  if (n == 1)
    head_dispatch<1>(w, r, n, logits, winners, f, e);
  else if (n <= 4)
    head_dispatch<verifier_width(4)>(w, r, n, logits, winners, f, e);
  else if (n == 7)
    head_dispatch<verifier_width(7)>(w, r, n, logits, winners, f, e);
  else
    head_dispatch<verifier_width(8)>(w, r, n, logits, winners, f, e);
}
} // namespace q4
