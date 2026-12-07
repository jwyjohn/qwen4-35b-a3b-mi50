#include "blocks.h"
#include "head.h"
#include "qsa.h"
using namespace q4;

#ifndef QWEN4_VERIFY_ROWS
#ifdef QWEN4_GWS
#include "gdn_chunk.h"
#endif
extern "C" __global__ void qwen4_gws_init(uint32_t limit) {
  if (threadIdx.x < 64)
    __builtin_amdgcn_ds_gws_init(limit, 0);
}
extern "C" __global__ void qwen4_geometry(uint64_t *out) {
  if (threadIdx.x == 0) {
    out[0] = sizeof(Row);
    out[1] = sizeof(Target);
    out[2] = sizeof(Cache);
    out[3] = sizeof(Run);
    out[4] = Fields;
    out[5] = sizeof(VerifyRow);
    out[6] = 16 * sizeof(GDNBlock);
    out[7] = __builtin_offsetof(Row, projectedGDN);
    out[8] = draftPanelSize;
    out[9] = draftPanelOffset;
    out[10] = expertPadding;
  }
}

#endif
// Four residual streams start with the same embedding. A compact first-layer
// projection reads representative tokens and later restores the original order.
__device__ __forceinline__ void embed_rows(Row *rows, const H *embeddings, int count,
                                           const int *representatives = nullptr) {
  constexpr int vectors = D / 8;
  for (int i = tid(); i < count * vectors; i += nt()) {
    int t = i / vectors, j = i % vectors;
    int source = representatives ? representatives[t] : t;
    uint4 value = reinterpret_cast<const uint4 *>(embeddings + source * D)[j];
#pragma unroll
    for (int stream = 0; stream < 4; stream++)
      reinterpret_cast<uint4 *>(rows[t].res + stream * D)[j] = value;
  }
}

// A long prefill span resumes at a QSA output and ends at the next QSA selection.
// The short target completes every layer in one dispatch.
template <bool Span, bool ChunkGDN = false, bool ProjectGDN = false>
__device__ __forceinline__ void forward_layers(Run &run, bool resume = false, const int *firstRowMap = nullptr,
                                                bool convolved = false) {
  Row *r = run.r;
  uint32_t epoch = initial_epoch(run.barrier);
  if (run.first == 0 && !resume) {
    if (!Span && run.priorState) {
      // GDN writes every state cell. Only the short history rings need a copy.
      constexpr size_t state = 30 * 32 * 128 * 128;
      constexpr size_t ringBytes = (30 * 3 * 8192 + 9 * 8192) * sizeof(H) + 10 * 4 * 128 * sizeof(float);
      auto src = reinterpret_cast<const uint4 *>(run.priorState + state);
      auto dst = reinterpret_cast<uint4 *>(run.cache->gdn + state);
      for (int j = tid(); j < ringBytes / sizeof(uint4); j += nt())
        dst[j] = src[j];
    }
    if (firstRowMap) {
      // The map includes valid source rows for the final 128-position GEMM tile.
      embed_rows(r, run.emb, firstRowMap[0], firstRowMap + 1);
    } else if constexpr (Span) {
      embed_rows(r, run.emb, run.count);
    } else {
      for (int i = tid(); i < run.count * 4 * D; i += nt()) {
        int t = i / (4 * D);
        r[t].res[i % (4 * D)] = run.emb[t * D + i % D];
      }
    }
    sync(run.barrier, epoch);
  }
#if QWEN4_VERIFY_ROWS == 2 || QWEN4_VERIFY_ROWS == 3
  const bool fuseUpdate = Span ? run.count >= 512 : run.count <= 8;
#else
  const bool fuseUpdate = Span && run.count >= 512;
#endif
  bool updateOnEntry = false;
  for (int i = run.first; i < run.end; i++) {
    const Layer &layer = run.target->layers[i];
    if (ProjectGDN && resume && i == run.first && i % 4 != 3) {
      if (i == 0 && firstRowMap) {
        // Restore token order before convolution. GDN then reuses scores for state.
        constexpr int outputs = 8192 + 4096, vectors = outputs / 8;
        auto compact = reinterpret_cast<const uint4 *>(reinterpret_cast<const H *>(run.scores) +
                                                       (outputs + firstRowMap[0]) * D);
        const int *index = firstRowMap + 1 + run.count;
        for (int j = tid(); j < run.count * vectors; j += nt()) {
          int t = j / vectors, ch = j % vectors;
          reinterpret_cast<uint4 *>(r[t].projectedGDN)[ch] = compact[index[t] * vectors + ch];
        }
        embed_rows(r, run.emb, run.count);
        // The first layer has no QSA index. Its unused index slots hold four
        // injection weights and the two 32-channel gate projections per token.
        constexpr int gateVectors = 1 + 2 * 32 / 4;
        for (int j = tid(); j < run.count * gateVectors; j += nt()) {
          int t = j / gateVectors, v = j % gateVectors;
          auto source = reinterpret_cast<const float4 *>(r[index[t]].idx);
          float *dst = v == 0 ? r[t].inject : v <= 8 ? r[t].alpha + 4 * (v - 1) : r[t].beta + 4 * (v - 9);
          *reinterpret_cast<float4 *>(dst) = source[v];
        }
        sync(run.barrier, epoch);
      }
      gdn<false, ChunkGDN, true>(layer, run, i, epoch, convolved);
    } else if (ChunkGDN && resume && i == run.first && i % 4 != 3) {
      if (dense_w4(layer.w[GQKV]) && run.count >= 256)
        gdn<false, true, true>(layer, run, i, epoch);
      else
        gdn<false, true>(layer, run, i, epoch);
    } else if (Span && i == run.first && i % 4 == 3) {
      qsa_output(layer, run, i, epoch);
    } else {
      if (run.ticks && !tid())
        run.ticks[i * 6] = __builtin_amdgcn_s_memrealtime();
      if (i == 1)
        engram(layer, run, epoch);
      // Use the same long-block FP16 reduction on the compact set of embeddings.
      bool compactFirst = i == 0 && firstRowMap;
      int controlRows = compactFirst ? firstRowMap[0] : run.count;
      hc<Span>(layer, r, controlRows, HN1, true, run.barrier, epoch, updateOnEntry, compactFirst);
      if (run.ticks && !tid())
        run.ticks[i * 6 + 1] = __builtin_amdgcn_s_memrealtime();
      if (i >= 20 && i <= 36 && i % 4 == 0 && run.auxFrom < run.count) {
        int tap = (i - 20) / 4;
        // The mixer already packed these FP16 activations for its next projection.
        constexpr int vectors = D / 8;
        for (int j = run.auxFrom * vectors + tid(); j < run.count * vectors; j += nt()) {
          Row &row = r[j / vectors];
          reinterpret_cast<uint4 *>(row.aux)[tap * vectors + j % vectors] =
              reinterpret_cast<const uint4 *>(row.panelInput)[j % vectors];
        }
        sync(run.barrier, epoch);
      }
      if (i % 4 == 3) {
        // Earlier prompt tiles need the final layer only to populate its KV and index.
        qsa_prepare(layer, run, i, epoch, Span && i == 39 && run.logitFrom == run.count);
        if constexpr (Span)
          return;
        qsa_attention(run, i, epoch);
        qsa_output(layer, run, i, epoch);
      } else {
        if (Span && dense_w4(layer.w[GQKV]) && (ProjectGDN || run.count >= 256)) {
          prepare_dense<D>(r, r->panelInput, run.count, run.barrier, epoch);
          if constexpr (ProjectGDN)
            return;
          gdn_gates<4>(layer, r, run.count);
          project_w4_input(layer, run);
          sync(run.barrier, epoch);
          gdn<ChunkGDN, false, true>(layer, run, i, epoch);
        } else if constexpr (ProjectGDN) {
          stage_gdn_projection(layer, run, i == 0 ? firstRowMap : nullptr);
          return;
        } else {
          gdn<ChunkGDN>(layer, run, i, epoch);
        }
        if constexpr (ChunkGDN)
          return;
      }
    }
    if (run.ticks && !tid())
      run.ticks[i * 6 + 2] = __builtin_amdgcn_s_memrealtime();
    if (!fuseUpdate)
      inject(r, run.count, run.barrier, epoch);
    hc<Span>(layer, r, run.count, HN2, true, run.barrier, epoch, fuseUpdate);
    if (run.ticks && !tid())
      run.ticks[i * 6 + 3] = __builtin_amdgcn_s_memrealtime();
    moe(layer, run, i, epoch);
    if (run.ticks && !tid())
      run.ticks[i * 6 + 4] = __builtin_amdgcn_s_memrealtime();
    // A span boundary and the Engram layer both consume the updated residual.
    updateOnEntry = fuseUpdate && i + 1 < run.end && i + 1 != 1;
    if (!updateOnEntry)
      inject(r, run.count, run.barrier, epoch);
    if (run.ticks && !tid())
      run.ticks[i * 6 + 5] = __builtin_amdgcn_s_memrealtime();
  }
  if (run.end == 40 && run.logitFrom < run.count) {
    Row *out = r + run.logitFrom;
    int count = run.count - run.logitFrom;
    hc(run.target->finalMix, out, count, HN1, false, run.barrier, epoch);
    head(run.target->head, out, count, run.logits, run.winners, run.barrier, epoch);
  }
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_forward(Run run) {
#ifdef QWEN4_VERIFY_ROWS
  if (run.count != QWEN4_VERIFY_ROWS || (run.logitFrom != 0 && run.logitFrom != run.count))
    return;
#endif
  forward_layers<false>(run);
}
#ifndef QWEN4_VERIFY_ROWS
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_prefill_span(Run run) { forward_layers<true>(run); }
#ifdef QWEN4_GWS
// The first span embeds the input. Later spans resume after state propagation
// or sparse attention. Both entries use the target megakernel's resident grid.
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_project_w4(Run run, const int *, uint64_t convolve) {
  gdn_gates<16>(run.target->layers[run.first], run.r, run.count);
  if (convolve)
    project_w4_input<true>(run.target->layers[run.first], run);
  else
    project_w4_input(run.target->layers[run.first], run);
}
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_projection_begin(Run run, const int *firstRowMap, uint64_t) {
  forward_layers<true, false, true>(run, false, firstRowMap);
}
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_projection_resume(Run run, const int *firstRowMap, uint64_t convolved) {
  forward_layers<true, false, true>(run, true, firstRowMap, convolved);
}
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_projected_chunk_resume(Run run, const int *, uint64_t) {
  if (run.first % 4 != 3) {
    // Every chunk has finished reading the previous history before this dispatch.
    auto history = run.cache->conv + (run.first - run.first / 4) * 3 * 8192;
    for (int i = tid(); i < 3 * 8192; i += nt()) {
      int t = run.count - 3 + i / 8192, ch = i % 8192;
      history[((run.start + t) % 3) * 8192 + ch] = run.r[t].projectedGDN[ch];
    }
  }
  forward_layers<true, true, true>(run, true);
}
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_chunk_begin(Run run) {
  forward_layers<true, true>(run);
}
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_chunk_resume(Run run) {
  forward_layers<true, true>(run, true);
}
#endif
// This pass has no grid-wide barrier. All (query, KV-head) jobs are independent.
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_sparse_prefill(Run run) {
  sparse_prefill_jobs(run, run.cache->q[run.first / 4]);
}
#endif

#ifndef QWEN4_VERIFY_ROWS
#include "draft.h"

// Independent HBM bandwidth and register-resident arithmetic calibration.
extern "C" __global__ __launch_bounds__(256) void qwen4_bw(const uint4 *src, uint32_t *out, int vectors) {
  uint4 v = {0, 0, 0, 0};
  for (int i = tid(); i < vectors; i += nt()) {
    uint4 x = src[i];
    v.x ^= x.x;
    v.y ^= x.y;
    v.z ^= x.z;
    v.w ^= x.w;
  }
  out[tid()] = v.x ^ v.y ^ v.z ^ v.w;
}
extern "C" __global__ __launch_bounds__(256) void qwen4_peak(float *out, int kind, int rounds) {
  uint32_t a = 0x3b403a20u + (threadIdx.x & 63), b = 0x3c003c00u;
  float f[8] = {};
  int z[8] = {};
  if (kind == 0) {
    for (int n = 0; n < rounds; n++) {
#pragma unroll
      for (int k = 0; k < 8; k++)
        asm volatile("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(z[k]) : "v"(a), "v"(b));
    }
  } else if (kind == 1) {
    for (int n = 0; n < rounds; n++) {
#pragma unroll
      for (int k = 0; k < 8; k++)
        asm volatile("v_dot2_f32_f16 %0,%1,%2,%0" : "+v"(f[k]) : "v"(a), "v"(b));
    }
  } else {
    float x = __uint_as_float(a), y = __uint_as_float(b);
    for (int n = 0; n < rounds; n++) {
#pragma unroll
      for (int k = 0; k < 8; k++)
        asm volatile("v_fma_f32 %0,%1,%2,%0" : "+v"(f[k]) : "v"(x), "v"(y));
    }
  }
  float v = 0;
  for (int k = 0; k < 8; k++)
    v += float(z[k]) + f[k];
  out[tid()] = v;
}

extern "C" __global__ void qwen4_rollback(Cache *cache, const H *snapshot, const VerifyRow *log, int start,
                                          int count) {
  constexpr int stateSize = 30 * 32 * 128 * 128, convSize = 30 * 3 * 8192, pleSize = 9 * 8192;
  for (int i = tid(); i < stateSize; i += nt()) {
    int offset = i % 128, k = (offset % 8) * 16 + offset / 8;
    int c = (i / 128) % 128, h = (i / (128 * 128)) % 32, l = i / (32 * 128 * 128);
    float x = __half2float(snapshot[i]);
    for (int t = 0; t < count; t++)
      x = fp16(fmaf(log[t].delta[l][h * 128 + c], log[t].key[l][h / 2 * 128 + k], x * log[t].alpha[l][h]));
    cache->gdn[i] = H(x);
  }
  int last = start + count - 1;
  for (int i = tid(); i < convSize; i += nt()) {
    int ch = i % 8192, slot = i / 8192 % 3, l = i / (3 * 8192), p = last - (last - slot + 3) % 3;
    cache->conv[i] = p >= start ? log[p - start].conv[l][ch] : snapshot[stateSize + i];
  }
  for (int i = tid(); i < pleSize; i += nt()) {
    int ch = i % 8192, slot = i / 8192, p = last - (last - slot + 9) % 9;
    cache->ple[i] = p >= start ? log[p - start].ple[ch] : snapshot[stateSize + convSize + i];
  }
  for (int i = tid(); i < 10 * 4 * 128; i += nt()) {
    int ch = i % 128, slot = (i / 128) % 4, l = i / (4 * 128), p = last - (last - slot + 4) % 4;
    auto tail = reinterpret_cast<const float *>(snapshot + stateSize + convSize + pleSize);
    cache->q[l].tail[slot * 128 + ch] = p >= start ? log[p - start].tail[l][ch] : tail[i];
  }
}

// Pack 64 G32 records into coalesced scale and code arrays at load time. A byte
// holds the same byte lane of two DOT4 operands, one in each nibble.
extern "C" __global__ void qwen4_repack(const uint8_t *src, uint8_t *dst, int rows, int width, int layout) {
  int groups = width / 32;
  for (int i = tid(); i < rows * groups; i += nt()) {
    int out = i / groups, g = i % groups, lane = out % 64;
    const uint8_t *p = src + size_t(i) * 18;
    size_t offset;
    if (layout == 2) {
      // Each 2,048-channel GDN gate row contains 64 G32 groups.
      offset = size_t(out) * 1152;
      lane = g;
    } else if (layout == 1)
      offset = expert_panel_base(out / 64, groups, out / (width == D ? 1024 : D)) + g * expertPanels * 1152;
    else
      offset = (size_t(out / 64) * groups + g) * 1152;
    uint8_t *tile = dst + offset;
    reinterpret_cast<uint16_t *>(tile)[lane] = *reinterpret_cast<const uint16_t *>(p);
    uint4 result = {};
    uint32_t words[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t v = 0;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        int a = 8 * j + k, b = a + 4;
        uint32_t lo = (p[2 + a / 2] >> (4 * (a % 2))) & 15u, hi = (p[2 + b / 2] >> (4 * (b % 2))) & 15u;
        v |= (lo | (hi << 4)) << (8 * k);
      }
      words[j] = v;
    }
    result = make_uint4(words[0], words[1], words[2], words[3]);
    reinterpret_cast<uint4 *>(tile + 128)[lane] = result;
  }
}

#endif
