#pragma once
#include "gdn_state.h"
#include "panels.h"
#include "w4_tile.h"

namespace q4 {
__device__ bool dense_w4(const H *w) { return uintptr_t(w) >> 63; }
__device__ const uint8_t *dense_bytes(const H *w) {
  return reinterpret_cast<const uint8_t *>(uintptr_t(w) & ~(uintptr_t(1) << 63));
}

__device__ float block_maximum(float x) {
  auto maxima = reinterpret_cast<float *>(workgroup_scratch());
  x = maxval(x);
  if (!lane())
    maxima[threadIdx.x / 64] = x;
  __syncthreads();
  return fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
}
// Preserve the signed INT8 representation in each packed byte.
__device__ uint8_t quantized_byte(float x, float inv) {
  return uint8_t(int8_t(rintf(fminf(127.f, fmaxf(-127.f, x * inv)))));
}
// A workgroup quantizes one row. Each lane retains its inputs through the max reduction.
template <int K>
__device__ __noinline__ void prepare_dense(Row *r, const uint32_t *packed, int n, uint32_t *flags,
                                           uint32_t &epoch) {
  if constexpr (K <= 512) {
    if (n >= 16) {
      for (int t = wave(); t < n; t += waves()) {
        const H *x = reinterpret_cast<const H *>(row(packed, t));
        float peak = 0;
        for (int j = lane(); j < K; j += 64)
          peak = fmaxf(peak, fabsf(__half2float(x[j])));
        float scale = maxval(peak) / 127.f, inv = scale ? 1.f / scale : 0.f;
        if (!lane())
          r[t].denseScale = scale;
        for (int j = lane(); j < K; j += 64)
          r[t].denseInput[j] = int8_t(quantized_byte(__half2float(x[j]), inv));
      }
      sync(flags, epoch);
      return;
    }
  }
  constexpr int Chunks = (K + 1023) / 1024;
  for (int t = blockIdx.x; t < n; t += gridDim.x) {
    auto src = reinterpret_cast<const uint2 *>(row(packed, t));
    float4 values[Chunks];
    float peak = 0;
#pragma unroll
    for (int j = 0; j < Chunks; j++) {
      int i = j * 256 + threadIdx.x;
      if (i < K / 4) {
        uint2 p = src[i];
        float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&p.x));
        float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&p.y));
        values[j] = make_float4(a.x, a.y, b.x, b.y);
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
      }
    }
    float scale = block_maximum(peak) / 127.f, inv = scale ? 1.f / scale : 0.f;
    if (!threadIdx.x)
      r[t].denseScale = scale;
#pragma unroll
    for (int j = 0; j < Chunks; j++) {
      int i = j * 256 + threadIdx.x;
      if (i < K / 4) {
        float4 v = values[j];
        reinterpret_cast<uint32_t *>(r[t].denseInput)[i] =
            quantized_byte(v.x, inv) | (uint32_t(quantized_byte(v.y, inv)) << 8) |
            (uint32_t(quantized_byte(v.z, inv)) << 16) | (uint32_t(quantized_byte(v.w, inv)) << 24);
      }
    }
    __syncthreads();
  }
  sync(flags, epoch);
}

// Expand four signed nibbles into the upper halves of four signed bytes.
__device__ __forceinline__ uint32_t narrow_codes(uint32_t v) {
  return ((v << 4) & 0xf0u) | ((v << 8) & 0xf000u) | ((v << 12) & 0xf00000u) | ((v << 16) & 0xf0000000u);
}

// The residual injection and shared-expert gate use the portable G32 layout.
__device__ __noinline__ void dense_narrow(const uint8_t *base, Row *r, float *out, int k, int m, int n,
                                            int firstWave = 0) {
  for (int task = wave() - firstWave; task < n * m; task += waves()) {
    int t = task / m, c = task % m;
    float acc = 0;
    for (int g = lane(); g < k / 32; g += 64) {
      const uint8_t *w = base + size_t(c * (k / 32) + g) * 18;
      auto codes = reinterpret_cast<const uint16_t *>(w + 2);
      auto input = reinterpret_cast<const uint32_t *>(r[t].denseInput + g * 32);
      int dot = 0;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        dot = __builtin_amdgcn_sdot4(input[j], narrow_codes(codes[j]), dot, false);
      }
      acc = fmaf(float(dot), __half2float(*reinterpret_cast<const H *>(w)), acc);
    }
    acc = sum(acc);
    if (!lane())
      row(out, t)[c] = fp16(acc * (r[t].denseScale / 16.f));
  }
}

// Each lane owns one G32 group. A wave shares its packed gate weights across consecutive rows.
template <int batch>
__device__ __noinline__ void gdn_gates(const Layer &layer, Row *rows, int count) {
  constexpr int heads = 32, columns = 2 * heads;
  static_assert(D / 32 == 64);
  for (int job = wave(); job < ((count + batch - 1) / batch) * columns; job += waves()) {
    int column = job % columns, first = job / columns * batch;
    const auto *base = dense_bytes(layer.w[column < heads ? GA : GB]) + (column % heads) * 1152;
    uint4 packed = reinterpret_cast<const uint4 *>(base + 128)[lane()];
    uint32_t codes[] = {packed.x, packed.y, packed.z, packed.w}, weights[8];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      weights[2 * j] = (codes[j] << 4) & 0xf0f0f0f0u;
      weights[2 * j + 1] = codes[j] & 0xf0f0f0f0u;
    }
    float scale = __half2float(reinterpret_cast<const H *>(base)[lane()]);
#pragma unroll
    for (int step = 0; step < batch; step++) {
      int t = first + step;
      if (t >= count)
        break;
      Row &row = rows[t];
      const auto *input = reinterpret_cast<const uint4 *>(row.denseInput + 32 * lane());
      uint4 lo = input[0], hi = input[1];
      uint32_t values[] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
      int dot = 0;
#pragma unroll
      for (int j = 0; j < 8; j++)
        dot = __builtin_amdgcn_sdot4(values[j], weights[j], dot, false);
      float value = sum(float(dot) * scale);
      if (!lane()) {
        float *output = column < heads ? row.alpha : row.beta;
        output[column % heads] = fp16(value * (row.denseScale / 16.f));
      }
    }
  }
}

// Round the scaled FP32 sum once. gfx906 can also select a separate
// FP32 multiply and FP16 conversion, which rounds twice near half-way values.
__device__ __forceinline__ float scaled_half(float value, float scale) {
  uint32_t result;
  asm("v_fma_mixlo_f16 %0,%1,%2,0" : "=v"(result) : "v"(value), "v"(scale));
  return __half2float(__ushort_as_half(uint16_t(result)));
}
// A workgroup shares two A8 vectors per G32 group and verifier position.
template <int Width, int K>
__device__ __forceinline__ void stage_dense_rows(uint4 *groups, const Row *rows, int count) {
  for (int i = threadIdx.x; i < Width * (K / 16); i += 256) {
    int t = i / (K / 16), vector = i % (K / 16);
    int slot = ((vector / 2) * Width + t) * 2 + vector % 2;
    groups[slot] = reinterpret_cast<const uint4 *>(rows[min(t, count - 1)].denseInput)[vector];
  }
  __syncthreads();
}
// Use the K dimension to fill the machine for narrow verifier matrices.
// Each workgroup computes Columns outputs for Width consecutive tokens.
enum class DenseOutput { Projection, Winner, ControlActivation };
template <int Width, int Columns, bool Listed = false, DenseOutput Output = DenseOutput::Projection, int GroupOffset = 0,
          int LocalParts = Columns == 64 ? 2 : 1, int StagedK = (LocalParts == 2 || (Output == DenseOutput::Winner && Width != 2)) ? D : 0>
__device__ __noinline__ void dense_short(const uint8_t *w, Row *r, float *out, int k, int m, int n, int stride,
                                        const int *selected = nullptr) {
  // A verifier block has up to eight rows. One lane tracks one vocabulary column per row.
  constexpr bool Greedy = Output == DenseOutput::Winner;
  static_assert(Output != DenseOutput::ControlActivation || (!Listed && Columns == 4));
  static_assert(!Greedy || ((Columns == 32 || (Columns == 64 && Width == 2)) && Width <= 8 && !Listed));
  float best = -INFINITY;
  int winner = Vocab;
  constexpr int Parts = 256 / Columns;
  const int groups = k / 32, tiles = m / Columns;
  int lid = threadIdx.x, part = lid / Columns, ch = lid % Columns;
  auto partial = reinterpret_cast<float(*)[Width][Columns]>(workgroup_scratch());
  constexpr int waveParts = 64 / Columns;
  auto inputGroups = reinterpret_cast<uint4 *>(workgroup_scratch() + 4 * Width * Columns);
  if constexpr (StagedK != 0) {
    static_assert(4 * Width * Columns * sizeof(float) + Width * StagedK <= 32768);
    stage_dense_rows<Width, StagedK>(inputGroups, r, n);
  }
  int first = blockIdx.x;
  if constexpr (GroupOffset != 0)
    if (gridDim.x == 120)
      first = (first + GroupOffset) % 120;
  for (int job = first; job < ((n + Width - 1) / Width) * tiles; job += gridDim.x) {
    const int t0 = job / tiles * Width, c = job % tiles * Columns + ch;
    // Listed vocabulary panels contain consecutive rows. The output stays compact.
    const int weightColumn = Listed ? draftPanelSize * selected[c / draftPanelSize] + c % draftPanelSize : c;
    const uint8_t *panel = w + size_t(weightColumn / 64) * groups * 1152;
    // A wider panel keeps the original K stripes in separate accumulators.
    // Combine the far stripes first to preserve the wave reduction order.
    float acc[LocalParts][Width] = {};
    int startGroup = (part / waveParts) * LocalParts * waveParts + part % waveParts;
    for (int firstGroup = startGroup; firstGroup < groups; firstGroup += Parts * LocalParts) {
#pragma unroll
      for (int neighbor = 0; neighbor < LocalParts; neighbor++) {
        int g = firstGroup + neighbor * waveParts;
        const auto *p = panel + g * 1152;
        uint4 wt = reinterpret_cast<const uint4 *>(p + 128)[c % 64];
        uint32_t words[4] = {wt.x, wt.y, wt.z, wt.w};
        float scale = __half2float(reinterpret_cast<const H *>(p)[c % 64]);
#pragma unroll
        for (int t = 0; t < Width; t++) {
          const uint4 *x;
          if constexpr (StagedK != 0)
            x = inputGroups + (g * Width + t) * 2;
          else
            x = reinterpret_cast<const uint4 *>(r[min(t0 + t, n - 1)].denseInput + 32 * g);
          uint4 a = x[0], b = x[1];
          uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
          int dot = 0;
#pragma unroll
          for (int j = 0; j < 4; j++) {
            dot = __builtin_amdgcn_sdot4((words[j] << 4) & 0xf0f0f0f0u, v[2 * j], dot, false);
            dot = __builtin_amdgcn_sdot4(words[j] & 0xf0f0f0f0u, v[2 * j + 1], dot, false);
          }
          acc[neighbor][t] = fmaf(float(dot), scale, acc[neighbor][t]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < Width; t++) {
      float v = acc[0][t];
      if constexpr (LocalParts == 2)
        v += acc[1][t];
#pragma unroll
      for (int shift = 32; shift >= Columns; shift /= 2)
        v += __shfl_down(v, shift);
      if (lane() < Columns)
        partial[lid / 64][t][ch] = v;
    }
    __syncthreads();
    for (int i = lid; i < Width * Columns; i += 256) {
      int t = i / Columns, col = i % Columns;
      if (t0 + t < n) {
        float sum = (partial[0][t][col] + partial[1][t][col]) + (partial[2][t][col] + partial[3][t][col]);
        float scale = r[t0 + t].denseScale / 16.f;
        int output = job % tiles * Columns + col;
        if constexpr (Greedy) {
          float value = sum * scale;
          if (value > best) {
            best = value;
            winner = output;
          }
        } else if constexpr (Output == DenseOutput::ControlActivation) {
          float down = scaled_half(sum, scale);
          reinterpret_cast<H *>(r[t0 + t].mix)[output] = H(silu(.25f * down));
        } else if (stride)
          out[(t0 + t) * stride + output] = sum * scale;
        else
          row(out, t0 + t)[output] = scaled_half(sum, scale);
      }
    }
    __syncthreads();
  }
  if constexpr (Greedy) {
    for (int shift = Columns / 2; shift; shift /= 2) {
      float other = __shfl_down(best, shift, Columns);
      int id = __shfl_down(winner, shift, Columns);
      if (other > best || (other == best && id < winner)) {
        best = other;
        winner = id;
      }
    }
    int t = lid / Columns;
    if (lid % Columns == 0 && t < n) {
      r[t].a[blockIdx.x] = best;
      r[t].b[blockIdx.x] = float(winner);
    }
  }
}
template <int Width>
__device__ void dense_verify(const uint8_t *w, Row *r, float *out, int k, int m, int n, int stride) {
  if (m <= 640)
    dense_short<Width, 4>(w, r, out, k, m, n, stride);
  else if (m <= 4096)
    dense_short<Width, 16>(w, r, out, k, m, n, stride);
  else
    dense_short<Width, 32>(w, r, out, k, m, n, stride);
}
// A wave computes one W4 projection panel. Keep the same K
// partitions and four-way reduction as the workgroup verifier.
template <int Width, int Columns, int K = D>
__device__ __forceinline__ void dense_wave_columns(const H *weight, const uint4 *groupsInput, Row *rows,
                                                  float *out, int panel) {
  constexpr int groups = K / 32, parts = 64 / Columns;
  int col = panel * Columns + lane() % Columns;
  auto base = dense_bytes(weight) + size_t(col / 64) * groups * 1152;
  float acc[Width] = {};
#pragma unroll 2
  for (int g = lane() / Columns; g < groups; g += parts) {
    const auto *p = base + g * 1152;
    uint4 packed = reinterpret_cast<const uint4 *>(p + 128)[col % 64];
    uint32_t weights[] = {packed.x, packed.y, packed.z, packed.w};
    float scale = __half2float(reinterpret_cast<const H *>(p)[col % 64]);
#pragma unroll
    for (int t = 0; t < Width; t++) {
      const uint4 *input = groupsInput + (g * Width + t) * 2;
      uint4 lo = input[0], hi = input[1];
      uint32_t activations[] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
      int dot = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        dot = __builtin_amdgcn_sdot4((weights[j] << 4) & 0xf0f0f0f0u, activations[2 * j], dot, false);
        dot = __builtin_amdgcn_sdot4(weights[j] & 0xf0f0f0f0u, activations[2 * j + 1], dot, false);
      }
      acc[t] = fmaf(float(dot), scale, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < Width; t++) {
    float value = acc[t];
#pragma unroll
    for (int shift = 8; shift >= Columns; shift /= 2)
      value += __shfl_down(value, shift, 16);
    value += __shfl_down(value, 16);
    value += __shfl_down(value, 32);
    if (lane() < Columns) {
      float scale = rows[t].denseScale / 16.f;
      row(out, t)[col] = scaled_half(value, scale);
    }
  }
}
template <int Width> __device__ __noinline__ void gdn_verify_input(const Layer &layer, Row *rows) {
  constexpr int qkvPanels = 8192 / 8, zPanels = 4096 / 4;
  // All QKV and Z panels use the same A8 rows. Keep the two vectors of
  // each G32 group together for every verifier position.
  static_assert(Width * D <= 32768);
  auto groupsInput = reinterpret_cast<uint4 *>(workgroup_scratch());
  stage_dense_rows<Width, D>(groupsInput, rows, Width);
  int first = wave();
  if constexpr (Width == 3)
    if (gridDim.x == 120)
      first = (first + 128) % 480;
  for (int job = first; job < qkvPanels + zPanels; job += waves()) {
    if (job < qkvPanels)
      dense_wave_columns<Width, 8>(layer.w[GQKV], groupsInput, rows, rows->a, job);
    else
      dense_wave_columns<Width, 4>(layer.w[GZ], groupsInput, rows, rows->b, job - qkvPanels);
  }
}
// QSA and GDN both project 4,096 gated channels back to the model width.
template <int Width>
__device__ __forceinline__ void verifier_output_projection(const H *weight, Row *rows) {
  if constexpr (Width == 8) {
    // Eight A8 rows fill the LDS. Reduce each panel inside a wave.
    auto groups = reinterpret_cast<uint4 *>(workgroup_scratch());
    stage_dense_rows<8, 4096>(groups, rows, 8);
    for (int panel = wave(); panel < D / 4; panel += waves())
      dense_wave_columns<8, 4, 4096>(weight, groups, rows, rows->result, panel);
  } else {
    dense_short<Width, 16, false, DenseOutput::Projection, 0, 1, 4096>(
        dense_bytes(weight), rows, rows->result, 4096, D, Width, 0);
  }
}
struct DenseOperands {
  Row *rows;
  float *dst;
  __device__ const int8_t *input(int i) const { return rows[i].denseInput; }
  __device__ float *output(int i) const { return row(dst, i); }
  __device__ float scale(int i) const { return rows[i].denseScale; }
};
struct ProjectedOperands {
  Row *rows;
  int offset;
  __device__ const int8_t *input(int i) const { return rows[i].denseInput; }
  __device__ H *output(int i) const { return rows[i].projectedGDN + offset; }
  __device__ float scale(int i) const { return rows[i].denseScale; }
};
struct ProjectedTileOperands {
  Row *rows;
  __device__ const int8_t *input(int i) const { return rows[i].denseInput; }
  __device__ H *output(int i) const { return reinterpret_cast<H *>(workgroup_scratch()) + i * 128; }
  __device__ float scale(int i) const { return rows[i].denseScale; }
};

// Save the four boundary outputs' inputs and the three inputs needed by the next tile.
__device__ __noinline__ void convolve_gdn_interior(const Layer &layer, Run &run, int first, int head) {
  auto tile = reinterpret_cast<const H *>(workgroup_scratch());
  int lid = threadIdx.x;
  if (lid < 7 * 16) {
    int t = lid / 16, vector = lid % 16;
    if (t >= 4)
      t += 57;
    reinterpret_cast<uint4 *>(run.r[first + t].projectedGDN)[head * 16 + vector] =
        reinterpret_cast<const uint4 *>(tile)[t * 16 + vector];
  }
  for (int t = 4 + 4 * (lid / 64); t < 64; t += 16)
    pack_gdn_head<true, true>(layer, run, nullptr, first + t, head, tile, first);
}

// QKV and Z share the A8 input. Store their rounded results in convolution order.
template <bool Convolve = false>
__device__ __noinline__ void project_w4_input(const Layer &layer, Run &run) {
  constexpr int rows = 64, columns = 128, panels = (8192 + 4096) / columns;
  // Four nearby row tiles share a weight panel in L2.
  constexpr int group = 4;
  int rowTiles = (run.count + rows - 1) / rows;
  for (int job = blockIdx.x; job < rowTiles * panels; job += gridDim.x) {
    int first = job / (group * panels) * group;
    int local = job % (group * panels);
    int active = min(group, rowTiles - first);
    int t = (first + local % active) * rows;
    int col = (local / active) * columns;
    int offset = col < 8192 ? col : col - 8192;
    auto w = dense_bytes(layer.w[col < 8192 ? GQKV : GZ]) + size_t(offset / 64) * (D / 32) * 1152;
    if constexpr (Convolve) {
      if (col < 8192) {
        w4_tile<rows, columns, false, true>(w, D, ProjectedTileOperands{run.r + t}, rows);
        __syncthreads();
        convolve_gdn_interior(layer, run, t, col / columns);
        __syncthreads();
        continue;
      }
    }
    w4_tile<rows, columns, false, true>(w, D, ProjectedOperands{run.r + t, col}, min(rows, run.count - t));
  }
}
template <int Rows, int Cols>
__device__ __forceinline__ void dense_tile(const uint8_t *w, Row *r, float *out, int k, int used, int panel) {
  int col = panel * Cols;
  w4_tile<Rows, Cols, false, Rows == 64>(w + size_t(col / 64) * (k / 32) * 1152, k, DenseOperands{r, out + col}, used);
}

// The residual up projection produces four control values per feature.
struct ControlMixOperands {
  Row *rows;
  int first;

  __device__ const int8_t *input(int i) const { return rows[i].denseInput; }
  __device__ float scale(int i) const { return rows[i].denseScale; }
  __device__ void store(int i, int offset, const float (&controls)[8], float sc) const {
    Row &v = rows[i];
    int k = first + offset;
    float x = 0, y = 0;
#pragma unroll
    for (int stream = 0; stream < 4; stream++) {
      auto norm = __half22float2(*reinterpret_cast<const __half2 *>(v.controlNorm + stream * D + k));
      x += norm.x * sig(fp16(controls[2 * stream] * sc));
      y += norm.y * sig(fp16(controls[2 * stream + 1] * sc));
    }
    // The next W4 projection quantizes this packed FP16 input.
    v.panelInput[k / 2] = halfPair(fp16(x * .25f), fp16(y * .25f));
  }
};

__device__ __noinline__ void w4_control_mix(const H *weights, Row *rows, int n) {
  constexpr int tileRows = 64, tileFeatures = 32, panels = D / tileFeatures;
  for (int job = blockIdx.x; job < ((n + tileRows - 1) / tileRows) * panels; job += gridDim.x) {
    int t = job / panels * tileRows, first = (job % panels) * tileFeatures;
    w4_tile<tileRows, 128, true, true>(dense_bytes(weights), 256, ControlMixOperands{rows + t, first}, min(tileRows, n - t));
  }
}

template <int Cols>
__device__ __noinline__ void dense_long(const uint8_t *w, Row *r, float *out, int k, int m, int n) {
  constexpr int Rows = 64;
  const int panels = m / Cols;
  constexpr int group = 4;
  int rowTiles = (n + Rows - 1) / Rows;
  for (int job = blockIdx.x; job < rowTiles * panels; job += gridDim.x) {
    int first = job / (group * panels) * group;
    int local = job % (group * panels);
    int active = min(group, rowTiles - first);
    int t = (first + local % active) * Rows;
    dense_tile<Rows, Cols>(w, r + t, row(out, t), k, min(Rows, n - t), local / active);
  }
}
__device__ void dense_project(const H *w, Row *r, float *out, int k, int m, int n, int stride = 0,
                             int firstPanel = 0) {
  const uint8_t *weights = dense_bytes(w) + size_t(firstPanel) * (k / 32) * 1152;
  if (m < 64)
    dense_narrow(weights, r, out, k, m, n);
  else if (n >= 16 && !stride) {
    if (n >= 256 && m >= 2048)
      dense_long<128>(weights, r, out, k, m, n);
    else
      dense_long<64>(weights, r, out, k, m, n);
  } else if (n == 1)
    dense_verify<1>(weights, r, out, k, m, n, stride);
  else if (n <= 4)
    dense_verify<verifier_width(4)>(weights, r, out, k, m, n, stride);
  else
    dense_verify<verifier_width(8)>(weights, r, out, k, m, n, stride);
}
template <int K, int M>
__device__ void target_projection(const H *w, Row *r, const uint32_t *x, float *out, int n) {
  if (dense_w4(w))
    dense_project(w, r, out, K, M, n);
  else if constexpr (M < 64)
    small_projection<K, M>(w, x, out, n);
  else
    linear_panel<K, M>(w, x, out, n);
}
} // namespace q4
