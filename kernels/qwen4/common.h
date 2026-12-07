#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
namespace q4 {
using H = __half;
// Weight and KV group scales are resident in VRAM. Keep the global address
// space on gfx906 when fetching their FP16 encodings.
using GlobalScale = const uint16_t __attribute__((address_space(1)));
__device__ __forceinline__ GlobalScale *global_scales(const void *p) {
  return reinterpret_cast<GlobalScale *>(uintptr_t(p));
}
constexpr int D = 2048;
constexpr int Vocab = 248320;
constexpr int draftPanelSize = 256;
constexpr int draftPanelOffset = 80 + 4 * 7 * 16;
static_assert(draftPanelSize % 64 == 0 && Vocab % draftPanelSize == 0);
// Consecutive 64-channel expert panels read the same G32 group together.
constexpr int expertPanels = 8;
constexpr int expertPadding = 128;
__device__ __forceinline__ size_t expert_panel_base(int panel, int groups, int expert) {
  return (size_t(panel / expertPanels) * groups * expertPanels + panel % expertPanels) * 1152 + size_t(expert) * expertPadding;
}
constexpr int NW = 4; // four wave64s per workgroup
// Fixed-width verifier code objects use the same target source and ABI.
__device__ __forceinline__ void verifier_rows(int rows) {
#ifdef QWEN4_VERIFY_ROWS
  __builtin_assume(rows == QWEN4_VERIFY_ROWS);
#endif
}
// A fixed verifier has exactly this many rows in its projections and output head.
constexpr int verifier_width(int fallback) {
#if defined(QWEN4_VERIFY_ROWS) && QWEN4_VERIFY_ROWS != 4 && QWEN4_VERIFY_ROWS != 8
  return QWEN4_VERIFY_ROWS;
#else
  return fallback;
#endif
}
enum Field {
#define W(sym, name) sym,
#include "layer.def"
#undef W
  Fields
};
struct Layer {
  const H *w[Fields];
};
// Each request tile owns these rows. All long-lived tensors live outside the tile.
struct alignas(16) Row {
  union {
    H res[4 * D];
    float draftResidual[D];
  };
  float lo[256], inject[4];
  union {
    float x[D];
    // The draft consumes its input before it writes keys and values.
    struct {
      float draftKey[256], draftValue[256];
    };
  };
  float result[D];
  union {
    float a[8192];
    H projectedGDN[8192 + 4096];
    struct {
      float sg[512], su[512], so[D];
    };
  };
  float alpha[32], beta[32], idx[640];
  float route[256], ew[8], sharedGate;
  alignas(16) int ids[8];
  // Residual mixing, routed experts, and attention reductions use disjoint phases.
  union {
    struct {
      union {
        float norm[8192];
        H controlNorm[8192];
      };
      float mix[8192];
    };
    struct {
      float gu[8 * 1024];
      union {
        float mid[8 * 512], b[4096];
      };
      float expert[8 * D];
    };
    struct {
      float partial[16 * 6 * 258];
      union {
        float c[4096], y[4096];
      };
    };
  };
  float midScale[8];
  alignas(16) int8_t qm[8 * 512];
  alignas(16) uint32_t aux[5 * D / 2];
  alignas(16) uint32_t panelInput[6144 / 2];
  // Dynamic A8 codes are shared by all dense projections of one activation.
  alignas(16) int8_t denseInput[4 * D];
  float denseScale;
};
struct QCache {
  int8_t *kv;
  H *scales, *index;
  float *tail;
};
struct Cache {
  H *gdn, *conv, *ple;
  QCache q[10];
};
struct Target {
  Layer layers[40], finalMix;
  const H *head;
};
// The verifier saves low-rank GDN updates and short-ring inputs for up to eight
// positions. A rejection can restore any admitted prefix without another model pass.
struct VerifyRow {
  float key[30][2048], delta[30][4096], alpha[30][32];
  H conv[30][8192], ple[8192];
  float tail[10][128];
};
struct Run {
  Target *target;
  Cache *cache;
  Row *r;
  uint32_t *barrier;
  const H *emb;
  const uint16_t *pleRows;
  float *logits, *scores;
  int *selected;
  uint64_t *ticks;
  VerifyRow *verify;
  int *winners;
  uint8_t *routes;
  int start, count, capacity, scoreStride;
  int first, end, logitFrom, auxFrom;
  const H *priorState; // Live recurrent allocation on entry to a verification block.
};
// Each phase has exclusive use of this workgroup storage. The verifier can stage eight
// full-width vocabulary inputs. Sharing it permits two resident blocks.
__device__ uint32_t *workgroup_scratch() {
  __shared__ __align__(16) uint32_t storage[8192];
  return storage;
}
__device__ int lane() { return threadIdx.x & 63; }
__device__ int wave() { return blockIdx.x * NW + (threadIdx.x >> 6); }
__device__ int waves() { return gridDim.x * NW; }
__device__ int tid() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ int nt() { return gridDim.x * blockDim.x; }
__device__ void mark_stage(Run &run, int layer, int stage) {
  if (run.ticks && !tid())
    run.ticks[240 + 4 * layer + stage] = __builtin_amdgcn_s_memrealtime();
}
// gfx906 DPP moves values between lanes of a 16-lane row. The shifts
// keep the original reduction order. The final swizzle selects its last lane.
template <int Control> __device__ __forceinline__ float lane_move(float x) {
  return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), Control, 15, 15, true));
}
__device__ float last_in_row(float x) {
  return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(x), 0x1f0));
}
__device__ float row_sum(float x) {
  x += lane_move<0x118>(x);
  x += lane_move<0x114>(x);
  x += lane_move<0x112>(x);
  x += lane_move<0x111>(x);
  return last_in_row(x);
}
__device__ float sum(float x) {
  x += __shfl_down(x, 32);
  x += __shfl_down(x, 16);
  x += lane_move<0x108>(x);
  x += lane_move<0x104>(x);
  x += lane_move<0x102>(x);
  x += lane_move<0x101>(x);
  return __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(x)));
}
__device__ float maxval(float x) {
  x = fmaxf(x, __shfl_down(x, 32));
  x = fmaxf(x, __shfl_down(x, 16));
  x = fmaxf(x, lane_move<0x108>(x));
  x = fmaxf(x, lane_move<0x104>(x));
  x = fmaxf(x, lane_move<0x102>(x));
  x = fmaxf(x, lane_move<0x101>(x));
  return __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(x)));
}
__device__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float silu(float x) { return x * sig(x); }
__device__ float fp16(float x) { return __half2float(__float2half(x)); }
#ifdef QWEN4_GWS
// One wave per resident workgroup arrives at the queue's hardware barrier.
__device__ uint32_t initial_epoch(uint32_t *) { return 0; }
__device__ void sync(uint32_t *, uint32_t &) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __syncthreads();
  if (threadIdx.x < 64)
    __builtin_amdgcn_ds_gws_barrier(int(gridDim.x) - 1, 0);
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}
#else
// Every resident block publishes its own sequence. Checking the flags in
// parallel avoids making all CUs increment the same atomic counter. Each
// launch starts from its own saved slot. The draft and target own separate pages.
__device__ uint32_t initial_epoch(uint32_t *flags) {
  return __hip_atomic_load(flags + blockIdx.x, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ void sync(uint32_t *flags, uint32_t &epoch) {
  __syncthreads();
  ++epoch;
  if (threadIdx.x < 64) {
    int l = threadIdx.x;
    if (!l)
      __hip_atomic_store(flags + blockIdx.x, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    for (;;) {
      bool ready = true;
      for (int b = l; b < gridDim.x; b += 64) {
        auto seen = __hip_atomic_load(flags + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        ready = ready && int32_t(seen - epoch) >= 0;
      }
      if (__all(ready))
        break;
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
}
#endif
template <class T> __device__ T *row(T *p, int t) { return (T *)((char *)p + size_t(t) * sizeof(Row)); }
__device__ uint32_t halfPair(float x, float y) {
  uint32_t packed;
  asm("v_cvt_pkrtz_f16_f32 %0,%1,%2" : "=v"(packed) : "v"(x), "v"(y));
  return packed;
}
__device__ float dot2(uint32_t w, uint32_t x, float a) {
  asm("v_dot2_f32_f16 %0,%1,%2,%0" : "+v"(a) : "v"(w), "v"(x));
  return a;
}
template <class T> __device__ void norm(T *x, float *out, const H *w, int d, int groups, int rows, bool bias = true,
                     uint32_t *packed = nullptr) {
  verifier_rows(rows);
  for (int i = wave(); i < rows * groups; i += waves()) {
    int g = i % groups;
    const T *src = row(x, i / groups) + g * d;
    float *dst = out ? row(out, i / groups) + g * d : nullptr;
    float a = 0;
    for (int j = lane(); j < d; j += 64)
      a = fmaf(float(src[j]), float(src[j]), a);
    float s = rsqrtf(sum(a) / d + 1e-6f);
    if (packed) {
      for (int k = lane() * 2; k < d; k += 128) {
        float v0 = fp16(float(src[k]) * s * ((bias ? 1.f : 0.f) + __half2float(w[g * d + k])));
        float v1 = fp16(float(src[k + 1]) * s * ((bias ? 1.f : 0.f) + __half2float(w[g * d + k + 1])));
        if (out) {
          dst[k] = v0;
          dst[k + 1] = v1;
        }
        row(packed, i / groups)[(g * d + k) / 2] = halfPair(v0, v1);
      }
    } else {
      for (int j = lane(); j < d; j += 64)
        dst[j] = fp16(float(src[j]) * s * ((bias ? 1.f : 0.f) + __half2float(w[g * d + j])));
    }
  }
}
__device__ void quant(const float *x, int8_t *y, float *scale, int d) {
  float m = 0;
  for (int j = lane(); j < d; j += 64)
    m = fmaxf(m, fabsf(x[j]));
  float s = maxval(m) / 127.f, inv = s ? 1.f / s : 0.f;
  if (!lane())
    *scale = s;
  for (int j = lane(); j < d; j += 64)
    y[j] = int8_t(rintf(fminf(127.f, fmaxf(-127.f, x[j] * inv))));
}
} // namespace q4
