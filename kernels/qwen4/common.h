#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
namespace q4 {
using H = __half;
constexpr int D = 2048;
constexpr int Vocab = 248320;
constexpr int NW = 4; // four wave64s per workgroup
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
  float res[8192], norm[8192], mix[8192], lo[256], inject[4], x[D], result[D];
  float a[8192], b[4096], c[4096], y[4096], alpha[32], beta[32], idx[640];
  float route[256], ew[8], sharedGate, sg[512], su[512], so[D];
  int ids[8];
  union {
    struct {
      float gu[8 * 1024], mid[8 * 512], expert[8 * D];
    };
    float partial[16 * 6 * 258];
  };
  float xScale, midScale[8];
  alignas(16) int8_t qx[D], qm[8 * 512];
  float aux[5 * D];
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
  int start, count, capacity, scoreStride;
  int first, end, logitFrom;
};
__device__ int lane() { return threadIdx.x & 63; }
__device__ int wave() { return blockIdx.x * NW + (threadIdx.x >> 6); }
__device__ int waves() { return gridDim.x * NW; }
__device__ int tid() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ int nt() { return gridDim.x * blockDim.x; }
__device__ float sum(float x) {
  for (int s = 32; s; s >>= 1)
    x += __shfl_down(x, s);
  return __shfl(x, 0);
}
__device__ float maxval(float x) {
  for (int s = 32; s; s >>= 1)
    x = fmaxf(x, __shfl_down(x, s));
  return __shfl(x, 0);
}
__device__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float silu(float x) { return x * sig(x); }
__device__ float fp16(float x) { return __half2float(__float2half(x)); }
__device__ void sync(uint32_t *flags, uint32_t &epoch) {
  __syncthreads();
  if (!threadIdx.x) {
    if (__hip_atomic_fetch_add(flags, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
      __hip_atomic_store(flags, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(flags + 1, epoch + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else
      while (__hip_atomic_load(flags + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == epoch)
        __builtin_amdgcn_s_sleep(1);
  }
  ++epoch;
  __syncthreads();
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
}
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
__device__ float dot(const H *w, const float *x, int n) {
  if (n >= 512) {
    float a = 0, b = 0, c = 0, d = 0;
    for (int k = lane(); k < n / 8; k += 64) {
      uint4 weights = reinterpret_cast<const uint4 *>(w)[k];
      const float *v = x + k * 8;
      a = dot2(weights.x, halfPair(v[0], v[1]), a);
      b = dot2(weights.y, halfPair(v[2], v[3]), b);
      c = dot2(weights.z, halfPair(v[4], v[5]), c);
      d = dot2(weights.w, halfPair(v[6], v[7]), d);
    }
    return sum((a + b) + (c + d));
  }
  float acc = 0;
  for (int k = lane() * 2; k < n; k += 128)
    acc = dot2(*reinterpret_cast<const uint32_t *>(w + k), halfPair(x[k], x[k + 1]), acc);
  return sum(acc);
}
// One tile reuses each weight across sixteen tokens. The padded strides avoid
// LDS bank conflicts as waves change from loading K to reading the output axes.
__device__ void linear_tile(const H *w, float *x, float *out, int n, int m, int rows) {
  __shared__ uint32_t weights[32][65], inputs[32][33];
  int lid = threadIdx.x, lx = lid % 16, ly = lid / 16;
  int cols = (m + 63) / 64;
  for (int tile = blockIdx.x; tile < cols * ((rows + 31) / 32); tile += gridDim.x) {
    int c0 = 64 * (tile % cols), t0 = 32 * (tile / cols);
    float a[2][4] = {};
    for (int k0 = 0; k0 < n; k0 += 64) {
      for (int j = lid; j < 64 * 32; j += 256) {
        int c = j / 32, k = j % 32;
        weights[k][c] =
            c0 + c < m ? *reinterpret_cast<const uint32_t *>(w + size_t(c0 + c) * n + k0 + k * 2) : 0;
      }
      for (int j = lid; j < 32 * 32; j += 256) {
        int t = j / 32, k = j % 32;
        float *v = row(x, t0 + t) + k0 + k * 2;
        inputs[k][t] = t0 + t < rows ? halfPair(v[0], v[1]) : 0;
      }
      __syncthreads();
#pragma unroll 8
      for (int k = 0; k < 32; k++) {
        uint32_t v0 = inputs[k][ly], v1 = inputs[k][ly + 16];
#pragma unroll
        for (int c = 0; c < 4; c++) {
          uint32_t v = weights[k][lx + 16 * c];
          a[0][c] = dot2(v, v0, a[0][c]);
          a[1][c] = dot2(v, v1, a[1][c]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < 2; t++)
      if (t0 + ly + 16 * t < rows) {
        float *dst = row(out, t0 + ly + 16 * t);
#pragma unroll
        for (int c = 0; c < 4; c++)
          if (c0 + lx + 16 * c < m)
            dst[c0 + lx + 16 * c] = fp16(a[t][c]);
      }
  }
}
template <int Width> __device__ void linear_short(const H *w, float *x, float *out, int n, int m, int rows) {
  for (int j = wave(); j < m; j += waves()) {
    float a[Width] = {};
    if(n>=512){
      for(int k=lane();k<n/8;k+=64){
        uint4 v=reinterpret_cast<const uint4*>(w+size_t(j)*n)[k];
        #pragma unroll
        for(int t=0;t<Width;t++)if(t<rows){
          float*p=row(x,t)+8*k;
          a[t]=dot2(v.x,halfPair(p[0],p[1]),a[t]);a[t]=dot2(v.y,halfPair(p[2],p[3]),a[t]);
          a[t]=dot2(v.z,halfPair(p[4],p[5]),a[t]);a[t]=dot2(v.w,halfPair(p[6],p[7]),a[t]);
        }
      }
    }else{
      for(int k=2*lane();k<n;k+=128){
        uint32_t v=*reinterpret_cast<const uint32_t*>(w+size_t(j)*n+k);
        #pragma unroll
        for(int t=0;t<Width;t++)if(t<rows){float*p=row(x,t)+k;a[t]=dot2(v,halfPair(p[0],p[1]),a[t]);}
      }
    }
#pragma unroll
    for (int t = 0; t < Width; t++)
      if (t < rows) {
        float v = sum(a[t]);
        if (!lane())
          row(out, t)[j] = fp16(v);
      }
  }
}
__device__ void linear(const H *w, float *x, float *out, int n, int m, int rows) {
  if (rows >= 16 && m >= 128) {
    linear_tile(w, x, out, n, m, rows);
    return;
  }
  if(rows==1 && m>=256){linear_short<1>(w,x,out,n,m,rows);return;}
  if (rows >= 2 && rows <= 8 && m >= 256) {
    linear_short<8>(w, x, out, n, m, rows);
    return;
  }
  for (int i = wave(); i < m * rows; i += waves()) {
    int t = i / m, j = i % m;
    float v = dot(w + size_t(j) * n, row(x, t), n);
    if (lane() == 0)
      row(out, t)[j] = fp16(v);
  }
}
__device__ void norm(float *x, float *out, const H *w, int d, int groups, int rows, bool bias = true) {
  for (int i = wave(); i < rows * groups; i += waves()) {
    int g = i % groups;
    float *src = row(x, i / groups) + g * d, *dst = row(out, i / groups) + g * d;
    float a = 0;
    for (int j = lane(); j < d; j += 64)
      a = fmaf(src[j], src[j], a);
    float s = rsqrtf(sum(a) / d + 1e-6f);
    for (int j = lane(); j < d; j += 64)
      dst[j] = fp16(src[j] * s * ((bias ? 1.f : 0.f) + __half2float(w[g * d + j])));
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
// Expand four adjacent signed nibbles into the four signed byte lanes of DOT4.
__device__ uint32_t unpack4(uint16_t x) {
  uint32_t bytes = (x & 15u) | ((x & 0xf0u) << 4) | ((x & 0xf00u) << 8) | ((x & 0xf000u) << 12);
  return bytes | ((bytes & 0x08080808u) * 30u);
}
__device__ float w4dot(const uint8_t *w, const int8_t *x, float scale, int n) {
  float acc = 0;
  int part = lane() % 4;
  for (int g = lane() / 4; g < n / 32; g += 16) {
    const uint8_t *p = w + 18 * g;
    float s = __half2float(*reinterpret_cast<const H *>(p));
    const uint16_t *codes = reinterpret_cast<const uint16_t *>(p + 2) + 2 * part;
    const uint32_t *acts = reinterpret_cast<const uint32_t *>(x + 32 * g) + 2 * part;
    int prod = 0;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      uint32_t b = unpack4(codes[i]);
      asm("v_dot4_i32_i8 %0,%1,%2,%0" : "+v"(prod) : "v"(b), "v"(acts[i]));
    }
    acc = fmaf(s, float(prod), acc);
  }
  return sum(acc) * scale;
}
} // namespace q4
