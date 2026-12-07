#include <hip/hip_runtime.h>
#include <stdint.h>

namespace ops {
constexpr int THREADS = 256;

__global__ __launch_bounds__(THREADS) void blit(const char* src, char* dst, int64_t bytes) {
  const int64_t off = (int64_t)blockIdx.x * 4096 + threadIdx.x * 16;
  if (off >= bytes) return;
  if ((((uintptr_t)src | (uintptr_t)dst) & 15) == 0 && bytes - off >= 16) {
    *reinterpret_cast<uint4*>(dst + off) = *reinterpret_cast<const uint4*>(src + off);
    return;
  }
  for (int i = 0; i < 16 && i < bytes - off; ++i)
    dst[off + i] = src[off + i];
}
}  // namespace ops
