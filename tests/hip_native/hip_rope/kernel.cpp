#include <hip/hip_runtime.h>
#include "common.h"

__global__ void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto src = reinterpret_cast<TYPE*>(arg->src_addr);
  auto cos = reinterpret_cast<TYPE*>(arg->cos_addr);
  auto sin = reinterpret_cast<TYPE*>(arg->sin_addr);
  auto dst = reinterpret_cast<TYPE*>(arg->dst_addr);
  uint32_t token = blockIdx.x * blockDim.x + threadIdx.x;
  if (token >= arg->seq) {
    return;
  }
  uint32_t dim = arg->dim;
  uint32_t half = dim / 2;
  uint32_t off  = token * dim;
  uint32_t toff = token * half;
  for (uint32_t i = 0; i < half; ++i) {
    float x0 = (float)src[off + 2 * i];
    float x1 = (float)src[off + 2 * i + 1];
    float c  = (float)cos[toff + i];
    float s  = (float)sin[toff + i];
    dst[off + 2 * i]     = (TYPE)(x0 * c - x1 * s);
    dst[off + 2 * i + 1] = (TYPE)(x0 * s + x1 * c);
  }
}
