#include <hip/hip_runtime.h>
#include "common.h"
#include <math.h>

__global__ void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto src = reinterpret_cast<TYPE*>(arg->src_addr);
  auto w   = reinterpret_cast<TYPE*>(arg->w_addr);
  auto dst = reinterpret_cast<TYPE*>(arg->dst_addr);
  uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= arg->rows) {
    return;
  }
  uint32_t cols = arg->cols;
  uint32_t off  = row * cols;
  float ss = 0.0f;
  for (uint32_t i = 0; i < cols; ++i) {
    float v = (float)src[off + i];
    ss += v * v;
  }
  float inv = 1.0f / sqrtf(ss / (float)cols + arg->eps);
  for (uint32_t i = 0; i < cols; ++i) {
    dst[off + i] = (TYPE)((float)src[off + i] * inv * (float)w[i]);
  }
}
