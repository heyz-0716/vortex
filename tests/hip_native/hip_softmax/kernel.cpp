#include <hip/hip_runtime.h>
#include "common.h"
#include <math.h>

__global__ void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto src = reinterpret_cast<TYPE*>(arg->src_addr);
  auto dst = reinterpret_cast<TYPE*>(arg->dst_addr);
  uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= arg->num_rows) {
    return;
  }
  uint32_t cols = arg->num_cols;
  uint32_t off  = row * cols;

  float maxv = src[off];
  for (uint32_t i = 1; i < cols; ++i) {
    float v = (float)src[off + i];
    if (v > maxv) {
      maxv = v;
    }
  }
  float sum = 0.0f;
  for (uint32_t i = 0; i < cols; ++i) {
    float e = expf((float)src[off + i] - maxv);
    dst[off + i] = (TYPE)e;
    sum += e;
  }
  float inv = 1.0f / sum;
  for (uint32_t i = 0; i < cols; ++i) {
    dst[off + i] = (TYPE)((float)dst[off + i] * inv);
  }
}
