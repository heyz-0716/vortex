#include <hip/hip_runtime.h>
#include "common.h"
#include <math.h>

__global__ void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto src = reinterpret_cast<TYPE*>(arg->src_addr);
  auto dst = reinterpret_cast<TYPE*>(arg->dst_addr);
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= arg->num_points) {
    return;
  }
  float x = (float)src[idx];
  dst[idx] = (TYPE)(x / (1.0f + expf(-x)));
}
