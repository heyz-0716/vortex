#include <hip/hip_runtime.h>
#include "common.h"

__global__ void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto src0 = reinterpret_cast<TYPE*>(arg->src0_addr);
  auto src1 = reinterpret_cast<TYPE*>(arg->src1_addr);
  auto dst  = reinterpret_cast<TYPE*>(arg->dst_addr);
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= arg->num_points) {
    return;
  }
  dst[idx] = src0[idx] + src1[idx];
}
