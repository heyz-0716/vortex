#ifndef HIP_RUNTIME_H
#define HIP_RUNTIME_H

#include <hip/hip_runtime_api.h>

#ifdef __cplusplus

struct dim3 {
  unsigned int x, y, z;
  dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
    : x(vx), y(vy), z(vz) {}
};

inline hipError_t hipLaunchKernelBlob(hipFunction_t f, dim3 grid, dim3 block,
                                      const void* args, size_t args_size,
                                      hipStream_t stream = hipStreamDefault,
                                      unsigned int shared_mem = 0) {
  size_t sz = args_size;
  void* extra[] = {
    HIP_LAUNCH_PARAM_BUFFER_POINTER, const_cast<void*>(args),
    HIP_LAUNCH_PARAM_BUFFER_SIZE,    &sz,
    HIP_LAUNCH_PARAM_END
  };
  return hipModuleLaunchKernel(f, grid.x, grid.y, grid.z,
                               block.x, block.y, block.z,
                               shared_mem, stream, nullptr, extra);
}

#endif

#ifdef __VORTEX__
#include <vx_spawn2.h>
#ifndef __global__
#define __global__ __kernel
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __forceinline__
#define __forceinline__ inline __attribute__((always_inline))
#endif
#endif

#endif
