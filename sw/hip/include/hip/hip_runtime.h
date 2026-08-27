// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef __HIP_RUNTIME_H__
#define __HIP_RUNTIME_H__

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  hipSuccess                 = 0,
  hipErrorInvalidValue       = 1,
  hipErrorOutOfMemory        = 2,
  hipErrorNotInitialized     = 3,
  hipErrorInvalidDevice      = 101,
  hipErrorInvalidDevicePointer = 17,
  hipErrorInvalidDeviceFunction = 98,
  hipErrorLaunchFailure      = 719,
  hipErrorUnknown            = 999
} hipError_t;

typedef enum {
  hipMemcpyHostToHost     = 0,
  hipMemcpyHostToDevice   = 1,
  hipMemcpyDeviceToHost   = 2,
  hipMemcpyDeviceToDevice = 3,
  hipMemcpyDefault        = 4
} hipMemcpyKind;

struct dim3 {
  uint32_t x, y, z;
#ifdef __cplusplus
  dim3(uint32_t vx = 1, uint32_t vy = 1, uint32_t vz = 1) : x(vx), y(vy), z(vz) {}
#endif
};

typedef struct ihipStream_t* hipStream_t;

typedef struct hipDeviceProp_t {
  char     name[256];
  size_t   totalGlobalMem;
  int      maxThreadsPerBlock;
  int      maxThreadsDim[3];
  int      maxGridSize[3];
  int      warpSize;
  int      multiProcessorCount;
  int      clockRate;
  int      major;
  int      minor;
} hipDeviceProp_t;

hipError_t hipMalloc(void** ptr, size_t size);
hipError_t hipFree(void* ptr);
hipError_t hipMemcpy(void* dst, const void* src, size_t size, hipMemcpyKind kind);
hipError_t hipMemset(void* dst, int value, size_t size);
hipError_t hipGetDevice(int* deviceId);
hipError_t hipGetDeviceProperties(hipDeviceProp_t* props, int deviceId);
hipError_t hipDeviceSynchronize(void);
const char* hipGetErrorString(hipError_t err);

#ifdef __cplusplus
} // extern "C"
#endif

#ifdef __cplusplus

hipError_t hipLaunchKernelByName(const char* name,
                                 dim3 grid,
                                 dim3 block,
                                 const void* args,
                                 size_t args_size,
                                 unsigned int sharedMemBytes,
                                 hipStream_t stream);

#ifndef VX_CFG_XLEN
#define VX_CFG_XLEN 32
#endif

#if VX_CFG_XLEN == 64
static constexpr size_t kHipVxPtrSize = 8;
#else
static constexpr size_t kHipVxPtrSize = 4;
#endif

inline void hipVxPackAlign(std::vector<uint8_t>& blob, size_t align) {
  while ((blob.size() % align) != 0) {
    blob.push_back(0);
  }
}

inline void hipVxPackBytes(std::vector<uint8_t>& blob, uint64_t value, size_t nbytes) {
  for (size_t i = 0; i < nbytes; ++i) {
    blob.push_back(static_cast<uint8_t>((value >> (8 * i)) & 0xffu));
  }
}

template <typename T>
inline void hipVxPackArg(std::vector<uint8_t>& blob, T value) {
  using U = std::remove_cv_t<T>;
  if constexpr (std::is_pointer<U>::value) {
    hipVxPackAlign(blob, kHipVxPtrSize);
    hipVxPackBytes(blob, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(value)),
                   kHipVxPtrSize);
  } else if constexpr (std::is_integral<U>::value && sizeof(U) <= 4) {
    hipVxPackAlign(blob, 4);
    hipVxPackBytes(blob, static_cast<uint32_t>(value), 4);
  } else if constexpr (std::is_floating_point<U>::value && sizeof(U) == 4) {
    hipVxPackAlign(blob, 4);
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    hipVxPackBytes(blob, bits, 4);
  } else {
    static_assert(sizeof(U) == 0, "unsupported HIP kernel argument type");
  }
}

template <typename... Args>
inline hipError_t hipLaunchKernelGGLImpl(const char* name,
                                         dim3 grid,
                                         dim3 block,
                                         unsigned int sharedMemBytes,
                                         hipStream_t stream,
                                         Args... args) {
  std::vector<uint8_t> blob;
  (void)std::initializer_list<int>{(hipVxPackArg(blob, args), 0)...};
  return hipLaunchKernelByName(name, grid, block, blob.data(), blob.size(),
                               sharedMemBytes, stream);
}

#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...) \
  hipLaunchKernelGGLImpl(#kernel, grid, block, shared, stream, __VA_ARGS__)

#endif // __cplusplus

#endif // __HIP_RUNTIME_H__
