#ifndef HIP_RUNTIME_API_H
#define HIP_RUNTIME_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  hipSuccess                 = 0,
  hipErrorInvalidValue       = 1,
  hipErrorOutOfMemory        = 2,
  hipErrorNotInitialized     = 3,
  hipErrorInvalidDevice      = 4,
  hipErrorInvalidDevicePointer = 5,
  hipErrorInvalidSymbol      = 6,
  hipErrorInvalidMemcpyDirection = 7,
  hipErrorNotSupported       = 8,
  hipErrorNotFound           = 9,
  hipErrorLaunchFailure      = 10,
  hipErrorUnknown            = 999
} hipError_t;

typedef enum {
  hipMemcpyHostToHost     = 0,
  hipMemcpyHostToDevice   = 1,
  hipMemcpyDeviceToHost   = 2,
  hipMemcpyDeviceToDevice = 3,
  hipMemcpyDefault        = 4
} hipMemcpyKind;

typedef enum {
  hipDeviceAttributeMaxThreadsPerBlock = 1,
  hipDeviceAttributeWarpSize           = 2,
  hipDeviceAttributeMultiprocessorCount = 3,
  hipDeviceAttributeMaxGridDimX        = 4,
  hipDeviceAttributeClockRate          = 5,
  hipDeviceAttributeTotalGlobalMem     = 6
} hipDeviceAttribute_t;

typedef struct hipDeviceProp_t {
  char     name[256];
  size_t   totalGlobalMem;
  int      warpSize;
  int      maxThreadsPerBlock;
  int      maxGridSize[3];
  int      multiProcessorCount;
  int      clockRate;
  int      major;
  int      minor;
  int      regsPerBlock;
  int      l2CacheSize;
  size_t   sharedMemPerBlock;
} hipDeviceProp_t;

typedef struct ihipStream_t*  hipStream_t;
typedef struct ihipModule_t*  hipModule_t;
typedef struct ihipModuleSymbol_t* hipFunction_t;
typedef struct ihipEvent_t*   hipEvent_t;
typedef void*                 hipDeviceptr_t;

#define hipStreamDefault  ((hipStream_t)0)

#define HIP_LAUNCH_PARAM_BUFFER_POINTER ((void*)(uintptr_t)0x01)
#define HIP_LAUNCH_PARAM_BUFFER_SIZE    ((void*)(uintptr_t)0x02)
#define HIP_LAUNCH_PARAM_END            ((void*)(uintptr_t)0x03)

const char* hipGetErrorString(hipError_t err);
hipError_t  hipGetLastError(void);
hipError_t  hipPeekAtLastError(void);

hipError_t hipInit(unsigned int flags);
hipError_t hipGetDeviceCount(int* count);
hipError_t hipGetDevice(int* device);
hipError_t hipSetDevice(int device);
hipError_t hipGetDeviceProperties(hipDeviceProp_t* props, int device);
hipError_t hipDeviceGetAttribute(int* value, hipDeviceAttribute_t attr, int device);
hipError_t hipDeviceSynchronize(void);

hipError_t hipMalloc(void** ptr, size_t size);
hipError_t hipFree(void* ptr);
hipError_t hipMemcpy(void* dst, const void* src, size_t size, hipMemcpyKind kind);
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t size, hipMemcpyKind kind,
                          hipStream_t stream);

hipError_t hipModuleLoad(hipModule_t* module, const char* fname);
hipError_t hipModuleUnload(hipModule_t module);
hipError_t hipModuleGetFunction(hipFunction_t* function, hipModule_t module, const char* kname);
hipError_t hipModuleLaunchKernel(hipFunction_t f,
                                 unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                 unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                 unsigned int sharedMemBytes, hipStream_t stream,
                                 void** kernelParams, void** extra);

#ifdef __cplusplus
}
#endif

#endif
