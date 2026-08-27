#include <hip/hip_runtime_api.h>

#include <vortex2.h>

#include <cstring>
#include <map>
#include <mutex>
#include <string>

namespace {

struct Alloc {
  vx_buffer_h buf = nullptr;
  uint64_t    addr = 0;
  uint64_t    size = 0;
};

struct State {
  vx_device_h dev   = nullptr;
  vx_queue_h  queue = nullptr;
  uint32_t    threads = 0;
  uint32_t    warps   = 0;
  uint32_t    cores   = 0;
  uint64_t    global_mem = 0;
  uint64_t    local_mem  = 0;
  uint64_t    clock_mhz  = 0;
  std::map<uint64_t, Alloc> allocs;
  hipError_t last = hipSuccess;
};

std::mutex g_mu;
State      g;

hipError_t to_hip(vx_result_t r) {
  switch (r) {
  case VX_SUCCESS:                  return hipSuccess;
  case VX_ERR_INVALID_VALUE:
  case VX_ERR_INVALID_HANDLE:
  case VX_ERR_INVALID_INFO:         return hipErrorInvalidValue;
  case VX_ERR_OUT_OF_HOST_MEMORY:
  case VX_ERR_OUT_OF_DEVICE_MEMORY: return hipErrorOutOfMemory;
  case VX_ERR_NOT_SUPPORTED:        return hipErrorNotSupported;
  default:                          return hipErrorUnknown;
  }
}

hipError_t fail(hipError_t e) {
  g.last = e;
  return e;
}

hipError_t fail_vx(vx_result_t r) {
  return fail(to_hip(r));
}

hipError_t ensure_locked() {
  if (g.dev != nullptr) {
    return hipSuccess;
  }
  vx_result_t r = vx_device_open(0, &g.dev);
  if (r != VX_SUCCESS) {
    return fail_vx(r);
  }
  vx_queue_info_t qi{};
  qi.struct_size = sizeof(qi);
  qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
  r = vx_queue_create(g.dev, &qi, &g.queue);
  if (r != VX_SUCCESS) {
    return fail_vx(r);
  }
  uint64_t v = 0;
  if (vx_device_query(g.dev, VX_CAPS_NUM_THREADS, &v) == VX_SUCCESS) {
    g.threads = (uint32_t)v;
  }
  if (vx_device_query(g.dev, VX_CAPS_NUM_WARPS, &v) == VX_SUCCESS) {
    g.warps = (uint32_t)v;
  }
  if (vx_device_query(g.dev, VX_CAPS_NUM_CORES, &v) == VX_SUCCESS) {
    g.cores = (uint32_t)v;
  }
  vx_device_query(g.dev, VX_CAPS_GLOBAL_MEM_SIZE, &g.global_mem);
  vx_device_query(g.dev, VX_CAPS_LOCAL_MEM_SIZE, &g.local_mem);
  vx_device_query(g.dev, VX_CAPS_CLOCK_RATE, &g.clock_mhz);
  return hipSuccess;
}

Alloc* find_alloc(uint64_t addr) {
  auto it = g.allocs.upper_bound(addr);
  if (it == g.allocs.begin()) {
    return nullptr;
  }
  --it;
  if (addr >= it->second.addr && addr < it->second.addr + it->second.size) {
    return &it->second;
  }
  return nullptr;
}

hipError_t memcpy_kind(void* dst, const void* src, size_t size, hipMemcpyKind kind,
                       bool sync) {
  if (size == 0) {
    return hipSuccess;
  }
  if (dst == nullptr || src == nullptr) {
    return fail(hipErrorInvalidValue);
  }
  hipError_t e = ensure_locked();
  if (e != hipSuccess) {
    return e;
  }

  auto enqueue_h2d = [&](void* d, const void* s, size_t n) -> hipError_t {
    Alloc* a = find_alloc((uint64_t)(uintptr_t)d);
    if (a == nullptr) {
      return fail(hipErrorInvalidDevicePointer);
    }
    uint64_t off = (uint64_t)(uintptr_t)d - a->addr;
    if (off + n > a->size) {
      return fail(hipErrorInvalidValue);
    }
    return fail_vx(vx_enqueue_write(g.queue, a->buf, off, s, n, 0, nullptr, nullptr));
  };
  auto enqueue_d2h = [&](void* d, const void* s, size_t n) -> hipError_t {
    Alloc* a = find_alloc((uint64_t)(uintptr_t)s);
    if (a == nullptr) {
      return fail(hipErrorInvalidDevicePointer);
    }
    uint64_t off = (uint64_t)(uintptr_t)s - a->addr;
    if (off + n > a->size) {
      return fail(hipErrorInvalidValue);
    }
    return fail_vx(vx_enqueue_read(g.queue, d, a->buf, off, n, 0, nullptr, nullptr));
  };
  auto enqueue_d2d = [&](void* d, const void* s, size_t n) -> hipError_t {
    Alloc* da = find_alloc((uint64_t)(uintptr_t)d);
    Alloc* sa = find_alloc((uint64_t)(uintptr_t)s);
    if (da == nullptr || sa == nullptr) {
      return fail(hipErrorInvalidDevicePointer);
    }
    uint64_t doff = (uint64_t)(uintptr_t)d - da->addr;
    uint64_t soff = (uint64_t)(uintptr_t)s - sa->addr;
    if (doff + n > da->size || soff + n > sa->size) {
      return fail(hipErrorInvalidValue);
    }
    return fail_vx(vx_enqueue_copy(g.queue, da->buf, doff, sa->buf, soff, n,
                                   0, nullptr, nullptr));
  };

  hipError_t r = hipSuccess;
  switch (kind) {
  case hipMemcpyHostToDevice:
    r = enqueue_h2d(dst, src, size);
    break;
  case hipMemcpyDeviceToHost:
    r = enqueue_d2h(dst, src, size);
    break;
  case hipMemcpyDeviceToDevice:
    r = enqueue_d2d(dst, src, size);
    break;
  case hipMemcpyDefault: {
    bool d_dev = find_alloc((uint64_t)(uintptr_t)dst) != nullptr;
    bool s_dev = find_alloc((uint64_t)(uintptr_t)src) != nullptr;
    if (d_dev && s_dev) {
      r = enqueue_d2d(dst, src, size);
    } else if (d_dev) {
      r = enqueue_h2d(dst, src, size);
    } else if (s_dev) {
      r = enqueue_d2h(dst, src, size);
    } else {
      std::memcpy(dst, src, size);
      r = hipSuccess;
    }
    break;
  }
  default:
    return fail(hipErrorInvalidMemcpyDirection);
  }
  if (r != hipSuccess) {
    return r;
  }
  if (sync) {
    return fail_vx(vx_queue_finish(g.queue, VX_TIMEOUT_INFINITE));
  }
  return hipSuccess;
}

} // namespace

extern "C" {

const char* hipGetErrorString(hipError_t err) {
  switch (err) {
  case hipSuccess:                     return "hipSuccess";
  case hipErrorInvalidValue:           return "hipErrorInvalidValue";
  case hipErrorOutOfMemory:            return "hipErrorOutOfMemory";
  case hipErrorNotInitialized:         return "hipErrorNotInitialized";
  case hipErrorInvalidDevice:          return "hipErrorInvalidDevice";
  case hipErrorInvalidDevicePointer:   return "hipErrorInvalidDevicePointer";
  case hipErrorInvalidSymbol:          return "hipErrorInvalidSymbol";
  case hipErrorInvalidMemcpyDirection: return "hipErrorInvalidMemcpyDirection";
  case hipErrorNotSupported:           return "hipErrorNotSupported";
  case hipErrorNotFound:               return "hipErrorNotFound";
  case hipErrorLaunchFailure:          return "hipErrorLaunchFailure";
  default:                             return "hipErrorUnknown";
  }
}

hipError_t hipGetLastError(void) {
  std::lock_guard<std::mutex> lock(g_mu);
  hipError_t e = g.last;
  g.last = hipSuccess;
  return e;
}

hipError_t hipPeekAtLastError(void) {
  std::lock_guard<std::mutex> lock(g_mu);
  return g.last;
}

hipError_t hipInit(unsigned int /*flags*/) {
  std::lock_guard<std::mutex> lock(g_mu);
  return ensure_locked();
}

hipError_t hipGetDeviceCount(int* count) {
  if (count == nullptr) {
    std::lock_guard<std::mutex> lock(g_mu);
    return fail(hipErrorInvalidValue);
  }
  uint32_t n = 0;
  vx_result_t r = vx_device_count(&n);
  if (r != VX_SUCCESS) {
    std::lock_guard<std::mutex> lock(g_mu);
    return fail_vx(r);
  }
  *count = (int)n;
  return hipSuccess;
}

hipError_t hipGetDevice(int* device) {
  if (device == nullptr) {
    std::lock_guard<std::mutex> lock(g_mu);
    return fail(hipErrorInvalidValue);
  }
  *device = 0;
  return hipSuccess;
}

hipError_t hipSetDevice(int device) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (device != 0) {
    return fail(hipErrorInvalidDevice);
  }
  return ensure_locked();
}

hipError_t hipGetDeviceProperties(hipDeviceProp_t* props, int device) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (props == nullptr || device != 0) {
    return fail(device != 0 ? hipErrorInvalidDevice : hipErrorInvalidValue);
  }
  hipError_t e = ensure_locked();
  if (e != hipSuccess) {
    return e;
  }
  std::memset(props, 0, sizeof(*props));
  std::strncpy(props->name, "Vortex GPGPU", sizeof(props->name) - 1);
  props->totalGlobalMem     = (size_t)g.global_mem;
  props->warpSize           = (int)(g.threads ? g.threads : 1);
  props->maxThreadsPerBlock = (int)((g.threads ? g.threads : 1) * (g.warps ? g.warps : 1));
  props->maxGridSize[0]     = 65535;
  props->maxGridSize[1]     = 65535;
  props->maxGridSize[2]     = 65535;
  props->multiProcessorCount = (int)(g.cores ? g.cores : 1);
  props->clockRate          = (int)g.clock_mhz * 1000;
  props->major              = 1;
  props->minor              = 0;
  props->sharedMemPerBlock  = (size_t)g.local_mem;
  return hipSuccess;
}

hipError_t hipDeviceGetAttribute(int* value, hipDeviceAttribute_t attr, int device) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (value == nullptr || device != 0) {
    return fail(device != 0 ? hipErrorInvalidDevice : hipErrorInvalidValue);
  }
  hipError_t e = ensure_locked();
  if (e != hipSuccess) {
    return e;
  }
  switch (attr) {
  case hipDeviceAttributeMaxThreadsPerBlock:
    *value = (int)((g.threads ? g.threads : 1) * (g.warps ? g.warps : 1));
    return hipSuccess;
  case hipDeviceAttributeWarpSize:
    *value = (int)(g.threads ? g.threads : 1);
    return hipSuccess;
  case hipDeviceAttributeMultiprocessorCount:
    *value = (int)(g.cores ? g.cores : 1);
    return hipSuccess;
  case hipDeviceAttributeMaxGridDimX:
    *value = 65535;
    return hipSuccess;
  case hipDeviceAttributeClockRate:
    *value = (int)g.clock_mhz * 1000;
    return hipSuccess;
  case hipDeviceAttributeTotalGlobalMem:
    *value = (int)g.global_mem;
    return hipSuccess;
  default:
    return fail(hipErrorInvalidValue);
  }
}

hipError_t hipDeviceSynchronize(void) {
  std::lock_guard<std::mutex> lock(g_mu);
  hipError_t e = ensure_locked();
  if (e != hipSuccess) {
    return e;
  }
  return fail_vx(vx_queue_finish(g.queue, VX_TIMEOUT_INFINITE));
}

hipError_t hipMalloc(void** ptr, size_t size) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (ptr == nullptr) {
    return fail(hipErrorInvalidValue);
  }
  if (size == 0) {
    *ptr = nullptr;
    return hipSuccess;
  }
  hipError_t e = ensure_locked();
  if (e != hipSuccess) {
    return e;
  }
  Alloc a;
  a.size = size;
  vx_result_t r = vx_buffer_create(g.dev, size, VX_MEM_READ_WRITE, &a.buf);
  if (r != VX_SUCCESS) {
    return fail_vx(r);
  }
  r = vx_buffer_address(a.buf, &a.addr);
  if (r != VX_SUCCESS) {
    vx_buffer_release(a.buf);
    return fail_vx(r);
  }
  g.allocs[a.addr] = a;
  *ptr = (void*)(uintptr_t)a.addr;
  return hipSuccess;
}

hipError_t hipFree(void* ptr) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (ptr == nullptr) {
    return hipSuccess;
  }
  uint64_t addr = (uint64_t)(uintptr_t)ptr;
  auto it = g.allocs.find(addr);
  if (it == g.allocs.end()) {
    return fail(hipErrorInvalidDevicePointer);
  }
  vx_buffer_release(it->second.buf);
  g.allocs.erase(it);
  return hipSuccess;
}

hipError_t hipMemcpy(void* dst, const void* src, size_t size, hipMemcpyKind kind) {
  std::lock_guard<std::mutex> lock(g_mu);
  return memcpy_kind(dst, src, size, kind, true);
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t size, hipMemcpyKind kind,
                          hipStream_t stream) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (stream != hipStreamDefault) {
    return fail(hipErrorNotSupported);
  }
  return memcpy_kind(dst, src, size, kind, false);
}

hipError_t hipModuleLoad(hipModule_t* module, const char* fname) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (module == nullptr || fname == nullptr) {
    return fail(hipErrorInvalidValue);
  }
  hipError_t e = ensure_locked();
  if (e != hipSuccess) {
    return e;
  }
  vx_module_h m = nullptr;
  vx_result_t r = vx_module_load_file(g.dev, fname, &m);
  if (r != VX_SUCCESS) {
    return fail_vx(r);
  }
  *module = reinterpret_cast<hipModule_t>(m);
  return hipSuccess;
}

hipError_t hipModuleUnload(hipModule_t module) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (module == nullptr) {
    return fail(hipErrorInvalidValue);
  }
  return fail_vx(vx_module_release(reinterpret_cast<vx_module_h>(module)));
}

hipError_t hipModuleGetFunction(hipFunction_t* function, hipModule_t module, const char* kname) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (function == nullptr || module == nullptr || kname == nullptr) {
    return fail(hipErrorInvalidValue);
  }
  vx_kernel_h k = nullptr;
  vx_result_t r = vx_module_get_kernel(reinterpret_cast<vx_module_h>(module), kname, &k);
  if (r != VX_SUCCESS) {
    return fail(hipErrorNotFound);
  }
  *function = reinterpret_cast<hipFunction_t>(k);
  return hipSuccess;
}

hipError_t hipModuleLaunchKernel(hipFunction_t f,
                                 unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                 unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                 unsigned int sharedMemBytes, hipStream_t stream,
                                 void** kernelParams, void** extra) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (f == nullptr) {
    return fail(hipErrorInvalidValue);
  }
  if (stream != hipStreamDefault) {
    return fail(hipErrorNotSupported);
  }
  if (kernelParams != nullptr && extra == nullptr) {
    return fail(hipErrorNotSupported);
  }
  hipError_t e = ensure_locked();
  if (e != hipSuccess) {
    return e;
  }

  const void* blob = nullptr;
  size_t blob_size = 0;
  if (extra != nullptr) {
    for (int i = 0; extra[i] != HIP_LAUNCH_PARAM_END; ) {
      if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_POINTER) {
        blob = extra[i + 1];
        i += 2;
      } else if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_SIZE) {
        blob_size = *static_cast<const size_t*>(extra[i + 1]);
        i += 2;
      } else {
        return fail(hipErrorInvalidValue);
      }
    }
  }

  uint32_t ndim = 1;
  if (gridDimY > 1 || blockDimY > 1) {
    ndim = 2;
  }
  if (gridDimZ > 1 || blockDimZ > 1) {
    ndim = 3;
  }

  vx_launch_info_t li{};
  li.struct_size   = sizeof(li);
  li.kernel        = reinterpret_cast<vx_kernel_h>(f);
  li.args_host     = blob;
  li.args_size     = blob_size;
  li.ndim          = ndim;
  li.grid_dim[0]   = gridDimX ? gridDimX : 1;
  li.grid_dim[1]   = gridDimY ? gridDimY : 1;
  li.grid_dim[2]   = gridDimZ ? gridDimZ : 1;
  li.block_dim[0]  = blockDimX ? blockDimX : 1;
  li.block_dim[1]  = blockDimY ? blockDimY : 1;
  li.block_dim[2]  = blockDimZ ? blockDimZ : 1;
  li.lmem_size     = sharedMemBytes;

  vx_result_t r = vx_enqueue_launch(g.queue, &li, 0, nullptr, nullptr);
  return (r == VX_SUCCESS) ? hipSuccess : fail_vx(r);
}

} // extern "C"
