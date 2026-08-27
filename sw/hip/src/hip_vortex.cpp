// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <hip/hip_runtime.h>
#include <vortex2.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {

hipError_t to_hip(vx_result_t r) {
  switch (r) {
  case VX_SUCCESS:                  return hipSuccess;
  case VX_ERR_INVALID_VALUE:        return hipErrorInvalidValue;
  case VX_ERR_INVALID_HANDLE:       return hipErrorInvalidValue;
  case VX_ERR_INVALID_INFO:         return hipErrorInvalidValue;
  case VX_ERR_OUT_OF_HOST_MEMORY:   return hipErrorOutOfMemory;
  case VX_ERR_OUT_OF_DEVICE_MEMORY: return hipErrorOutOfMemory;
  case VX_ERR_NOT_SUPPORTED:        return hipErrorUnknown;
  default:                          return hipErrorUnknown;
  }
}

struct Allocation {
  vx_buffer_h buf  = nullptr;
  uint64_t    addr = 0;
  uint64_t    size = 0;
};

struct Context {
  std::mutex mu;
  bool ready = false;
  vx_device_h dev = nullptr;
  vx_queue_h  queue = nullptr;
  vx_module_h module = nullptr;
  std::map<uint64_t, Allocation> allocs;
  std::map<std::string, vx_kernel_h> kernels;

  ~Context() {
    for (auto& kv : kernels) {
      if (kv.second) {
        vx_kernel_release(kv.second);
      }
    }
    kernels.clear();
    for (auto& kv : allocs) {
      if (kv.second.buf) {
        vx_buffer_release(kv.second.buf);
      }
    }
    allocs.clear();
    if (module) {
      vx_module_release(module);
      module = nullptr;
    }
    if (queue) {
      vx_queue_release(queue);
      queue = nullptr;
    }
    if (dev) {
      vx_device_release(dev);
      dev = nullptr;
    }
  }
};

Context& ctx() {
  // Leaked on purpose. ~Context calls vx_device_release, which finalizes
  // SimPlatform; that singleton is constructed later (first Processor) and
  // would already be destroyed if this Context were a function-local static.
  static Context* c = new Context;
  return *c;
}

hipError_t ensure_ready() {
  Context& c = ctx();
  if (c.ready) {
    return hipSuccess;
  }
  vx_result_t r = vx_device_open(0, &c.dev);
  if (r != VX_SUCCESS) {
    return to_hip(r);
  }
  vx_queue_info_t qi{};
  qi.struct_size = sizeof(qi);
  qi.priority = VX_QUEUE_PRIORITY_NORMAL;
  r = vx_queue_create(c.dev, &qi, &c.queue);
  if (r != VX_SUCCESS) {
    vx_device_release(c.dev);
    c.dev = nullptr;
    return to_hip(r);
  }
  c.ready = true;
  return hipSuccess;
}

Allocation* find_alloc(uint64_t addr) {
  Context& c = ctx();
  auto it = c.allocs.upper_bound(addr);
  if (it == c.allocs.begin()) {
    return nullptr;
  }
  --it;
  if (addr < it->first || addr >= it->first + it->second.size) {
    return nullptr;
  }
  return &it->second;
}

const char* vxbin_path() {
  const char* env = std::getenv("VX_HIP_VXBIN");
  if (env && env[0]) {
    return env;
  }
  return "kernel.vxbin";
}

hipError_t ensure_module() {
  Context& c = ctx();
  if (c.module) {
    return hipSuccess;
  }
  vx_result_t r = vx_module_load_file(c.dev, vxbin_path(), &c.module);
  if (r != VX_SUCCESS) {
    return hipErrorInvalidDeviceFunction;
  }
  return hipSuccess;
}

hipError_t kernel_by_name(const char* name, vx_kernel_h* out) {
  Context& c = ctx();
  std::string key(name);
  auto it = c.kernels.find(key);
  if (it != c.kernels.end()) {
    *out = it->second;
    return hipSuccess;
  }
  hipError_t hr = ensure_module();
  if (hr != hipSuccess) {
    return hr;
  }
  vx_kernel_h k = nullptr;
  vx_result_t r = vx_module_get_kernel(c.module, name, &k);
  if (r != VX_SUCCESS || !k) {
    return hipErrorInvalidDeviceFunction;
  }
  c.kernels.emplace(key, k);
  *out = k;
  return hipSuccess;
}

} // namespace

extern "C" hipError_t hipMalloc(void** ptr, size_t size) {
  if (!ptr || size == 0) {
    return hipErrorInvalidValue;
  }
  std::lock_guard<std::mutex> g(ctx().mu);
  hipError_t hr = ensure_ready();
  if (hr != hipSuccess) {
    return hr;
  }
  vx_buffer_h buf = nullptr;
  vx_result_t r = vx_buffer_create(ctx().dev, size, VX_MEM_READ_WRITE, &buf);
  if (r != VX_SUCCESS) {
    return to_hip(r);
  }
  uint64_t addr = 0;
  r = vx_buffer_address(buf, &addr);
  if (r != VX_SUCCESS) {
    vx_buffer_release(buf);
    return to_hip(r);
  }
  Allocation a;
  a.buf = buf;
  a.addr = addr;
  a.size = size;
  ctx().allocs[addr] = a;
  *ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
  return hipSuccess;
}

extern "C" hipError_t hipFree(void* ptr) {
  if (!ptr) {
    return hipSuccess;
  }
  std::lock_guard<std::mutex> g(ctx().mu);
  hipError_t hr = ensure_ready();
  if (hr != hipSuccess) {
    return hr;
  }
  uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
  auto it = ctx().allocs.find(addr);
  if (it == ctx().allocs.end()) {
    return hipErrorInvalidDevicePointer;
  }
  vx_buffer_release(it->second.buf);
  ctx().allocs.erase(it);
  return hipSuccess;
}

extern "C" hipError_t hipMemcpy(void* dst, const void* src, size_t size,
                                hipMemcpyKind kind) {
  if (size == 0) {
    return hipSuccess;
  }
  if (!dst || !src) {
    return hipErrorInvalidValue;
  }
  std::lock_guard<std::mutex> g(ctx().mu);
  hipError_t hr = ensure_ready();
  if (hr != hipSuccess) {
    return hr;
  }
  vx_result_t r = VX_SUCCESS;
  if (kind == hipMemcpyHostToDevice) {
    uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst));
    Allocation* a = find_alloc(addr);
    if (!a) {
      return hipErrorInvalidDevicePointer;
    }
    r = vx_enqueue_write(ctx().queue, a->buf, addr - a->addr, src, size,
                         0, nullptr, nullptr);
  } else if (kind == hipMemcpyDeviceToHost) {
    uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src));
    Allocation* a = find_alloc(addr);
    if (!a) {
      return hipErrorInvalidDevicePointer;
    }
    r = vx_enqueue_read(ctx().queue, dst, a->buf, addr - a->addr, size,
                        0, nullptr, nullptr);
  } else if (kind == hipMemcpyDeviceToDevice) {
    uint64_t daddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst));
    uint64_t saddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src));
    Allocation* d = find_alloc(daddr);
    Allocation* s = find_alloc(saddr);
    if (!d || !s) {
      return hipErrorInvalidDevicePointer;
    }
    r = vx_enqueue_copy(ctx().queue, d->buf, daddr - d->addr,
                        s->buf, saddr - s->addr, size, 0, nullptr, nullptr);
  } else if (kind == hipMemcpyHostToHost) {
    std::memcpy(dst, src, size);
    return hipSuccess;
  } else {
    return hipErrorInvalidValue;
  }
  if (r != VX_SUCCESS) {
    return to_hip(r);
  }
  r = vx_queue_finish(ctx().queue, VX_TIMEOUT_INFINITE);
  return to_hip(r);
}

extern "C" hipError_t hipMemset(void* dst, int value, size_t size) {
  if (size == 0) {
    return hipSuccess;
  }
  if (!dst) {
    return hipErrorInvalidValue;
  }
  std::lock_guard<std::mutex> g(ctx().mu);
  hipError_t hr = ensure_ready();
  if (hr != hipSuccess) {
    return hr;
  }
  uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst));
  Allocation* a = find_alloc(addr);
  if (!a) {
    return hipErrorInvalidDevicePointer;
  }
  uint8_t pattern = static_cast<uint8_t>(value & 0xff);
  vx_result_t r = vx_enqueue_fill_buffer(ctx().queue, a->buf, addr - a->addr,
                                         size, &pattern, 1, 0, nullptr, nullptr);
  if (r != VX_SUCCESS) {
    return to_hip(r);
  }
  r = vx_queue_finish(ctx().queue, VX_TIMEOUT_INFINITE);
  return to_hip(r);
}

extern "C" hipError_t hipGetDevice(int* deviceId) {
  if (!deviceId) {
    return hipErrorInvalidValue;
  }
  *deviceId = 0;
  return hipSuccess;
}

extern "C" hipError_t hipGetDeviceProperties(hipDeviceProp_t* props, int deviceId) {
  if (!props || deviceId != 0) {
    return hipErrorInvalidDevice;
  }
  std::lock_guard<std::mutex> g(ctx().mu);
  hipError_t hr = ensure_ready();
  if (hr != hipSuccess) {
    return hr;
  }
  std::memset(props, 0, sizeof(*props));
  const char name[] = "Vortex";
  std::memcpy(props->name, name, sizeof(name));
  uint64_t threads = 0, warps = 0, cores = 0, mem = 0, clock = 0;
  vx_device_query(ctx().dev, VX_CAPS_NUM_THREADS, &threads);
  vx_device_query(ctx().dev, VX_CAPS_NUM_WARPS, &warps);
  vx_device_query(ctx().dev, VX_CAPS_NUM_CORES, &cores);
  vx_device_query(ctx().dev, VX_CAPS_GLOBAL_MEM_SIZE, &mem);
  vx_device_query(ctx().dev, VX_CAPS_CLOCK_RATE, &clock);
  props->warpSize = static_cast<int>(threads);
  props->maxThreadsPerBlock = static_cast<int>(threads * warps);
  props->maxThreadsDim[0] = props->maxThreadsPerBlock;
  props->maxThreadsDim[1] = props->maxThreadsPerBlock;
  props->maxThreadsDim[2] = 1;
  props->maxGridSize[0] = 0x7fffffff;
  props->maxGridSize[1] = 0x7fffffff;
  props->maxGridSize[2] = 0x7fffffff;
  props->multiProcessorCount = static_cast<int>(cores);
  props->totalGlobalMem = static_cast<size_t>(mem);
  props->clockRate = static_cast<int>(clock * 1000);
  props->major = 3;
  props->minor = 0;
  return hipSuccess;
}

extern "C" hipError_t hipDeviceSynchronize(void) {
  std::lock_guard<std::mutex> g(ctx().mu);
  hipError_t hr = ensure_ready();
  if (hr != hipSuccess) {
    return hr;
  }
  return to_hip(vx_queue_finish(ctx().queue, VX_TIMEOUT_INFINITE));
}

hipError_t hipLaunchKernelByName(const char* name,
                                            dim3 grid,
                                            dim3 block,
                                            const void* args,
                                            size_t args_size,
                                            unsigned int sharedMemBytes,
                                            hipStream_t /*stream*/) {
  if (!name) {
    return hipErrorInvalidValue;
  }
  std::lock_guard<std::mutex> g(ctx().mu);
  hipError_t hr = ensure_ready();
  if (hr != hipSuccess) {
    return hr;
  }
  vx_kernel_h kernel = nullptr;
  hr = kernel_by_name(name, &kernel);
  if (hr != hipSuccess) {
    return hr;
  }
  vx_launch_info_t li{};
  li.struct_size = sizeof(li);
  li.kernel = kernel;
  li.args_host = args;
  li.args_size = args_size;
  li.lmem_size = sharedMemBytes;
  uint32_t ndim = 1;
  if (grid.z > 1 || block.z > 1) {
    ndim = 3;
  } else if (grid.y > 1 || block.y > 1) {
    ndim = 2;
  }
  li.ndim = ndim;
  li.grid_dim[0] = grid.x ? grid.x : 1;
  li.grid_dim[1] = grid.y ? grid.y : 1;
  li.grid_dim[2] = grid.z ? grid.z : 1;
  li.block_dim[0] = block.x ? block.x : 1;
  li.block_dim[1] = block.y ? block.y : 1;
  li.block_dim[2] = block.z ? block.z : 1;
  vx_result_t r = vx_enqueue_launch(ctx().queue, &li, 0, nullptr, nullptr);
  return to_hip(r);
}

extern "C" const char* hipGetErrorString(hipError_t err) {
  switch (err) {
  case hipSuccess:                   return "hipSuccess";
  case hipErrorInvalidValue:         return "hipErrorInvalidValue";
  case hipErrorOutOfMemory:          return "hipErrorOutOfMemory";
  case hipErrorNotInitialized:       return "hipErrorNotInitialized";
  case hipErrorInvalidDevice:        return "hipErrorInvalidDevice";
  case hipErrorInvalidDevicePointer: return "hipErrorInvalidDevicePointer";
  case hipErrorInvalidDeviceFunction: return "hipErrorInvalidDeviceFunction";
  case hipErrorLaunchFailure:        return "hipErrorLaunchFailure";
  default:                           return "hipErrorUnknown";
  }
}
