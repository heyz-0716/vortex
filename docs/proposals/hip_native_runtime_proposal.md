# Native HIP Runtime on Vortex (`libhip_vortex`)

**Scope:** a HIP runtime that maps host HIP calls onto `vortex2.h`,
plus a host/device split of in-tree HIP tests so `__global__` kernels
compile with the Vortex device toolchain. Covers `sw/hip/` and
`tests/hip/`. ChipStar/SPIR-V remains the external conformance path;
it is no longer required to run the four in-tree HIP operators.

**Status:** implemented for `vecadd`, `sgemm`, `histogram`, `atomicreduce`.

---

## 1. Why

The chipStar path is HIP → SPIR-V → POCL → `libvortex.so`. That cannot
reach Vortex-specific ISA (WMMA/WGMMA/TMA) and hides `hipMalloc` behind
OpenCL buffers. `vortex2.h` is already the surface upper-layer
translators are supposed to target. A native HIP runtime is that
translator.

---

## 2. Mapping

HIP returns **device pointers**. Vortex allocates **buffer handles**.
`libhip_vortex` keeps `device_ptr → vx_buffer_h`:

| HIP | vortex2 |
|---|---|
| `hipMalloc` | `vx_buffer_create` + `vx_buffer_address` |
| `hipFree` | `vx_buffer_release` |
| `hipMemcpy` H2D/D2H/D2D | `vx_enqueue_write` / `read` / `copy` |
| `hipMemset` | `vx_enqueue_fill_buffer` |
| `hipLaunchKernelGGL` | pack args → `vx_enqueue_launch` |
| `hipDeviceSynchronize` | `vx_queue_finish` |
| `hipGetDeviceProperties` | `vx_device_query` |

`vx_mem_alloc` is the legacy wrapper around `vx_buffer_create`; new
code uses vortex2.

Default stream is one `vx_queue_h` per process. `kernel.vxbin` is loaded
on first launch (`VX_HIP_VXBIN`, else `./kernel.vxbin`).

---

## 3. Kernel ABI

The CTA prologue puts the kargs pointer in `a0` (`MSCRATCH`). Each
`__global__` kernel is compiled as:

1. A C++ body with the original signature (`threadIdx` from `vx_spawn2.h`).
2. A `__kernel` trampoline `name(name_args* arg)` that unpacks the blob
   and calls the body. LLVM emits `__vx_kentry_<name>` for `vxbin.py`.

Host packing (must match the device struct layout):

- pointer: `XLEN/8` bytes, aligned to `XLEN/8` (rv32 device pointers are
  4 bytes even though the host pointer is 8)
- `int` / 32-bit: 4 bytes, align 4
- `float`: 4 bytes, align 4

`<<<grid, block, shared, stream>>>` is rewritten at build time to
`hipLaunchKernelGGL` (the `<<<>>>` token is not C++). Operator sources
keep HIP syntax.

---

## 4. Build

`tests/hip/common.mk`:

1. `hip_split.py` → `kernel.device.cpp` + `main.host.cpp`
2. device: `clang++ --target=riscv$(XLEN)` + `libvortex2.a` → `kernel.vxbin`
3. host: `g++` + `libhip_vortex.so` + `libvortex.so`

`histogram` / `atomicreduce` still need `CONFIGS="-DVX_CFG_EXT_A_ENABLE"`
(`atomicAdd` → RVA `amoadd.w`). They stay off the default sweep.

---

## 5. Not in this change

Clang HIP offload (a real `hipcc` that understands `<<<>>>` without
splitting), HIP graphs/managed memory/textures, and WMMA/TMA HIP
headers. Those stay future work on top of this runtime.
