# Native HIP Runtime (`libhip_vortex`) — Design

**Scope:** how in-tree HIP programs run on Vortex without chipStar or
POCL. Companion to the still-valid chipStar path in
[`hip_on_vortex_chipstar.md`](hip_on_vortex_chipstar.md). Source proposal:
[`../proposals/hip_native_runtime_proposal.md`](../proposals/hip_native_runtime_proposal.md).

```
  tests/hip/<op>/main.cpp     HIP source (__global__, hipMalloc, <<<>>>)
        │
        ▼  sw/hip/scripts/hip_split.py
  main.host.cpp               kernel.device.cpp
        │                            │
        │  g++ + libhip_vortex       │  clang++ riscv + libvortex2.a
        ▼                            ▼
  host ELF                    kernel.vxbin  (__vx_kentry_<name>)
        │                            │
        ▼                            ▼
  hipMalloc → vx_buffer_create + vx_buffer_address
  hipMemcpy → vx_enqueue_{write,read,copy}
  launch    → vx_enqueue_launch (args blob in a0 / MSCRATCH)
  sync      → vx_queue_finish
        │
        ▼
  libvortex.so  ($VORTEX_DRIVER=simx|rtlsim|opae|xrt)
```

There is still **no HIP code in `sw/runtime`**. `libhip_vortex` is an
upper-layer translator, same role POCL plays for OpenCL.

In-tree HIP operators on this path: `vecadd`, `sgemm`, `histogram`,
`atomicreduce`.

The HIP context is process-lifetime. Tearing the device down from a
function-local static destructor races SimX's `SimPlatform` singleton
(constructed later, destroyed first).
