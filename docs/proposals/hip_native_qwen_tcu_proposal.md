# Native HIP → Vortex MVP (Qwen ops + TCU)

**Status:** Implementation (split-compile MVP)
**Related:** [hip_on_vortex_chipstar.md](../designs/hip_on_vortex_chipstar.md),
archived `hip_support_proposal.md` (full Clang `HIPVortex` toolchain — not this slice)

## 1. Goal

Stand up a **native** HIP host runtime on `vortex2.h` that can run the
Qwen-inference operator subset on **simx / rtlsim / xrt**, including
**HIP → TCU (WMMA)** GEMM. Do **not** wait on a Clang HIP offload
toolchain (`HIPVortex.cpp`) or a full HIP API.

chipStar → SPIR-V → POCL remains the unmodified-HIP-app path. It cannot
carry Vortex TCU opcodes, which is why this stack exists.

## 2. What this MVP is (and is not)

**Is:**

- In-tree `libhip_vortex.so` translating a HIP **driver-API subset** to
  `vortex2.h`.
- Device kernels compiled with the existing RISC-V/`+xvortex` clang
  flow (same as `tests/regression`), not `hipcc -x hip`.
- `__global__` is a macro for `__kernel`. `threadIdx` / `blockIdx` /
  `__syncthreads` come from `vx_spawn2.h`.
- TCU via `hip/vortex_tcu.h`, a thin alias over `vx_tensor.h`
  (`wmma_context` / `wgmma_context`).
- Qwen-shaped ops only: residual add, RMSNorm, SiLU, softmax, RoPE,
  GEMM-TCU (fp16→fp32).

**Is not:**

- Clang `--offload-arch=vortex` / fatbin / `__hipRegisterFatBinary`.
- `<<<>>>` in a unified host+device TU.
- Full HIP (graphs, managed memory, cooperative groups, textures, …).
- SPIR-V, POCL, or chipStar.

Later phases (full `HIPVortex` driver, MLIR, `nvcuda::wmma` headers)
stay on the archived `hip_support_proposal` roadmap.

## 3. Compilation / run path

```
kernel.cpp  (+ hip/hip_runtime.h, __VORTEX__)
  → clang --target=riscv$XLEN +xvortex → kernel.elf → vxbin.py → kernel.vxbin

main.cpp    (+ hip/hip_runtime.h, host)
  → g++ -lhip_vortex -lvortex → hip_vecadd

run: VORTEX_DRIVER=simx|rtlsim|xrt
  hipMalloc / hipMemcpy / hipModuleLoad("kernel.vxbin")
  hipModuleGetFunction(..., "main")
  hipModuleLaunchKernel (HIP extra-buffer = Vortex args blob)
```

Launch uses the CUDA/HIP driver extra convention, which is already the
Vortex kargs shape (`args_host` / `args_size` on `vx_launch_info_t`):

```
void* extra[] = {
  HIP_LAUNCH_PARAM_BUFFER_POINTER, &args,
  HIP_LAUNCH_PARAM_BUFFER_SIZE,    &args_size,
  HIP_LAUNCH_PARAM_END
};
```

`kernelParams[]` (per-arg pointers with unknown sizes) is **not**
implemented. Every MVP kernel takes one POD `kernel_arg_t*`.

## 4. HIP API surface (implemented)

| HIP | Vortex |
|---|---|
| `hipMalloc` / `hipFree` | `vx_buffer_create` + `vx_buffer_address` / `vx_buffer_release` |
| `hipMemcpy` / `hipMemcpyAsync` | `vx_enqueue_{write,read,copy}` |
| `hipDeviceSynchronize` | `vx_queue_finish` |
| `hipGetDeviceCount` / `hipGetDeviceProperties` / `hipDeviceGetAttribute` | `vx_device_query` |
| `hipModuleLoad` / `hipModuleGetFunction` | `vx_module_load_file` / `vx_module_get_kernel` |
| `hipModuleLaunchKernel` (extra-buffer) | `vx_enqueue_launch` |
| `hipGetErrorString` / `hipGetLastError` | `vx_result_string` + sticky last-error |
| default stream | one `vx_queue_h` |

`hipMalloc` returns the **device address** as `void*` (UVA token). The
runtime keeps `addr → vx_buffer_h`. Kernel args store that address as
`uint64_t`, matching existing `kernel_arg_t`.

## 5. Qwen operator set

Qwen2/2.5/3 decode/prefill (minus sampling) is:

1. RMSNorm
2. QKV / O / MLP GEMM (TCU)
3. RoPE
4. Attention softmax (and QKᵀ / PV GEMM — same GEMM kernel)
5. SiLU (SwiGLU: silu(gate) * up)
6. Residual add

| Test | Maps to | Device |
|---|---|---|
| `hip_vecadd` | residual add | ALU |
| `hip_rmsnorm` | RMSNorm | ALU + rsqrt |
| `hip_silu` | SwiGLU activation | ALU + exp |
| `hip_softmax` | attention softmax | ALU + exp |
| `hip_rope` | rotary embedding | ALU + sin/cos |
| `hip_gemm_tcu` | every Linear / QKᵀ / PV | TCU WMMA fp16→fp32 |

Not in this slice: fused flash-attn, KV-cache paging, MoE routing,
fp8/mx GEMM, WGMMA shared-memory descriptors. Those add kernels on
the same runtime, not new HIP entry points.

## 6. TCU exposure

`sw/hip/include/hip/vortex_tcu.h` re-exports `vortex::tensor::{wmma,wgmma}_context`
under `hip::wmma`. Kernels look like `tests/regression/sgemm_tcu` with a
HIP include instead of `vx_tensor.h` directly. No new ISA, no new
SimX/RTL — the existing TCU path is the backend.

Default GEMM config: `ITYPE=fp16`, `OTYPE=fp32`, `EXT_TCU_ENABLE`.
rtlsim additionally needs `TCU_TYPE_DPI` (same as the tensor catalog).

## 7. Layout

| Path | Role |
|---|---|
| `sw/hip/` | `libhip_vortex.so` + public `hip/` headers |
| `tests/hip_native/` | split-compile tests (not chipStar `tests/hip/`) |
| `ci/testcases/hip_native.yaml` | simx/rtlsim/xrt catalog |

`tests/hip/` stays chipStar-only so the two stacks cannot share a
`common.mk`.

## 8. Follow-ups (not this PR)

1. `HIPVortex` Clang toolchain + fatbin (`hip_support_proposal` Phase 2).
2. Named `__global__` kernels other than `kernel_main` / `"main"` in a
   unified TU.
3. `kernelParams[]` packing; host `size_t` narrowing on rv32.
4. Additional Qwen kernels (SwiGLU fused, attention GEMM wrapper,
   embedding gather) on this same API.
5. WGMMA SS/RS and DXA prefetch from HIP headers.
