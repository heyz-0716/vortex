#include "../hip_check.h"
#include "common.h"

#include <rvfloats.h>
#include <tensor_cfg.h>
#include <util.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define FLOAT_ULP 10
#define MAX_ERRORS 16

namespace vt = vortex::tensor;
using cfg = vt::wmma_config_t<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE>;
using itype_t = typename vt::ITYPE::dtype;
using otype_t = typename vt::OTYPE::dtype;

static const char* kernel_file = "kernel.vxbin";
static uint32_t xm = 16;
static uint32_t xn = 16;
static uint32_t xk = 16;

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "m:n:k:h")) != -1) {
    switch (c) {
    case 'm': xm = (uint32_t)std::atoi(optarg); break;
    case 'n': xn = (uint32_t)std::atoi(optarg); break;
    case 'k': xk = (uint32_t)std::atoi(optarg); break;
    default:
      std::printf("Usage: [-m M] [-n N] [-k K] [-h]\n");
      std::exit(c == 'h' ? 0 : -1);
    }
  }
}

static float f16_to_f32(uint16_t h) {
  return vortex::bit_cast<float>(rv_htof_s(h, 0, nullptr));
}

static uint16_t f32_to_f16(float f) {
  return rv_ftoh_s(vortex::bit_cast<uint32_t>(f), 0, nullptr);
}

template <typename T>
static void convert_row_to_col_major(T* dst, const T* src, uint32_t rows, uint32_t cols) {
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t c = 0; c < cols; ++c) {
      dst[c * rows + r] = src[r * cols + c];
    }
  }
}

static bool fp_close(float a, float b) {
  union fi { float f; int32_t i; };
  fi fa{a}, fb{b};
  return std::abs(fa.i - fb.i) <= FLOAT_ULP;
}

int main(int argc, char** argv) {
  parse_args(argc, argv);
  std::srand(50);
  HIP_CHECK(hipInit(0));

  int warp = 1;
  HIP_CHECK(hipDeviceGetAttribute(&warp, hipDeviceAttributeWarpSize, 0));
  if ((uint32_t)warp != VX_CFG_NUM_THREADS) {
    std::printf("Error: device warp size (%d) != VX_CFG_NUM_THREADS (%d)\n",
                warp, VX_CFG_NUM_THREADS);
    return 1;
  }

  uint32_t M = xm, N = xn, K = xk;
  if ((M % cfg::tileM) != 0 || (N % cfg::tileN) != 0 || (K % cfg::tileK) != 0) {
    std::printf("Error: dims must be multiples of tileM=%u tileN=%u tileK=%u\n",
                cfg::tileM, cfg::tileN, cfg::tileK);
    return 1;
  }

  hipModule_t module = nullptr;
  hipFunction_t fn = nullptr;
  HIP_CHECK(hipModuleLoad(&module, kernel_file));
  HIP_CHECK(hipModuleGetFunction(&fn, module, "main"));

  const size_t sizeA = (size_t)M * K;
  const size_t sizeB = (size_t)K * N;
  const size_t sizeC = (size_t)M * N;

  std::vector<itype_t> h_A(sizeA), h_B(sizeB), h_B_col(sizeB);
  std::vector<otype_t> h_C(sizeC), h_ref(sizeC);
  for (size_t i = 0; i < sizeA; ++i) {
    h_A[i] = f32_to_f16(static_cast<float>(std::rand()) / RAND_MAX);
  }
  for (size_t i = 0; i < sizeB; ++i) {
    h_B[i] = f32_to_f16(static_cast<float>(std::rand()) / RAND_MAX);
  }
  convert_row_to_col_major(h_B_col.data(), h_B.data(), K, N);

  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        acc += (double)f16_to_f32(h_A[m * K + k]) * (double)f16_to_f32(h_B[k * N + n]);
      }
      h_ref[m * N + n] = static_cast<otype_t>(acc);
    }
  }

  void *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  HIP_CHECK(hipMalloc(&d_A, sizeA * sizeof(itype_t)));
  HIP_CHECK(hipMalloc(&d_B, sizeB * sizeof(itype_t)));
  HIP_CHECK(hipMalloc(&d_C, sizeC * sizeof(otype_t)));
  HIP_CHECK(hipMemcpy(d_A, h_A.data(), sizeA * sizeof(itype_t), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_B, h_B_col.data(), sizeB * sizeof(itype_t), hipMemcpyHostToDevice));

  kernel_arg_t args{};
  args.M = M;
  args.N = N;
  args.K = K;
  args.A_addr = (uint64_t)(uintptr_t)d_A;
  args.B_addr = (uint64_t)(uintptr_t)d_B;
  args.C_addr = (uint64_t)(uintptr_t)d_C;

  dim3 grid(N / cfg::tileN, M / cfg::tileM);
  dim3 block((unsigned)warp, 1);
  HIP_CHECK(hipLaunchKernelBlob(fn, grid, block, &args, sizeof(args)));
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(h_C.data(), d_C, sizeC * sizeof(otype_t), hipMemcpyDeviceToHost));

  int errors = 0;
  for (size_t i = 0; i < sizeC; ++i) {
    if (!fp_close((float)h_C[i], (float)h_ref[i])) {
      if (errors < MAX_ERRORS) {
        std::printf("*** [%zu] expected=%f actual=%f\n", i, (float)h_ref[i], (float)h_C[i]);
      }
      ++errors;
    }
  }

  HIP_CHECK(hipFree(d_A));
  HIP_CHECK(hipFree(d_B));
  HIP_CHECK(hipFree(d_C));
  HIP_CHECK(hipModuleUnload(module));

  if (errors) {
    std::printf("FAILED! - %d / %zu errors\n", errors, sizeC);
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
