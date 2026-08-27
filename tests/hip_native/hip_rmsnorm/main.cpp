#include "../hip_check.h"
#include "common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

#define FLOAT_ULP 8

static const char* kernel_file = "kernel.vxbin";
static uint32_t rows = 8;
static uint32_t cols = 32;

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "r:c:k:h")) != -1) {
    switch (c) {
    case 'r': rows = (uint32_t)std::atoi(optarg); break;
    case 'c': cols = (uint32_t)std::atoi(optarg); break;
    case 'k': kernel_file = optarg; break;
    default:
      std::printf("Usage: [-r rows] [-c cols] [-k kernel] [-h]\n");
      std::exit(c == 'h' ? 0 : -1);
    }
  }
}

static bool float_eq(float a, float b) {
  union fi { float f; int32_t i; };
  fi fa{a}, fb{b};
  return std::abs(fa.i - fb.i) <= FLOAT_ULP;
}

int main(int argc, char** argv) {
  parse_args(argc, argv);
  std::srand(50);
  HIP_CHECK(hipInit(0));

  hipModule_t module = nullptr;
  hipFunction_t fn = nullptr;
  HIP_CHECK(hipModuleLoad(&module, kernel_file));
  HIP_CHECK(hipModuleGetFunction(&fn, module, "main"));

  const uint32_t n = rows * cols;
  const size_t nbytes = n * sizeof(TYPE);
  const size_t wbytes = cols * sizeof(TYPE);
  const float eps = 1e-6f;

  std::vector<TYPE> h_x(n), h_w(cols), h_y(n), h_ref(n);
  for (uint32_t i = 0; i < n; ++i) {
    h_x[i] = static_cast<TYPE>(std::rand()) / RAND_MAX * 2.0f - 1.0f;
  }
  for (uint32_t i = 0; i < cols; ++i) {
    h_w[i] = static_cast<TYPE>(std::rand()) / RAND_MAX + 0.5f;
  }
  for (uint32_t r = 0; r < rows; ++r) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < cols; ++i) {
      float v = (float)h_x[r * cols + i];
      ss += v * v;
    }
    float inv = 1.0f / std::sqrt(ss / (float)cols + eps);
    for (uint32_t i = 0; i < cols; ++i) {
      h_ref[r * cols + i] = (TYPE)((float)h_x[r * cols + i] * inv * (float)h_w[i]);
    }
  }

  TYPE *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
  HIP_CHECK(hipMalloc((void**)&d_x, nbytes));
  HIP_CHECK(hipMalloc((void**)&d_w, wbytes));
  HIP_CHECK(hipMalloc((void**)&d_y, nbytes));
  HIP_CHECK(hipMemcpy(d_x, h_x.data(), nbytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_w, h_w.data(), wbytes, hipMemcpyHostToDevice));

  kernel_arg_t args{};
  args.rows = rows;
  args.cols = cols;
  args.eps  = eps;
  args.src_addr = (uint64_t)(uintptr_t)d_x;
  args.w_addr   = (uint64_t)(uintptr_t)d_w;
  args.dst_addr = (uint64_t)(uintptr_t)d_y;

  int warp = 1;
  HIP_CHECK(hipDeviceGetAttribute(&warp, hipDeviceAttributeWarpSize, 0));
  uint32_t block = (uint32_t)warp;
  uint32_t grid  = (rows + block - 1) / block;
  HIP_CHECK(hipLaunchKernelBlob(fn, dim3(grid), dim3(block), &args, sizeof(args)));
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(h_y.data(), d_y, nbytes, hipMemcpyDeviceToHost));

  int errors = 0;
  for (uint32_t i = 0; i < n; ++i) {
    if (!float_eq((float)h_y[i], (float)h_ref[i])) {
      if (errors < 16) {
        std::printf("*** [%u] expected=%f actual=%f\n", i, (float)h_ref[i], (float)h_y[i]);
      }
      ++errors;
    }
  }

  HIP_CHECK(hipFree(d_x));
  HIP_CHECK(hipFree(d_w));
  HIP_CHECK(hipFree(d_y));
  HIP_CHECK(hipModuleUnload(module));

  if (errors) {
    std::printf("FAILED! - %d errors\n", errors);
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
