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
static uint32_t seq = 8;
static uint32_t dim = 16;

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "s:d:k:h")) != -1) {
    switch (c) {
    case 's': seq = (uint32_t)std::atoi(optarg); break;
    case 'd': dim = (uint32_t)std::atoi(optarg); break;
    case 'k': kernel_file = optarg; break;
    default:
      std::printf("Usage: [-s seq] [-d dim] [-k kernel] [-h]\n");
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
  if ((dim % 2) != 0) {
    std::printf("dim must be even\n");
    return 1;
  }
  std::srand(50);
  HIP_CHECK(hipInit(0));

  hipModule_t module = nullptr;
  hipFunction_t fn = nullptr;
  HIP_CHECK(hipModuleLoad(&module, kernel_file));
  HIP_CHECK(hipModuleGetFunction(&fn, module, "main"));

  const uint32_t half = dim / 2;
  const uint32_t n = seq * dim;
  const uint32_t ncs = seq * half;
  std::vector<TYPE> h_x(n), h_cos(ncs), h_sin(ncs), h_y(n), h_ref(n);
  for (uint32_t t = 0; t < seq; ++t) {
    for (uint32_t i = 0; i < half; ++i) {
      float theta = (float)t * (1.0f / std::pow(10000.0f, (2.0f * i) / (float)dim));
      h_cos[t * half + i] = (TYPE)std::cos(theta);
      h_sin[t * half + i] = (TYPE)std::sin(theta);
    }
  }
  for (uint32_t i = 0; i < n; ++i) {
    h_x[i] = static_cast<TYPE>(std::rand()) / RAND_MAX * 2.0f - 1.0f;
  }
  for (uint32_t t = 0; t < seq; ++t) {
    for (uint32_t i = 0; i < half; ++i) {
      float x0 = (float)h_x[t * dim + 2 * i];
      float x1 = (float)h_x[t * dim + 2 * i + 1];
      float c  = (float)h_cos[t * half + i];
      float s  = (float)h_sin[t * half + i];
      h_ref[t * dim + 2 * i]     = (TYPE)(x0 * c - x1 * s);
      h_ref[t * dim + 2 * i + 1] = (TYPE)(x0 * s + x1 * c);
    }
  }

  TYPE *d_x = nullptr, *d_cos = nullptr, *d_sin = nullptr, *d_y = nullptr;
  HIP_CHECK(hipMalloc((void**)&d_x, n * sizeof(TYPE)));
  HIP_CHECK(hipMalloc((void**)&d_cos, ncs * sizeof(TYPE)));
  HIP_CHECK(hipMalloc((void**)&d_sin, ncs * sizeof(TYPE)));
  HIP_CHECK(hipMalloc((void**)&d_y, n * sizeof(TYPE)));
  HIP_CHECK(hipMemcpy(d_x, h_x.data(), n * sizeof(TYPE), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_cos, h_cos.data(), ncs * sizeof(TYPE), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_sin, h_sin.data(), ncs * sizeof(TYPE), hipMemcpyHostToDevice));

  kernel_arg_t args{};
  args.seq = seq;
  args.dim = dim;
  args.src_addr = (uint64_t)(uintptr_t)d_x;
  args.cos_addr = (uint64_t)(uintptr_t)d_cos;
  args.sin_addr = (uint64_t)(uintptr_t)d_sin;
  args.dst_addr = (uint64_t)(uintptr_t)d_y;

  int warp = 1;
  HIP_CHECK(hipDeviceGetAttribute(&warp, hipDeviceAttributeWarpSize, 0));
  uint32_t block = (uint32_t)warp;
  uint32_t grid  = (seq + block - 1) / block;
  HIP_CHECK(hipLaunchKernelBlob(fn, dim3(grid), dim3(block), &args, sizeof(args)));
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(h_y.data(), d_y, n * sizeof(TYPE), hipMemcpyDeviceToHost));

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
  HIP_CHECK(hipFree(d_cos));
  HIP_CHECK(hipFree(d_sin));
  HIP_CHECK(hipFree(d_y));
  HIP_CHECK(hipModuleUnload(module));

  if (errors) {
    std::printf("FAILED! - %d errors\n", errors);
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
