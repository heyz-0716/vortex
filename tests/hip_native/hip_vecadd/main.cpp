#include "../hip_check.h"
#include "common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

#define FLOAT_ULP 6

static const char* kernel_file = "kernel.vxbin";
static uint32_t size = 64;

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "n:k:h")) != -1) {
    switch (c) {
    case 'n': size = (uint32_t)std::atoi(optarg); break;
    case 'k': kernel_file = optarg; break;
    default:
      std::printf("Usage: [-n words] [-k kernel] [-h]\n");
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

  const uint32_t n = size;
  const size_t nbytes = n * sizeof(TYPE);

  std::vector<TYPE> h_a(n), h_b(n), h_c(n);
  for (uint32_t i = 0; i < n; ++i) {
    h_a[i] = static_cast<TYPE>(std::rand()) / RAND_MAX;
    h_b[i] = static_cast<TYPE>(std::rand()) / RAND_MAX;
  }

  TYPE *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  HIP_CHECK(hipMalloc((void**)&d_a, nbytes));
  HIP_CHECK(hipMalloc((void**)&d_b, nbytes));
  HIP_CHECK(hipMalloc((void**)&d_c, nbytes));
  HIP_CHECK(hipMemcpy(d_a, h_a.data(), nbytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_b, h_b.data(), nbytes, hipMemcpyHostToDevice));

  kernel_arg_t args{};
  args.num_points = n;
  args.src0_addr  = (uint64_t)(uintptr_t)d_a;
  args.src1_addr  = (uint64_t)(uintptr_t)d_b;
  args.dst_addr   = (uint64_t)(uintptr_t)d_c;

  int warp = 1;
  HIP_CHECK(hipDeviceGetAttribute(&warp, hipDeviceAttributeWarpSize, 0));
  uint32_t block = (uint32_t)warp;
  uint32_t grid  = (n + block - 1) / block;
  HIP_CHECK(hipLaunchKernelBlob(fn, dim3(grid), dim3(block), &args, sizeof(args)));
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipMemcpy(h_c.data(), d_c, nbytes, hipMemcpyDeviceToHost));

  int errors = 0;
  for (uint32_t i = 0; i < n; ++i) {
    TYPE ref = h_a[i] + h_b[i];
    if (!float_eq(h_c[i], ref)) {
      if (errors < 16) {
        std::printf("*** [%u] expected=%f actual=%f\n", i, (float)ref, (float)h_c[i]);
      }
      ++errors;
    }
  }

  HIP_CHECK(hipFree(d_a));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipFree(d_c));
  HIP_CHECK(hipModuleUnload(module));

  if (errors) {
    std::printf("FAILED! - %d errors\n", errors);
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
