#ifndef HIP_NATIVE_CHECK_H
#define HIP_NATIVE_CHECK_H

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define HIP_CHECK(_expr)                                                      \
  do {                                                                        \
    hipError_t _err = (_expr);                                                \
    if (_err != hipSuccess) {                                                 \
      std::fprintf(stderr, "HIP error: '%s' returned %d (%s)\n",              \
                   #_expr, (int)_err, hipGetErrorString(_err));               \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

#endif
