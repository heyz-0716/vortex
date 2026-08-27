#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#ifndef TYPE
#define TYPE float
#endif

typedef struct {
  uint32_t seq;
  uint32_t dim;
  uint64_t src_addr;
  uint64_t cos_addr;
  uint64_t sin_addr;
  uint64_t dst_addr;
} kernel_arg_t;

#endif
