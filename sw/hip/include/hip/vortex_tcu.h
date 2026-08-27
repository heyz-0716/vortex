#ifndef HIP_VORTEX_TCU_H
#define HIP_VORTEX_TCU_H

#include <vx_tensor.h>

namespace hip {
namespace wmma {

using vortex::tensor::row_major;
using vortex::tensor::col_major;
using vortex::tensor::smem_matrix_desc;
using vortex::tensor::vx_make_smem_desc;

template <uint32_t NT, typename It, typename Ot,
          bool is_sparse = false, uint32_t NR = 8, uint32_t DK = 0>
using wmma_context = vortex::tensor::wmma_context<NT, It, Ot, is_sparse, NR, DK>;

template <uint32_t NT, typename It, typename Ot,
          bool is_sparse = false, uint32_t NRC = 8>
using wgmma_context = vortex::tensor::wgmma_context<NT, It, Ot, is_sparse, NRC>;

} // namespace wmma
} // namespace hip

#endif
