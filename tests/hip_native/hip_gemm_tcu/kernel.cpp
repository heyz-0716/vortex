#include "common.h"
#include <hip/hip_runtime.h>
#include <hip/vortex_tcu.h>

namespace vt = vortex::tensor;
using ctx = hip::wmma::wmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE>;

__global__ void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto pA = reinterpret_cast<ctx::input_t *>(arg->A_addr);
  auto pB = reinterpret_cast<ctx::input_t *>(arg->B_addr);
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);

  uint32_t N = arg->N;
  uint32_t K = arg->K;

  ctx::fragment_a   fragA;
  ctx::fragment_b   fragB;
  ctx::fragment_acc fragC;

  uint32_t tile_row = blockIdx.y * ctx::tileM;
  uint32_t tile_col = blockIdx.x * ctx::tileN;

  ctx::fill_fragment(fragC, 0);

  for (uint32_t i = 0; i < K; i += ctx::tileK) {
    auto pTileA = pA + tile_row * K + i;
    auto pTileB = pB + tile_col * K + i;
    ctx::load_matrix_sync(fragA, pTileA, K);
    ctx::load_matrix_sync<hip::wmma::col_major>(fragB, pTileB, K);
    ctx::mma_sync(fragC, fragA, fragB, fragC);
  }

  auto pTileC = pC + tile_row * N + tile_col;
  ctx::store_matrix_sync(pTileC, fragC, N);
}
