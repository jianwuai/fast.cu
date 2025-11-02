#pragma once

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <mma.h>
#include <vector>

#include "./utils.cuh"

namespace ac4k {
namespace kernel3 {

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;

//===----------------------------------------------------------------------===//
// Define tile size for mma inst
//===----------------------------------------------------------------------===//

const int TILE_M = 16;
const int TILE_N = 8;
const int TILE_K = 16;

template <int BlockMajorSize, int BlockMinorSize>
__forceinline__ CUtensorMap create_tensor_map(__nv_bfloat16 *gmem_ptr,
                                              int global_major_size,
                                              int global_minor_size) {
  CUtensorMap template_tensor_map{};

  void *gmem_address = (void *)gmem_ptr;
  uint64_t gmem_prob_shape[5] = {static_cast<uint64_t>(global_minor_size),
                                 static_cast<uint64_t>(global_major_size), 1, 1,
                                 1};
  uint64_t gmem_prob_stride[5] = {sizeof(__nv_bfloat16),
                                  sizeof(__nv_bfloat16) * global_minor_size, 0,
                                  0, 0};
  uint32_t smem_box_shape[5] = {static_cast<uint64_t>(BlockMinorSize),
                                static_cast<uint64_t>(BlockMajorSize), 1, 1, 1};
  uint32_t smem_box_stride[5] = {1, 1, 1, 1, 1};

  CUresult result = cuTensorMapEncodeTiled(
      &template_tensor_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, gmem_address,
      gmem_prob_shape, gmem_prob_stride + 1, smem_box_shape, smem_box_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  assert(result == CUDA_SUCCESS);

  return template_tensor_map;
}

//===----------------------------------------------------------------------===//
// Matrix matmul kernel
// A/B/C bf16 dtype, accumulator dtype:float
// A shape:MxK stride:Kx1 matrix, row major
// B shape:KxN stride:1xK matrix, col major
// C shape:MxN stride:1xM matrix, col major
//===----------------------------------------------------------------------===//

__global__ void mma_kernel(const __nv_bfloat16 *A, const __nv_bfloat16 *B,
                           __nv_bfloat16 *C, int M, int N, int K,
                           const __grid_constant__ CUtensorMap a_tensor_map,
                           const __grid_constant__ CUtensorMap b_tensor_map) {
  int tile_row = blockIdx.y;
  int tile_col = blockIdx.x;

  /// Each thread has a copy of this tile
  AFrag_16x16<__nv_bfloat16> a_tile;
  BFrag_16x8<__nv_bfloat16> b_tile;
  CFrag_16x8<float> c_tile;

  /// Shared mem for a and b operand
  __shared__ alignas(16) __nv_bfloat16 A_shared[TILE_M][TILE_K];
  __shared__ alignas(16) __nv_bfloat16 B_shared[TILE_N][TILE_K];

#pragma unroll
  for (int i = 0; i < c_tile.ne; ++i) {
    /// Initialize C(accumulator) tile to 0
    c_tile.x[i] = 0.0f;
  }

  const int tid = threadIdx.x;
  const int lane = tid & 31;

  __shared__ barrier barA;
  __shared__ barrier barB;
  if (threadIdx.x == 0) {
    init(&barA, blockDim.x);
    init(&barB, blockDim.x);
    cde::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  barrier::arrival_token tokenA, tokenB;
  for (int k_tile = 0; k_tile < K / TILE_K; ++k_tile) {
    /// Load a/b from global to shared memory
    if (threadIdx.x == 0) {
      cde::cp_async_bulk_tensor_2d_global_to_shared(
          A_shared, &a_tensor_map, k_tile * TILE_K, tile_row * TILE_M, barA);
      tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(A_shared));
      cde::cp_async_bulk_tensor_2d_global_to_shared(
          B_shared, &b_tensor_map, k_tile * TILE_K, tile_col * TILE_N, barB);
      tokenB = cuda::device::barrier_arrive_tx(barB, 1, sizeof(B_shared));
    } else {
      tokenA = barA.arrive();
      tokenB = barB.arrive();
    }
    barA.wait(std::move(tokenA));
    barB.wait(std::move(tokenB));
    __syncthreads();

    int *a_regs = (int *)a_tile.x;
    int *b_regs = (int *)b_tile.x;

    int lane_id = tid;
    uint32_t a_addr =
        __cvta_generic_to_shared(&A_shared[(lane_id % 16)][(lane_id / 16) * 8]);
    uint32_t b_addr = __cvta_generic_to_shared(
        &B_shared[(lane_id % 8)][((lane_id % 16) / 8) * 8]);

    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                 "{%0, %1, %2, %3}, [%4];"
                 : "=r"(a_regs[0]), "=r"(a_regs[1]), "=r"(a_regs[2]),
                   "=r"(a_regs[3])
                 : "r"(a_addr));

    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 "
                 "{%0, %1}, [%2];"
                 : "=r"(b_regs[0]), "=r"(b_regs[1])
                 : "r"(b_addr));

    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, "
                 "{%4, %5, %6, %7}, "
                 "{%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+f"(c_tile.x[0]), "+f"(c_tile.x[1]), "+f"(c_tile.x[2]),
                   "+f"(c_tile.x[3])
                 : "r"(a_regs[0]), "r"(a_regs[1]), "r"(a_regs[2]),
                   "r"(a_regs[3]), "r"(b_regs[0]), "r"(b_regs[1]));
  }

/// Write back to C
#pragma unroll
  for (int i = 0; i < c_tile.ne; ++i) {
    int row = c_tile.get_row(tid, i);
    int col = c_tile.get_col(tid, i);

    C[tile_row * TILE_M + row + (tile_col * TILE_N + col) * M] =
        __float2bfloat16_rn(c_tile.x[i]);
  }
}

} // namespace kernel3

void run_mma_kernel3(int M, int N, int K, __nv_bfloat16 *A, __nv_bfloat16 *B,
                     __nv_bfloat16 *C) {
  using namespace kernel3;

  dim3 grid_large(N / TILE_N, M / TILE_M);
  dim3 block_large(32);

  /// tma description
  CUtensorMap a_tensor_map = create_tensor_map<TILE_M, TILE_K>(A, M, K);
  CUtensorMap b_tensor_map = create_tensor_map<TILE_N, TILE_K>(B, N, K);

  mma_kernel<<<grid_large, block_large>>>(A, B, C, M, N, K, a_tensor_map,
                                          b_tensor_map);
}

} // end namespace ac4k
