#pragma once

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <mma.h>
#include <vector>

#include "./utils.cuh"

namespace ac4k {
namespace kernel2 {

//===----------------------------------------------------------------------===//
// Define tile size for mma inst
//===----------------------------------------------------------------------===//

const int TILE_M = 16;
const int TILE_N = 8;
const int TILE_K = 16;

//===----------------------------------------------------------------------===//
// Matrix matmul kernel
// A/B/C bf16 dtype, accumulator dtype:float
// A shape:MxK stride:Kx1 matrix, row major
// B shape:KxN stride:1xK matrix, col major
// C shape:MxN stride:1xM matrix, col major
//===----------------------------------------------------------------------===//

__global__ void mma_kernel(const __nv_bfloat16 *A, const __nv_bfloat16 *B,
                           __nv_bfloat16 *C, int M, int N, int K) {
  int tile_row = blockIdx.y;
  int tile_col = blockIdx.x;

  /// Each thread has a copy of this tile
  AFrag_16x16<__nv_bfloat16> a_tile;
  BFrag_16x8<__nv_bfloat16> b_tile;
  CFrag_16x8<float> c_tile;

  /// Shared mem for a and b operand
  __shared__ alignas(16) __nv_bfloat16 A_shared[TILE_M][TILE_K];
  __shared__ alignas(16) __nv_bfloat16 B_shared[TILE_K][TILE_N];

#pragma unroll
  for (int i = 0; i < c_tile.ne; ++i) {
    /// Initialize C(accumulator) tile to 0
    c_tile.x[i] = 0.0f;
  }

  const int tid = threadIdx.x;
  const int lane = tid & 31;

  for (int k_tile = 0; k_tile < K / TILE_K; ++k_tile) {
    /// Load shared mem for A
    if (lane < TILE_M) {
#pragma unroll
      for (int idx = 0; idx < TILE_K; ++idx) {
        A_shared[lane][idx] =
            A[(lane + tile_row * TILE_M) * K + idx + k_tile * TILE_K];
      }
    }
    /// Load shared mem for B
    if (lane < TILE_K) {
#pragma unroll
      for (int idx = 0; idx < TILE_N; ++idx) {
        B_shared[lane][idx] =
            B[lane + k_tile * TILE_K + (idx + tile_col * TILE_N) * K];
      }
    }

    int *a_regs = (int *)a_tile.x;
    int *b_regs = (int *)b_tile.x;

    int lane_id = tid;
    uint32_t a_addr =
        __cvta_generic_to_shared(&A_shared[(lane_id % 16)][(lane_id / 16) * 8]);
    uint32_t b_addr = __cvta_generic_to_shared(&B_shared[(lane_id % 16)]);

    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                 "{%0, %1, %2, %3}, [%4];"
                 : "=r"(a_regs[0]), "=r"(a_regs[1]), "=r"(a_regs[2]),
                   "=r"(a_regs[3])
                 : "r"(a_addr));

    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.trans.b16 "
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

} // end namespace kernel2

void run_mma_kernel2(int M, int N, int K, __nv_bfloat16 *A, __nv_bfloat16 *B,
                     __nv_bfloat16 *C) {
  using namespace kernel2;

  dim3 grid_large(N / TILE_N, M / TILE_M);
  dim3 block_large(32);

  kernel2::mma_kernel<<<grid_large, block_large>>>(A, B, C, M, N, K);
}

} // end namespace ac4k
