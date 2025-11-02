#pragma once

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <mma.h>
#include <vector>

#include "./utils.cuh"

namespace ac4k {
namespace kernel1 {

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

#pragma unroll
  for (int i = 0; i < c_tile.ne; ++i) {
    /// Initialize C(accumulator) tile to 0
    c_tile.x[i] = 0.0f;
  }

  const int tid = threadIdx.x;

  for (int k_tile = 0; k_tile < K / TILE_K; ++k_tile) {
    const __nv_bfloat16 *A_tile = &A[tile_row * TILE_M * K + k_tile * TILE_K];
    const __nv_bfloat16 *B_tile = &B[k_tile * TILE_K + tile_col * TILE_N * K];

/// Load A fragments
#pragma unroll
    for (int idx = 0; idx < a_tile.ne; ++idx) {
      a_tile.x[idx] =
          A_tile[a_tile.get_row(tid, idx) * K + a_tile.get_col(tid, idx)];
    }

/// Load B fragments
#pragma unroll
    for (int idx = 0; idx < b_tile.ne; ++idx) {
      b_tile.x[idx] =
          B_tile[b_tile.get_row(tid, idx) + b_tile.get_col(tid, idx) * K];
    }

    /// mma instruction expects 32-bit int registers, we cast
    const int *a_regs = (const int *)a_tile.x;
    const int *b_regs = (const int *)b_tile.x;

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

} // end namespace kernel1

void run_mma_kernel1(int M, int N, int K, __nv_bfloat16 *A, __nv_bfloat16 *B,
                     __nv_bfloat16 *C) {
  using namespace kernel1;

  dim3 grid_large(N / TILE_N, M / TILE_M);
  dim3 block_large(32);

  mma_kernel<<<grid_large, block_large>>>(A, B, C, M, N, K);
}

} // end namespace ac4k
