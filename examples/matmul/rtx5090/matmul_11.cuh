#pragma once

#include <algorithm>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda/barrier>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "./utils.cuh"

namespace ac4k {
namespace kernel11 {

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;

//===----------------------------------------------------------------------===//
// Define tile size for block level, warp level and atomic level
//===----------------------------------------------------------------------===//

/// Block level tile size
const int TILE_BLOCK_M = 128;
const int TILE_BLOCK_N = 128;
const int TILE_BLOCK_K = 32;
const int TILE_BLOCK_A_ELES = TILE_BLOCK_M * TILE_BLOCK_K;
const int TILE_BLOCK_B_ELES = TILE_BLOCK_N * TILE_BLOCK_K;
const int TILE_IN_ELES = TILE_BLOCK_A_ELES + TILE_BLOCK_B_ELES;

/// Warp level tile size
const int TILE_WARP_M = 64;
const int TILE_WARP_N = 64;
const int TILE_WARP_K = 32;

/// Atomic level tile size
const int TILE_ATOMIC_M = 16;
const int TILE_ATOMIC_N = 8;
const int TILE_ATOMIC_K = 16;

const int WARP_M_NUM = TILE_BLOCK_M / TILE_WARP_M;
const int WARP_N_NUM = TILE_BLOCK_N / TILE_WARP_N;
const int WARP_NUM = WARP_M_NUM * WARP_N_NUM;

//===----------------------------------------------------------------------===//
// Define mutiple buffer stage
//===----------------------------------------------------------------------===//

const int STAGE = 2;

//===----------------------------------------------------------------------===//
// Consumer & Producer
//===----------------------------------------------------------------------===//

const int CONSUMER_THREAD_NUM = WARP_NUM * 32;
const int PRODUCER_THREAD_NUM = 32;

//===----------------------------------------------------------------------===//
// Create tma tensor map
//===----------------------------------------------------------------------===//

template <int BlockMajorSize, int BlockMinorSize,
          CUtensorMapSwizzle Swizzle = CU_TENSOR_MAP_SWIZZLE_NONE>
__host__ static __forceinline__ CUtensorMap create_tensor_map(
    __nv_bfloat16 *gmem_ptr, int global_major_size, int global_minor_size) {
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

  cuTensorMapEncodeTiled(
      &template_tensor_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, gmem_address,
      gmem_prob_shape, gmem_prob_stride + 1, smem_box_shape, smem_box_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, Swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  return template_tensor_map;
}

//===----------------------------------------------------------------------===//
// Mbarrier
//===----------------------------------------------------------------------===//

__device__ static __forceinline__ void init_barrier(uint64_t *bar, int count) {
  uint32_t bar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar_ptr),
               "r"(count));
}

__device__ static __forceinline__ void expect_bytes(uint64_t *bar,
                                                    uint32_t bytes) {
  uint32_t bar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" ::
          "r"(bar_ptr),
      "r"(bytes));
}

__device__ static __forceinline__ void wait(uint64_t *bar, int phase) {
  uint32_t mbar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "{\n"
      ".reg .pred                P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
      "@P1                       bra.uni DONE;\n"
      "bra.uni                   LAB_WAIT;\n"
      "DONE:\n"
      "}\n" ::"r"(mbar_ptr),
      "r"(phase));
}

__device__ static __forceinline__ void arrive(uint64_t *bar,
                                              uint32_t count = 1) {
  uint32_t mbar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0], %1;\n"
               :
               : "r"(mbar_ptr), "r"(count)
               : "memory");
}

//===----------------------------------------------------------------------===//
// TMA with mbarrier
//===----------------------------------------------------------------------===//

__device__ static __forceinline__ void load_async(void *dst,
                                                  void const *const tma_map,
                                                  uint64_t *bar, int global_row,
                                                  int global_col) {
  uint64_t tma_ptr = reinterpret_cast<uint64_t>(tma_map);
  uint32_t mbar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  uint32_t dst_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));

  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::"
               "complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];"
               :
               : "r"(dst_ptr), "l"(tma_ptr), "r"(mbar_ptr), "r"(global_col),
                 "r"(global_row)
               : "memory");
}

//===----------------------------------------------------------------------===//
// Counter util function
//===----------------------------------------------------------------------===//

__device__ int lock = 0;

__device__ static __forceinline__ void acquire_lock(int *lock) {
  while (atomicCAS(lock, 0, 1) != 0) {
    ;
  }
  __threadfence();
}

__device__ static __forceinline__ void release_lock(int *lock) {
  __threadfence();
  atomicExch(lock, 0);
}

__device__ static __forceinline__ int block_id(int *counter) {
  acquire_lock(&lock);
  int id = (*counter)++;
  release_lock(&lock);
  return id;
}

//===----------------------------------------------------------------------===//
// Matrix matmul kernel
// A/B/C bf16 dtype, accumulator dtype:float
// A shape:MxK stride:Kx1 matrix, row major
// B shape:KxN stride:1xK matrix, col major
// C shape:MxN stride:1xM matrix, row major
//===----------------------------------------------------------------------===//

template <CUtensorMapSwizzle Swizzle>
__launch_bounds__(CONSUMER_THREAD_NUM + PRODUCER_THREAD_NUM) __global__
    void mma_kernel(const __nv_bfloat16 *A, const __nv_bfloat16 *B,
                    __nv_bfloat16 *C, int M, int N, int K,
                    const __grid_constant__ CUtensorMap a_tensor_map,
                    const __grid_constant__ CUtensorMap b_tensor_map,
                    int *counter, int *space) {
  //===----------------------------------------------------------------------===//
  // Distribute for block, warp
  //===----------------------------------------------------------------------===//

  int tid = threadIdx.x;
  bool is_consumer = tid < CONSUMER_THREAD_NUM;
  bool is_producer = tid >= CONSUMER_THREAD_NUM;

  __shared__ int shred_block_id;
  if (tid == 0) {
    shred_block_id = block_id(counter);
    if (shred_block_id + 1 == M / TILE_BLOCK_M * N / TILE_BLOCK_N) {
      *counter = 0;
    }
  }
  __syncthreads();

  int block_m = space[2 * shred_block_id] * TILE_BLOCK_M;
  int block_n = space[2 * shred_block_id + 1] * TILE_BLOCK_N;
  int warp_id = tid / 32;
  int warp_id_m = warp_id % WARP_M_NUM;
  int warp_id_n = warp_id / WARP_M_NUM;
  int warp_m = warp_id_m * TILE_WARP_M;
  int warp_n = warp_id_n * TILE_WARP_N;
  int lane_id = tid % 32;

  //===----------------------------------------------------------------------===//
  // Define fragment for a, b and c operand
  //===----------------------------------------------------------------------===//

  AFrag_16x16<__nv_bfloat16> a_frag;
  BFrag_16x8<__nv_bfloat16> b_frag;
  CFrag_16x8<float> c_frag[TILE_WARP_M / TILE_ATOMIC_M]
                          [TILE_WARP_N / TILE_ATOMIC_N];

  /// Init c fragment with 0.0
  if (is_consumer) {
#pragma unroll
    for (int row = 0; row < TILE_WARP_M / TILE_ATOMIC_M; ++row) {
#pragma unroll
      for (int col = 0; col < TILE_WARP_N / TILE_ATOMIC_N; ++col) {
#pragma unroll
        for (int i = 0; i < c_frag[row][col].ne; ++i) {
          c_frag[row][col].x[i] = 0.0f;
        }
      }
    }
  }

  //===----------------------------------------------------------------------===//
  // Define shared memory for a and b operand
  //===----------------------------------------------------------------------===//

  extern __shared__ __align__(1024) __nv_bfloat16 smem[];
  __nv_bfloat16 *a_shared = smem;
  __nv_bfloat16 *b_shared = a_shared + STAGE * TILE_BLOCK_A_ELES;

  //===----------------------------------------------------------------------===//
  // Define brrier for a and b tma
  //===----------------------------------------------------------------------===//

  __shared__ __align__(8) uint64_t empty_bar[STAGE];
  __shared__ __align__(8) uint64_t full_bar[STAGE];
  if (is_producer) {
#pragma unroll
    for (int i = 0; i < STAGE; ++i) {
      init_barrier(&empty_bar[i], WARP_NUM);
      init_barrier(&full_bar[i], 1);
    }
  }
  asm volatile("barrier.cluster.arrive;\n" : :);
  asm volatile("barrier.cluster.wait;\n" : :);

  //===----------------------------------------------------------------------===//
  // Producer
  //===----------------------------------------------------------------------===//

  if (is_producer && tid == CONSUMER_THREAD_NUM) {
    for (int block_k = 0, stage = 0, phase = 0; block_k < K;
         block_k += TILE_BLOCK_K, ++stage) {
      if (stage == STAGE) {
        stage = 0;
        phase ^= 1;
      }

      wait(&empty_bar[stage], phase);

      load_async(a_shared + stage * TILE_BLOCK_A_ELES, &a_tensor_map,
                 &full_bar[stage], block_m, block_k);
      load_async(b_shared + stage * TILE_BLOCK_B_ELES, &b_tensor_map,
                 &full_bar[stage], block_n, block_k);

      expect_bytes(&full_bar[stage], TILE_IN_ELES * sizeof(__nv_bfloat16));
    } // end loop block_k
  }

  //===----------------------------------------------------------------------===//
  // Consumer
  //===----------------------------------------------------------------------===//

  if (is_consumer) {
    if (lane_id == 0) {
#pragma unroll
      for (int i = 0; i < STAGE; ++i) {
        arrive(&empty_bar[i], 1);
      }
    }

    //===----------------------------------------------------------------------===//
    // Loop
    //===----------------------------------------------------------------------===//

    for (int block_k = 0, stage = 0, phase = 0; block_k < K;
         block_k += TILE_BLOCK_K, ++stage) {
      if (stage == STAGE) {
        stage = 0;
        phase ^= 1;
      }

      wait(&full_bar[stage], phase);

#pragma unroll
      for (int warp_k = 0; warp_k < TILE_BLOCK_K; warp_k += TILE_WARP_K) {
#pragma unroll
        for (int atomic_k = 0; atomic_k < TILE_WARP_K;
             atomic_k += TILE_ATOMIC_K) {

#pragma unroll
          for (int atomic_m_cnt = 0; atomic_m_cnt < TILE_WARP_M / TILE_ATOMIC_M;
               ++atomic_m_cnt) {
            int atomic_m = atomic_m_cnt * TILE_ATOMIC_M;

            /// Load shared to fragment for A operand
            int *a_regs = (int *)a_frag.x;
            int a_shared_row = warp_m + atomic_m + (lane_id % 16);
            int a_shared_col = warp_k + atomic_k + (lane_id / 16) * 8;
            int a_shared_row_swiz = SwizzleIndexMap<Swizzle>::get_row(
                a_shared_row, a_shared_col, sizeof(__nv_bfloat16));
            int a_shared_col_swiz = SwizzleIndexMap<Swizzle>::get_col(
                a_shared_row, a_shared_col, sizeof(__nv_bfloat16));
            uint32_t a_addr = __cvta_generic_to_shared(
                a_shared + stage * TILE_BLOCK_A_ELES +
                a_shared_row_swiz * TILE_BLOCK_K + a_shared_col_swiz);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                         "{%0, %1, %2, %3}, [%4];"
                         : "=r"(a_regs[0]), "=r"(a_regs[1]), "=r"(a_regs[2]),
                           "=r"(a_regs[3])
                         : "r"(a_addr));

#pragma unroll
            for (int atomic_n_cnt = 0;
                 atomic_n_cnt < TILE_WARP_N / TILE_ATOMIC_N; ++atomic_n_cnt) {
              int atomic_n = atomic_n_cnt * TILE_ATOMIC_N;

              /// Load shared to fragment for B operand
              int *b_regs = (int *)b_frag.x;
              int b_shared_row = warp_n + atomic_n + (lane_id % 8);
              int b_shared_col = warp_k + atomic_k + ((lane_id % 16) / 8) * 8;
              int b_shared_row_swiz = SwizzleIndexMap<Swizzle>::get_row(
                  b_shared_row, b_shared_col, sizeof(__nv_bfloat16));
              int b_shared_col_swiz = SwizzleIndexMap<Swizzle>::get_col(
                  b_shared_row, b_shared_col, sizeof(__nv_bfloat16));
              uint32_t b_addr = __cvta_generic_to_shared(
                  b_shared + stage * TILE_BLOCK_B_ELES +
                  b_shared_row_swiz * TILE_BLOCK_K + b_shared_col_swiz);
              asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 "
                           "{%0, %1}, [%2];"
                           : "=r"(b_regs[0]), "=r"(b_regs[1])
                           : "r"(b_addr));

              /// Perform mma
              asm volatile(
                  "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                  "{%0, %1, %2, %3}, "
                  "{%4, %5, %6, %7}, "
                  "{%8, %9}, "
                  "{%0, %1, %2, %3};\n"
                  : "+f"(c_frag[atomic_m_cnt][atomic_n_cnt].x[0]),
                    "+f"(c_frag[atomic_m_cnt][atomic_n_cnt].x[1]),
                    "+f"(c_frag[atomic_m_cnt][atomic_n_cnt].x[2]),
                    "+f"(c_frag[atomic_m_cnt][atomic_n_cnt].x[3])
                  : "r"(a_regs[0]), "r"(a_regs[1]), "r"(a_regs[2]),
                    "r"(a_regs[3]), "r"(b_regs[0]), "r"(b_regs[1]));
            } // end loop atomic_n_cnt
          } // end loop atomic_m_cnt
        } // end loop atomic_k
      } // end loop warp_k

      if (lane_id == 0) {
        arrive(&empty_bar[stage], 1);
      }
    } // end loop block_k

    //===----------------------------------------------------------------------===//
    // Epilogue
    //===----------------------------------------------------------------------===//

#pragma unroll
    for (int atomic_m_cnt = 0; atomic_m_cnt < TILE_WARP_M / TILE_ATOMIC_M;
         ++atomic_m_cnt) {
#pragma unroll
      for (int atomic_n_cnt = 0; atomic_n_cnt < TILE_WARP_N / TILE_ATOMIC_N;
           ++atomic_n_cnt) {
        int c01;
        __nv_bfloat16 *c01_bf16 = (__nv_bfloat16 *)(&c01);
        c01_bf16[0] =
            __float2bfloat16_rn(c_frag[atomic_m_cnt][atomic_n_cnt].x[0]);
        c01_bf16[1] =
            __float2bfloat16_rn(c_frag[atomic_m_cnt][atomic_n_cnt].x[1]);
        int thread_m_c0 =
            atomic_m_cnt * TILE_ATOMIC_M +
            c_frag[atomic_m_cnt][atomic_n_cnt].get_row(lane_id, 0);
        int thread_n_c0 =
            atomic_n_cnt * TILE_ATOMIC_N +
            c_frag[atomic_m_cnt][atomic_n_cnt].get_col(lane_id, 0);
        int m_c0 = block_m + warp_m + thread_m_c0;
        int n_c0 = block_n + warp_n + thread_n_c0;
        *((int *)(C + m_c0 * N + n_c0)) = c01;

        int c23;
        __nv_bfloat16 *c23_bf16 = (__nv_bfloat16 *)(&c23);
        c23_bf16[0] =
            __float2bfloat16_rn(c_frag[atomic_m_cnt][atomic_n_cnt].x[2]);
        c23_bf16[1] =
            __float2bfloat16_rn(c_frag[atomic_m_cnt][atomic_n_cnt].x[3]);
        int thread_m_c2 =
            atomic_m_cnt * TILE_ATOMIC_M +
            c_frag[atomic_m_cnt][atomic_n_cnt].get_row(lane_id, 2);
        int thread_n_c2 =
            atomic_n_cnt * TILE_ATOMIC_N +
            c_frag[atomic_m_cnt][atomic_n_cnt].get_col(lane_id, 2);
        int m_c2 = block_m + warp_m + thread_m_c2;
        int n_c2 = block_n + warp_n + thread_n_c2;
        *((int *)(C + m_c2 * N + n_c2)) = c23;
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// Hilbert map
//===----------------------------------------------------------------------===//

/// @brief Thread block luanch id
int *dcounter = nullptr;
/// @brief Hilbert map(i, j) for all thread block
int *dspace = nullptr;
/// @brief Hilbert map(i, j) for current thread block
struct Point2 {
  int i, j;
};

__host__ static __forceinline__ Point2 hilbert2(int s, int ROW, int COL) {
  assert(ROW == COL || ROW == COL / 2);
  int i = 0, j = 0;
  int t = s;
  for (int k = 1; k < std::max(ROW, COL); k *= 2) {
    int bi = 1 & (t / 2); // local gray code, u shape top left to bottom left
    int bj = 1 & (t ^ bi);
    if (bj == 0) {
      if (bi == 1) {
        i = k - 1 - i; // flip up-down
        j = k - 1 - j; // flip left-right
      }
      int tmp = i; // transpose
      i = j;
      j = tmp;
    }
    i += k * bi;
    j += k * bj;
    t /= 4;
  }
  return {i, j};
}

__host__ static __forceinline__ void init_hilbert(int *space, int ROW,
                                                  int COL) {
  for (int i = 0; i < ROW * COL; ++i) {
    auto point2 = hilbert2(i, ROW, COL);
    space[i * 2] = point2.i;
    space[i * 2 + 1] = point2.j;
  }
}

} // namespace kernel11

void run_mma_kernel11(int M, int N, int K, __nv_bfloat16 *A, __nv_bfloat16 *B,
                      __nv_bfloat16 *C) {
  using namespace kernel11;

  /// Swap a and b since c is col major
  std::swap(M, N);
  std::swap(A, B);

  /// Grid and block size
  dim3 grid(N / TILE_BLOCK_N, M / TILE_BLOCK_M);
  dim3 block(CONSUMER_THREAD_NUM + PRODUCER_THREAD_NUM);

  /// TMA description
  CUtensorMap a_tensor_map =
      create_tensor_map<TILE_BLOCK_M, TILE_BLOCK_K, CU_TENSOR_MAP_SWIZZLE_64B>(
          A, M, K);
  CUtensorMap b_tensor_map =
      create_tensor_map<TILE_BLOCK_N, TILE_BLOCK_K, CU_TENSOR_MAP_SWIZZLE_64B>(
          B, N, K);

  /// Set dynamic shared memory size
  auto *kernel = mma_kernel<CU_TENSOR_MAP_SWIZZLE_64B>;
  size_t smem_size = (TILE_BLOCK_A_ELES * sizeof(__nv_bfloat16) +
                      TILE_BLOCK_B_ELES * sizeof(__nv_bfloat16)) *
                     STAGE;
  CHECK_CUDA_ERROR(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  /// Init hilbert map
  if (!dcounter) {
    auto *counter = (int *)malloc(sizeof(int));
    *counter = 0;
    CHECK_CUDA_ERROR(cudaMalloc((void **)&dcounter, sizeof(int)));
    CHECK_CUDA_ERROR(
        cudaMemcpy(dcounter, counter, sizeof(int), cudaMemcpyHostToDevice));

    auto *space = (int *)malloc(/* i/j */ 2 * sizeof(int) * N / TILE_BLOCK_N *
                                M / TILE_BLOCK_M);
    init_hilbert(space, M / TILE_BLOCK_M, N / TILE_BLOCK_N);
    CHECK_CUDA_ERROR(cudaMalloc((void **)&dspace, /* i/j */ 2 * sizeof(int) *
                                                      N / TILE_BLOCK_N * M /
                                                      TILE_BLOCK_M));
    CHECK_CUDA_ERROR(cudaMemcpy(dspace, space,
                                /* i/j */ 2 * sizeof(int) * N / TILE_BLOCK_N *
                                    M / TILE_BLOCK_M,
                                cudaMemcpyHostToDevice));
  }

  /// Launch kernel
  kernel<<<grid, block, smem_size>>>(A, B, C, M, N, K, a_tensor_map,
                                     b_tensor_map, dcounter, dspace);
}
} // end namespace ac4k
