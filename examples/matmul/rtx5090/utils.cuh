#pragma once

#include <iostream>
#include <string>

#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>

//===----------------------------------------------------------------------===//
// Error - checking macro
//===----------------------------------------------------------------------===//

/// Check CUDA Runtime API
#define CHECK_CUDA_ERROR(call)                                                 \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      std::cerr << "CUDA Runtime error at " << __FILE__ << ":" << __LINE__     \
                << " - ";                                                      \
      std::cerr << cudaGetErrorString(err) << " (" << #call << ")"             \
                << std::endl;                                                  \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

/// Check CUDA Driver API
#define CHECK_CUDA_DRIVER_ERROR(call)                                          \
  do {                                                                         \
    CUresult err = call;                                                       \
    if (err != CUDA_SUCCESS) {                                                 \
      const char *errName = nullptr;                                           \
      const char *errDesc = nullptr;                                           \
      cuGetErrorName(err, &errName);                                           \
      cuGetErrorString(err, &errDesc);                                         \
      std::cerr << "CUDA Driver error at " << __FILE__ << ":" << __LINE__      \
                << " - ";                                                      \
      std::cerr << (errName ? errName : "Unknown") << ": "                     \
                << (errDesc ? errDesc : "No description") << " (" << #call     \
                << ")" << std::endl;                                           \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

namespace ac4k {

//===----------------------------------------------------------------------===//
// A, B and C fragment description
//===----------------------------------------------------------------------===//

template <typename T> struct AFrag_16x16 {
  static constexpr size_t ne = 8; // num of elements per thread

  T x[ne];

  __forceinline__ static __device__ size_t get_row(int tid, int l) {
    int group_id = tid >> 2;
    return group_id + 8 * ((l / 2) % 2);
  }

  __forceinline__ static __device__ size_t get_col(int tid, int l) {
    return 2 * (tid % 4) + (l % 2) + 8 * (l / 4);
  }
};

template <typename T> struct BFrag_16x8 {
  static constexpr size_t ne = 4;
  T x[ne] = {};
  __forceinline__ static __device__ size_t get_row(int tid, int l) {
    return (tid % 4) * 2 + (l % 2) + 8 * (l / 2);
  }

  __forceinline__ static __device__ size_t get_col(int tid, int l) {
    return tid >> 2;
  }
};

template <typename T> struct CFrag_16x8 {
  static constexpr size_t ne = 4;
  T x[ne] = {};

  __forceinline__ static __device__ size_t get_row(int tid, int l) {
    return (tid >> 2) + 8 * (l / 2);
  }

  __forceinline__ static __device__ size_t get_col(int tid, int l) {
    return 2 * (tid % 4) + (l % 2);
  }
};

//===----------------------------------------------------------------------===//
// Swizzle
//===----------------------------------------------------------------------===//

template <CUtensorMapSwizzle Swizzle = CU_TENSOR_MAP_SWIZZLE_NONE>
struct SwizzleIndexMap {
  __forceinline__ static __device__ int get_row(int row, int col, int bpe) {
    return row;
  }

  __forceinline__ static __device__ int get_col(int row, int col, int bpe) {
    return col;
  }
};

template <> struct SwizzleIndexMap<CU_TENSOR_MAP_SWIZZLE_128B> {
  __forceinline__ static __device__ int get_row(int row, int col, int bpe) {
    return row;
  }

  __forceinline__ static __device__ int get_col(int row, int col, int bpe) {
    int int4_row = row;
    int int4_col = col * bpe / sizeof(int4);
    return ((int4_row % 8) ^ int4_col) * sizeof(int4) / bpe;
  }
};

template <> struct SwizzleIndexMap<CU_TENSOR_MAP_SWIZZLE_64B> {
  __forceinline__ static __device__ int get_row(int row, int col, int bpe) {
    return row;
  }

  __forceinline__ static __device__ int get_col(int row, int col, int bpe) {
    // int index = (row * 64 + col * bpe) / sizeof(int4);
    // // int new_row = index / (128 / sizeof(int4));
    // int new_row = row * 64 / 128;
    // int new_col = index % (128 / sizeof(int4));
    // int row_swiz = new_row;
    // int col_swiz = (row_swiz % 4) ^ new_col;
    // int index_swiz = (row_swiz * 128 + col_swiz * sizeof(int4)) / bpe;
    // return index_swiz % (64 / bpe);

    int new_row = row * 64 / 128;
    int new_col = col * bpe / sizeof(int4);
    int row_swiz = new_row;
    int col_swiz = (row_swiz % 4) ^ new_col;
    return col_swiz * sizeof(int4) / bpe;
  }
};

template <> struct SwizzleIndexMap<CU_TENSOR_MAP_SWIZZLE_32B> {
  __forceinline__ static __device__ int get_row(int row, int col, int bpe) {
    return row;
  }

  __forceinline__ static __device__ int get_col(int row, int col, int bpe) {
    int index = (row * 32 + col * bpe) / sizeof(int4);
    int new_row = index / (128 / sizeof(int4));
    int new_col = index % (128 / sizeof(int4));
    int row_swiz = new_row;
    int col_swiz = (row_swiz % 4) ^ new_col;
    int index_swiz = (row_swiz * 128 + col_swiz * sizeof(int4)) / bpe;
    return index_swiz % (32 / bpe);
  }
};

} // namespace ac4k
