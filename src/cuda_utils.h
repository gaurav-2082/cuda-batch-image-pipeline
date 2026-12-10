// Copyright 2026 Mayank Pratap Singh
//
// Error-checking helper for CUDA runtime calls.

#ifndef SRC_CUDA_UTILS_H_
#define SRC_CUDA_UTILS_H_

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

// Aborts the program with a readable message if a CUDA call fails.
#define CUDA_CHECK(call)                                                  \
  do {                                                                    \
    const cudaError_t cuda_check_status = (call);                         \
    if (cuda_check_status != cudaSuccess) {                               \
      std::fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n", __FILE__,    \
                   __LINE__, cudaGetErrorString(cuda_check_status), #call); \
      std::exit(EXIT_FAILURE);                                            \
    }                                                                     \
  } while (0)

#endif  // SRC_CUDA_UTILS_H_
