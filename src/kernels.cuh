// Copyright 2026 Mayank Pratap Singh
//
// Host-side launchers for the CUDA kernels of the image pipeline. All
// launches are asynchronous on the given stream; buffers are device memory.

#ifndef SRC_KERNELS_CUH_
#define SRC_KERNELS_CUH_

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace gpu_pipeline {

// Side length of the square thread blocks / shared-memory tiles.
constexpr int kTileDim = 16;
// Threads per block of the 1-D kernels (histogram, LUT).
constexpr int kThreadsPerBlock = 256;

// Copies the integer Gaussian weights to constant memory (call once).
void UploadGaussianWeights(const std::vector<int>& weights);

// Converts interleaved RGB (channels == 3) or gray (channels == 1) input to
// an 8-bit grayscale plane.
void LaunchGrayscale(const uint8_t* input, uint8_t* gray, int width,
                     int height, int channels, cudaStream_t stream);

// Separable Gaussian blur: a row pass into the int buffer `tmp`, then a
// column pass into `blurred`. `radius` must match the uploaded weights.
void LaunchGaussianBlur(const uint8_t* gray, int* tmp, uint8_t* blurred,
                        int width, int height, int radius,
                        cudaStream_t stream);

// Sobel gradient magnitude (clamped to 255).
void LaunchSobel(const uint8_t* src, uint8_t* edges, int width, int height,
                 cudaStream_t stream);

// Computes the 256-bin histogram of `src` into `histogram` (zeroed here),
// builds the equalization look-up table `lut` and writes `equalized`.
void LaunchHistogramEqualize(const uint8_t* src, uint32_t* histogram,
                             uint8_t* lut, uint8_t* equalized, int width,
                             int height, cudaStream_t stream);

}  // namespace gpu_pipeline

#endif  // SRC_KERNELS_CUH_
