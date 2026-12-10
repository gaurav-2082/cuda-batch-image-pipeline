// Copyright 2026 Mayank Pratap Singh
//
// Filter parameters and the CPU reference implementation of the image
// pipeline. The GPU kernels in kernels.cu implement exactly the same integer
// arithmetic, so GPU and CPU results can be compared for bit-exact equality.
//
// Pipeline for every image:
//   1. grayscale    : RGB -> 8-bit luma (BT.601 weights in fixed point)
//   2. blurred      : separable Gaussian blur (fixed-point weights)
//   3. edges        : Sobel gradient magnitude of the blurred image
//   4. histogram    : 256-bin intensity histogram of the grayscale image
//   5. equalized    : histogram-equalized grayscale image

#ifndef SRC_FILTERS_H_
#define SRC_FILTERS_H_

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "src/image_io.h"

namespace gpu_pipeline {

constexpr int kHistogramBins = 256;
constexpr int kMaxGaussianRadius = 15;
constexpr int kMaxGaussianTaps = 2 * kMaxGaussianRadius + 1;
// Gaussian weights are integers that sum to 2^kGaussianWeightBits.
constexpr int kGaussianWeightBits = 10;
constexpr int kGaussianWeightSum = 1 << kGaussianWeightBits;

// All outputs of the pipeline for one image (each plane is width x height).
struct ProcessedImage {
  std::vector<uint8_t> gray;
  std::vector<uint8_t> blurred;
  std::vector<uint8_t> edges;
  std::vector<uint8_t> equalized;
  std::array<uint32_t, kHistogramBins> histogram{};
};

// Builds 2 * radius + 1 integer Gaussian weights (radius = ceil(3 * sigma))
// whose sum is exactly kGaussianWeightSum. Returns false if sigma is out of
// the supported range (0, kMaxGaussianRadius / 3].
bool BuildGaussianWeights(float sigma, std::vector<int>* weights);

// Integer square root: the largest r with r * r <= n (n >= 0). A float
// estimate is corrected with exact integer checks, so the result does not
// depend on floating-point rounding and matches the GPU version exactly.
inline int IntegerSqrt(int n) {
  int r = static_cast<int>(std::sqrt(static_cast<float>(n)));
  while (r * r > n) --r;
  while ((r + 1) * (r + 1) <= n) ++r;
  return r;
}

// Runs the whole pipeline on the CPU (single-threaded reference).
void CpuProcessImage(const Image& input, const std::vector<int>& weights,
                     ProcessedImage* output);

}  // namespace gpu_pipeline

#endif  // SRC_FILTERS_H_
