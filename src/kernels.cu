// Copyright 2026 Mayank Pratap Singh
//
// CUDA kernels of the image pipeline. Every kernel uses the same integer
// arithmetic as the CPU reference in filters_cpu.cc, so the results are
// bit-exact and can be verified automatically.

#include <algorithm>
#include <cstdint>
#include <vector>

#include "src/cuda_utils.h"
#include "src/filters.h"
#include "src/kernels.cuh"

namespace gpu_pipeline {
namespace {

// Fixed-point Gaussian weights (sum = kGaussianWeightSum), shared by all
// threads through the constant cache.
__constant__ int c_gaussian_weights[kMaxGaussianTaps];

__device__ __forceinline__ int ClampInt(int value, int low, int high) {
  return min(max(value, low), high);
}

// Same algorithm as IntegerSqrt() in filters.h.
__device__ __forceinline__ int DeviceIntegerSqrt(int n) {
  int r = static_cast<int>(sqrtf(static_cast<float>(n)));
  while (r * r > n) --r;
  while ((r + 1) * (r + 1) <= n) ++r;
  return r;
}

__global__ void GrayscaleKernel(const uint8_t* input, uint8_t* gray,
                                int num_pixels, int channels) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_pixels) return;
  if (channels == 1) {
    gray[i] = input[i];
  } else {
    const int r = input[3 * i];
    const int g = input[3 * i + 1];
    const int b = input[3 * i + 2];
    gray[i] = static_cast<uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
  }
}

// Row pass of the separable Gaussian. Each block loads a tile of
// kTileDim rows x (kTileDim + 2 * radius) columns into shared memory, so
// every input pixel is read from global memory about once per block instead
// of (2 * radius + 1) times.
__global__ void BlurRowsKernel(const uint8_t* src, int* tmp, int width,
                               int height, int radius) {
  __shared__ int tile[kTileDim][kTileDim + 2 * kMaxGaussianRadius];
  const int x = blockIdx.x * kTileDim + threadIdx.x;
  const int y = blockIdx.y * kTileDim + threadIdx.y;
  const int row = min(y, height - 1);
  const int tile_width = kTileDim + 2 * radius;
  for (int i = threadIdx.x; i < tile_width; i += kTileDim) {
    const int source_x =
        ClampInt(blockIdx.x * kTileDim + i - radius, 0, width - 1);
    tile[threadIdx.y][i] = src[row * width + source_x];
  }
  __syncthreads();
  if (x >= width || y >= height) return;

  int sum = 0;
  for (int k = 0; k <= 2 * radius; ++k) {
    sum += c_gaussian_weights[k] * tile[threadIdx.y][threadIdx.x + k];
  }
  tmp[y * width + x] = sum;
}

// Column pass of the separable Gaussian, with a
// (kTileDim + 2 * radius) x kTileDim shared-memory tile.
__global__ void BlurColumnsKernel(const int* tmp, uint8_t* dst, int width,
                                  int height, int radius) {
  __shared__ int tile[kTileDim + 2 * kMaxGaussianRadius][kTileDim];
  const int x = blockIdx.x * kTileDim + threadIdx.x;
  const int y = blockIdx.y * kTileDim + threadIdx.y;
  const int column = min(x, width - 1);
  const int tile_height = kTileDim + 2 * radius;
  for (int j = threadIdx.y; j < tile_height; j += kTileDim) {
    const int source_y =
        ClampInt(blockIdx.y * kTileDim + j - radius, 0, height - 1);
    tile[j][threadIdx.x] = tmp[source_y * width + column];
  }
  __syncthreads();
  if (x >= width || y >= height) return;

  int sum = 0;
  for (int k = 0; k <= 2 * radius; ++k) {
    sum += c_gaussian_weights[k] * tile[threadIdx.y + k][threadIdx.x];
  }
  const int shift = 2 * kGaussianWeightBits;
  dst[y * width + x] =
      static_cast<uint8_t>(min(255, (sum + (1 << (shift - 1))) >> shift));
}

// Sobel operator on a (kTileDim + 2)^2 shared-memory tile (1-pixel halo,
// clamped at the image border).
__global__ void SobelKernel(const uint8_t* src, uint8_t* dst, int width,
                            int height) {
  __shared__ uint8_t tile[kTileDim + 2][kTileDim + 2];
  const int x = blockIdx.x * kTileDim + threadIdx.x;
  const int y = blockIdx.y * kTileDim + threadIdx.y;
  for (int j = threadIdx.y; j < kTileDim + 2; j += kTileDim) {
    for (int i = threadIdx.x; i < kTileDim + 2; i += kTileDim) {
      const int source_x = ClampInt(blockIdx.x * kTileDim + i - 1, 0,
                                    width - 1);
      const int source_y = ClampInt(blockIdx.y * kTileDim + j - 1, 0,
                                    height - 1);
      tile[j][i] = src[source_y * width + source_x];
    }
  }
  __syncthreads();
  if (x >= width || y >= height) return;

  const int tx = threadIdx.x + 1;
  const int ty = threadIdx.y + 1;
  const int gx = (tile[ty - 1][tx + 1] + 2 * tile[ty][tx + 1] +
                  tile[ty + 1][tx + 1]) -
                 (tile[ty - 1][tx - 1] + 2 * tile[ty][tx - 1] +
                  tile[ty + 1][tx - 1]);
  const int gy = (tile[ty + 1][tx - 1] + 2 * tile[ty + 1][tx] +
                  tile[ty + 1][tx + 1]) -
                 (tile[ty - 1][tx - 1] + 2 * tile[ty - 1][tx] +
                  tile[ty - 1][tx + 1]);
  dst[y * width + x] =
      static_cast<uint8_t>(min(255, DeviceIntegerSqrt(gx * gx + gy * gy)));
}

// Histogram with per-block private bins in shared memory: threads update the
// fast shared bins with atomics and each block merges its 256 bins into the
// global histogram once, which avoids heavy contention on global atomics.
__global__ void HistogramKernel(const uint8_t* src, unsigned int* histogram,
                                int num_pixels) {
  __shared__ unsigned int bins[kHistogramBins];
  for (int i = threadIdx.x; i < kHistogramBins; i += blockDim.x) bins[i] = 0;
  __syncthreads();

  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_pixels;
       i += stride) {
    atomicAdd(&bins[src[i]], 1u);
  }
  __syncthreads();

  for (int i = threadIdx.x; i < kHistogramBins; i += blockDim.x) {
    if (bins[i] > 0) atomicAdd(&histogram[i], bins[i]);
  }
}

// Builds the equalization look-up table with a single block of 256 threads:
// a Hillis-Steele inclusive scan turns the histogram into the cumulative
// distribution function (CDF), which is then rescaled to 0..255.
__global__ void BuildLutKernel(const unsigned int* histogram, uint8_t* lut,
                               unsigned int num_pixels) {
  __shared__ uint64_t cdf[kHistogramBins];
  __shared__ int first_nonzero_bin;
  const int t = threadIdx.x;
  if (t == 0) first_nonzero_bin = kHistogramBins;
  __syncthreads();

  const unsigned int count = histogram[t];
  cdf[t] = count;
  if (count > 0) atomicMin(&first_nonzero_bin, t);
  __syncthreads();

  for (int offset = 1; offset < kHistogramBins; offset <<= 1) {
    const uint64_t addend = (t >= offset) ? cdf[t - offset] : 0;
    __syncthreads();
    cdf[t] += addend;
    __syncthreads();
  }

  const uint64_t cdf_min =
      (first_nonzero_bin < kHistogramBins) ? cdf[first_nonzero_bin] : 0;
  const uint64_t denominator = num_pixels - cdf_min;
  if (denominator == 0) {
    lut[t] = static_cast<uint8_t>(t);  // Constant image: keep it as is.
  } else if (cdf[t] < cdf_min) {
    lut[t] = 0;
  } else {
    lut[t] = static_cast<uint8_t>(
        ((cdf[t] - cdf_min) * 255 + denominator / 2) / denominator);
  }
}

__global__ void ApplyLutKernel(const uint8_t* src, const uint8_t* lut,
                               uint8_t* dst, int num_pixels) {
  __shared__ uint8_t table[kHistogramBins];
  for (int i = threadIdx.x; i < kHistogramBins; i += blockDim.x) {
    table[i] = lut[i];
  }
  __syncthreads();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_pixels) dst[i] = table[src[i]];
}

int BlocksFor(int num_items, int threads) {
  return (num_items + threads - 1) / threads;
}

}  // namespace

void UploadGaussianWeights(const std::vector<int>& weights) {
  int padded[kMaxGaussianTaps] = {0};
  std::copy(weights.begin(), weights.end(), padded);
  CUDA_CHECK(cudaMemcpyToSymbol(c_gaussian_weights, padded, sizeof(padded)));
}

void LaunchGrayscale(const uint8_t* input, uint8_t* gray, int width,
                     int height, int channels, cudaStream_t stream) {
  const int num_pixels = width * height;
  GrayscaleKernel<<<BlocksFor(num_pixels, kThreadsPerBlock), kThreadsPerBlock,
                    0, stream>>>(input, gray, num_pixels, channels);
}

void LaunchGaussianBlur(const uint8_t* gray, int* tmp, uint8_t* blurred,
                        int width, int height, int radius,
                        cudaStream_t stream) {
  const dim3 block(kTileDim, kTileDim);
  const dim3 grid(BlocksFor(width, kTileDim), BlocksFor(height, kTileDim));
  BlurRowsKernel<<<grid, block, 0, stream>>>(gray, tmp, width, height,
                                              radius);
  BlurColumnsKernel<<<grid, block, 0, stream>>>(tmp, blurred, width, height,
                                                 radius);
}

void LaunchSobel(const uint8_t* src, uint8_t* edges, int width, int height,
                 cudaStream_t stream) {
  const dim3 block(kTileDim, kTileDim);
  const dim3 grid(BlocksFor(width, kTileDim), BlocksFor(height, kTileDim));
  SobelKernel<<<grid, block, 0, stream>>>(src, edges, width, height);
}

void LaunchHistogramEqualize(const uint8_t* src, uint32_t* histogram,
                             uint8_t* lut, uint8_t* equalized, int width,
                             int height, cudaStream_t stream) {
  const int num_pixels = width * height;
  CUDA_CHECK(cudaMemsetAsync(histogram, 0,
                             kHistogramBins * sizeof(uint32_t), stream));
  // Enough blocks to fill the GPU; the grid-stride loop covers the rest.
  const int histogram_blocks =
      std::min(BlocksFor(num_pixels, kThreadsPerBlock), 1024);
  HistogramKernel<<<histogram_blocks, kThreadsPerBlock, 0, stream>>>(
      src, histogram, num_pixels);
  BuildLutKernel<<<1, kHistogramBins, 0, stream>>>(
      histogram, lut, static_cast<unsigned int>(num_pixels));
  ApplyLutKernel<<<BlocksFor(num_pixels, kThreadsPerBlock), kThreadsPerBlock,
                   0, stream>>>(src, lut, equalized, num_pixels);
}

}  // namespace gpu_pipeline
