// Copyright 2026 Mayank Pratap Singh

#include "src/gpu_pipeline.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "src/cuda_utils.h"
#include "src/kernels.cuh"

namespace gpu_pipeline {
namespace {

template <typename T>
void AllocateDevice(T** pointer, size_t bytes) {
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(pointer), bytes));
}

// Page-locked host memory: required for truly asynchronous copies.
template <typename T>
void AllocatePinned(T** pointer, size_t bytes) {
  CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(pointer), bytes));
}

}  // namespace

GpuPipeline::GpuPipeline(int num_streams,
                         const std::vector<int>& gaussian_weights)
    : slots_(std::max(1, num_streams)),
      gaussian_radius_(static_cast<int>(gaussian_weights.size()) / 2) {
  UploadGaussianWeights(gaussian_weights);
  for (StreamSlot& slot : slots_) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&slot.stream,
                                         cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&slot.start));
    CUDA_CHECK(cudaEventCreate(&slot.stop));
  }
}

GpuPipeline::~GpuPipeline() {
  for (StreamSlot& slot : slots_) {
    cudaStreamSynchronize(slot.stream);
    FreeBuffers(&slot);
    cudaEventDestroy(slot.start);
    cudaEventDestroy(slot.stop);
    cudaStreamDestroy(slot.stream);
  }
}

void GpuPipeline::FreeBuffers(StreamSlot* slot) {
  cudaFree(slot->d_input);
  cudaFree(slot->d_gray);
  cudaFree(slot->d_tmp);
  cudaFree(slot->d_blurred);
  cudaFree(slot->d_edges);
  cudaFree(slot->d_equalized);
  cudaFree(slot->d_histogram);
  cudaFree(slot->d_lut);
  cudaFreeHost(slot->h_input);
  cudaFreeHost(slot->h_gray);
  cudaFreeHost(slot->h_blurred);
  cudaFreeHost(slot->h_edges);
  cudaFreeHost(slot->h_equalized);
  cudaFreeHost(slot->h_histogram);
  slot->capacity = 0;
}

void GpuPipeline::EnsureCapacity(StreamSlot* slot, size_t num_pixels) {
  if (num_pixels <= slot->capacity) return;
  CUDA_CHECK(cudaStreamSynchronize(slot->stream));
  FreeBuffers(slot);

  const size_t n = num_pixels;
  AllocateDevice(&slot->d_input, 3 * n);
  AllocateDevice(&slot->d_gray, n);
  AllocateDevice(&slot->d_tmp, n * sizeof(int));
  AllocateDevice(&slot->d_blurred, n);
  AllocateDevice(&slot->d_edges, n);
  AllocateDevice(&slot->d_equalized, n);
  AllocateDevice(&slot->d_histogram, kHistogramBins * sizeof(uint32_t));
  AllocateDevice(&slot->d_lut, kHistogramBins);
  AllocatePinned(&slot->h_input, 3 * n);
  AllocatePinned(&slot->h_gray, n);
  AllocatePinned(&slot->h_blurred, n);
  AllocatePinned(&slot->h_edges, n);
  AllocatePinned(&slot->h_equalized, n);
  AllocatePinned(&slot->h_histogram, kHistogramBins * sizeof(uint32_t));
  slot->capacity = n;
}

void GpuPipeline::Submit(int slot_index, const Image& image) {
  StreamSlot& slot = slots_[slot_index];
  const size_t n = image.NumPixels();
  EnsureCapacity(&slot, n);
  slot.width = image.width;
  slot.height = image.height;

  std::memcpy(slot.h_input, image.pixels.data(), image.pixels.size());

  CUDA_CHECK(cudaEventRecord(slot.start, slot.stream));
  CUDA_CHECK(cudaMemcpyAsync(slot.d_input, slot.h_input, image.pixels.size(),
                             cudaMemcpyHostToDevice, slot.stream));

  LaunchGrayscale(slot.d_input, slot.d_gray, image.width, image.height,
                  image.channels, slot.stream);
  LaunchGaussianBlur(slot.d_gray, slot.d_tmp, slot.d_blurred, image.width,
                     image.height, gaussian_radius_, slot.stream);
  LaunchSobel(slot.d_blurred, slot.d_edges, image.width, image.height,
              slot.stream);
  LaunchHistogramEqualize(slot.d_gray, slot.d_histogram, slot.d_lut,
                          slot.d_equalized, image.width, image.height,
                          slot.stream);
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaMemcpyAsync(slot.h_gray, slot.d_gray, n,
                             cudaMemcpyDeviceToHost, slot.stream));
  CUDA_CHECK(cudaMemcpyAsync(slot.h_blurred, slot.d_blurred, n,
                             cudaMemcpyDeviceToHost, slot.stream));
  CUDA_CHECK(cudaMemcpyAsync(slot.h_edges, slot.d_edges, n,
                             cudaMemcpyDeviceToHost, slot.stream));
  CUDA_CHECK(cudaMemcpyAsync(slot.h_equalized, slot.d_equalized, n,
                             cudaMemcpyDeviceToHost, slot.stream));
  CUDA_CHECK(cudaMemcpyAsync(slot.h_histogram, slot.d_histogram,
                             kHistogramBins * sizeof(uint32_t),
                             cudaMemcpyDeviceToHost, slot.stream));
  CUDA_CHECK(cudaEventRecord(slot.stop, slot.stream));
}

float GpuPipeline::Collect(int slot_index, ProcessedImage* output) {
  StreamSlot& slot = slots_[slot_index];
  CUDA_CHECK(cudaEventSynchronize(slot.stop));
  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, slot.start, slot.stop));

  const size_t n = static_cast<size_t>(slot.width) * slot.height;
  output->gray.assign(slot.h_gray, slot.h_gray + n);
  output->blurred.assign(slot.h_blurred, slot.h_blurred + n);
  output->edges.assign(slot.h_edges, slot.h_edges + n);
  output->equalized.assign(slot.h_equalized, slot.h_equalized + n);
  std::copy(slot.h_histogram, slot.h_histogram + kHistogramBins,
            output->histogram.begin());
  return elapsed_ms;
}

}  // namespace gpu_pipeline
