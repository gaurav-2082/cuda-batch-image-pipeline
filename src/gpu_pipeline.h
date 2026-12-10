// Copyright 2026 Mayank Pratap Singh
//
// GpuPipeline runs the image pipeline on several CUDA streams. Each stream
// ("slot") owns its own pinned host buffers and device buffers, so several
// images can be in flight at once: while one image is being copied to the
// GPU, another one can be processed by the kernels.

#ifndef SRC_GPU_PIPELINE_H_
#define SRC_GPU_PIPELINE_H_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "src/filters.h"
#include "src/image_io.h"

namespace gpu_pipeline {

class GpuPipeline {
 public:
  // Creates `num_streams` streams and the Gaussian weights of the blur.
  GpuPipeline(int num_streams, const std::vector<int>& gaussian_weights);
  ~GpuPipeline();

  GpuPipeline(const GpuPipeline&) = delete;
  GpuPipeline& operator=(const GpuPipeline&) = delete;

  int num_streams() const { return static_cast<int>(slots_.size()); }

  // Asynchronously processes `image` on stream `slot`. The slot must be idle
  // (Collect() called for its previous image).
  void Submit(int slot, const Image& image);

  // Waits for the image submitted to `slot`, copies all results into
  // `output` and returns the GPU time of that image (upload + kernels +
  // download) in milliseconds, measured with CUDA events.
  float Collect(int slot, ProcessedImage* output);

 private:
  struct StreamSlot {
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    size_t capacity = 0;  // Pixels the buffers can hold.
    int width = 0;
    int height = 0;
    // Device buffers.
    uint8_t* d_input = nullptr;
    uint8_t* d_gray = nullptr;
    int* d_tmp = nullptr;
    uint8_t* d_blurred = nullptr;
    uint8_t* d_edges = nullptr;
    uint8_t* d_equalized = nullptr;
    uint32_t* d_histogram = nullptr;
    uint8_t* d_lut = nullptr;
    // Pinned (page-locked) host buffers, required for asynchronous copies.
    uint8_t* h_input = nullptr;
    uint8_t* h_gray = nullptr;
    uint8_t* h_blurred = nullptr;
    uint8_t* h_edges = nullptr;
    uint8_t* h_equalized = nullptr;
    uint32_t* h_histogram = nullptr;
  };

  // (Re)allocates the buffers of `slot` if they are smaller than
  // `num_pixels`.
  void EnsureCapacity(StreamSlot* slot, size_t num_pixels);
  void FreeBuffers(StreamSlot* slot);

  std::vector<StreamSlot> slots_;
  int gaussian_radius_ = 0;
};

}  // namespace gpu_pipeline

#endif  // SRC_GPU_PIPELINE_H_
