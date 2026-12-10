// Copyright 2026 Mayank Pratap Singh
//
// Minimal, dependency-free reading and writing of binary PGM (P5, grayscale)
// and PPM (P6, RGB) images, plus a synthetic image generator used when no
// input data set is available.

#ifndef SRC_IMAGE_IO_H_
#define SRC_IMAGE_IO_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gpu_pipeline {

// An 8-bit image stored row-major with interleaved channels.
struct Image {
  int width = 0;
  int height = 0;
  int channels = 0;  // 1 = grayscale (PGM), 3 = RGB (PPM).
  std::vector<uint8_t> pixels;

  size_t NumPixels() const {
    return static_cast<size_t>(width) * static_cast<size_t>(height);
  }
};

// Reads a binary PGM (P5) or PPM (P6) file. Images with a maximum value other
// than 255 are rescaled to the 0..255 range. Returns false and fills `error`
// on failure.
bool ReadPnm(const std::string& path, Image* image, std::string* error);

// Writes `image` as PGM (1 channel) or PPM (3 channels).
bool WritePnm(const std::string& path, const Image& image, std::string* error);

// Writes a single-channel buffer of `width` x `height` bytes as a PGM file.
bool WritePgm(const std::string& path, const uint8_t* data, int width,
              int height, std::string* error);

// Creates a deterministic synthetic test image (gradient background, random
// shapes and noise) so the pipeline can run without downloading a data set.
Image GenerateSyntheticImage(int width, int height, int channels,
                             unsigned int seed);

}  // namespace gpu_pipeline

#endif  // SRC_IMAGE_IO_H_
