// Copyright 2026 Mayank Pratap Singh
//
// Single-threaded CPU reference implementation of the pipeline. It is used to
// verify the GPU results and to measure the GPU speed-up.

#include <algorithm>
#include <cmath>
#include <vector>

#include "src/filters.h"

namespace gpu_pipeline {
namespace {

inline int Clamp(int value, int low, int high) {
  return std::min(std::max(value, low), high);
}

void Grayscale(const Image& input, std::vector<uint8_t>* gray) {
  const size_t n = input.NumPixels();
  gray->resize(n);
  if (input.channels == 1) {
    std::copy(input.pixels.begin(), input.pixels.end(), gray->begin());
    return;
  }
  for (size_t i = 0; i < n; ++i) {
    const int r = input.pixels[3 * i];
    const int g = input.pixels[3 * i + 1];
    const int b = input.pixels[3 * i + 2];
    // BT.601 luma in 8.8 fixed point: 77 + 150 + 29 = 256.
    (*gray)[i] = static_cast<uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
  }
}

void GaussianBlur(const std::vector<uint8_t>& src, int width, int height,
                  const std::vector<int>& weights,
                  std::vector<uint8_t>* dst) {
  const int radius = static_cast<int>(weights.size()) / 2;
  std::vector<int> tmp(src.size());
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      int sum = 0;
      for (int k = -radius; k <= radius; ++k) {
        const int sx = Clamp(x + k, 0, width - 1);
        sum += weights[k + radius] * src[static_cast<size_t>(y) * width + sx];
      }
      tmp[static_cast<size_t>(y) * width + x] = sum;
    }
  }
  dst->resize(src.size());
  const int shift = 2 * kGaussianWeightBits;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      int sum = 0;
      for (int k = -radius; k <= radius; ++k) {
        const int sy = Clamp(y + k, 0, height - 1);
        sum += weights[k + radius] * tmp[static_cast<size_t>(sy) * width + x];
      }
      (*dst)[static_cast<size_t>(y) * width + x] =
          static_cast<uint8_t>(std::min(255, (sum + (1 << (shift - 1))) >>
                                                 shift));
    }
  }
}

void Sobel(const std::vector<uint8_t>& src, int width, int height,
           std::vector<uint8_t>* dst) {
  dst->resize(src.size());
  auto at = [&](int x, int y) -> int {
    x = Clamp(x, 0, width - 1);
    y = Clamp(y, 0, height - 1);
    return src[static_cast<size_t>(y) * width + x];
  };
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int gx = (at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1)) -
                     (at(x - 1, y - 1) + 2 * at(x - 1, y) + at(x - 1, y + 1));
      const int gy = (at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1)) -
                     (at(x - 1, y - 1) + 2 * at(x, y - 1) + at(x + 1, y - 1));
      (*dst)[static_cast<size_t>(y) * width + x] =
          static_cast<uint8_t>(std::min(255, IntegerSqrt(gx * gx + gy * gy)));
    }
  }
}

void HistogramEqualize(const std::vector<uint8_t>& src,
                       std::array<uint32_t, kHistogramBins>* histogram,
                       std::vector<uint8_t>* dst) {
  histogram->fill(0);
  for (uint8_t value : src) ++(*histogram)[value];

  std::array<uint64_t, kHistogramBins> cdf{};
  uint64_t running = 0;
  for (int i = 0; i < kHistogramBins; ++i) {
    running += (*histogram)[i];
    cdf[i] = running;
  }
  uint64_t cdf_min = 0;
  for (int i = 0; i < kHistogramBins; ++i) {
    if ((*histogram)[i] > 0) {
      cdf_min = cdf[i];
      break;
    }
  }

  const uint64_t total = src.size();
  const uint64_t denominator = total - cdf_min;
  std::array<uint8_t, kHistogramBins> lut{};
  for (int i = 0; i < kHistogramBins; ++i) {
    if (denominator == 0) {
      lut[i] = static_cast<uint8_t>(i);  // Constant image: keep it as is.
    } else if (cdf[i] < cdf_min) {
      lut[i] = 0;
    } else {
      lut[i] = static_cast<uint8_t>(
          ((cdf[i] - cdf_min) * 255 + denominator / 2) / denominator);
    }
  }
  dst->resize(src.size());
  for (size_t i = 0; i < src.size(); ++i) (*dst)[i] = lut[src[i]];
}

}  // namespace

bool BuildGaussianWeights(float sigma, std::vector<int>* weights) {
  if (!(sigma > 0.0f)) return false;
  const int radius = static_cast<int>(std::ceil(3.0f * sigma));
  if (radius > kMaxGaussianRadius) return false;

  std::vector<double> real(2 * radius + 1);
  double sum = 0.0;
  for (int i = -radius; i <= radius; ++i) {
    real[i + radius] = std::exp(-(i * i) / (2.0 * sigma * sigma));
    sum += real[i + radius];
  }
  weights->assign(2 * radius + 1, 0);
  int integer_sum = 0;
  for (int i = 0; i <= 2 * radius; ++i) {
    (*weights)[i] =
        static_cast<int>(std::lround(real[i] / sum * kGaussianWeightSum));
    integer_sum += (*weights)[i];
  }
  // Put the rounding error on the centre tap so the weights sum exactly to
  // kGaussianWeightSum (the filter then preserves overall brightness).
  (*weights)[radius] += kGaussianWeightSum - integer_sum;
  return true;
}

void CpuProcessImage(const Image& input, const std::vector<int>& weights,
                     ProcessedImage* output) {
  Grayscale(input, &output->gray);
  GaussianBlur(output->gray, input.width, input.height, weights,
               &output->blurred);
  Sobel(output->blurred, input.width, input.height, &output->edges);
  HistogramEqualize(output->gray, &output->histogram, &output->equalized);
}

}  // namespace gpu_pipeline
