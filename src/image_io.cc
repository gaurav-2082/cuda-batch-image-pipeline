// Copyright 2026 Mayank Pratap Singh

#include "src/image_io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace gpu_pipeline {
namespace {

// Reads the next header token of a PNM file, skipping whitespace and
// '#'-comments.
bool ReadHeaderToken(std::istream* in, std::string* token) {
  token->clear();
  int c = in->get();
  while (c != EOF) {
    if (c == '#') {
      while (c != EOF && c != '\n') c = in->get();
    } else if (std::isspace(c)) {
      c = in->get();
    } else {
      break;
    }
  }
  while (c != EOF && !std::isspace(c) && c != '#') {
    token->push_back(static_cast<char>(c));
    c = in->get();
  }
  // `c` is the single whitespace character that ends the token; after the
  // last header field this is the separator before the binary data.
  return !token->empty();
}

bool ParsePositiveInt(const std::string& token, int* value) {
  if (token.empty()) return false;
  for (char c : token) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
  }
  *value = std::stoi(token);
  return *value > 0;
}

}  // namespace

bool ReadPnm(const std::string& path, Image* image, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "cannot open " + path;
    return false;
  }
  std::string magic, width_token, height_token, max_token;
  if (!ReadHeaderToken(&in, &magic) || (magic != "P5" && magic != "P6")) {
    *error = path + ": only binary PGM (P5) and PPM (P6) are supported";
    return false;
  }
  int width = 0, height = 0, max_value = 0;
  if (!ReadHeaderToken(&in, &width_token) ||
      !ReadHeaderToken(&in, &height_token) ||
      !ReadHeaderToken(&in, &max_token) ||
      !ParsePositiveInt(width_token, &width) ||
      !ParsePositiveInt(height_token, &height) ||
      !ParsePositiveInt(max_token, &max_value) || max_value > 255) {
    *error = path + ": invalid header (8-bit images only)";
    return false;
  }

  image->width = width;
  image->height = height;
  image->channels = (magic == "P5") ? 1 : 3;
  image->pixels.resize(image->NumPixels() * image->channels);
  in.read(reinterpret_cast<char*>(image->pixels.data()),
          static_cast<std::streamsize>(image->pixels.size()));
  if (in.gcount() != static_cast<std::streamsize>(image->pixels.size())) {
    *error = path + ": file is truncated";
    return false;
  }
  if (max_value != 255) {
    for (uint8_t& value : image->pixels) {
      value = static_cast<uint8_t>(
          std::min(255, (value * 255 + max_value / 2) / max_value));
    }
  }
  return true;
}

bool WritePnm(const std::string& path, const Image& image,
              std::string* error) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    *error = "cannot create " + path;
    return false;
  }
  out << (image.channels == 1 ? "P5" : "P6") << "\n"
      << image.width << " " << image.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.pixels.data()),
            static_cast<std::streamsize>(image.pixels.size()));
  if (!out) {
    *error = "failed writing " + path;
    return false;
  }
  return true;
}

bool WritePgm(const std::string& path, const uint8_t* data, int width,
              int height, std::string* error) {
  Image image;
  image.width = width;
  image.height = height;
  image.channels = 1;
  image.pixels.assign(data, data + image.NumPixels());
  return WritePnm(path, image, error);
}

Image GenerateSyntheticImage(int width, int height, int channels,
                             unsigned int seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, 8.0f);

  Image image;
  image.width = width;
  image.height = height;
  image.channels = channels;
  image.pixels.resize(image.NumPixels() * channels);

  // Random linear gradient as the background.
  const float gx = unit(rng) * 2.0f - 1.0f;
  const float gy = unit(rng) * 2.0f - 1.0f;
  std::vector<float> plane(image.NumPixels());
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      plane[static_cast<size_t>(y) * width + x] =
          96.0f + 60.0f * (gx * x / width + gy * y / height);
    }
  }

  // Random filled circles and rectangles create strong edges.
  const int num_shapes = 6 + static_cast<int>(unit(rng) * 10.0f);
  for (int s = 0; s < num_shapes; ++s) {
    const float cx = unit(rng) * width;
    const float cy = unit(rng) * height;
    const float size = (0.04f + unit(rng) * 0.18f) * std::min(width, height);
    const float level = unit(rng) * 255.0f;
    const bool circle = unit(rng) < 0.5f;
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const float dx = x - cx;
        const float dy = y - cy;
        const bool inside =
            circle ? (dx * dx + dy * dy <= size * size)
                   : (std::fabs(dx) <= size && std::fabs(dy) <= 0.6f * size);
        if (inside) plane[static_cast<size_t>(y) * width + x] = level;
      }
    }
  }

  // Per-channel tint and Gaussian noise.
  for (int c = 0; c < channels; ++c) {
    const float tint = 0.7f + 0.3f * unit(rng);
    for (size_t i = 0; i < image.NumPixels(); ++i) {
      const float value = plane[i] * tint + noise(rng);
      image.pixels[i * channels + c] =
          static_cast<uint8_t>(std::clamp(value, 0.0f, 255.0f));
    }
  }
  return image;
}

}  // namespace gpu_pipeline
