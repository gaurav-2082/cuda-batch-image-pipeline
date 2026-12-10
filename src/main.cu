// Copyright 2026 Mayank Pratap Singh
//
// image_pipeline: batch image processing on the GPU.
//
// Reads every PGM/PPM image in an input directory, runs the GPU pipeline
// (grayscale -> Gaussian blur -> Sobel edges, and histogram equalization) on
// several CUDA streams, verifies every result against a CPU reference
// implementation, and writes a CSV log, a run summary and sample outputs.

#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "src/cuda_utils.h"
#include "src/filters.h"
#include "src/gpu_pipeline.h"
#include "src/image_io.h"

namespace gpu_pipeline {
namespace {

struct Options {
  std::string input_dir = "data/input";
  std::string output_dir = "output";
  float sigma = 2.0f;
  int num_streams = 4;
  int max_saved = 10;  // Images whose outputs are written; -1 = all.
  int edge_threshold = 64;
  bool verify = true;
  int generate = 0;  // If > 0, create this many synthetic images first.
  int generate_size = 512;
  bool help = false;
};

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s [options]\n"
      "  --input_dir=DIR       directory with .pgm/.ppm images "
      "(default data/input)\n"
      "  --output_dir=DIR      results directory (default output)\n"
      "  --sigma=S             Gaussian blur sigma, 0 < S <= 5 "
      "(default 2.0)\n"
      "  --streams=N           number of CUDA streams (default 4)\n"
      "  --max_saved=N         images whose outputs are saved, -1 = all "
      "(default 10)\n"
      "  --edge_threshold=T    Sobel value counted as an edge "
      "(default 64)\n"
      "  --no_verify           skip the CPU reference check\n"
      "  --generate=N          first create N synthetic images in "
      "input_dir\n"
      "  --generate_size=PX    width/height of synthetic images "
      "(default 512)\n"
      "  --help                show this message\n",
      program);
}

bool ParseInt(const std::string& text, int* value) {
  char* end = nullptr;
  const long parsed = std::strtol(text.c_str(), &end, 10);  // NOLINT
  if (text.empty() || *end != '\0') return false;
  *value = static_cast<int>(parsed);
  return true;
}

bool ParseFloat(const std::string& text, float* value) {
  char* end = nullptr;
  *value = std::strtof(text.c_str(), &end);
  return !text.empty() && *end == '\0';
}

// Accepts both "--name=value" and "--name value".
bool ParseArguments(int argc, char** argv, Options* options,
                    std::string* error) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    std::string value;
    const size_t equals = arg.find('=');
    if (equals != std::string::npos) {
      value = arg.substr(equals + 1);
      arg = arg.substr(0, equals);
    }
    const bool is_flag =
        (arg == "--help" || arg == "-h" || arg == "--no_verify");
    const bool takes_value =
        (arg == "--input_dir" || arg == "--output_dir" || arg == "--sigma" ||
         arg == "--streams" || arg == "--max_saved" ||
         arg == "--edge_threshold" || arg == "--generate" ||
         arg == "--generate_size");
    if (!is_flag && !takes_value) {
      *error = "unknown option " + arg;
      return false;
    }
    if (takes_value && equals == std::string::npos) {
      if (i + 1 >= argc) {
        *error = "missing value for " + arg;
        return false;
      }
      value = argv[++i];
    }

    bool ok = true;
    if (arg == "--help" || arg == "-h") {
      options->help = true;
    } else if (arg == "--no_verify") {
      options->verify = false;
    } else if (arg == "--input_dir") {
      options->input_dir = value;
    } else if (arg == "--output_dir") {
      options->output_dir = value;
    } else if (arg == "--sigma") {
      ok = ParseFloat(value, &options->sigma);
    } else if (arg == "--streams") {
      ok = ParseInt(value, &options->num_streams) &&
           options->num_streams >= 1 && options->num_streams <= 32;
    } else if (arg == "--max_saved") {
      ok = ParseInt(value, &options->max_saved);
    } else if (arg == "--edge_threshold") {
      ok = ParseInt(value, &options->edge_threshold) &&
           options->edge_threshold >= 0 && options->edge_threshold <= 255;
    } else if (arg == "--generate") {
      ok = ParseInt(value, &options->generate) && options->generate >= 0;
    } else if (arg == "--generate_size") {
      ok = ParseInt(value, &options->generate_size) &&
           options->generate_size >= 16 && options->generate_size <= 8192;
    } else {
      *error = "unknown option " + arg;
      return false;
    }
    if (!ok) {
      *error = "invalid value '" + value + "' for " + arg;
      return false;
    }
  }
  return true;
}

bool MakeDirectories(const std::string& path) {
  std::string partial;
  for (size_t i = 0; i < path.size(); ++i) {
    partial.push_back(path[i]);
    if (path[i] == '/' || i + 1 == path.size()) {
      if (mkdir(partial.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
  }
  return true;
}

std::string ToLower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return text;
}

bool HasImageExtension(const std::string& name) {
  const size_t dot = name.rfind('.');
  if (dot == std::string::npos) return false;
  const std::string extension = ToLower(name.substr(dot));
  return extension == ".pgm" || extension == ".ppm" || extension == ".pnm";
}

std::vector<std::string> ListImages(const std::string& directory) {
  std::vector<std::string> files;
  DIR* dir = opendir(directory.c_str());
  if (dir == nullptr) return files;
  while (dirent* entry = readdir(dir)) {
    const std::string name = entry->d_name;
    if (HasImageExtension(name)) files.push_back(name);
  }
  closedir(dir);
  std::sort(files.begin(), files.end());
  return files;
}

std::string StripExtension(const std::string& name) {
  const size_t dot = name.rfind('.');
  return dot == std::string::npos ? name : name.substr(0, dot);
}

double Mean(const std::vector<uint8_t>& plane) {
  if (plane.empty()) return 0.0;
  double sum = 0.0;
  for (uint8_t value : plane) sum += value;
  return sum / plane.size();
}

// Number of differing pixels and the largest absolute difference.
struct Difference {
  size_t mismatched = 0;
  int max_abs = 0;
};

void Accumulate(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
                Difference* difference) {
  if (a.size() != b.size()) {
    difference->mismatched += std::max(a.size(), b.size());
    difference->max_abs = 255;
    return;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    const int delta = std::abs(static_cast<int>(a[i]) - b[i]);
    if (delta != 0) {
      ++difference->mismatched;
      difference->max_abs = std::max(difference->max_abs, delta);
    }
  }
}

Difference Compare(const ProcessedImage& gpu, const ProcessedImage& cpu) {
  Difference difference;
  Accumulate(gpu.gray, cpu.gray, &difference);
  Accumulate(gpu.blurred, cpu.blurred, &difference);
  Accumulate(gpu.edges, cpu.edges, &difference);
  Accumulate(gpu.equalized, cpu.equalized, &difference);
  if (gpu.histogram != cpu.histogram) ++difference.mismatched;
  return difference;
}

bool SaveOutputs(const std::string& directory, const std::string& stem,
                 const ProcessedImage& result, int width, int height) {
  std::string error;
  const struct {
    const char* suffix;
    const std::vector<uint8_t>* plane;
  } planes[] = {{"gray", &result.gray},
                {"blur", &result.blurred},
                {"edges", &result.edges},
                {"equalized", &result.equalized}};
  for (const auto& plane : planes) {
    const std::string path =
        directory + "/" + stem + "_" + plane.suffix + ".pgm";
    if (!WritePgm(path, plane.plane->data(), width, height, &error)) {
      std::fprintf(stderr, "warning: %s\n", error.c_str());
      return false;
    }
  }
  return true;
}

void PrintDeviceInfo() {
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp properties;
  CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  int runtime_version = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
  std::printf("GPU: %s | compute capability %d.%d | %d SMs | %.1f GB | "
              "CUDA runtime %d.%d\n",
              properties.name, properties.major, properties.minor,
              properties.multiProcessorCount,
              properties.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
              runtime_version / 1000, (runtime_version % 1000) / 10);
}

bool GenerateDataset(const Options& options) {
  if (!MakeDirectories(options.input_dir)) return false;
  std::printf("Generating %d synthetic %dx%d images in %s\n",
              options.generate, options.generate_size, options.generate_size,
              options.input_dir.c_str());
  for (int i = 0; i < options.generate; ++i) {
    const int channels = (i % 2 == 0) ? 3 : 1;
    const Image image =
        GenerateSyntheticImage(options.generate_size, options.generate_size,
                               channels, static_cast<unsigned int>(i + 1));
    char name[64];
    std::snprintf(name, sizeof(name), "/synthetic_%04d.%s", i,
                  channels == 3 ? "ppm" : "pgm");
    std::string error;
    if (!WritePnm(options.input_dir + name, image, &error)) {
      std::fprintf(stderr, "error: %s\n", error.c_str());
      return false;
    }
  }
  return true;
}

double MillisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

int Run(const Options& options) {
  std::vector<int> weights;
  if (!BuildGaussianWeights(options.sigma, &weights)) {
    std::fprintf(stderr, "error: sigma must be in (0, %.1f]\n",
                 kMaxGaussianRadius / 3.0);
    return EXIT_FAILURE;
  }
  if (options.generate > 0 && !GenerateDataset(options)) return EXIT_FAILURE;

  const std::vector<std::string> files = ListImages(options.input_dir);
  if (files.empty()) {
    std::fprintf(stderr,
                 "error: no .pgm/.ppm images found in %s "
                 "(run scripts/fetch_sipi_data.sh or use --generate=N)\n",
                 options.input_dir.c_str());
    return EXIT_FAILURE;
  }
  const std::string image_dir = options.output_dir + "/images";
  if (!MakeDirectories(image_dir)) {
    std::fprintf(stderr, "error: cannot create %s\n", image_dir.c_str());
    return EXIT_FAILURE;
  }

  PrintDeviceInfo();
  CUDA_CHECK(cudaFree(nullptr));  // Create the CUDA context before timing.
  std::printf("Images: %zu in %s | streams: %d | sigma: %.2f "
              "(%zu taps) | verify: %s\n",
              files.size(), options.input_dir.c_str(), options.num_streams,
              options.sigma, weights.size(), options.verify ? "yes" : "no");

  std::ofstream csv(options.output_dir + "/results.csv");
  csv << "image,width,height,channels,gpu_ms,cpu_ms,mean_gray,"
         "mean_equalized,edge_fraction,mismatched_pixels,verified\n";

  GpuPipeline pipeline(options.num_streams, weights);
  const int streams = pipeline.num_streams();

  size_t processed = 0, failed_to_load = 0, verified = 0, saved = 0;
  double total_megapixels = 0.0, gpu_wall_ms = 0.0, gpu_event_ms = 0.0;
  double cpu_ms_total = 0.0;

  for (size_t begin = 0; begin < files.size(); begin += streams) {
    const size_t count = std::min<size_t>(streams, files.size() - begin);
    std::vector<Image> images(count);
    std::vector<bool> loaded(count, false);
    for (size_t i = 0; i < count; ++i) {
      std::string error;
      loaded[i] = ReadPnm(options.input_dir + "/" + files[begin + i],
                          &images[i], &error);
      if (!loaded[i]) {
        std::fprintf(stderr, "warning: skipping %s\n", error.c_str());
        ++failed_to_load;
      }
    }

    // GPU: submit the whole batch, then collect it (streams run
    // concurrently).
    std::vector<ProcessedImage> gpu_results(count);
    std::vector<float> gpu_ms(count, 0.0f);
    const auto batch_start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < count; ++i) {
      if (loaded[i]) pipeline.Submit(static_cast<int>(i), images[i]);
    }
    for (size_t i = 0; i < count; ++i) {
      if (loaded[i]) {
        gpu_ms[i] = pipeline.Collect(static_cast<int>(i), &gpu_results[i]);
      }
    }
    gpu_wall_ms += MillisecondsSince(batch_start);

    for (size_t i = 0; i < count; ++i) {
      if (!loaded[i]) continue;
      const Image& image = images[i];
      const ProcessedImage& result = gpu_results[i];
      const std::string& name = files[begin + i];

      double cpu_ms = 0.0;
      Difference difference;
      if (options.verify) {
        ProcessedImage reference;
        const auto cpu_start = std::chrono::steady_clock::now();
        CpuProcessImage(image, weights, &reference);
        cpu_ms = MillisecondsSince(cpu_start);
        difference = Compare(result, reference);
        cpu_ms_total += cpu_ms;
      }
      const bool ok = options.verify && difference.mismatched == 0;
      if (ok) ++verified;

      size_t edge_pixels = 0;
      for (uint8_t value : result.edges) {
        if (value >= options.edge_threshold) ++edge_pixels;
      }
      const double edge_fraction =
          static_cast<double>(edge_pixels) / image.NumPixels();
      const double mean_gray = Mean(result.gray);
      const double mean_equalized = Mean(result.equalized);

      if (options.max_saved < 0 ||
          saved < static_cast<size_t>(options.max_saved)) {
        if (SaveOutputs(image_dir, StripExtension(name), result, image.width,
                        image.height)) {
          ++saved;
        }
      }

      ++processed;
      total_megapixels += image.NumPixels() / 1.0e6;
      gpu_event_ms += gpu_ms[i];
      std::printf("[%4zu/%zu] %-28s %5dx%-5d %s gpu %7.3f ms  cpu %8.3f ms"
                  "  edges %5.1f%%  %s\n",
                  processed + failed_to_load, files.size(), name.c_str(),
                  image.width, image.height,
                  image.channels == 3 ? "RGB " : "gray", gpu_ms[i], cpu_ms,
                  100.0 * edge_fraction,
                  !options.verify ? "(not verified)"
                  : ok            ? "MATCH"
                                  : "MISMATCH");
      csv << name << "," << image.width << "," << image.height << ","
          << image.channels << "," << gpu_ms[i] << "," << cpu_ms << ","
          << mean_gray << "," << mean_equalized << "," << edge_fraction
          << "," << difference.mismatched << ","
          << (ok ? "yes" : (options.verify ? "no" : "skipped")) << "\n";
    }
  }

  std::printf("\n==== Summary ====\n");
  std::printf("Images processed        : %zu (failed to load: %zu)\n",
              processed, failed_to_load);
  std::printf("Total pixels            : %.2f megapixels\n",
              total_megapixels);
  std::printf("GPU batch wall time     : %.2f ms (upload + kernels + "
              "download, %d streams)\n",
              gpu_wall_ms, streams);
  if (gpu_wall_ms > 0.0) {
    std::printf("GPU throughput          : %.1f megapixels/s\n",
                total_megapixels / (gpu_wall_ms / 1000.0));
  }
  std::printf("Sum of per-image GPU ms : %.2f ms (CUDA events)\n",
              gpu_event_ms);
  if (options.verify) {
    std::printf("CPU reference time      : %.2f ms (single thread)\n",
                cpu_ms_total);
    if (gpu_wall_ms > 0.0) {
      std::printf("Speed-up vs CPU         : %.1fx\n",
                  cpu_ms_total / gpu_wall_ms);
    }
    std::printf("Verification            : %zu/%zu images bit-exact with "
                "the CPU reference\n",
                verified, processed);
  }
  std::printf("Outputs saved for       : %zu images in %s\n", saved,
              image_dir.c_str());
  std::printf("Per-image log           : %s/results.csv\n",
              options.output_dir.c_str());

  const bool success =
      processed > 0 && (!options.verify || verified == processed);
  return success ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace
}  // namespace gpu_pipeline

int main(int argc, char** argv) {
  gpu_pipeline::Options options;
  std::string error;
  if (!gpu_pipeline::ParseArguments(argc, argv, &options, &error)) {
    std::fprintf(stderr, "error: %s\n\n", error.c_str());
    gpu_pipeline::PrintUsage(argv[0]);
    return EXIT_FAILURE;
  }
  if (options.help) {
    gpu_pipeline::PrintUsage(argv[0]);
    return EXIT_SUCCESS;
  }
  return gpu_pipeline::Run(options);
}
