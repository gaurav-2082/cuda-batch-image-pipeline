# CUDA Batch Image Processing Pipeline

Independent project for **CUDA at Scale for the Enterprise** (Johns Hopkins
University, Coursera).

## Overview

`image_pipeline` is a command-line program that processes a whole directory
of images on the GPU. For every image it computes four results with custom
CUDA kernels:

| Stage | Output | GPU technique |
|---|---|---|
| 1. Grayscale | 8-bit luma from RGB (BT.601 weights) | one thread per pixel |
| 2. Gaussian blur | smoothed image (sigma configurable, up to a 31-tap filter) | separable filter, shared-memory tiles with halo, weights in constant memory |
| 3. Sobel edges | gradient magnitude of the blurred image | shared-memory tile with a 1-pixel halo |
| 4. Histogram equalization | contrast-enhanced image | per-block shared-memory histograms with atomics, parallel prefix scan (CDF) to build a look-up table |

The program is designed for **large numbers of images**. Images are spread
over several **CUDA streams**, and each stream has its own **pinned host
buffers** and device buffers, so the upload, kernels and download of
different images overlap.

Every GPU result is **verified bit-for-bit** against a single-threaded CPU
reference implementation of the same algorithms. The program also reports
the speed-up over that CPU version. Bit-exact checking is possible because
all filters use **fixed-point integer arithmetic** (see
[Design notes](#design-notes-and-lessons-learned)).

The project is run on two data sets:

1. **Real images:** the USC-SIPI *Textures* volume (155 grayscale images,
   512x512 and 1024x1024) and *Miscellaneous* volume (44 gray and colour
   images, 256x256 to 1024x1024), about 200 images in total.
2. **Many small images:** 500 synthetic 256x256 images (gradients, shapes
   and noise) produced by the program's built-in generator.

## Proof of execution

`./run.sh` builds the code, runs both experiments and saves:

| File | Content |
|---|---|
| [`output/SUMMARY.md`](output/SUMMARY.md) | GPU model, number of images, megapixels, GPU time and throughput, CPU time, speed-up, verification result for each experiment |
| `logs/sipi.log`, `logs/synthetic.log` | complete console output: one line per image with its size, GPU time, CPU time, edge percentage and `MATCH`/`MISMATCH` |
| `output/<experiment>/results.csv` | per-image measurements (one row per image) |
| `output/<experiment>/contact_sheet.png` | grayscale, blur, edges and equalized outputs for the first images |

SIPI images (grayscale | blur | edges | equalized):

![SIPI contact sheet](output/sipi/contact_sheet.png)

Synthetic images:

![Synthetic contact sheet](output/synthetic/contact_sheet.png)

## Code organization

```
.
├── src/
│   ├── main.cu              CLI, batch loop, verification, logging, CSV
│   ├── gpu_pipeline.h/.cu   multi-stream executor (pinned + device buffers)
│   ├── kernels.cuh/.cu      CUDA kernels and their launchers
│   ├── filters.h            filter constants, CPU reference interface
│   ├── filters_cpu.cc       CPU reference implementation
│   ├── image_io.h/.cc       PGM/PPM reading and writing, synthetic images
│   └── cuda_utils.h         CUDA_CHECK error macro
├── scripts/
│   ├── fetch_sipi_data.sh   downloads the SIPI volumes, converts to PGM/PPM
│   ├── convert_to_pnm.py    TIFF/PNG/JPEG -> PGM/PPM (Pillow)
│   ├── make_contact_sheet.py  PNG preview of the outputs
│   └── make_test_images.py  edge-case images for `make test`
├── data/                    input images (downloaded/generated, git-ignored)
├── output/                  results of the latest run
├── logs/                    console logs of the latest run
├── bin/                     compiled executable
├── Makefile, run.sh, INSTALL
```

## Building and running

Requirements: an NVIDIA GPU, the CUDA Toolkit (nvcc, CUDA 11 or newer) and
a C++17 host compiler. Python 3 with Pillow is used only to convert the SIPI
TIFF files and to draw the contact sheets. See [INSTALL](INSTALL) for
details.

```bash
make build      # compiles bin/image_pipeline
make test       # edge-case images, verified for three blur sizes
./run.sh        # downloads data on first use, runs both experiments
```

Run the program directly on any folder of `.pgm`/`.ppm` images:

```bash
./bin/image_pipeline --input_dir data/input --output_dir output/sipi \
    --sigma 2.0 --streams 4 --max_saved 12
```

| Option | Meaning | Default |
|---|---|---|
| `--input_dir=DIR` | folder with `.pgm` / `.ppm` images | `data/input` |
| `--output_dir=DIR` | folder for `results.csv` and `images/` | `output` |
| `--sigma=S` | Gaussian sigma, `0 < S <= 5` (radius = ceil(3S)) | `2.0` |
| `--streams=N` | number of CUDA streams (1-32) | `4` |
| `--max_saved=N` | images whose output planes are written, `-1` = all | `10` |
| `--edge_threshold=T` | Sobel value counted as an edge pixel | `64` |
| `--no_verify` | skip the CPU reference check | off |
| `--generate=N` | first create `N` synthetic images in `input_dir` | `0` |
| `--generate_size=PX` | size of the synthetic images | `512` |
| `--help` | print the usage | |

The program exits with a non-zero status if any image does not match the
CPU reference, so it can be used in scripts and tests.

## How it works

For each batch of `N` images (`N` = number of streams):

1. The CPU reads the images and copies each one into the pinned input buffer
   of its stream.
2. Each stream asynchronously uploads its image, runs the 7 kernel launches
   (grayscale, blur rows, blur columns, Sobel, histogram, LUT, apply LUT) and
   downloads the four output planes and the histogram. CUDA events around
   this sequence measure the GPU time of each image.
3. The CPU waits for the streams, runs the CPU reference on each image,
   compares all outputs and the histogram, and writes the log line, the CSV
   row and, for the first images, the output files.

Kernel details:

* **Blur:** the 2-D Gaussian is split into a row pass and a column pass
  (2 x 31 instead of 31 x 31 multiplications per pixel at the largest
  radius). Each 16x16 block loads its tile plus a halo of `radius` pixels
  into shared memory once, so neighbouring threads do not re-read the same
  pixels from global memory. Borders use clamp-to-edge.
* **Sobel:** a 18x18 shared tile (16x16 plus a 1-pixel halo) serves the
  3x3 stencil of all 256 threads of a block.
* **Histogram:** each block counts into its own 256 bins in shared memory
  (fast shared-memory atomics) and adds them to the global histogram once
  per block. This avoids millions of contended global atomics on the few
  most common intensity values.
* **Equalization LUT:** one block of 256 threads computes the cumulative
  histogram with a Hillis-Steele inclusive scan in shared memory, finds the
  first non-empty bin with `atomicMin`, and builds the look-up table that
  `ApplyLutKernel` (LUT cached in shared memory) applies to every pixel.

## Design notes and lessons learned

* **Fixed-point arithmetic makes GPU results verifiable.** A float
  implementation produces slightly different results on the GPU and the CPU
  (fused multiply-add and a different order of operations), so it could
  only be checked with a tolerance. The Gaussian weights are integers that
  sum to 1024, the row pass keeps the exact integer sums, and the column
  pass rounds once at the end. Sobel uses an integer square root. The GPU
  output is therefore identical to the CPU output, and any indexing or
  synchronization bug shows up as a `MISMATCH`.
* **Barriers inside the scan.** The Hillis-Steele scan needs two
  `__syncthreads()` per step: one after reading the neighbour's value, one
  after writing. Without the first, a thread can read a value that another
  thread has already updated in the same step. This is a race that only
  shows up as occasional wrong results, and the bit-exact verification is
  what catches it.
* **Halos are the cost of tiling.** With radius 15, a 16-pixel-wide tile
  needs 46 loaded columns, so most loads are halo. Tiling still pays off
  because each loaded value is reused by up to 31 threads, but larger tiles
  would amortize the halo better for large sigmas.
* **Pinned memory is required for overlap.** `cudaMemcpyAsync` from normal
  (pageable) memory is staged through a driver buffer and does not overlap
  with kernels. Each stream therefore has its own page-locked buffers, which
  are reused and only grow when a larger image arrives.
* **Small images are dominated by fixed costs.** A 256x256 image needs 7
  kernel launches and 6 copies for only 65,536 pixels. Using several
  streams hides part of this latency. The next optimization would be to
  pack many small images into one buffer and process them with a single
  launch per stage.
* **The first CUDA call is slow.** Creating the CUDA context takes a
  noticeable time, so the program creates it before any timing starts.

## Possible extensions

* Batched kernels that process many small images per launch.
* An NPP backend (`nppiFilterGauss`, `nppiFilterSobel`,
  `nppiHistogramEven`) to compare against the custom kernels.
* Overlapping disk I/O with GPU work using a CPU reader thread.

## Data sources

* USC-SIPI Image Database, *Textures* and *Miscellaneous* volumes:
  https://sipi.usc.edu/database/database.php
* Project template: https://github.com/PascaleCourseraCourses/CUDAatScaleForTheEnterpriseCourseProjectTemplate
