# Build file for the CUDA batch image-processing pipeline.
#
#   make build          compile bin/image_pipeline
#   make run            build and run both experiments (./run.sh)
#   make test           run edge-case images through GPU + CPU check
#   make fetch-data     download and convert the SIPI images
#   make clean          remove the binary
#   make clean-results  remove generated outputs and logs
#
# Optional: ARCH=-arch=sm_75 (or your GPU's compute capability) to build
# native code for one GPU; by default nvcc's default target is used and
# the driver JIT-compiles the embedded PTX for newer GPUs.

NVCC      ?= nvcc
ARCH      ?=
NVCCFLAGS := -std=c++17 -O3 $(ARCH) -I. -Wno-deprecated-gpu-targets \
             -Xcompiler -Wall

SOURCES := src/main.cu src/gpu_pipeline.cu src/kernels.cu \
           src/image_io.cc src/filters_cpu.cc
HEADERS := $(wildcard src/*.h src/*.cuh)
TARGET  := bin/image_pipeline

.PHONY: all build run test fetch-data clean clean-results help

all: build

build: $(TARGET)

$(TARGET): $(SOURCES) $(HEADERS)
	@mkdir -p bin
	$(NVCC) $(NVCCFLAGS) $(SOURCES) -o $@

run: build
	./run.sh

# Every edge case is checked for bit-exact equality with the CPU reference
# for three blur sizes (radius 2, 6 and the maximum 15); any mismatch makes
# the program, and therefore `make test`, fail.
test: build
	python3 scripts/make_test_images.py data/test
	for sigma in 0.4 2.0 5.0; do \
	  ./bin/image_pipeline --input_dir data/test --output_dir output/test \
	    --sigma $$sigma --streams 3 --max_saved 0 || exit 1; \
	done
	@echo "All edge-case tests passed."

fetch-data:
	bash scripts/fetch_sipi_data.sh

clean:
	rm -f $(TARGET)

clean-results:
	rm -rf output/sipi output/synthetic output/test output/SUMMARY.md \
	  logs/*.log

help:
	@sed -n '3,13p' Makefile
