# Build configuration for the STREAM memory bandwidth benchmark
CXX       ?= g++
NVCC      ?= nvcc
CUDA_ARCH ?= sm_75

SRC_DIR   := src
BUILD_DIR := build

CXXFLAGS  := -O3 -march=native -std=c++17 -Wall -Wextra
NVCCFLAGS := -arch=$(CUDA_ARCH) -O3

# Default benchmark parameters (nx, warm-up iterations, timed iterations)
NX        ?= 67108864
NWARM     ?= 2
NIT       ?= 10
PARAMS    := $(NX) $(NWARM) $(NIT)

HEADERS   := $(SRC_DIR)/util.h $(SRC_DIR)/stream_util.h
CPU_BINS  := $(BUILD_DIR)/stream-base $(BUILD_DIR)/stream-omp-host
GPU_BINS  := $(BUILD_DIR)/stream-cuda
ALL_BINS  := $(CPU_BINS) $(GPU_BINS)

.PHONY: all cpu stream-base stream-omp-host stream-cuda bench clean

all: $(ALL_BINS)

cpu: $(CPU_BINS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/stream-base: $(SRC_DIR)/stream_base.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/stream-omp-host: $(SRC_DIR)/stream_omp_host.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $<

$(BUILD_DIR)/stream-cuda: $(SRC_DIR)/stream_cuda.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ $<

# Convenience aliases
stream-base: $(BUILD_DIR)/stream-base
stream-omp-host: $(BUILD_DIR)/stream-omp-host
stream-cuda: $(BUILD_DIR)/stream-cuda

bench: all
	@echo "Base:"
	$(BUILD_DIR)/stream-base $(PARAMS)
	@echo ""
	@echo "OpenMP Host:"
	$(BUILD_DIR)/stream-omp-host $(PARAMS)
	@echo ""
	@echo "CUDA:"
	$(BUILD_DIR)/stream-cuda $(PARAMS)
	@echo ""

clean:
	rm -rf $(BUILD_DIR)
