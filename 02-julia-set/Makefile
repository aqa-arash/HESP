# Build configuration for the Julia set PNG generator (CPU and CUDA)
CXX       ?= g++
NVCC      ?= nvcc

SRC_DIR   := src
BUILD_DIR := build
LODEPNG   := third_party/lodepng/lodepng.cpp

CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra
LDFLAGS   := -lm
NVCCFLAGS := -O3 -std=c++17

.PHONY: all cpu cuda clean

all: cpu cuda

cpu: $(BUILD_DIR)/julia_cpu

cuda: $(BUILD_DIR)/julia_cuda

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/julia_cpu: $(SRC_DIR)/julia_cpu.cpp $(LODEPNG) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

$(BUILD_DIR)/julia_cuda: $(SRC_DIR)/julia_cuda.cu $(SRC_DIR)/cuda_util.h $(LODEPNG) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRC_DIR)/julia_cuda.cu $(LODEPNG)

clean:
	rm -rf $(BUILD_DIR)
