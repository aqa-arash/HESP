# Build configuration for the DEM/MD CUDA Simulation
NVCC       ?= nvcc
CXX        ?= g++
ARCH       ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | sed 's/\.//')
NVCCFLAGS  := -O3 -std=c++17 $(if $(ARCH),-gencode arch=compute_$(ARCH),code=sm_$(ARCH))
CXXFLAGS   := -O3 -std=c++17 -Wall -Wextra

SRC_DIR    := src
BUILD_DIR  := build

HEADERS    := $(SRC_DIR)/parser.hpp $(SRC_DIR)/cpufuncs.hpp $(SRC_DIR)/cudafuncs.hpp

.PHONY: all tools cuda clean

all: cuda tools

tools: $(BUILD_DIR)/initialVTKmaker $(BUILD_DIR)/sphere-initializer

cuda: $(BUILD_DIR)/md

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/md: $(SRC_DIR)/md.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRC_DIR)/md.cu

$(BUILD_DIR)/initialVTKmaker: $(SRC_DIR)/initial_vtk_maker.cpp $(SRC_DIR)/parser.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $(SRC_DIR)/initial_vtk_maker.cpp

$(BUILD_DIR)/sphere-initializer: $(SRC_DIR)/sphere_initializer.cpp $(SRC_DIR)/parser.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $(SRC_DIR)/sphere_initializer.cpp

clean:
	rm -rf $(BUILD_DIR)
