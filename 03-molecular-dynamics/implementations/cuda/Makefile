# Native CUDA GPU Molecular Dynamics build configuration
NVCC        ?= nvcc
CXX         ?= g++
ARCH        ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | sed 's/\.//')
NVCCFLAGS   := -O3 -std=c++17 $(if $(ARCH),-gencode arch=compute_$(ARCH),code=sm_$(ARCH))
CXXFLAGS    := -O3 -std=c++17
COMMON_DIR  := ../../common

TARGET      := md
INIT_TARGET := initialVTKmaker

.PHONY: all clean

all: $(TARGET) $(INIT_TARGET)

$(TARGET): md.cu cudafuncs.hpp cpufuncs.hpp $(COMMON_DIR)/parser.hpp
	$(NVCC) $(NVCCFLAGS) -o $@ md.cu

$(INIT_TARGET): $(COMMON_DIR)/initial_vtk_maker.cpp $(COMMON_DIR)/parser.hpp
	$(CXX) $(CXXFLAGS) -o $@ $(COMMON_DIR)/initial_vtk_maker.cpp

clean:
	rm -f *.o $(TARGET) $(INIT_TARGET)
