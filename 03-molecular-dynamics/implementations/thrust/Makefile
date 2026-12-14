# CUDA Thrust GPU Molecular Dynamics build configuration
NVCC        ?= nvcc
CXX         ?= g++
NVCCFLAGS   ?= -O3
NVCCFLAGS   += --extended-lambda -std=c++17 -lm
CXXFLAGS    ?= -O3 -std=c++17
COMMON_DIR  := ../../common

ifdef GCC_BIN
    NVCCFLAGS += --compiler-bindir=$(GCC_BIN)
endif

TARGET      := md
INIT_TARGET := initialVTKmaker

.PHONY: all clean

all: $(TARGET) $(INIT_TARGET)

$(TARGET): md.cu cudafuncs.hpp ../cuda/cudafuncs.hpp ../cuda/cpufuncs.hpp $(COMMON_DIR)/parser.hpp
	$(NVCC) $(NVCCFLAGS) -o $@ md.cu

$(INIT_TARGET): $(COMMON_DIR)/initial_vtk_maker.cpp $(COMMON_DIR)/parser.hpp
	$(CXX) $(CXXFLAGS) -o $@ $(COMMON_DIR)/initial_vtk_maker.cpp

clean:
	rm -f *.o $(TARGET) $(INIT_TARGET)
