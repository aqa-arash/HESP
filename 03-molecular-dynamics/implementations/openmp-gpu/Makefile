# OpenMP GPU target-offload Molecular Dynamics (NVIDIA HPC SDK / A100 cc80)
COMPILER    ?= nvc++
GPU_ARCH    ?= cc80
CXXFLAGS    := -O3 -mp=gpu -gpu=$(GPU_ARCH) -fPIC -std=c++17
LDFLAGS     := -mp=gpu -gpu=$(GPU_ARCH)
COMMON_DIR  := ../../common

TARGET      := md
INIT_TARGET := initialVTKmaker

.PHONY: all clean debug profile

all: $(TARGET) $(INIT_TARGET)

$(TARGET): md.cpp ../openmp-cpu/cpufuncs.hpp $(COMMON_DIR)/parser.hpp
	$(COMPILER) $(CXXFLAGS) $(LDFLAGS) -o $@ md.cpp

$(INIT_TARGET): $(COMMON_DIR)/initial_vtk_maker.cpp $(COMMON_DIR)/parser.hpp
	$(COMPILER) $(CXXFLAGS) -o $@ $(COMMON_DIR)/initial_vtk_maker.cpp

debug: CXXFLAGS += -g -Minfo=all
debug: $(TARGET)

profile: CXXFLAGS += -pg
profile: LDFLAGS += -pg
profile: $(TARGET)

clean:
	rm -f *.o $(TARGET) $(INIT_TARGET)
