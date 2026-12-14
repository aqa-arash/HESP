# OpenACC GPU-offloaded Molecular Dynamics (NVIDIA HPC SDK / A100 cc80)
COMPILER    ?= nvc++
GPU_ARCH    ?= cc80
CXXFLAGS    := -O3 -acc -gpu=$(GPU_ARCH) -fPIC -std=c++17 -Minfo=accel
LDFLAGS     := $(CXXFLAGS)
COMMON_DIR  := ../../common

TARGET      := md
INIT_TARGET := initialVTKmaker

.PHONY: all clean debug profile

all: $(TARGET) $(INIT_TARGET)

$(TARGET): md.cpp cpufuncs.hpp $(COMMON_DIR)/parser.hpp
	$(COMPILER) $(LDFLAGS) -o $@ md.cpp

$(INIT_TARGET): $(COMMON_DIR)/initial_vtk_maker.cpp $(COMMON_DIR)/parser.hpp
	$(COMPILER) $(LDFLAGS) -o $@ $(COMMON_DIR)/initial_vtk_maker.cpp

debug: CXXFLAGS += -g -Minfo=all
debug: LDFLAGS += -g
debug: clean all

profile: CXXFLAGS += -pg
profile: LDFLAGS += -pg
profile: clean all

clean:
	rm -f *.o $(TARGET) $(INIT_TARGET)
