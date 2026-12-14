# C++17 std::execution::par_unseq (stdpar) Molecular Dynamics (NVIDIA HPC SDK)
COMPILER    ?= nvc++
LIBS        := -L$(CUDA_HOME)/lib64 -lcudart
CXXFLAGS    := -std=c++17 -O3 -stdpar -pthread $(LIBS)
COMMON_DIR  := ../../common

TARGET      := md-gpu
INIT_TARGET := initialVTKmaker

.PHONY: all clean

all: $(TARGET) $(INIT_TARGET)

$(TARGET): md.cpp cpufuncs.hpp $(COMMON_DIR)/parser.hpp
	$(COMPILER) $(CXXFLAGS) -o $@ md.cpp

$(INIT_TARGET): $(COMMON_DIR)/initial_vtk_maker.cpp $(COMMON_DIR)/parser.hpp
	$(COMPILER) $(CXXFLAGS) -o $@ $(COMMON_DIR)/initial_vtk_maker.cpp

clean:
	rm -f *.o $(TARGET) $(INIT_TARGET)
