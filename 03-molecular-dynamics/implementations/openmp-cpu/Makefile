# OpenMP CPU Molecular Dynamics build configuration
# Defaults to GCC (g++ -fopenmp). On Intel HPC clusters (e.g., Fritz), override:
#   make CXX=icpx CXXFLAGS="-O3 -qopenmp -fPIC -std=c++17" LDFLAGS="-qopenmp"
CXX        ?= g++
CXXFLAGS   ?= -O3 -fopenmp -fPIC -std=c++17
LDFLAGS    ?= -fopenmp
COMMON_DIR := ../../common

TARGET      := md
INIT_TARGET := initialVTKmaker

.PHONY: all clean check-openmp

all: $(TARGET) $(INIT_TARGET)

$(TARGET): md.cpp cpufuncs.hpp $(COMMON_DIR)/parser.hpp
	$(CXX) $(CXXFLAGS) -o $@ md.cpp $(LDFLAGS)

$(INIT_TARGET): $(COMMON_DIR)/initial_vtk_maker.cpp $(COMMON_DIR)/parser.hpp
	$(CXX) $(CXXFLAGS) -o $@ $(COMMON_DIR)/initial_vtk_maker.cpp

check-openmp:
	@$(CXX) --version

clean:
	rm -f *.o $(TARGET) $(INIT_TARGET)
