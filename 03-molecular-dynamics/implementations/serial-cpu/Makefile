# Serial CPU Molecular Dynamics (linked-cell)
# Override CXX=icpx on Intel HPC clusters if desired.
CXX        ?= g++
CXXFLAGS   ?= -O3 -std=c++17 -Wall
COMMON_DIR := ../../common

TARGET      := md
INIT_TARGET := initialVTKmaker

.PHONY: all clean

all: $(TARGET) $(INIT_TARGET)

$(TARGET): md.cpp cpufuncs.hpp $(COMMON_DIR)/parser.hpp
	$(CXX) $(CXXFLAGS) -o $@ md.cpp

$(INIT_TARGET): $(COMMON_DIR)/initial_vtk_maker.cpp $(COMMON_DIR)/parser.hpp
	$(CXX) $(CXXFLAGS) -o $@ $(COMMON_DIR)/initial_vtk_maker.cpp

clean:
	rm -f *.o $(TARGET) $(INIT_TARGET)
