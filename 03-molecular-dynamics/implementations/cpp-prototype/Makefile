# Naive O(N^2) serial CPU Molecular Dynamics prototype
CXX        ?= g++
CXXFLAGS   := -O3 -Wall -std=c++17
COMMON_DIR := ../../common

TARGET      := md
INIT_TARGET := initialVTKmaker

.PHONY: all clean

all: $(TARGET) $(INIT_TARGET)

$(TARGET): md.cpp $(COMMON_DIR)/parser.hpp
	$(CXX) $(CXXFLAGS) -o $@ md.cpp

$(INIT_TARGET): $(COMMON_DIR)/initial_vtk_maker.cpp $(COMMON_DIR)/parser.hpp
	$(CXX) $(CXXFLAGS) -o $@ $(COMMON_DIR)/initial_vtk_maker.cpp

clean:
	rm -f *.o $(TARGET) $(INIT_TARGET)
