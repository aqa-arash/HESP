# Build shared VTK initialization utilities for the Molecular Dynamics simulations
CXX      ?= g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra

TARGETS  := initialVTKmaker sphere-initializer

.PHONY: all clean

all: $(TARGETS)

initialVTKmaker: initial_vtk_maker.cpp parser.hpp
	$(CXX) $(CXXFLAGS) -o $@ initial_vtk_maker.cpp

sphere-initializer: sphere_initializer.cpp parser.hpp
	$(CXX) $(CXXFLAGS) -o $@ sphere_initializer.cpp

clean:
	rm -f $(TARGETS)
