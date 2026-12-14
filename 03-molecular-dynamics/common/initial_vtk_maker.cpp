/**
 * Generates an initial cubic-grid particle configuration in VTK format
 * with uniform masses (1.0) and small random velocities in [-0.1, 0.1].
 *
 * Usage: initialVTKmaker [numParticles] [boxSize]
 */

#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "parser.hpp"

int main(int argc, char *argv[]) {
    double boxSize = 500.0;
    int numParticles = 1000;

    if (argc == 2) {
        numParticles = std::stoi(argv[1]);
    } else if (argc == 3) {
        numParticles = std::stoi(argv[1]);
        boxSize = std::stod(argv[2]);
    } else if (argc > 3) {
        std::cerr << "Usage: " << argv[0] << " [numParticles] [boxSize]\n"
                  << "  No arguments: defaults to 1000 particles, boxSize = 500.0\n"
                  << "  One argument: numParticles (boxSize = 500.0)\n"
                  << "  Two arguments: numParticles boxSize\n";
        return 1;
    }

    std::cout << "Using numParticles = " << numParticles << ", boxSize = " << boxSize << std::endl;

    std::vector<double> positions;
    std::vector<double> velocities;
    std::vector<double> masses;
    positions.reserve(static_cast<size_t>(numParticles) * 3);
    velocities.reserve(static_cast<size_t>(numParticles) * 3);
    masses.reserve(static_cast<size_t>(numParticles));

    std::default_random_engine generator;
    std::uniform_real_distribution<double> distribution(-0.1, 0.1);

    // Place particles on a regular 3D cubic lattice inside [0, boxSize)^3
    int remaining = numParticles;
    const double gridDim = std::cbrt(numParticles);
    const double spacing = boxSize / gridDim;

    for (int x = 0; x < gridDim && remaining > 0; ++x) {
        for (int y = 0; y < gridDim && remaining > 0; ++y) {
            for (int z = 0; z < gridDim && remaining > 0; ++z) {
                positions.push_back(x * spacing);
                positions.push_back(y * spacing);
                positions.push_back(z * spacing);
                --remaining;
            }
        }
    }

    // Assign random initial velocities and unit masses
    for (size_t i = 0; i < positions.size(); ++i) {
        velocities.push_back(distribution(generator));
    }
    masses.assign(numParticles, 1.0);

    const std::string outputFile =
        "initial/initial" + std::to_string(numParticles) + "_" + std::to_string(static_cast<int>(boxSize)) + ".vtk";
    writeVTKFile(outputFile, positions, velocities, masses);

    return 0;
}
