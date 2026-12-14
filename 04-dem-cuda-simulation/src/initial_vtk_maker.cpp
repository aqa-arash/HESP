/**
 * Generates an initial cubic-grid DEM particle configuration in VTK format
 * with uniform masses (1.0), uniform radii (1.0), and small random velocities.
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
        std::cerr << "Usage: " << argv[0] << " [numParticles] [boxSize]\n";
        return 1;
    }

    std::vector<double> positions;
    std::vector<double> velocities;
    positions.reserve(static_cast<size_t>(numParticles) * 3);
    velocities.reserve(static_cast<size_t>(numParticles) * 3);

    std::default_random_engine generator;
    std::uniform_real_distribution<double> distribution(-0.1, 0.1);

    // Place particles on a regular cubic lattice inside [0, boxSize)^3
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

    for (size_t i = 0; i < positions.size(); ++i) {
        velocities.push_back(distribution(generator));
    }

    const std::vector<double> masses(static_cast<size_t>(numParticles), 1.0);
    const std::vector<double> radii(static_cast<size_t>(numParticles), 1.0);

    const std::string outputFile = "initial/initial" + std::to_string(numParticles) + ".vtk";
    writeVTKFile(outputFile, positions, velocities, masses, radii);

    return 0;
}
