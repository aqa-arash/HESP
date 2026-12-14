/**
 * Generates DEM particles evenly distributed on a 3D sphere using a Fibonacci spiral,
 * with unit masses and unit radii, and saves them to a VTK file.
 *
 * Usage: sphere-initializer [numParticles] [radius]
 */

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "parser.hpp"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/**
 * Generates numParticles positions on a sphere of the given radius centered at the origin.
 */
std::vector<double> generateSphereParticles(int numParticles, float radius) {
    std::vector<double> particles;
    particles.reserve(static_cast<size_t>(numParticles) * 3);

    const double goldenAngle = M_PI * (1.0 + std::sqrt(5.0));
    for (int i = 0; i < numParticles; ++i) {
        const double phi = std::acos(1.0 - 2.0 * (i + 0.5) / numParticles);
        const double theta = goldenAngle * i;

        particles.push_back(radius * std::sin(phi) * std::cos(theta));
        particles.push_back(radius * std::sin(phi) * std::sin(theta));
        particles.push_back(radius * std::cos(phi));
    }

    return particles;
}

int main(int argc, char *argv[]) {
    int numParticles = 100;
    float radius = 5.0f;

    if (argc >= 2) {
        numParticles = std::stoi(argv[1]);
    }
    if (argc >= 3) {
        radius = std::stof(argv[2]);
    }

    const std::vector<double> particles = generateSphereParticles(numParticles, radius);
    const std::vector<double> velocities(static_cast<size_t>(numParticles) * 3, 0.0);
    const std::vector<double> masses(static_cast<size_t>(numParticles), 1.0);
    const std::vector<double> radii(static_cast<size_t>(numParticles), 1.0);

    const std::string filename = "output/sphere_particles.vtk";
    writeVTKFile(filename, particles, velocities, masses, radii);

    std::cout << "VTK file written to " << filename << "\n";
    return 0;
}
