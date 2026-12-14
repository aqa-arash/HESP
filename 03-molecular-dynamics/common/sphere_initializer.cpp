/**
 * Generates particles distributed evenly on the surface of a 3D sphere
 * using a Fibonacci (golden-angle) spiral and saves them as a VTK file.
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
 * Computes numParticles positions arranged on a sphere of the given radius,
 * shifted into the positive octant centered at (2*radius, 2*radius, 2*radius).
 */
std::vector<double> generateSphereParticles(int numParticles, float radius) {
    std::vector<double> particles;
    particles.reserve(static_cast<size_t>(numParticles) * 3);

    const double goldenAngle = M_PI * (1.0 + std::sqrt(5.0));
    for (int i = 0; i < numParticles; ++i) {
        const double phi = std::acos(1.0 - 2.0 * (i + 0.5) / numParticles);
        const double theta = goldenAngle * i;

        const double x = 2.0 * radius + radius * std::sin(phi) * std::cos(theta);
        const double y = 2.0 * radius + radius * std::sin(phi) * std::sin(theta);
        const double z = 2.0 * radius + radius * std::cos(phi);

        particles.push_back(x);
        particles.push_back(y);
        particles.push_back(z);
    }

    return particles;
}

int main(int argc, char *argv[]) {
    int numParticles = 10000;
    float radius = 50.0f;

    if (argc >= 2) {
        numParticles = std::stoi(argv[1]);
    }
    if (argc >= 3) {
        radius = std::stof(argv[2]);
    }

    const std::vector<double> particles = generateSphereParticles(numParticles, radius);
    const std::vector<double> velocities(static_cast<size_t>(numParticles) * 3, 0.0);
    const std::vector<double> masses(static_cast<size_t>(numParticles), 1.0);

    const std::string filename = "output/sphere_particles.vtk";
    writeVTKFile(filename, particles, velocities, masses);

    std::cout << "VTK file written to " << filename << "\n";
    return 0;
}
