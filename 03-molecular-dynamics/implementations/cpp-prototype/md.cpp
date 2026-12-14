/**
 * Initial naive O(N^2) serial CPU prototype for 3D Molecular Dynamics
 * using the Lennard-Jones potential (cutoff 2.5 * sigma) and Velocity Verlet integration.
 */

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "../../common/parser.hpp"

/**
 * Wraps particle coordinates into the periodic simulation box [0, boxSize)^3.
 */
inline void checkPeriodicBoundaries(double &x, double &y, double &z, double boxSize) {
    x = std::fmod(std::fmod(x, boxSize) + boxSize, boxSize);
    y = std::fmod(std::fmod(y, boxSize) + boxSize, boxSize);
    z = std::fmod(std::fmod(z, boxSize) + boxSize, boxSize);
}

/**
 * Computes the minimum-image periodic displacement vector from particle 2 to particle 1.
 */
std::vector<double> periodic_distance(double x1, double y1, double z1,
                                      double x2, double y2, double z2,
                                      double boxSize) {
    std::vector<double> pbc_distance(3);
    const double dx = x1 - x2;
    const double dy = y1 - y2;
    const double dz = z1 - z2;

    pbc_distance[0] = dx - boxSize * std::round(dx / boxSize);
    pbc_distance[1] = dy - boxSize * std::round(dy / boxSize);
    pbc_distance[2] = dz - boxSize * std::round(dz / boxSize);
    return pbc_distance;
}

/**
 * Returns the Euclidean norm of a 3D displacement vector.
 */
double distance_size(const std::vector<double> &distances) {
    return std::sqrt(distances[0] * distances[0] +
                     distances[1] * distances[1] +
                     distances[2] * distances[2]);
}

/**
 * Evaluates the pairwise Lennard-Jones force vector between two particles
 * using a fixed cutoff radius of 2.5 * sigma.
 */
std::vector<double> ij_forces(const std::vector<double> &distances, double sigma, double epsilon) {
    const double r = distance_size(distances);
    if (r == 0.0) {
        std::cerr << "Error: Zero distance between particles!" << std::endl;
        return {0.0, 0.0, 0.0};
    }
    if (r > 2.5 * sigma) {
        return {0.0, 0.0, 0.0};
    }

    const double r6 = std::pow(sigma / r, 6);
    const double force_multiplier = 24.0 * epsilon * r6 * (2.0 * r6 - 1.0) / (r * r);
    return {
        force_multiplier * distances[0],
        force_multiplier * distances[1],
        force_multiplier * distances[2]
    };
}

/**
 * Computes the total force acting on the particle at coordinate offset particle_idx
 * by summing pairwise interactions against all other particles (O(N) per particle).
 */
void force_updater(size_t particle_idx,
                   const std::vector<double> &positions,
                   std::vector<double> &forces,
                   double sigma,
                   double epsilon,
                   double boxSize) {
    forces[particle_idx] = 0.0;
    forces[particle_idx + 1] = 0.0;
    forces[particle_idx + 2] = 0.0;

    for (size_t j = 0; j < positions.size(); j += 3) {
        if (j != particle_idx) {
            const std::vector<double> distances = periodic_distance(
                positions[particle_idx], positions[particle_idx + 1], positions[particle_idx + 2],
                positions[j], positions[j + 1], positions[j + 2],
                boxSize
            );
            const std::vector<double> force = ij_forces(distances, sigma, epsilon);
            forces[particle_idx] += force[0];
            forces[particle_idx + 1] += force[1];
            forces[particle_idx + 2] += force[2];
        }
    }

    // Guard against numerical blow-up (NaN / Inf)
    if (std::isnan(forces[particle_idx]) || std::isnan(forces[particle_idx + 1]) || std::isnan(forces[particle_idx + 2])) {
        std::cerr << "Error: Forces are NaN for particle " << particle_idx / 3 << std::endl;
        forces[particle_idx] = forces[particle_idx + 1] = forces[particle_idx + 2] = 0.0;
    } else if (std::isinf(forces[particle_idx]) || std::isinf(forces[particle_idx + 1]) || std::isinf(forces[particle_idx + 2])) {
        std::cerr << "Error: Forces are Inf for particle " << particle_idx / 3 << std::endl;
        forces[particle_idx] = forces[particle_idx + 1] = forces[particle_idx + 2] = 0.0;
    }
}

/**
 * Computes acceleration a = F / m for the particle at coordinate offset idx.
 */
void acceleration_calculator(size_t idx,
                             const std::vector<double> &forces,
                             std::vector<double> &acceleration,
                             const std::vector<double> &mass) {
    const double particle_mass = mass[idx / 3];
    acceleration[idx + 0] = forces[idx + 0] / particle_mass;
    acceleration[idx + 1] = forces[idx + 1] / particle_mass;
    acceleration[idx + 2] = forces[idx + 2] / particle_mass;
}

int main(int argc, char **argv) {
    const std::string configFile = (argc == 2) ? argv[1] : "config.txt";

    std::vector<double> positions_old, velocities_old, masses;
    std::vector<double> position_new, velocities_new, accelerations, forces;

    double timeStepLength = 0.0, timeStepCount = 0.0, sigma = 0.0, epsilon = 0.0;
    double boxSize = 0.0, cutoffRadius = 0.0;
    int printInterval = 0, useAcc = 0;

    parseConfigFile(configFile, positions_old, velocities_old, masses,
                    boxSize, cutoffRadius, timeStepLength, timeStepCount,
                    sigma, epsilon, printInterval, useAcc);

    std::cout << "Parsed Data:\n"
              << "Time Step Length: " << timeStepLength << "\n"
              << "Time Step Count: " << timeStepCount << "\n"
              << "Sigma: " << sigma << "\n"
              << "Epsilon: " << epsilon << "\n"
              << "Box Size: " << boxSize << "\n"
              << "Print Interval: " << printInterval << "\n"
              << "Number of particles: " << positions_old.size() / 3 << std::endl;

    if (sigma <= 0.0 || epsilon <= 0.0) {
        std::cerr << "Error: Invalid sigma or epsilon values. Exiting simulation." << std::endl;
        return -1;
    }
    if (positions_old.empty() || *std::min_element(positions_old.begin(), positions_old.end()) < 0.0) {
        std::cerr << "Error: Positions are empty or out of bounds!" << std::endl;
        return -1;
    }

    accelerations.resize(positions_old.size(), 0.0);
    forces.resize(positions_old.size(), 0.0);
    position_new.resize(positions_old.size(), 0.0);
    velocities_new.resize(positions_old.size(), 0.0);

    // Compute initial forces and accelerations at t = 0
    for (size_t i = 0; i < positions_old.size(); i += 3) {
        force_updater(i, positions_old, forces, sigma, epsilon, boxSize);
        acceleration_calculator(i, forces, accelerations, masses);

        if (std::isnan(accelerations[i]) || std::isnan(accelerations[i + 1]) || std::isnan(accelerations[i + 2])) {
            std::cerr << "Error: Accelerations are NaN for particle " << i / 3 << std::endl;
            accelerations[i] = accelerations[i + 1] = accelerations[i + 2] = 0.0;
        } else if (std::isinf(accelerations[i]) || std::isinf(accelerations[i + 1]) || std::isinf(accelerations[i + 2])) {
            std::cerr << "Error: Accelerations are Inf for particle " << i / 3 << std::endl;
            accelerations[i] = accelerations[i + 1] = accelerations[i + 2] = 0.0;
        }
    }

    // Write initial snapshot
    writeVTKFile("output/output0.vtk", positions_old, velocities_old, masses);

    std::cout << "Starting time loop..." << std::endl;
    for (int timestep = 0; timestep < timeStepCount; ++timestep) {
        // Velocity Verlet step 1: update positions and first half-step velocities
        for (size_t i = 0; i < positions_old.size(); i += 3) {
            position_new[i] = positions_old[i] + velocities_old[i] * timeStepLength +
                              0.5 * accelerations[i] * timeStepLength * timeStepLength;
            position_new[i + 1] = positions_old[i + 1] + velocities_old[i + 1] * timeStepLength +
                                  0.5 * accelerations[i + 1] * timeStepLength * timeStepLength;
            position_new[i + 2] = positions_old[i + 2] + velocities_old[i + 2] * timeStepLength +
                                  0.5 * accelerations[i + 2] * timeStepLength * timeStepLength;

            checkPeriodicBoundaries(position_new[i], position_new[i + 1], position_new[i + 2], boxSize);

            velocities_new[i] = velocities_old[i] + 0.5 * accelerations[i] * timeStepLength;
            velocities_new[i + 1] = velocities_old[i + 1] + 0.5 * accelerations[i + 1] * timeStepLength;
            velocities_new[i + 2] = velocities_old[i + 2] + 0.5 * accelerations[i + 2] * timeStepLength;
        }

        // Velocity Verlet step 2: recompute forces and accelerations at updated positions
        for (size_t i = 0; i < positions_old.size(); i += 3) {
            force_updater(i, position_new, forces, sigma, epsilon, boxSize);
            acceleration_calculator(i, forces, accelerations, masses);
        }

        std::swap(velocities_old, velocities_new);

        // Velocity Verlet step 3: second half-step velocity update
        for (size_t i = 0; i < positions_old.size(); i += 3) {
            velocities_new[i] = velocities_old[i] + 0.5 * accelerations[i] * timeStepLength;
            velocities_new[i + 1] = velocities_old[i + 1] + 0.5 * accelerations[i + 1] * timeStepLength;
            velocities_new[i + 2] = velocities_old[i + 2] + 0.5 * accelerations[i + 2] * timeStepLength;
        }

        std::swap(positions_old, position_new);
        std::swap(velocities_old, velocities_new);

        if (printInterval > 0 && timestep % printInterval == 0) {
            std::cout << "writing iteration " << timestep << " to file" << std::endl;
            const std::string outputFile = "output/output" + std::to_string(timestep / printInterval) + ".vtk";
            writeVTKFile(outputFile, positions_old, velocities_old, masses);
        }
    }

    return 0;
}
