/**
 * CUDA Thrust Molecular Dynamics simulation driver.
 * Uses thrust::device_vector for GPU memory management and thrust::for_each
 * kernels for Velocity Verlet integration and linked-cell force evaluation.
 */

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/swap.h>

#include "../../common/parser.hpp"
#include "../cuda/cpufuncs.hpp"
#include "cudafuncs.hpp"

int main(int argc, char **argv) {
    const std::string configFile = (argc == 2) ? argv[1] : "config.txt";

    std::vector<double> positions_old, velocities_old, masses;
    std::vector<double> positions_new, velocities_new, accelerations, forces;

    double timeStepLength = 0.0, timeStepCount = 0.0, sigma = 0.0, epsilon = 0.0;
    double boxSize = 0.0, cutoffRadius = 0.0;
    int printInterval = 0, useAcc = 0;

    parseConfigFile(configFile, positions_old, velocities_old, masses,
                    boxSize, cutoffRadius, timeStepLength, timeStepCount,
                    sigma, epsilon, printInterval, useAcc);

    const int numParticles = static_cast<int>(positions_old.size() / 3);
    std::cout << "Parsed Data:\n"
              << "Time Step Length: " << timeStepLength << "\n"
              << "Time Step Count: " << timeStepCount << "\n"
              << "Sigma: " << sigma << "\n"
              << "Epsilon: " << epsilon << "\n"
              << "Box Size: " << boxSize << "\n"
              << "Cutoff Radius: " << cutoffRadius << "\n"
              << "Print Interval: " << printInterval << "\n"
              << "Number of particles: " << numParticles << "\n"
              << "Use acceleration: " << useAcc << std::endl;

    if (sigma <= 0.0 || epsilon <= 0.0) {
        std::cerr << "Error: Invalid sigma or epsilon values. Exiting simulation." << std::endl;
        return -1;
    }
    if (positions_old.size() % 3 != 0) {
        std::cerr << "Error: Invalid number of position values. Exiting simulation." << std::endl;
        return -1;
    }
    if (boxSize > 1e-9) {
        for (const auto &pos : positions_old) {
            if (pos < 0.0 || pos > boxSize) {
                std::cerr << "Error: Positions are out of bounds!" << std::endl;
                return -1;
            }
        }
    }

    accelerations.resize(positions_old.size(), 0.0);
    forces.resize(positions_old.size(), 0.0);
    positions_new.resize(positions_old.size(), 0.0);
    velocities_new.resize(positions_old.size(), 0.0);

    // Configure linked-cell spatial grid
    double cell_size = boxSize;
    int num_cells = 1;
    if (boxSize == 0.0 || cutoffRadius == 0.0 || useAcc == 0) {
        std::cout << "Box size or cutoff radius or useAcc is zero, setting num_cells = 1, cell_size = "
                  << cell_size << std::endl;
    } else {
        try {
            std::tie(cell_size, num_cells) = findMinimalDivisor(cutoffRadius, boxSize);
            std::cout << "Found cell_size: " << cell_size
                      << ", with num_cells per dimension = " << num_cells << std::endl;
        } catch (const std::exception &e) {
            std::cerr << "Error: " << e.what() << std::endl;
        }
    }

    const int total_cells = num_cells * num_cells * num_cells;

    // Allocate and initialize GPU device vectors via Thrust
    thrust::device_vector<double> positions_old_T(positions_old);
    thrust::device_vector<double> velocities_old_T(velocities_old);
    thrust::device_vector<double> forces_T(forces);
    thrust::device_vector<double> accelerations_T(accelerations);
    thrust::device_vector<double> masses_T(masses);
    thrust::device_vector<double> positions_new_T(positions_new);
    thrust::device_vector<double> velocities_new_T(velocities_new);
    thrust::device_vector<int> particleCell_T(numParticles, -1);
    thrust::device_vector<int> cells_T(total_cells, -1);
    std::cout << "Data copied to device" << std::endl;

    thrust_computeParticleCells(positions_old_T, cells_T, particleCell_T,
                                numParticles, num_cells, total_cells, cell_size);

    std::cout << "Starting time loop for GPU ..." << std::endl;

    auto positions_total = std::chrono::duration<double>::zero();
    auto velocities_total = std::chrono::duration<double>::zero();
    auto forces_and_accelerations_total = std::chrono::duration<double>::zero();
    int positions_count = 0;
    int velocities_count = 0;
    int forces_and_accelerations_count = 0;

    auto total_start = std::chrono::high_resolution_clock::now();
    for (int timestep = 0; timestep < timeStepCount; ++timestep) {
        auto positions_start = std::chrono::high_resolution_clock::now();
        thrust_update_positions(positions_new_T, positions_old_T, velocities_old_T,
                                accelerations_T, timeStepLength, boxSize, numParticles);
        positions_total += std::chrono::high_resolution_clock::now() - positions_start;
        ++positions_count;

        auto velocities_start = std::chrono::high_resolution_clock::now();
        thrust_update_velocities(velocities_new_T, velocities_old_T, accelerations_T,
                                 timeStepLength, numParticles);
        velocities_total += std::chrono::high_resolution_clock::now() - velocities_start;
        ++velocities_count;

        thrust::swap(positions_old_T, positions_new_T);
        thrust::swap(velocities_old_T, velocities_new_T);

        // Rebuild linked-cell neighbor list every 10 steps
        if (useAcc == 1 && timestep % 10 == 0) {
            thrust::fill(cells_T.begin(), cells_T.end(), -1);
            thrust::fill(particleCell_T.begin(), particleCell_T.end(), -1);
            thrust_computeParticleCells(positions_old_T, cells_T, particleCell_T,
                                        numParticles, num_cells, total_cells, cell_size);
        }

        auto forces_start = std::chrono::high_resolution_clock::now();
        thrust_acceleration_updater(accelerations_T, positions_old_T, forces_T, masses_T,
                                    sigma, epsilon, boxSize, cutoffRadius, numParticles,
                                    cells_T, particleCell_T, num_cells);
        forces_and_accelerations_total += std::chrono::high_resolution_clock::now() - forces_start;
        ++forces_and_accelerations_count;

        auto update_vel_start = std::chrono::high_resolution_clock::now();
        thrust_update_velocities(velocities_new_T, velocities_old_T, accelerations_T,
                                 timeStepLength, numParticles);
        velocities_total += std::chrono::high_resolution_clock::now() - update_vel_start;
        ++velocities_count;

        thrust::swap(velocities_old_T, velocities_new_T);

        if (printInterval > 0 && timestep % printInterval == 0) {
            std::cout << "writing iteration " << timestep << " to file" << std::endl;
            thrust::copy(positions_old_T.begin(), positions_old_T.end(), positions_old.begin());
            thrust::copy(velocities_old_T.begin(), velocities_old_T.end(), velocities_old.begin());

            const std::string outputFile = "output/cuda-output" + std::to_string(timestep / printInterval) + ".vtk";
            writeVTKFile(outputFile, positions_old, velocities_old, masses);
        }
    }
    auto total_end = std::chrono::high_resolution_clock::now();

    const double pos_sec = std::chrono::duration<double>(positions_total).count();
    const double vel_sec = std::chrono::duration<double>(velocities_total).count();
    const double force_sec = std::chrono::duration<double>(forces_and_accelerations_total).count();
    const double total_sec = std::chrono::duration<double>(total_end - total_start).count();

    std::cout << "Elapsed time on GPU: " << total_sec << " seconds\n"
              << "Time for " << positions_count << " calls of the updating positions function: " << pos_sec << " seconds\n"
              << "Time for " << velocities_count << " calls of the updating velocities function: " << vel_sec << " seconds\n"
              << "Time for " << forces_and_accelerations_count << " calls of the forces and accelerations function: " << force_sec << " seconds\n"
              << "Total time for GPU simulation: " << total_sec << " seconds\n"
              << "Simulation complete!" << std::endl;

    std::ofstream runtime_file("runtimes.txt", std::ios::app);
    if (runtime_file.is_open()) {
        runtime_file << "----------------------------------------\n"
                     << "Configuration File: " << configFile << "\n"
                     << "Time for " << positions_count << " calls of the updating positions function: " << pos_sec << " seconds\n"
                     << "Time for " << velocities_count << " calls of the updating velocities function: " << vel_sec << " seconds\n"
                     << "Time for " << forces_and_accelerations_count << " calls of the forces and accelerations function: " << force_sec << " seconds\n"
                     << "Total time for GPU simulation: " << total_sec << " seconds\n"
                     << "----------------------------------------\n";
    } else {
        std::cerr << "Could not open runtimes.txt for writing!" << std::endl;
    }

    return 0;
}
