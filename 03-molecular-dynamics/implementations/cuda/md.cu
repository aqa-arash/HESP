/**
 * Native CUDA GPU Molecular Dynamics simulation driver.
 * Performs Velocity Verlet integration with Lennard-Jones interactions and
 * linked-cell spatial neighbor lists on an NVIDIA GPU.
 */

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "../../common/parser.hpp"
#include "cpufuncs.hpp"
#include "cudafuncs.hpp"

#define CUDA_CHECK(ans) gpuAssert((ans), __FILE__, __LINE__)

inline void gpuAssert(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        std::exit(code);
    }
}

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

    // Allocate device buffers
    double *positions_old_d = nullptr, *velocities_old_d = nullptr;
    double *positions_new_d = nullptr, *velocities_new_d = nullptr;
    double *forces_d = nullptr, *accelerations_d = nullptr, *masses_d = nullptr;
    int *cells_d = nullptr, *particleCell_d = nullptr;

    const size_t vecBytes = positions_old.size() * sizeof(double);
    CUDA_CHECK(cudaMalloc(&positions_old_d, vecBytes));
    CUDA_CHECK(cudaMalloc(&velocities_old_d, vecBytes));
    CUDA_CHECK(cudaMalloc(&forces_d, vecBytes));
    CUDA_CHECK(cudaMalloc(&accelerations_d, vecBytes));
    CUDA_CHECK(cudaMalloc(&masses_d, masses.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&positions_new_d, vecBytes));
    CUDA_CHECK(cudaMalloc(&velocities_new_d, vecBytes));
    CUDA_CHECK(cudaMalloc(&particleCell_d, numParticles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&cells_d, total_cells * sizeof(int)));

    // Copy initial particle state to GPU
    CUDA_CHECK(cudaMemcpy(positions_old_d, positions_old.data(), vecBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(velocities_old_d, velocities_old.data(), vecBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(forces_d, forces.data(), vecBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(accelerations_d, accelerations.data(), vecBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(masses_d, masses.data(), masses.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(positions_new_d, positions_new.data(), vecBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(velocities_new_d, velocities_new.data(), vecBytes, cudaMemcpyHostToDevice));
    std::cout << "Data copied to device" << std::endl;

    // Configure CUDA execution grid and build initial cell lists
    const dim3 blockSize(256);
    const dim3 gridSize((numParticles + blockSize.x - 1) / blockSize.x);
    const dim3 cellGridSize((total_cells + blockSize.x - 1) / blockSize.x);

    resetCells<<<cellGridSize, blockSize>>>(cells_d, total_cells);
    CUDA_CHECK(cudaGetLastError());
    computeParticleCells<<<gridSize, blockSize>>>(
        positions_old_d, cells_d, particleCell_d, numParticles, num_cells, total_cells, cell_size
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::cout << "Starting time loop for GPU ..." << std::endl;

    auto positions_total = std::chrono::duration<double>::zero();
    auto velocities_total = std::chrono::duration<double>::zero();
    auto forces_and_accelerations_total = std::chrono::duration<double>::zero();
    int positions_count = 0;
    int velocities_count = 0;
    int forces_and_accelerations_count = 0;

    auto total_start = std::chrono::high_resolution_clock::now();
    for (int timestep = 0; timestep < timeStepCount; ++timestep) {
        // Step 1: Position update
        auto positions_start = std::chrono::high_resolution_clock::now();
        update_positions_d<<<gridSize, blockSize>>>(
            positions_new_d, positions_old_d, velocities_old_d, accelerations_d,
            timeStepLength, boxSize, numParticles
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        positions_total += std::chrono::high_resolution_clock::now() - positions_start;
        ++positions_count;

        // Step 2: First half-step velocity update
        auto velocities_start = std::chrono::high_resolution_clock::now();
        update_velocities_d<<<gridSize, blockSize>>>(
            velocities_new_d, velocities_old_d, accelerations_d, timeStepLength, numParticles
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        velocities_total += std::chrono::high_resolution_clock::now() - velocities_start;
        ++velocities_count;

        std::swap(positions_old_d, positions_new_d);
        std::swap(velocities_old_d, velocities_new_d);

        // Step 3: Rebuild linked-cell neighbor list every 10 steps
        if (useAcc == 1 && timestep % 10 == 0) {
            resetCells<<<cellGridSize, blockSize>>>(cells_d, total_cells);
            computeParticleCells<<<gridSize, blockSize>>>(
                positions_old_d, cells_d, particleCell_d, numParticles, num_cells, total_cells, cell_size
            );
        }

        // Step 4: Force and acceleration computation
        auto forces_start = std::chrono::high_resolution_clock::now();
        acceleration_updater_d<<<gridSize, blockSize>>>(
            accelerations_d, positions_old_d, forces_d, masses_d,
            sigma, epsilon, boxSize, cutoffRadius, numParticles,
            cells_d, particleCell_d, num_cells
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        forces_and_accelerations_total += std::chrono::high_resolution_clock::now() - forces_start;
        ++forces_and_accelerations_count;

        // Step 5: Second half-step velocity update
        auto update_vel_start = std::chrono::high_resolution_clock::now();
        update_velocities_d<<<gridSize, blockSize>>>(
            velocities_new_d, velocities_old_d, accelerations_d, timeStepLength, numParticles
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        velocities_total += std::chrono::high_resolution_clock::now() - update_vel_start;
        ++velocities_count;

        std::swap(velocities_old_d, velocities_new_d);

        // Periodic VTK snapshot output
        if (printInterval > 0 && timestep % printInterval == 0) {
            std::cout << "writing iteration " << timestep << " to file" << std::endl;
            CUDA_CHECK(cudaMemcpy(positions_old.data(), positions_old_d, vecBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(velocities_old.data(), velocities_old_d, vecBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());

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

    // Release device buffers
    cudaFree(positions_old_d);
    cudaFree(velocities_old_d);
    cudaFree(forces_d);
    cudaFree(accelerations_d);
    cudaFree(masses_d);
    cudaFree(positions_new_d);
    cudaFree(velocities_new_d);
    cudaFree(cells_d);
    cudaFree(particleCell_d);

    return 0;
}
