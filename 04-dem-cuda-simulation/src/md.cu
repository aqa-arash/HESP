/**
 * GPU-accelerated Discrete Element Method (DEM) and Molecular Dynamics (MD)
 * simulation driver using CUDA kernels, linked-cell spatial neighbor lists,
 * and asynchronous background VTK output.
 */

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "cpufuncs.hpp"
#include "cudafuncs.hpp"
#include "parser.hpp"

#define CUDA_CHECK(ans) gpuAssert((ans), __FILE__, __LINE__)

inline void gpuAssert(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        std::exit(code);
    }
}

int main(int argc, char **argv) {
    const std::string configFile = (argc == 2) ? argv[1] : "config.txt";

    std::vector<double> positions_old, velocities_old, masses, radii;
    std::vector<double> positions_new, velocities_new, accelerations, forces;

    double timeStepLength = 0.0, timeStepCount = 0.0, sigma = 0.0, epsilon = 0.0;
    double boxSize = 0.0, cutoffRadius = 0.0;
    int printInterval = 0;
    int boundaryType = 0;  // 0 = periodic, 1 = fixed
    int useAcc = 1;
    int forceModel = 0;    // 0 = Lennard-Jones, 1 = Spring-Dashpot, 2 = Gravity + Spring-Dashpot

    parseConfigFile(configFile, positions_old, velocities_old, masses, radii,
                    boxSize, cutoffRadius, timeStepLength, timeStepCount,
                    sigma, epsilon, printInterval, useAcc, forceModel, boundaryType);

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
              << "Use acceleration: " << useAcc << "\n";

    std::cout << "Force Model: ";
    if (forceModel == 0) {
        std::cout << "Lennard-Jones\n";
    } else if (forceModel == 1) {
        std::cout << "Spring\n";
    } else if (forceModel == 2) {
        std::cout << "Gravity + Spring\n";
    }

    std::cout << "Boundary Type: ";
    if (boundaryType == 0) {
        std::cout << "Periodic\n";
    } else if (boundaryType == 1) {
        std::cout << "Fixed\n";
    } else {
        std::cout << "Not implemented yet\n";
    }

    if (boundaryType == 1 && boxSize == 0.0) {
        std::cerr << "Error: Box size must be greater than 0 for fixed boundaries. Exiting simulation." << std::endl;
        return -1;
    }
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

    // For contact models, set interaction cutoff to twice the largest particle radius
    if (forceModel >= 1) {
        cutoffRadius = 2.0 * getMax(radii);
    }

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

    // Allocate device memory
    double *positions_old_d = nullptr, *velocities_old_d = nullptr;
    double *positions_new_d = nullptr, *velocities_new_d = nullptr;
    double *forces_d = nullptr, *accelerations_d = nullptr;
    double *masses_d = nullptr, *radii_d = nullptr;
    int *cells_d = nullptr, *particleCell_d = nullptr;

    const size_t vecBytes = positions_old.size() * sizeof(double);
    CUDA_CHECK(cudaMalloc(&positions_old_d, vecBytes));
    CUDA_CHECK(cudaMalloc(&velocities_old_d, vecBytes));
    CUDA_CHECK(cudaMalloc(&forces_d, vecBytes));
    CUDA_CHECK(cudaMalloc(&accelerations_d, vecBytes));
    CUDA_CHECK(cudaMalloc(&masses_d, masses.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&radii_d, radii.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&positions_new_d, vecBytes));
    CUDA_CHECK(cudaMalloc(&velocities_new_d, vecBytes));
    CUDA_CHECK(cudaMalloc(&particleCell_d, numParticles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&cells_d, total_cells * sizeof(int)));

    // Transfer initial particle state to GPU
    CUDA_CHECK(cudaMemcpy(positions_old_d, positions_old.data(), vecBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(velocities_old_d, velocities_old.data(), vecBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(forces_d, forces.data(), vecBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(accelerations_d, accelerations.data(), vecBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(masses_d, masses.data(), masses.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(radii_d, radii.data(), radii.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(positions_new_d, positions_new.data(), vecBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(velocities_new_d, velocities_new.data(), vecBytes, cudaMemcpyHostToDevice));
    std::cout << "Data copied to device" << std::endl;

    const dim3 blockSize(256);
    const dim3 gridSize((masses.size() + blockSize.x - 1) / blockSize.x);
    const dim3 cellGridSize((total_cells + blockSize.x - 1) / blockSize.x);

    std::thread vtk_writer;

    std::cout << "Starting time loop for GPU ..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    for (int timestep = 0; timestep < timeStepCount; ++timestep) {
        // Step 1: Update positions and first half-step velocities
        update_positions_d<<<gridSize, blockSize>>>(
            positions_new_d, positions_old_d, velocities_old_d, accelerations_d,
            radii_d, timeStepLength, boxSize, numParticles, boundaryType
        );
        CUDA_CHECK(cudaGetLastError());

        update_velocities_d<<<gridSize, blockSize>>>(
            velocities_new_d, velocities_old_d, accelerations_d, timeStepLength, numParticles
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::swap(positions_old_d, positions_new_d);
        std::swap(velocities_old_d, velocities_new_d);

        // Step 2: Rebuild linked-cell spatial neighbor list
        if (num_cells > 0) {
            resetCells<<<cellGridSize, blockSize>>>(cells_d, total_cells);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            computeParticleCells<<<gridSize, blockSize>>>(
                positions_old_d, cells_d, particleCell_d, numParticles, num_cells, total_cells, cell_size
            );
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        // Step 3: Compute pairwise forces and accelerations
        acceleration_updater_d<<<gridSize, blockSize>>>(
            accelerations_d, velocities_new_d, positions_old_d, forces_d, masses_d, radii_d,
            sigma, epsilon, boxSize, cutoffRadius, numParticles, cells_d, particleCell_d, num_cells, forceModel
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        // Step 4: Second half-step velocity update
        update_velocities_d<<<gridSize, blockSize>>>(
            velocities_new_d, velocities_old_d, accelerations_d, timeStepLength, numParticles
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::swap(velocities_old_d, velocities_new_d);

        // Periodic asynchronous VTK snapshot output
        if (printInterval > 0 && timestep % printInterval == 0) {
            if (vtk_writer.joinable()) {
                vtk_writer.join();
            }
            std::cout << "writing iteration " << timestep << " to file" << std::endl;
            CUDA_CHECK(cudaMemcpy(positions_old.data(), positions_old_d, vecBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(velocities_old.data(), velocities_old_d, vecBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());

            const std::string outputFile = "output/cuda-output" + std::to_string(timestep / printInterval) + ".vtk";
            vtk_writer = std::thread(writeVTKFile, outputFile, positions_old, velocities_old, masses, radii);
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::cout << "Elapsed time on GPU: " << std::chrono::duration<double>(end - start).count() << " seconds\n"
              << "Simulation complete!" << std::endl;

    if (vtk_writer.joinable()) {
        vtk_writer.join();
    }

    // Release device memory
    cudaFree(positions_old_d);
    cudaFree(velocities_old_d);
    cudaFree(forces_d);
    cudaFree(accelerations_d);
    cudaFree(masses_d);
    cudaFree(radii_d);
    cudaFree(positions_new_d);
    cudaFree(velocities_new_d);
    cudaFree(cells_d);
    cudaFree(particleCell_d);

    return 0;
}
