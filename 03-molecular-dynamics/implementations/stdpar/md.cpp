/**
 * C++17 std::execution::par_unseq (stdpar) Molecular Dynamics simulation driver.
 * Uses parallel standard algorithms for physics updates and a background thread
 * for asynchronous VTK snapshot writing.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <execution>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "../../common/parser.hpp"
#include "cpufuncs.hpp"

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
    std::vector<std::atomic<int>> cells(total_cells);
    std::vector<int> particleCell(numParticles, 0);

    resetCells_h(cells);
    computeParticleCells_h(positions_old, cells, particleCell, num_cells, cell_size);

    std::cout << "Number of cells: " << total_cells << "\n"
              << "Cell size: " << cell_size << "\n"
              << "First 10 cells: ";
    for (int i = 0; i < std::min(10, total_cells); ++i) {
        std::cout << cells[i].load() << " ";
    }
    std::cout << "\n\nFirst 10 particleCell: ";
    for (int i = 0; i < std::min(10, numParticles); ++i) {
        std::cout << particleCell[i] << " ";
    }
    std::cout << std::endl;

    std::cout << "Starting time loop " << std::endl;

    auto positions_total = std::chrono::duration<double>::zero();
    auto velocities_total = std::chrono::duration<double>::zero();
    auto forces_and_accelerations_total = std::chrono::duration<double>::zero();
    int positions_count = 0;
    int velocities_count = 0;
    int forces_and_accelerations_count = 0;

    std::thread writer_thread;

    auto total_start = std::chrono::high_resolution_clock::now();
    for (int timestep = 0; timestep < timeStepCount; ++timestep) {
        auto positions_start = std::chrono::high_resolution_clock::now();
        update_positions(positions_new, positions_old, velocities_old, accelerations,
                         timeStepLength, boxSize, numParticles);
        auto positions_end = std::chrono::high_resolution_clock::now();
        positions_total += positions_end - positions_start;
        ++positions_count;
        std::swap(positions_old, positions_new);

        auto velocities_start = std::chrono::high_resolution_clock::now();
        update_velocities(velocities_new, velocities_old, accelerations, timeStepLength, numParticles);
        auto velocities_end = std::chrono::high_resolution_clock::now();
        velocities_total += velocities_end - velocities_start;
        ++velocities_count;
        std::swap(velocities_old, velocities_new);

        if (useAcc == 1 && timestep % 10 == 0) {
            resetCells_h(cells);
            computeParticleCells_h(positions_old, cells, particleCell, num_cells, cell_size);
        }

        auto forces_start = std::chrono::high_resolution_clock::now();
        acceleration_updater(accelerations, positions_old, forces, masses,
                             sigma, epsilon, boxSize, cutoffRadius,
                             numParticles, cells, particleCell, num_cells);
        auto forces_end = std::chrono::high_resolution_clock::now();
        forces_and_accelerations_total += forces_end - forces_start;
        ++forces_and_accelerations_count;

        auto update_vel_start = std::chrono::high_resolution_clock::now();
        update_velocities(velocities_new, velocities_old, accelerations, timeStepLength, numParticles);
        auto update_vel_end = std::chrono::high_resolution_clock::now();
        velocities_total += update_vel_end - update_vel_start;
        ++velocities_count;
        std::swap(velocities_old, velocities_new);

        // Write VTK snapshot asynchronously on a background thread
        if (printInterval > 0 && timestep % printInterval == 0) {
            if (writer_thread.joinable()) {
                writer_thread.join();
            }
            std::cout << "writing iteration " << timestep << " to file" << std::endl;
            std::vector<double> positions_copy = positions_old;
            std::vector<double> velocities_copy = velocities_old;
            const std::string outputFile = "output/cuda-output" + std::to_string(timestep / printInterval) + ".vtk";
            writer_thread = std::thread(writeVTKFile, outputFile, positions_copy, velocities_copy, masses);
        }
    }
    auto total_end = std::chrono::high_resolution_clock::now();
    auto total_elapsed = total_end - total_start;

    const double pos_sec = std::chrono::duration<double>(positions_total).count();
    const double vel_sec = std::chrono::duration<double>(velocities_total).count();
    const double force_sec = std::chrono::duration<double>(forces_and_accelerations_total).count();
    const double total_sec = std::chrono::duration<double>(total_elapsed).count();

    std::cout << "Time for " << positions_count << " calls of the updating positions function: " << pos_sec << " seconds\n"
              << "Time for " << velocities_count << " calls of the updating velocities function: " << vel_sec << " seconds\n"
              << "Time for " << forces_and_accelerations_count << " calls of the forces and accelerations function: " << force_sec << " seconds\n"
              << "Total time for simulation: " << total_sec << " seconds\n"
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

    if (writer_thread.joinable()) {
        writer_thread.join();
    }

    return 0;
}
