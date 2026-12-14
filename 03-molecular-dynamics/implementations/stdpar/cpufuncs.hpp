#pragma once

/**
 * C++17 parallel algorithms (std::execution::par_unseq) Molecular Dynamics kernels.
 * Targets GPU/CPU parallelism via nvc++ -stdpar using lock-free atomic linked-cell
 * construction and parallel std::for_each loops.
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <execution>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

/**
 * Finds the minimal cell size d >= cutoffRadius that divides boxSize evenly into n cells.
 * Falls back to (boxSize, 1) if no valid subdivision exists.
 */
inline std::pair<double, int> findMinimalDivisor(double cutoffRadius, double boxSize) {
    const double epsilon = 1e-10;
    double best_d = std::numeric_limits<double>::max();
    int best_n = -1;

    const int max_n = static_cast<int>(boxSize / cutoffRadius);
    for (int n = 1; n <= max_n; ++n) {
        const double d = boxSize / n;
        if (d < cutoffRadius) {
            continue;
        }

        const double approx_n = boxSize / d;
        if (std::abs(approx_n - std::round(approx_n)) < epsilon && d < best_d) {
            best_d = d;
            best_n = n;
        }
    }

    if (best_n == -1) {
        return {boxSize, 1};
    }
    return {best_d, best_n};
}

/**
 * Wraps particle coordinates into the periodic box [0, boxSize)^3 in place.
 */
inline void checkPeriodicBoundaries(double *x, double *y, double *z, double boxSize) {
    *x = std::fmod(std::fmod(*x, boxSize) + boxSize, boxSize);
    *y = std::fmod(std::fmod(*y, boxSize) + boxSize, boxSize);
    *z = std::fmod(std::fmod(*z, boxSize) + boxSize, boxSize);
}

/**
 * Computes the minimum-image displacement vector from particle 2 to particle 1.
 */
inline std::vector<double> periodic_distance(double x1, double y1, double z1,
                                             double x2, double y2, double z2,
                                             double boxSize) {
    std::vector<double> pbc_distance(3, 0.0);
    const double dx = x1 - x2;
    const double dy = y1 - y2;
    const double dz = z1 - z2;

    if (boxSize > 0.0) {
        pbc_distance[0] = dx - boxSize * std::round(dx / boxSize);
        pbc_distance[1] = dy - boxSize * std::round(dy / boxSize);
        pbc_distance[2] = dz - boxSize * std::round(dz / boxSize);
    }
    return pbc_distance;
}

/**
 * Returns the Euclidean length of a 3D displacement vector.
 */
inline double distance_size(const std::vector<double> &distances) {
    return std::sqrt(distances[0] * distances[0] +
                     distances[1] * distances[1] +
                     distances[2] * distances[2]);
}

/**
 * Computes the pairwise Lennard-Jones force vector between two particles.
 */
inline void ij_forces(std::vector<double> &forces,
                      const std::vector<double> &distances,
                      double sigma,
                      double epsilon,
                      double cutoffRadius) {
    const double r = distance_size(distances);
    if (r == 0.0) {
        std::printf("Error: Zero distance between particles!\n");
        forces[0] = forces[1] = forces[2] = 0.0;
    } else if (cutoffRadius > 1e-9 && r > cutoffRadius) {
        forces[0] = forces[1] = forces[2] = 0.0;
    } else {
        const double r6 = std::pow(sigma / r, 6.0);
        const double force_multiplier = 24.0 * epsilon * r6 * (2.0 * r6 - 1.0) / (r * r);
        forces[0] = force_multiplier * distances[0];
        forces[1] = force_multiplier * distances[1];
        forces[2] = force_multiplier * distances[2];
    }
}

// ============================================================================
// Parallel Linked-Cell Spatial Grid Helpers (std::execution::par_unseq)
// ============================================================================

/**
 * Resets all atomic cell head pointers to -1 in parallel.
 */
inline void resetCells_h(std::vector<std::atomic<int>> &cells) {
    const int N = static_cast<int>(cells.size());
    std::vector<int> range(N);
    std::iota(range.begin(), range.end(), 0);
    std::atomic<int> *cells_ptr = cells.data();

    std::for_each(std::execution::par_unseq, range.begin(), range.end(), [cells_ptr](int idx) {
        cells_ptr[idx].store(-1, std::memory_order_relaxed);
    });
}

/**
 * Assigns particles to cells in parallel using lock-free compare_exchange_weak
 * to prepend each particle to its cell's linked list.
 */
inline void computeParticleCells_h(const std::vector<double> &positions,
                                   std::vector<std::atomic<int>> &cells,
                                   std::vector<int> &particleCell,
                                   int num_cells,
                                   double cell_size) {
    const int N = static_cast<int>(particleCell.size());
    std::vector<int> range(N);
    std::iota(range.begin(), range.end(), 0);

    int *particleCell_ptr = particleCell.data();
    std::atomic<int> *cells_ptr = cells.data();

    std::for_each(
        std::execution::par_unseq,
        range.begin(),
        range.end(),
        [cells_ptr, particleCell_ptr, positions, num_cells, cell_size](int i) {
            const double x = positions[3 * i + 0];
            const double y = positions[3 * i + 1];
            const double z = positions[3 * i + 2];

            int cx = static_cast<int>(x / cell_size) % num_cells;
            int cy = static_cast<int>(y / cell_size) % num_cells;
            int cz = static_cast<int>(z / cell_size) % num_cells;

            if (cx < 0) cx += num_cells;
            if (cy < 0) cy += num_cells;
            if (cz < 0) cz += num_cells;

            const int cell_index = cx + cy * num_cells + cz * num_cells * num_cells;

            int current_head = 0;
            do {
                current_head = cells_ptr[cell_index].load(std::memory_order_acquire);
                particleCell_ptr[i] = current_head;
            } while (!cells_ptr[cell_index].compare_exchange_weak(
                current_head, i, std::memory_order_release, std::memory_order_acquire));
        }
    );
}

/**
 * Converts a linear 1D cell index into 3D cubic grid coordinates (x, y, z).
 */
inline void getCellCoords(int cellId, int num_cells, int &x, int &y, int &z) {
    z = cellId / (num_cells * num_cells);
    const int rem = cellId % (num_cells * num_cells);
    y = rem / num_cells;
    x = rem % num_cells;
}

// ============================================================================
// Parallel Force, Acceleration, and Velocity Verlet Functions
// ============================================================================

/**
 * Computes Lennard-Jones forces and accelerations for every particle in parallel
 * across its 3x3x3 cell neighborhood.
 */
inline void acceleration_updater(std::vector<double> &acceleration,
                                 const std::vector<double> &positions,
                                 std::vector<double> &forces,
                                 const std::vector<double> &masses,
                                 double sigma,
                                 double epsilon,
                                 double boxSize,
                                 double cutoffRadius,
                                 int numParticles,
                                 std::vector<std::atomic<int>> &cells,
                                 const std::vector<int> &particleCell,
                                 int num_cells) {
    std::vector<int> range(numParticles);
    std::iota(range.begin(), range.end(), 0);

    double *acceleration_ptr = acceleration.data();
    double *forces_ptr = forces.data();
    std::atomic<int> *cells_ptr = cells.data();

    std::for_each(
        std::execution::par_unseq,
        range.begin(),
        range.end(),
        [cells_ptr, acceleration_ptr, forces_ptr, num_cells, particleCell,
         sigma, epsilon, boxSize, cutoffRadius, positions, masses](int particle_idx) {
            const int particle_pos = particle_idx * 3;
            forces_ptr[particle_pos] = 0.0;
            forces_ptr[particle_pos + 1] = 0.0;
            forces_ptr[particle_pos + 2] = 0.0;

            const double x_P = positions[particle_pos + 0];
            const double y_P = positions[particle_pos + 1];
            const double z_P = positions[particle_pos + 2];

            const double cell_size = boxSize / num_cells;
            const int cell_x = static_cast<int>(x_P / cell_size) % num_cells;
            const int cell_y = static_cast<int>(y_P / cell_size) % num_cells;
            const int cell_z = static_cast<int>(z_P / cell_size) % num_cells;

            for (int x = -1; x <= 1; ++x) {
                for (int y = -1; y <= 1; ++y) {
                    for (int z = -1; z <= 1; ++z) {
                        const int neighbor_cell_x = (cell_x + x + num_cells) % num_cells;
                        const int neighbor_cell_y = (cell_y + y + num_cells) % num_cells;
                        const int neighbor_cell_z = (cell_z + z + num_cells) % num_cells;
                        const int neighbor_cell_index =
                            neighbor_cell_x +
                            neighbor_cell_y * num_cells +
                            neighbor_cell_z * num_cells * num_cells;

                        int j = cells_ptr[neighbor_cell_index].load(std::memory_order_acquire);
                        while (j != -1) {
                            if (j != particle_idx) {
                                const std::vector<double> distances = periodic_distance(
                                    positions[particle_pos], positions[particle_pos + 1], positions[particle_pos + 2],
                                    positions[j * 3], positions[j * 3 + 1], positions[j * 3 + 2],
                                    boxSize
                                );
                                std::vector<double> ij_force(3, 0.0);
                                ij_forces(ij_force, distances, sigma, epsilon, cutoffRadius);

                                forces_ptr[particle_pos] += ij_force[0];
                                forces_ptr[particle_pos + 1] += ij_force[1];
                                forces_ptr[particle_pos + 2] += ij_force[2];
                            }
                            j = particleCell[j];
                        }
                    }
                }
            }

            const double mass = masses[particle_idx];
            acceleration_ptr[particle_pos] = forces_ptr[particle_pos] / mass;
            acceleration_ptr[particle_pos + 1] = forces_ptr[particle_pos + 1] / mass;
            acceleration_ptr[particle_pos + 2] = forces_ptr[particle_pos + 2] / mass;
        }
    );
}

/**
 * Advances particle positions in parallel and applies periodic boundary conditions.
 */
inline void update_positions(std::vector<double> &positions_new,
                             const std::vector<double> &positions_old,
                             const std::vector<double> &velocities_old,
                             const std::vector<double> &accelerations,
                             double dt,
                             double boxSize,
                             int numParticles) {
    std::vector<int> range(numParticles);
    std::iota(range.begin(), range.end(), 0);
    double *positions_new_ptr = positions_new.data();

    std::for_each(std::execution::par_unseq, range.begin(), range.end(), [=](int particle_idx) {
        const int particle_pos = 3 * particle_idx;
        positions_new_ptr[particle_pos] = positions_old[particle_pos] + velocities_old[particle_pos] * dt +
                                          0.5 * accelerations[particle_pos] * dt * dt;
        positions_new_ptr[particle_pos + 1] = positions_old[particle_pos + 1] + velocities_old[particle_pos + 1] * dt +
                                              0.5 * accelerations[particle_pos + 1] * dt * dt;
        positions_new_ptr[particle_pos + 2] = positions_old[particle_pos + 2] + velocities_old[particle_pos + 2] * dt +
                                              0.5 * accelerations[particle_pos + 2] * dt * dt;

        if (boxSize > 1e-9) {
            checkPeriodicBoundaries(
                positions_new_ptr + particle_pos,
                positions_new_ptr + particle_pos + 1,
                positions_new_ptr + particle_pos + 2,
                boxSize
            );
        }
    });
}

/**
 * Advances particle velocities by a half-step in parallel.
 */
inline void update_velocities(std::vector<double> &velocities_new,
                              const std::vector<double> &velocities_old,
                              const std::vector<double> &accelerations,
                              double dt,
                              int numParticles) {
    std::vector<int> range(numParticles);
    std::iota(range.begin(), range.end(), 0);
    double *velocities_new_ptr = velocities_new.data();

    std::for_each(std::execution::par_unseq, range.begin(), range.end(), [=](int i) {
        const int particle_idx = 3 * i;
        velocities_new_ptr[particle_idx] = velocities_old[particle_idx] + 0.5 * accelerations[particle_idx] * dt;
        velocities_new_ptr[particle_idx + 1] = velocities_old[particle_idx + 1] + 0.5 * accelerations[particle_idx + 1] * dt;
        velocities_new_ptr[particle_idx + 2] = velocities_old[particle_idx + 2] + 0.5 * accelerations[particle_idx + 2] * dt;
    });
}
