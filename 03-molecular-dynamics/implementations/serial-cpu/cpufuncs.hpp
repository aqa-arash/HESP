#pragma once

/**
 * Serial CPU simulation kernels for Molecular Dynamics with linked-cell neighbor lists
 * and Lennard-Jones pairwise interactions.
 */

#include <cmath>
#include <cstdio>
#include <limits>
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
 * Wraps particle coordinates into the periodic domain [0, boxSize)^3.
 */
inline void checkPeriodicBoundaries(double &x, double &y, double &z, double boxSize) {
    x = std::fmod(std::fmod(x, boxSize) + boxSize, boxSize);
    y = std::fmod(std::fmod(y, boxSize) + boxSize, boxSize);
    z = std::fmod(std::fmod(z, boxSize) + boxSize, boxSize);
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
// Linked-Cell Spatial Grid Helpers
// ============================================================================

/**
 * Clears all cell head pointers to -1 (empty linked list).
 */
inline void resetCells_h(std::vector<int> &cells) {
    for (size_t idx = 0; idx < cells.size(); ++idx) {
        cells[idx] = -1;
    }
}

/**
 * Assigns each particle to its 3D grid cell and prepends it to that cell's linked list.
 */
inline void computeParticleCells_h(const std::vector<double> &positions,
                                   std::vector<int> &cells,
                                   std::vector<int> &particleCell,
                                   int num_cells,
                                   double cell_size) {
    const int N = static_cast<int>(particleCell.size());
    for (int i = 0; i < N; ++i) {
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

        // Prepend particle i to the linked list for cell_index
        particleCell[i] = cells[cell_index];
        cells[cell_index] = i;
    }
}

/**
 * Converts a linear 1D cell index back into 3D cubic grid coordinates (x, y, z).
 */
inline void getCellCoords(int cellId, int num_cells, int &x, int &y, int &z) {
    z = cellId / (num_cells * num_cells);
    const int rem = cellId % (num_cells * num_cells);
    y = rem / num_cells;
    x = rem % num_cells;
}

// ============================================================================
// Force, Acceleration, and Velocity Verlet Integrator Functions
// ============================================================================

/**
 * Evaluates Lennard-Jones forces and resulting accelerations for all particles
 * by traversing the 3x3x3 neighborhood of each particle's linked cell.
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
                                 const std::vector<int> &cells,
                                 const std::vector<int> &particleCell,
                                 int num_cells) {
    const double cell_size = boxSize / num_cells;

    for (int particle_idx = 0; particle_idx < numParticles; ++particle_idx) {
        const int particle_pos = particle_idx * 3;
        forces[particle_pos] = 0.0;
        forces[particle_pos + 1] = 0.0;
        forces[particle_pos + 2] = 0.0;

        const double x_P = positions[particle_pos + 0];
        const double y_P = positions[particle_pos + 1];
        const double z_P = positions[particle_pos + 2];

        const int cell_x = static_cast<int>(x_P / cell_size) % num_cells;
        const int cell_y = static_cast<int>(y_P / cell_size) % num_cells;
        const int cell_z = static_cast<int>(z_P / cell_size) % num_cells;

        // Traverse the 27 neighboring cells (3x3x3 stencil with periodic wrap)
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    const int neighbor_cell_x = (cell_x + dx + num_cells) % num_cells;
                    const int neighbor_cell_y = (cell_y + dy + num_cells) % num_cells;
                    const int neighbor_cell_z = (cell_z + dz + num_cells) % num_cells;
                    const int neighbor_cell_index =
                        neighbor_cell_x +
                        neighbor_cell_y * num_cells +
                        neighbor_cell_z * num_cells * num_cells;

                    int j = cells[neighbor_cell_index];
                    while (j != -1) {
                        if (j != particle_idx) {
                            const std::vector<double> distances = periodic_distance(
                                positions[particle_pos], positions[particle_pos + 1], positions[particle_pos + 2],
                                positions[j * 3], positions[j * 3 + 1], positions[j * 3 + 2],
                                boxSize
                            );
                            std::vector<double> ij_force(3, 0.0);
                            ij_forces(ij_force, distances, sigma, epsilon, cutoffRadius);

                            forces[particle_pos] += ij_force[0];
                            forces[particle_pos + 1] += ij_force[1];
                            forces[particle_pos + 2] += ij_force[2];
                        }
                        j = particleCell[j];
                    }
                }
            }
        }

        const double mass = masses[particle_idx];
        acceleration[particle_pos] = forces[particle_pos] / mass;
        acceleration[particle_pos + 1] = forces[particle_pos + 1] / mass;
        acceleration[particle_pos + 2] = forces[particle_pos + 2] / mass;
    }
}

/**
 * Advances particle positions using Velocity Verlet: x(t+dt) = x(t) + v(t)*dt + 0.5*a(t)*dt^2,
 * then enforces periodic boundary conditions if boxSize > 0.
 */
inline void update_positions(std::vector<double> &positions_new,
                             const std::vector<double> &positions_old,
                             const std::vector<double> &velocities_old,
                             const std::vector<double> &accelerations,
                             double dt,
                             double boxSize,
                             int numParticles) {
    for (int particle_idx = 0; particle_idx < numParticles; ++particle_idx) {
        const int particle_pos = 3 * particle_idx;
        positions_new[particle_pos] = positions_old[particle_pos] + velocities_old[particle_pos] * dt +
                                      0.5 * accelerations[particle_pos] * dt * dt;
        positions_new[particle_pos + 1] = positions_old[particle_pos + 1] + velocities_old[particle_pos + 1] * dt +
                                          0.5 * accelerations[particle_pos + 1] * dt * dt;
        positions_new[particle_pos + 2] = positions_old[particle_pos + 2] + velocities_old[particle_pos + 2] * dt +
                                          0.5 * accelerations[particle_pos + 2] * dt * dt;

        if (boxSize > 1e-9) {
            checkPeriodicBoundaries(
                positions_new[particle_pos],
                positions_new[particle_pos + 1],
                positions_new[particle_pos + 2],
                boxSize
            );
        }
    }
}

/**
 * Advances particle velocities by a half-step: v += 0.5 * a * dt.
 */
inline void update_velocities(std::vector<double> &velocities_new,
                              const std::vector<double> &velocities_old,
                              const std::vector<double> &accelerations,
                              double dt,
                              int numParticles) {
    for (int i = 0; i < numParticles; ++i) {
        const int particle_idx = 3 * i;
        velocities_new[particle_idx] = velocities_old[particle_idx] + 0.5 * accelerations[particle_idx] * dt;
        velocities_new[particle_idx + 1] = velocities_old[particle_idx + 1] + 0.5 * accelerations[particle_idx + 1] * dt;
        velocities_new[particle_idx + 2] = velocities_old[particle_idx + 2] + 0.5 * accelerations[particle_idx + 2] * dt;
    }
}
