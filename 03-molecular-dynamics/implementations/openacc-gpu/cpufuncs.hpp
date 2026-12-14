#pragma once

/**
 * OpenACC GPU-offloaded Molecular Dynamics kernels.
 * Uses #pragma acc parallel loop, atomic capture, and routine seq directives
 * to execute linked-cell neighbor construction, force evaluation, and Velocity Verlet
 * updates directly on device-resident arrays.
 */

#include <cmath>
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
 * Returns the Euclidean length of a 3D displacement vector.
 */
inline double distance_size(const std::vector<double> &distances) {
    return std::sqrt(distances[0] * distances[0] +
                     distances[1] * distances[1] +
                     distances[2] * distances[2]);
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
// OpenACC Linked-Cell Spatial Grid Kernels
// ============================================================================

/**
 * Builds the initial linked-cell list from host std::vector buffers using OpenACC data mapping.
 */
inline void computeParticleCells_h(const std::vector<double> &positions,
                                   std::vector<int> &cells,
                                   std::vector<int> &particleCell,
                                   int num_cells,
                                   double cell_size) {
    const int N = static_cast<int>(particleCell.size());
    double *pos = const_cast<double *>(positions.data());
    int *cell_data = cells.data();
    int *particle_cell = particleCell.data();
    const size_t total_cells = cells.size();

    #pragma acc data copyin(pos[0:N*3]) copy(cell_data[0:total_cells], particle_cell[0:N])
    {
        #pragma acc parallel loop
        for (int i = 0; i < N; ++i) {
            const double x = pos[3 * i + 0];
            const double y = pos[3 * i + 1];
            const double z = pos[3 * i + 2];

            int cx = static_cast<int>(x / cell_size) % num_cells;
            int cy = static_cast<int>(y / cell_size) % num_cells;
            int cz = static_cast<int>(z / cell_size) % num_cells;

            if (cx < 0) cx += num_cells;
            if (cy < 0) cy += num_cells;
            if (cz < 0) cz += num_cells;

            const int cell_index = cx + cy * num_cells + cz * num_cells * num_cells;

            int old_head;
            #pragma acc atomic capture
            {
                old_head = cell_data[cell_index];
                cell_data[cell_index] = i;
            }
            particle_cell[i] = old_head;
        }
    }
}

/**
 * Resets all device-resident cell head pointers to -1.
 */
inline void resetCells_kernel(int *cell_data, size_t cell_size) {
    #pragma acc parallel loop present(cell_data[0:cell_size])
    for (size_t idx = 0; idx < cell_size; ++idx) {
        cell_data[idx] = -1;
    }
}

/**
 * Rebuilds the linked-cell neighbor list on device-resident arrays using atomic capture.
 */
inline void computeParticleCells_kernel(const double *pos,
                                        int *cell_data,
                                        int *particle_cell,
                                        int N,
                                        int num_cells,
                                        double cell_size,
                                        size_t total_cells) {
    #pragma acc parallel loop present(pos[0:N*3], cell_data[0:total_cells], particle_cell[0:N])
    for (int i = 0; i < N; ++i) {
        const double x = pos[3 * i + 0];
        const double y = pos[3 * i + 1];
        const double z = pos[3 * i + 2];

        int cx = static_cast<int>(x / cell_size) % num_cells;
        int cy = static_cast<int>(y / cell_size) % num_cells;
        int cz = static_cast<int>(z / cell_size) % num_cells;

        if (cx < 0) cx += num_cells;
        if (cy < 0) cy += num_cells;
        if (cz < 0) cz += num_cells;

        const int cell_index = cx + cy * num_cells + cz * num_cells * num_cells;

        int old_head;
        #pragma acc atomic capture
        {
            old_head = cell_data[cell_index];
            cell_data[cell_index] = i;
        }
        particle_cell[i] = old_head;
    }
}

// ============================================================================
// Device Sequential Physics Routines & Integration Kernels
// ============================================================================

#pragma acc routine seq
inline double distance_size_gpu(double dx, double dy, double dz) {
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

#pragma acc routine seq
inline void periodic_distance_gpu(double x1, double y1, double z1,
                                  double x2, double y2, double z2,
                                  double boxSize,
                                  double *dx, double *dy, double *dz) {
    *dx = x1 - x2;
    *dy = y1 - y2;
    *dz = z1 - z2;

    if (boxSize > 0.0) {
        *dx -= boxSize * std::round(*dx / boxSize);
        *dy -= boxSize * std::round(*dy / boxSize);
        *dz -= boxSize * std::round(*dz / boxSize);
    }
}

#pragma acc routine seq
inline void ij_forces_gpu(double dx, double dy, double dz,
                          double sigma, double epsilon, double cutoffRadius,
                          double *fx, double *fy, double *fz) {
    const double r = distance_size_gpu(dx, dy, dz);
    if (r == 0.0 || (cutoffRadius > 1e-9 && r > cutoffRadius)) {
        *fx = *fy = *fz = 0.0;
        return;
    }

    const double r6 = std::pow(sigma / r, 6.0);
    const double force_multiplier = 24.0 * epsilon * r6 * (2.0 * r6 - 1.0) / (r * r);
    *fx = force_multiplier * dx;
    *fy = force_multiplier * dy;
    *fz = force_multiplier * dz;
}

#pragma acc routine seq
inline void checkPeriodicBoundaries_gpu(double *positions, int idx, double boxSize) {
    positions[idx] = std::fmod(std::fmod(positions[idx], boxSize) + boxSize, boxSize);
    positions[idx + 1] = std::fmod(std::fmod(positions[idx + 1], boxSize) + boxSize, boxSize);
    positions[idx + 2] = std::fmod(std::fmod(positions[idx + 2], boxSize) + boxSize, boxSize);
}

/**
 * Evaluates Lennard-Jones forces and accelerations across the 3x3x3 cell neighborhood.
 */
inline void acceleration_updater_kernel(double *acc,
                                        const double *pos,
                                        double *force,
                                        const double *mass,
                                        const int *cell_data,
                                        const int *particle_cell,
                                        double sigma,
                                        double epsilon,
                                        double boxSize,
                                        double cutoffRadius,
                                        int numParticles,
                                        int num_cells) {
    #pragma acc parallel loop present(acc[0:numParticles*3], pos[0:numParticles*3], force[0:numParticles*3], \
                                      mass[0:numParticles], cell_data[0:num_cells*num_cells*num_cells], \
                                      particle_cell[0:numParticles])
    for (int particle_idx = 0; particle_idx < numParticles; ++particle_idx) {
        const int particle_pos = particle_idx * 3;
        force[particle_pos] = 0.0;
        force[particle_pos + 1] = 0.0;
        force[particle_pos + 2] = 0.0;

        const double x_P = pos[particle_pos + 0];
        const double y_P = pos[particle_pos + 1];
        const double z_P = pos[particle_pos + 2];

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

                    int j = cell_data[neighbor_cell_index];
                    while (j != -1) {
                        if (j != particle_idx) {
                            double dx = 0.0, dy = 0.0, dz = 0.0;
                            periodic_distance_gpu(
                                pos[particle_pos], pos[particle_pos + 1], pos[particle_pos + 2],
                                pos[j * 3], pos[j * 3 + 1], pos[j * 3 + 2],
                                boxSize, &dx, &dy, &dz
                            );

                            double fx = 0.0, fy = 0.0, fz = 0.0;
                            ij_forces_gpu(dx, dy, dz, sigma, epsilon, cutoffRadius, &fx, &fy, &fz);

                            force[particle_pos] += fx;
                            force[particle_pos + 1] += fy;
                            force[particle_pos + 2] += fz;
                        }
                        j = particle_cell[j];
                    }
                }
            }
        }

        const double particle_mass = mass[particle_idx];
        acc[particle_pos] = force[particle_pos] / particle_mass;
        acc[particle_pos + 1] = force[particle_pos + 1] / particle_mass;
        acc[particle_pos + 2] = force[particle_pos + 2] / particle_mass;
    }
}

/**
 * Advances particle positions using Velocity Verlet on device-resident arrays.
 */
inline void update_positions_kernel(double *pos_new,
                                    const double *pos_old,
                                    const double *vel_old,
                                    const double *acc,
                                    double dt,
                                    int total_size) {
    #pragma acc parallel loop present(pos_new[0:total_size], pos_old[0:total_size], \
                                      vel_old[0:total_size], acc[0:total_size])
    for (int i = 0; i < total_size; ++i) {
        pos_new[i] = pos_old[i] + vel_old[i] * dt + 0.5 * acc[i] * dt * dt;
    }
}

/**
 * Wraps device-resident particle coordinates into [0, boxSize)^3.
 */
inline void apply_periodic_boundaries_kernel(double *pos_new, double boxSize, int numParticles) {
    #pragma acc parallel loop present(pos_new[0:numParticles*3])
    for (int particle_idx = 0; particle_idx < numParticles; ++particle_idx) {
        checkPeriodicBoundaries_gpu(pos_new, 3 * particle_idx, boxSize);
    }
}

/**
 * Advances particle velocities by a half-step on device-resident arrays.
 */
inline void update_velocities_kernel(double *vel_new,
                                     const double *vel_old,
                                     const double *acc,
                                     double dt,
                                     int total_size) {
    #pragma acc parallel loop present(vel_new[0:total_size], vel_old[0:total_size], acc[0:total_size])
    for (int i = 0; i < total_size; ++i) {
        vel_new[i] = vel_old[i] + 0.5 * acc[i] * dt;
    }
}
