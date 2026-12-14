#pragma once

/**
 * CUDA device helper functions and kernels for 3D Lennard-Jones Molecular Dynamics
 * with periodic boundary conditions, Velocity Verlet integration, and linked-cell
 * spatial neighbor lists.
 */

#include <cmath>
#include <cstdio>

#include <cuda_runtime.h>

// ============================================================================
// Device Helper Functions
// ============================================================================

/**
 * Wraps particle coordinates into the periodic box [0, boxSize)^3.
 */
__device__ inline void checkPeriodicBoundaries_d(double *x, double *y, double *z, double boxSize) {
    *x = fmod(fmod(*x, boxSize) + boxSize, boxSize);
    *y = fmod(fmod(*y, boxSize) + boxSize, boxSize);
    *z = fmod(fmod(*z, boxSize) + boxSize, boxSize);
}

/**
 * Computes the minimum-image displacement vector from particle 2 to particle 1.
 */
__device__ inline void periodic_distance_d(double *distance,
                                           const double *x1, const double *y1, const double *z1,
                                           const double *x2, const double *y2, const double *z2,
                                           double boxSize) {
    double dx = *x1 - *x2;
    double dy = *y1 - *y2;
    double dz = *z1 - *z2;

    if (boxSize > 1e-9) {
        dx -= boxSize * round(dx / boxSize);
        dy -= boxSize * round(dy / boxSize);
        dz -= boxSize * round(dz / boxSize);
    }

    distance[0] = dx;
    distance[1] = dy;
    distance[2] = dz;
}

/**
 * Computes the Euclidean norm of a 3D displacement vector.
 */
__device__ inline void distance_size_d(double *size, const double *distances) {
    *size = sqrt(distances[0] * distances[0] +
                 distances[1] * distances[1] +
                 distances[2] * distances[2]);
}

/**
 * Evaluates the pairwise Lennard-Jones force vector between two particles.
 */
__device__ inline void ij_forces_d(double *forces,
                                   const double *distances,
                                   double sigma,
                                   double epsilon,
                                   double cutoffRadius) {
    double r = 0.0;
    distance_size_d(&r, distances);

    if (r == 0.0) {
        printf("Error: Zero distance between particles!\n");
        forces[0] = forces[1] = forces[2] = 0.0;
    } else if (cutoffRadius > 1e-9 && r > cutoffRadius) {
        forces[0] = forces[1] = forces[2] = 0.0;
    } else {
        const double r6 = pow(sigma / r, 6.0);
        const double force_multiplier = 24.0 * epsilon * r6 * (2.0 * r6 - 1.0) / (r * r);
        forces[0] = force_multiplier * distances[0];
        forces[1] = force_multiplier * distances[1];
        forces[2] = force_multiplier * distances[2];
    }
}

/**
 * Converts a linear 1D cell index into 3D cubic grid coordinates (x, y, z).
 */
__device__ inline void getCellCoords(int cellId, int num_cells, int *x, int *y, int *z) {
    *z = cellId / (num_cells * num_cells);
    const int rem = cellId % (num_cells * num_cells);
    *y = rem / num_cells;
    *x = rem % num_cells;
}

// ============================================================================
// CUDA Kernels
// ============================================================================

/**
 * Advances particle positions using Velocity Verlet and applies periodic wrapping.
 */
__global__ void update_positions_d(double *positions_new,
                                   const double *positions_old,
                                   const double *velocities_old,
                                   const double *accelerations,
                                   double dt,
                                   double boxSize,
                                   int numParticles) {
    int particle_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_idx >= numParticles) {
        return;
    }

    particle_idx *= 3;
    positions_new[particle_idx] = positions_old[particle_idx] + velocities_old[particle_idx] * dt +
                                  0.5 * accelerations[particle_idx] * dt * dt;
    positions_new[particle_idx + 1] = positions_old[particle_idx + 1] + velocities_old[particle_idx + 1] * dt +
                                      0.5 * accelerations[particle_idx + 1] * dt * dt;
    positions_new[particle_idx + 2] = positions_old[particle_idx + 2] + velocities_old[particle_idx + 2] * dt +
                                      0.5 * accelerations[particle_idx + 2] * dt * dt;

    if (boxSize > 1e-9) {
        checkPeriodicBoundaries_d(
            positions_new + particle_idx,
            positions_new + particle_idx + 1,
            positions_new + particle_idx + 2,
            boxSize
        );
    }
}

/**
 * Advances particle velocities by a half-step: v_new = v_old + 0.5 * a * dt.
 */
__global__ void update_velocities_d(double *velocities_new,
                                    const double *velocities_old,
                                    const double *accelerations,
                                    double dt,
                                    int numParticles) {
    int particle_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_idx >= numParticles) {
        return;
    }

    particle_idx *= 3;
    velocities_new[particle_idx] = velocities_old[particle_idx] + 0.5 * accelerations[particle_idx] * dt;
    velocities_new[particle_idx + 1] = velocities_old[particle_idx + 1] + 0.5 * accelerations[particle_idx + 1] * dt;
    velocities_new[particle_idx + 2] = velocities_old[particle_idx + 2] + 0.5 * accelerations[particle_idx + 2] * dt;
}

/**
 * Computes Lennard-Jones forces and accelerations for all particles.
 * Uses the 3x3x3 linked-cell neighborhood when num_cells > 3; falls back to
 * an all-pairs loop for small grids (num_cells <= 3).
 */
__global__ void acceleration_updater_d(double *acceleration,
                                       const double *positions,
                                       double *forces,
                                       const double *masses,
                                       double sigma,
                                       double epsilon,
                                       double boxSize,
                                       double cutoffRadius,
                                       int numParticles,
                                       const int *cells,
                                       const int *particleCell,
                                       int num_cells) {
    const int particle_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_idx >= numParticles) {
        return;
    }

    const int particle_pos = particle_idx * 3;
    forces[particle_pos] = 0.0;
    forces[particle_pos + 1] = 0.0;
    forces[particle_pos + 2] = 0.0;

    if (num_cells > 3) {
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

                    int j = cells[neighbor_cell_index];
                    while (j != -1) {
                        if (j != particle_idx) {
                            double distances[3];
                            double ij_force[3];

                            periodic_distance_d(
                                distances,
                                positions + particle_pos, positions + particle_pos + 1, positions + particle_pos + 2,
                                positions + j * 3, positions + j * 3 + 1, positions + j * 3 + 2,
                                boxSize
                            );
                            ij_forces_d(ij_force, distances, sigma, epsilon, cutoffRadius);

                            forces[particle_pos] += ij_force[0];
                            forces[particle_pos + 1] += ij_force[1];
                            forces[particle_pos + 2] += ij_force[2];
                        }
                        j = particleCell[j];
                    }
                }
            }
        }
    } else {
        // Direct all-pairs fallback when the grid has <= 3 cells per axis
        for (int j = 0; j < numParticles; ++j) {
            if (j == particle_idx) {
                continue;
            }
            const int j_pos = j * 3;
            double distances[3];
            double ij_force[3];

            periodic_distance_d(
                distances,
                positions + particle_pos, positions + particle_pos + 1, positions + particle_pos + 2,
                positions + j_pos, positions + j_pos + 1, positions + j_pos + 2,
                boxSize
            );
            ij_forces_d(ij_force, distances, sigma, epsilon, cutoffRadius);

            forces[particle_pos] += ij_force[0];
            forces[particle_pos + 1] += ij_force[1];
            forces[particle_pos + 2] += ij_force[2];
        }
    }

    const double mass = masses[particle_idx];
    acceleration[particle_pos] = forces[particle_pos] / mass;
    acceleration[particle_pos + 1] = forces[particle_pos + 1] / mass;
    acceleration[particle_pos + 2] = forces[particle_pos + 2] / mass;
}

/**
 * Resets all cell linked-list head pointers to -1.
 */
__global__ void resetCells(int *cells, int total_cells) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_cells) {
        cells[idx] = -1;
    }
}

/**
 * Inserts each particle atomically at the head of its 3D spatial cell linked list.
 */
__global__ void computeParticleCells(const double *positions,
                                     int *cells,
                                     int *particleCell,
                                     int N,
                                     int num_cells,
                                     int /*total_cells*/,
                                     double cell_size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) {
        return;
    }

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
    particleCell[i] = atomicExch(&cells[cell_index], i);
}
