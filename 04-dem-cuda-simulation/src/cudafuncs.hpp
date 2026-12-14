#pragma once

/**
 * CUDA device helper functions and kernels for the 3D DEM/MD simulation.
 * Supports Lennard-Jones and Spring-Dashpot (Hertz-Mindlin) contact forces,
 * optional downward gravity, periodic/fixed boundaries, and linked-cell lists.
 */

#include <cmath>
#include <cstdio>

#include <cuda_runtime.h>

// ============================================================================
// Device Geometry & Force Model Helpers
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
 * Computes the Euclidean length of a 3D displacement vector.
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
        const double r6 = pow(sigma / r, 6);
        const double force_multiplier = 24.0 * epsilon * r6 * (2.0 * r6 - 1.0) / (r * r);
        forces[0] = force_multiplier * distances[0];
        forces[1] = force_multiplier * distances[1];
        forces[2] = force_multiplier * distances[2];
    }
}

/**
 * Evaluates normal contact force using a linear Spring-Dashpot DEM model:
 *   F_n = (k * xi + gamma * xidot) * x_hat
 * where xi = (r_i + r_j - |x_ij|) * H(r_i + r_j - |x_ij|) is the overlap depth.
 */
__device__ inline void SpringDashpot(double *forces,
                                     const double *velocities,
                                     const double *distances,
                                     double k,
                                     double gamma,
                                     const double *radii) {
    double r = 0.0;
    distance_size_d(&r, distances);

    const double contact_dist = radii[0] + radii[1];
    const double overlap = contact_dist - r;

    if (overlap < 0.0) {
        forces[0] = forces[1] = forces[2] = 0.0;
        return;
    }

    // Unit vector along particle centers and relative velocity v_ij = v_i - v_j
    const double xhat[3] = {distances[0] / r, distances[1] / r, distances[2] / r};
    const double vij[3] = {
        velocities[0] - velocities[3],
        velocities[1] - velocities[4],
        velocities[2] - velocities[5]
    };

    const double theta = (overlap > 0.0) ? 1.0 : 0.0;
    const double xi_scalar = overlap * theta;
    const double vij_dot_xhat = vij[0] * xhat[0] + vij[1] * xhat[1] + vij[2] * xhat[2];
    const double xidot_scalar = -vij_dot_xhat * theta;

    for (int d = 0; d < 3; ++d) {
        forces[d] = k * xi_scalar * xhat[d] + gamma * xidot_scalar * xhat[d];
    }
}

// ============================================================================
// CUDA Simulation Kernels
// ============================================================================

/**
 * Advances particle positions using Velocity Verlet and applies either
 * periodic (boundaryType == 0) or fixed wall (boundaryType == 1) boundaries.
 */
__global__ void update_positions_d(double *positions_new,
                                   const double *positions_old,
                                   const double *velocities_old,
                                   const double *accelerations,
                                   const double *radii,
                                   double dt,
                                   double boxSize,
                                   int numParticles,
                                   int boundaryType) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) {
        return;
    }

    const int pos = idx * 3;
    positions_new[pos] = positions_old[pos] + velocities_old[pos] * dt +
                         0.5 * accelerations[pos] * dt * dt;
    positions_new[pos + 1] = positions_old[pos + 1] + velocities_old[pos + 1] * dt +
                             0.5 * accelerations[pos + 1] * dt * dt;
    positions_new[pos + 2] = positions_old[pos + 2] + velocities_old[pos + 2] * dt +
                             0.5 * accelerations[pos + 2] * dt * dt;

    if (boxSize > 1e-9) {
        if (boundaryType == 0) {
            checkPeriodicBoundaries_d(
                positions_new + pos, positions_new + pos + 1, positions_new + pos + 2, boxSize
            );
        } else if (boundaryType == 1) {
            // Clamp particle centers to remain inside [radius, boxSize - radius]^3
            const double rad = radii[idx];
            if (positions_new[pos] < rad) positions_new[pos] = rad;
            if (positions_new[pos + 1] < rad) positions_new[pos + 1] = rad;
            if (positions_new[pos + 2] < rad) positions_new[pos + 2] = rad;

            if (positions_new[pos] > boxSize - rad) positions_new[pos] = boxSize - rad;
            if (positions_new[pos + 1] > boxSize - rad) positions_new[pos + 1] = boxSize - rad;
            if (positions_new[pos + 2] > boxSize - rad) positions_new[pos + 2] = boxSize - rad;
        }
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
 * Evaluates forces and accelerations for all particles using the selected force model:
 *   forceModel == 0: Lennard-Jones (sigma, epsilon)
 *   forceModel == 1: Spring-Dashpot (k = sigma, gamma = epsilon)
 *   forceModel == 2: Spring-Dashpot + Gravity (-9.81 * m along z)
 */
__global__ void acceleration_updater_d(double *acceleration,
                                       const double *velocities,
                                       const double *positions,
                                       double *forces,
                                       const double *masses,
                                       const double *radii,
                                       double sigma,
                                       double epsilon,
                                       double boxSize,
                                       double cutoffRadius,
                                       int numParticles,
                                       const int *cells,
                                       const int *particleCell,
                                       int num_cells,
                                       int forceModel) {
    const int particle_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_idx >= numParticles) {
        return;
    }

    const int particle_pos = particle_idx * 3;
    forces[particle_pos] = 0.0;
    forces[particle_pos + 1] = 0.0;
    forces[particle_pos + 2] = 0.0;

    // Apply downward gravitational body force when forceModel == 2
    if (forceModel == 2) {
        forces[particle_pos + 2] -= 9.81 * masses[particle_idx];
    }

    if (num_cells > 0) {
        const double x_P = positions[particle_pos + 0];
        const double y_P = positions[particle_pos + 1];
        const double z_P = positions[particle_pos + 2];

        const double cell_size = boxSize / num_cells;
        const int cell_x = static_cast<int>(x_P / cell_size) % num_cells;
        const int cell_y = static_cast<int>(y_P / cell_size) % num_cells;
        const int cell_z = static_cast<int>(z_P / cell_size) % num_cells;

        double velocities_temp[6];
        velocities_temp[0] = velocities[particle_pos];
        velocities_temp[1] = velocities[particle_pos + 1];
        velocities_temp[2] = velocities[particle_pos + 2];

        // Traverse 3x3x3 neighborhood of linked cells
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

                            if (forceModel == 0) {
                                ij_forces_d(ij_force, distances, sigma, epsilon, cutoffRadius);
                            } else if (forceModel >= 1) {
                                const double radii_temp[2] = {radii[particle_idx], radii[j]};
                                velocities_temp[3] = velocities[j * 3];
                                velocities_temp[4] = velocities[j * 3 + 1];
                                velocities_temp[5] = velocities[j * 3 + 2];
                                SpringDashpot(ij_force, velocities_temp, distances, sigma, epsilon, radii_temp);
                            } else {
                                printf("Error: Unknown force model %d\n", forceModel);
                                return;
                            }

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
        // All-pairs fallback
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
 * Atomically prepends each particle to the linked list for its 3D spatial cell.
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
