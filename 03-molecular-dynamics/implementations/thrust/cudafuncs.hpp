#pragma once

/**
 * CUDA Thrust parallel wrappers for 3D Lennard-Jones Molecular Dynamics.
 * Reuses the device physics helpers from ../cuda/cudafuncs.hpp and dispatches
 * all per-particle updates via thrust::for_each with extended device lambdas.
 */

#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include "../cuda/cudafuncs.hpp"

/**
 * Inserts each particle atomically at the head of its 3D spatial cell linked list.
 */
inline void thrust_computeParticleCells(const thrust::device_vector<double> &positions,
                                        thrust::device_vector<int> &cells,
                                        thrust::device_vector<int> &particleCell,
                                        int N,
                                        int num_cells,
                                        int /*total_cells*/,
                                        double cell_size) {
    const double *pos_ptr = thrust::raw_pointer_cast(positions.data());
    int *cells_ptr = thrust::raw_pointer_cast(cells.data());
    int *particle_ptr = thrust::raw_pointer_cast(particleCell.data());

    auto counting_iter = thrust::make_counting_iterator(0);
    thrust::for_each(
        thrust::cuda::par,
        counting_iter,
        counting_iter + N,
        [pos_ptr, cells_ptr, particle_ptr, num_cells, cell_size] __device__ (int i) {
            const double x = pos_ptr[3 * i + 0];
            const double y = pos_ptr[3 * i + 1];
            const double z = pos_ptr[3 * i + 2];

            int cx = static_cast<int>(x / cell_size) % num_cells;
            int cy = static_cast<int>(y / cell_size) % num_cells;
            int cz = static_cast<int>(z / cell_size) % num_cells;

            if (cx < 0) cx += num_cells;
            if (cy < 0) cy += num_cells;
            if (cz < 0) cz += num_cells;

            const int cell_index = cx + cy * num_cells + cz * num_cells * num_cells;
            particle_ptr[i] = atomicExch(&cells_ptr[cell_index], i);
        }
    );
}

/**
 * Advances particle positions using Velocity Verlet and applies periodic boundary wrapping.
 */
inline void thrust_update_positions(thrust::device_vector<double> &positions_new,
                                    const thrust::device_vector<double> &positions_old,
                                    const thrust::device_vector<double> &velocities_old,
                                    const thrust::device_vector<double> &accelerations,
                                    double dt,
                                    double boxSize,
                                    int numParticles) {
    double *positions_new_ptr = thrust::raw_pointer_cast(positions_new.data());
    const double *positions_old_ptr = thrust::raw_pointer_cast(positions_old.data());
    const double *velocities_old_ptr = thrust::raw_pointer_cast(velocities_old.data());
    const double *accelerations_ptr = thrust::raw_pointer_cast(accelerations.data());

    thrust::for_each(
        thrust::cuda::par,
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(numParticles),
        [positions_new_ptr, positions_old_ptr, velocities_old_ptr, accelerations_ptr, dt, boxSize]
        __device__ (int particle_idx) {
            const int pos = particle_idx * 3;
            positions_new_ptr[pos] = positions_old_ptr[pos] + velocities_old_ptr[pos] * dt +
                                     0.5 * accelerations_ptr[pos] * dt * dt;
            positions_new_ptr[pos + 1] = positions_old_ptr[pos + 1] + velocities_old_ptr[pos + 1] * dt +
                                         0.5 * accelerations_ptr[pos + 1] * dt * dt;
            positions_new_ptr[pos + 2] = positions_old_ptr[pos + 2] + velocities_old_ptr[pos + 2] * dt +
                                         0.5 * accelerations_ptr[pos + 2] * dt * dt;

            if (boxSize > 1e-9) {
                checkPeriodicBoundaries_d(
                    positions_new_ptr + pos,
                    positions_new_ptr + pos + 1,
                    positions_new_ptr + pos + 2,
                    boxSize
                );
            }
        }
    );
}

/**
 * Advances particle velocities by a half-step: v_new = v_old + 0.5 * a * dt.
 */
inline void thrust_update_velocities(thrust::device_vector<double> &velocities_new,
                                     const thrust::device_vector<double> &velocities_old,
                                     const thrust::device_vector<double> &accelerations,
                                     double dt,
                                     int numParticles) {
    double *velocities_new_ptr = thrust::raw_pointer_cast(velocities_new.data());
    const double *velocities_old_ptr = thrust::raw_pointer_cast(velocities_old.data());
    const double *accelerations_ptr = thrust::raw_pointer_cast(accelerations.data());

    thrust::for_each(
        thrust::cuda::par,
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(numParticles),
        [velocities_new_ptr, velocities_old_ptr, accelerations_ptr, dt]
        __device__ (int particle_idx) {
            const int pos = particle_idx * 3;
            velocities_new_ptr[pos] = velocities_old_ptr[pos] + 0.5 * accelerations_ptr[pos] * dt;
            velocities_new_ptr[pos + 1] = velocities_old_ptr[pos + 1] + 0.5 * accelerations_ptr[pos + 1] * dt;
            velocities_new_ptr[pos + 2] = velocities_old_ptr[pos + 2] + 0.5 * accelerations_ptr[pos + 2] * dt;
        }
    );
}

/**
 * Evaluates Lennard-Jones forces and accelerations across the 3x3x3 cell neighborhood.
 */
inline void thrust_acceleration_updater(thrust::device_vector<double> &acceleration,
                                        const thrust::device_vector<double> &positions,
                                        thrust::device_vector<double> &forces,
                                        const thrust::device_vector<double> &masses,
                                        double sigma,
                                        double epsilon,
                                        double boxSize,
                                        double cutoffRadius,
                                        int numParticles,
                                        const thrust::device_vector<int> &cells,
                                        const thrust::device_vector<int> &particleCell,
                                        int num_cells) {
    double *acceleration_ptr = thrust::raw_pointer_cast(acceleration.data());
    const double *positions_ptr = thrust::raw_pointer_cast(positions.data());
    double *forces_ptr = thrust::raw_pointer_cast(forces.data());
    const double *masses_ptr = thrust::raw_pointer_cast(masses.data());
    const int *cells_ptr = thrust::raw_pointer_cast(cells.data());
    const int *particleCell_ptr = thrust::raw_pointer_cast(particleCell.data());

    thrust::for_each(
        thrust::cuda::par,
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(numParticles),
        [acceleration_ptr, positions_ptr, forces_ptr, masses_ptr, sigma, epsilon,
         boxSize, cutoffRadius, cells_ptr, particleCell_ptr, num_cells]
        __device__ (int particle_idx) {
            const int particle_pos = particle_idx * 3;
            forces_ptr[particle_pos] = 0.0;
            forces_ptr[particle_pos + 1] = 0.0;
            forces_ptr[particle_pos + 2] = 0.0;

            const double x_P = positions_ptr[particle_pos + 0];
            const double y_P = positions_ptr[particle_pos + 1];
            const double z_P = positions_ptr[particle_pos + 2];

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

                        int j = cells_ptr[neighbor_cell_index];
                        while (j != -1) {
                            if (j != particle_idx) {
                                double distances[3];
                                double ij_force[3];

                                periodic_distance_d(
                                    distances,
                                    positions_ptr + particle_pos,
                                    positions_ptr + particle_pos + 1,
                                    positions_ptr + particle_pos + 2,
                                    positions_ptr + j * 3,
                                    positions_ptr + j * 3 + 1,
                                    positions_ptr + j * 3 + 2,
                                    boxSize
                                );
                                ij_forces_d(ij_force, distances, sigma, epsilon, cutoffRadius);

                                forces_ptr[particle_pos] += ij_force[0];
                                forces_ptr[particle_pos + 1] += ij_force[1];
                                forces_ptr[particle_pos + 2] += ij_force[2];
                            }
                            j = particleCell_ptr[j];
                        }
                    }
                }
            }

            const double mass = masses_ptr[particle_idx];
            acceleration_ptr[particle_pos] = forces_ptr[particle_pos] / mass;
            acceleration_ptr[particle_pos + 1] = forces_ptr[particle_pos + 1] / mass;
            acceleration_ptr[particle_pos + 2] = forces_ptr[particle_pos + 2] / mass;
        }
    );
}
