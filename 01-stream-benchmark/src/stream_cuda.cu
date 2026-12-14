/**
 * CUDA GPU implementation of the STREAM memory bandwidth benchmark.
 * Performs element-wise increment (dest[i] = src[i] + 1) on device memory.
 */

#include <chrono>
#include <iostream>
#include <utility>

#include "stream_util.h"
#include "util.h"

/**
 * CUDA kernel computing dest[i] = src[i] + 1 for all valid indices i < nx.
 */
__global__ void copyOnGPU(const double *__restrict__ src, double *__restrict__ dest, size_t nx) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < nx) {
        dest[i] = src[i] + 1.0;
    }
}

int main(int argc, char *argv[]) {
    size_t nx = 0, nItWarmUp = 0, nIt = 0;
    parseCLA_1d(argc, argv, nx, nItWarmUp, nIt);

    const size_t sizeBytes = sizeof(double) * nx;

    // Allocate pinned host arrays for fast host-device transfers
    double *src = nullptr;
    double *dest = nullptr;
    cudaMallocHost(&src, sizeBytes);
    cudaMallocHost(&dest, sizeBytes);

    // Allocate device arrays
    double *d_src = nullptr;
    double *d_dest = nullptr;
    cudaMalloc(&d_src, sizeBytes);
    cudaMalloc(&d_dest, sizeBytes);

    // Initialize input data on host and transfer to GPU
    initStream(src, nx);
    cudaMemcpy(d_src, src, sizeBytes, cudaMemcpyHostToDevice);

    const unsigned int numThreadsPerBlock = 256;
    const unsigned int numBlocks = static_cast<unsigned int>((nx + numThreadsPerBlock - 1) / numThreadsPerBlock);

    // Timed GPU kernel iterations
    auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < nIt; ++i) {
        copyOnGPU<<<numBlocks, numThreadsPerBlock>>>(d_src, d_dest, nx);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "CUDA kernel launch error: " << cudaGetErrorString(err) << "\n";
        }
        std::swap(d_src, d_dest);
        cudaDeviceSynchronize();
    }
    auto end = std::chrono::steady_clock::now();

    // Copy final result back to host for verification
    cudaMemcpy(src, d_src, sizeBytes, cudaMemcpyDeviceToHost);

    printStats(end - start, nx, nIt, streamNumReads, streamNumWrites);
    checkSolutionStream(src, nx, nIt);

    // Release device and pinned host memory
    cudaFree(d_src);
    cudaFree(d_dest);
    cudaFreeHost(src);
    cudaFreeHost(dest);

    return 0;
}
