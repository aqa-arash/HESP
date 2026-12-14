/**
 * OpenMP multi-threaded CPU implementation of the STREAM memory bandwidth benchmark.
 * Distributes the element-wise increment (dest[i] = src[i] + 1) across host threads.
 */

#include <chrono>
#include <utility>

#include "stream_util.h"
#include "util.h"

/**
 * Executes one OpenMP-parallelized stream kernel pass with static scheduling.
 */
inline void stream(size_t nx, const double *__restrict__ src, double *__restrict__ dest) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nx; ++i) {
        dest[i] = src[i] + 1.0;
    }
}

int main(int argc, char *argv[]) {
    size_t nx = 0, nItWarmUp = 0, nIt = 0;
    parseCLA_1d(argc, argv, nx, nItWarmUp, nIt);

    auto *src = new double[nx];
    auto *dest = new double[nx];

    // Initialize input array
    initStream(src, nx);

    // Warm-up iterations
    for (size_t i = 0; i < nItWarmUp; ++i) {
        stream(nx, src, dest);
        std::swap(src, dest);
    }

    // Timed benchmark iterations
    auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < nIt; ++i) {
        stream(nx, src, dest);
        std::swap(src, dest);
    }
    auto end = std::chrono::steady_clock::now();

    printStats(end - start, nx, nIt, streamNumReads, streamNumWrites);
    checkSolutionStream(src, nx, nIt + nItWarmUp);

    delete[] src;
    delete[] dest;
    return 0;
}
