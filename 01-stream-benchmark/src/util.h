#pragma once

#include <chrono>
#include <cstdlib>
#include <iostream>

/**
 * Parses 1D benchmark command-line arguments.
 *
 * Usage: <executable> [nx] [nItWarmUp] [nIt]
 *   - nx:        Number of array elements (default: 1024 * 1024)
 *   - nItWarmUp: Number of warm-up iterations (default: 2)
 *   - nIt:       Number of timed benchmark iterations (default: 10)
 */
inline void parseCLA_1d(int argc, char *const *argv, size_t &nx, size_t &nItWarmUp, size_t &nIt) {
    // Default benchmark parameters
    nx = 1024 * 1024;
    nItWarmUp = 2;
    nIt = 10;

    // Override defaults with any provided positional arguments
    int argIdx = 1;
    if (argc > argIdx) nx = static_cast<size_t>(std::strtoull(argv[argIdx], nullptr, 10));
    ++argIdx;
    if (argc > argIdx) nItWarmUp = static_cast<size_t>(std::strtoull(argv[argIdx], nullptr, 10));
    ++argIdx;
    if (argc > argIdx) nIt = static_cast<size_t>(std::strtoull(argv[argIdx], nullptr, 10));
}

/**
 * Prints elapsed time, throughput (MLUP/s), and effective memory bandwidth (GB/s).
 */
inline void printStats(const std::chrono::duration<double> elapsedSeconds,
                       size_t nCells,
                       size_t nIt,
                       unsigned int numReads,
                       unsigned int numWrites) {
    const double seconds = elapsedSeconds.count();
    const double totalUpdates = static_cast<double>(nCells) * static_cast<double>(nIt);
    const double bytesTransferred = static_cast<double>(numReads + numWrites) * sizeof(double) * totalUpdates;

    std::cout << "  #cells / #it:  " << nCells << " / " << nIt << "\n";
    std::cout << "  elapsed time:  " << 1e3 * seconds << " ms\n";
    std::cout << "  per iteration: " << 1e3 * seconds / nIt << " ms\n";
    std::cout << "  MLUP/s:        " << 1e-6 * totalUpdates / seconds << "\n";
    std::cout << "  bandwidth:     " << 1e-9 * bytesTransferred / seconds << " GB/s\n";
}
