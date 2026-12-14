#pragma once

#include <cstddef>
#include <iostream>

// Memory traffic accounting per array element (assuming non-temporal stores)
constexpr unsigned int streamNumWrites = 1;
constexpr unsigned int streamNumReads = 1 + 0 * streamNumWrites;

/**
 * Initializes the stream array with sequential values: vec[i] = i.
 */
inline void initStream(double *vec, size_t nx) {
    for (size_t i = 0; i < nx; ++i) {
        vec[i] = static_cast<double>(i);
    }
}

/**
 * Verifies that every element has been incremented exactly nIt times.
 */
inline void checkSolutionStream(const double *const vec, size_t nx, size_t nIt) {
    for (size_t i = 0; i < nx; ++i) {
        const double expected = static_cast<double>(i + nIt);
        if (expected != vec[i]) {
            std::cerr << "Stream check failed for element " << i
                      << " (expected " << expected << " but got " << vec[i] << ")"
                      << std::endl;
            return;
        }
    }

    std::cout << "  Passed result check" << std::endl;
}
