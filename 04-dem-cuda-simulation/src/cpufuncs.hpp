#pragma once

/**
 * Host-side utility functions for the DEM/MD CUDA simulation.
 */

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

/**
 * Returns the maximum value in a non-empty vector of doubles.
 */
inline double getMax(const std::vector<double> &vec) {
    double maxVal = std::numeric_limits<double>::lowest();
    for (const auto &val : vec) {
        if (val > maxVal) {
            maxVal = val;
        }
    }
    return maxVal;
}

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
