#pragma once

#include <cstdlib>
#include <iostream>
#include <string>

#include <cuda_runtime.h>

/**
 * Macro wrapper that checks a CUDA API return code and optionally queries
 * cudaGetLastError(), exiting with status 1 on failure.
 */
#define checkCudaError(...) \
    checkCudaErrorImpl(__FILE__, __LINE__, __VA_ARGS__)

inline void checkCudaErrorImpl(const std::string &file,
                               int line,
                               cudaError_t code,
                               bool checkGetLastError = false) {
    if (code != cudaSuccess) {
        std::cerr << "CUDA Error (" << file << ":" << line << ") --- "
                  << cudaGetErrorString(code) << std::endl;
        std::exit(1);
    }

    if (checkGetLastError) {
        checkCudaErrorImpl(file, line, cudaGetLastError(), false);
    }
}
