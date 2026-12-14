/**
 * CUDA GPU Julia set fractal generator.
 * Maps each pixel of an 800x800 RGBA image to a CUDA thread in a 2D grid,
 * computes escape iterations for z_{n+1} = z_n^2 + c, and saves the PNG output.
 */

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "../third_party/lodepng/lodepng.h"
#include "cuda_util.h"

constexpr int WIDTH = 800;
constexpr int HEIGHT = 800;

struct Complex {
    double re;
    double im;
};

/**
 * CUDA kernel computing the Julia set color value for each pixel (x, y).
 */
__global__ void compute_julia(unsigned char *image,
                              Complex c,
                              double x_min,
                              double x_max,
                              double y_min,
                              double y_max,
                              int max_iter,
                              int color_map,
                              double threshold) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= WIDTH || y >= HEIGHT) {
        return;
    }

    // Map pixel coordinates onto the complex plane domain
    const double re = x_min + (x_max - x_min) * x / (WIDTH - 1);
    const double im = y_max - (y_max - y_min) * y / (HEIGHT - 1);
    Complex z = {re, im};

    // Iterate z_{n+1} = z_n^2 + c until escape threshold or max_iter
    const double threshold_sq = threshold * threshold;
    int iter = 0;
    for (; iter < max_iter; ++iter) {
        const double z_re2 = z.re * z.re;
        const double z_im2 = z.im * z.im;
        if (z_re2 + z_im2 > threshold_sq) {
            break;
        }

        const double new_re = z_re2 - z_im2 + c.re;
        const double new_im = 2.0 * z.re * z.im + c.im;
        z.re = new_re;
        z.im = new_im;
    }

    const int index = 4 * (y * WIDTH + x);
    const float t = static_cast<float>(iter) / max_iter;

    unsigned char r = 0, g = 0, b = 0;
    if (color_map == 0) {
        // Rainbow-like polynomial palette
        r = static_cast<unsigned char>(9.0f * (1.0f - t) * t * t * t * 255.0f);
        g = static_cast<unsigned char>(15.0f * (1.0f - t) * (1.0f - t) * t * t * 255.0f);
        b = static_cast<unsigned char>(8.5f * (1.0f - t) * (1.0f - t) * (1.0f - t) * t * 255.0f);
    } else {
        // Inverted gradient palette
        r = static_cast<unsigned char>(255.0f * (1.0f - t));
        g = static_cast<unsigned char>(128.0f * (1.0f - t));
        b = static_cast<unsigned char>(255.0f * t);
    }

    image[index + 0] = r;
    image[index + 1] = g;
    image[index + 2] = b;
    image[index + 3] = 255;  // Opaque alpha channel
}

int main(int argc, char **argv) {
    if (argc != 10) {
        std::fprintf(
            stderr,
            "Usage: %s c_re c_im max_iter x_min x_max y_min y_max color_map threshold\n",
            argv[0]
        );
        return 1;
    }

    // Parse simulation parameters from command line
    const Complex c = {std::atof(argv[1]), std::atof(argv[2])};
    const int max_iter = std::atoi(argv[3]);
    const double x_min = std::atof(argv[4]);
    const double x_max = std::atof(argv[5]);
    const double y_min = std::atof(argv[6]);
    const double y_max = std::atof(argv[7]);
    const int color_map = std::atoi(argv[8]);
    const double threshold = std::atof(argv[9]);

    const size_t image_size = static_cast<size_t>(WIDTH) * HEIGHT * 4;
    unsigned char *image = nullptr;
    unsigned char *d_image = nullptr;

    checkCudaError(cudaMallocHost(&image, image_size));
    checkCudaError(cudaMalloc(&d_image, image_size));

    const dim3 blockDim(16, 16);
    const dim3 gridDim((WIDTH + blockDim.x - 1) / blockDim.x,
                       (HEIGHT + blockDim.y - 1) / blockDim.y);

    // Launch GPU kernel and time execution
    auto start = std::chrono::steady_clock::now();
    compute_julia<<<gridDim, blockDim>>>(
        d_image, c, x_min, x_max, y_min, y_max, max_iter, color_map, threshold
    );
    checkCudaError(cudaDeviceSynchronize(), true);
    auto end = std::chrono::steady_clock::now();

    // Transfer rendered image back to host
    checkCudaError(cudaMemcpy(image, d_image, image_size, cudaMemcpyDeviceToHost));

    // Encode PNG image to images/ directory
    char filename[256];
    std::snprintf(
        filename,
        sizeof(filename),
        "images/julia_cuda_re%.2f_im%.2f_iter%d_map%d_thr%.1f_x%.2f-%.2f_y%.2f-%.2f.png",
        c.re, c.im, max_iter, color_map, threshold, x_min, x_max, y_min, y_max
    );

    const unsigned error = lodepng_encode32_file(filename, image, WIDTH, HEIGHT);
    if (error) {
        std::fprintf(stderr, "Error %u: %s\n", error, lodepng_error_text(error));
    } else {
        std::printf("PNG image written to '%s'\n", filename);
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        std::printf("Elapsed time: %ld ms\n", static_cast<long>(elapsed_ms));
    }

    checkCudaError(cudaFreeHost(image));
    checkCudaError(cudaFree(d_image));
    return 0;
}
