/**
 * Serial CPU Julia set fractal generator.
 * Evaluates z_{n+1} = z_n^2 + c over an 800x800 grid and saves the result
 * as an RGBA PNG image (via LodePNG) alongside a metadata text file.
 */

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "../third_party/lodepng/lodepng.h"

constexpr int WIDTH = 800;
constexpr int HEIGHT = 800;
constexpr int MAX_ITER = 128;
constexpr double THRESHOLD = 10.0;

struct Complex {
    double re;
    double im;
};

/**
 * Returns z^2 for a complex number z = re + i*im.
 */
inline Complex complex_square(Complex z) {
    return {z.re * z.re - z.im * z.im, 2.0 * z.re * z.im};
}

/**
 * Returns z + c for two complex numbers.
 */
inline Complex complex_add(Complex z, Complex c) {
    return {z.re + c.re, z.im + c.im};
}

/**
 * Returns the Euclidean modulus |z| = sqrt(re^2 + im^2).
 */
inline double complex_abs(Complex z) {
    return std::sqrt(z.re * z.re + z.im * z.im);
}

/**
 * Computes the escape iteration count for initial point z0 under constant c.
 * Returns MAX_ITER if the orbit does not exceed THRESHOLD.
 */
int julia_iterations(Complex z0, Complex c) {
    Complex z = z0;
    for (int i = 0; i < MAX_ITER; ++i) {
        z = complex_add(complex_square(z), c);
        if (complex_abs(z) > THRESHOLD) {
            return i;
        }
    }
    return MAX_ITER;
}

/**
 * Finds the next unused sequential output index n such that "julia_<n>.png"
 * does not already exist in the working directory.
 */
int find_next_output_index(char *filename, size_t filename_size) {
    int n = 1;
    while (true) {
        std::snprintf(filename, filename_size, "julia_%d.png", n);
        FILE *file = std::fopen(filename, "r");
        if (file) {
            std::fclose(file);
            ++n;
        } else {
            return n;
        }
    }
}

int main() {
    auto *image = static_cast<unsigned char *>(std::malloc(WIDTH * HEIGHT * 4));
    if (!image) {
        std::fprintf(stderr, "Memory allocation failed\n");
        return 1;
    }

    const Complex c = {-0.9, 0.4};
    const double x_min = -1.0, x_max = 1.0;
    const double y_min = -2.0, y_max = 2.0;

    // Render Julia set across the complex plane domain
    auto start = std::chrono::steady_clock::now();
    for (int y = 0; y < HEIGHT; ++y) {
        for (int x = 0; x < WIDTH; ++x) {
            const double re = x_min + (x_max - x_min) * x / (WIDTH - 1);
            const double im = y_max - (y_max - y_min) * y / (HEIGHT - 1);
            const int iter = julia_iterations({re, im}, c);

            const int index = 4 * (y * WIDTH + x);
            const float t = static_cast<float>(iter) / MAX_ITER;

            // Smooth polynomial rainbow-like RGB mapping
            image[index + 0] = static_cast<unsigned char>(9.0f * (1.0f - t) * t * t * t * 255.0f);
            image[index + 1] = static_cast<unsigned char>(15.0f * (1.0f - t) * (1.0f - t) * t * t * 255.0f);
            image[index + 2] = static_cast<unsigned char>(8.5f * (1.0f - t) * (1.0f - t) * (1.0f - t) * t * 255.0f);
            image[index + 3] = 255;  // Opaque alpha channel
        }
    }
    auto end = std::chrono::steady_clock::now();

    // Determine next available output filename and write PNG + metadata
    char filename[64];
    const int n = find_next_output_index(filename, sizeof(filename));

    const unsigned error = lodepng_encode32_file(filename, image, WIDTH, HEIGHT);
    if (error) {
        std::fprintf(stderr, "Error %u: %s\n", error, lodepng_error_text(error));
    } else {
        std::printf("PNG image written to '%s'\n", filename);
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        std::printf("Elapsed time: %ld ms\n", static_cast<long>(elapsed_ms));

        // Save generation parameters to a companion metadata text file
        char metadata_filepath[64];
        std::snprintf(metadata_filepath, sizeof(metadata_filepath), "julia_%d_metadata.txt", n);
        FILE *metadata_file = std::fopen(metadata_filepath, "w");
        if (metadata_file) {
            std::fprintf(
                metadata_file,
                "c = (%.2f, %.2f), max_iter = %d, threshold = %.2f, domain = [%.2f, %.2f] x [%.2f, %.2f]\n",
                c.re, c.im, MAX_ITER, THRESHOLD, x_min, x_max, y_min, y_max
            );
            std::fclose(metadata_file);
            std::printf("Metadata written to '%s'\n", metadata_filepath);
        } else {
            std::fprintf(stderr, "Failed to write metadata to '%s'\n", metadata_filepath);
        }
    }

    std::free(image);
    return 0;
}
