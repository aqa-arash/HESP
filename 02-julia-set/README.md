# Julia Set Fractal Generator

Generates `800 x 800` RGBA PNG visualizations of Julia sets ($z_{n+1} = z_n^2 + c$) using [LodePNG](https://lodev.org/lodepng/), with both a serial CPU implementation and a CUDA GPU implementation.

## Structure

```text
02-julia-set/
├── Makefile
├── src/
│   ├── julia_cpu.cpp        # Serial CPU implementation + metadata output
│   ├── julia_cuda.cu        # CUDA GPU implementation with CLI parameters
│   └── cuda_util.h          # CUDA error-checking helper
├── third_party/
│   └── lodepng/             # Minimal LodePNG encoder (lodepng.h, lodepng.cpp, LICENSE)
└── scripts/
    └── run_cuda_sweep.sh    # Sweeps complex parameters and writes images/
```

## Build & Run

```bash
# Build CPU version only
make cpu
./build/julia_cpu

# Build CUDA version (requires nvcc)
make cuda
mkdir -p images
./build/julia_cuda -0.9 0.4 128 -1.0 1.0 -2.0 2.0 0 10.0

# Run full CUDA parameter sweep
bash scripts/run_cuda_sweep.sh
```
