# 3D Molecular Dynamics Simulation (Multi-Backend)

Implements a 3D Lennard-Jones Molecular Dynamics (MD) simulation using Velocity Verlet time integration, periodic boundary conditions, and linked-cell spatial neighbor lists across multiple CPU and GPU parallelization models.

## Structure

```text
03-molecular-dynamics/
├── common/                        # Shared parser, VTK initializers, sample configs & inputs
│   ├── parser.hpp                 # Unified config/VTK I/O (handles LF and CRLF)
│   ├── initial_vtk_maker.cpp      # Cubic-grid particle generator
│   ├── sphere_initializer.cpp     # Fibonacci-sphere particle generator
│   ├── configs/                   # Sample simulation configs
│   └── inputs/                    # Sample initial .vtk particle files
├── implementations/
│   ├── cpp-prototype/             # Initial naive O(N^2) serial CPU prototype
│   ├── serial-cpu/                # Serial CPU with linked-cell neighbor lists
│   ├── openmp-cpu/                # OpenMP multi-threaded CPU
│   ├── openmp-gpu/                # OpenMP GPU target offloading (nvc++)
│   ├── openacc-gpu/               # OpenACC GPU offloading (nvc++)
│   ├── stdpar/                    # C++17 std::execution::par_unseq (nvc++)
│   ├── cuda/                      # Native CUDA GPU kernels (nvcc)
│   └── thrust/                    # CUDA Thrust device algorithms (nvcc)
├── benchmarks/
│   ├── results/                   # Measured scaling CSVs (Fritz CPU & Alex A100 GPU)
│   ├── scripts/                   # Benchmark runners, SLURM job scripts, plotting tools
│   ├── plots/                     # Total time & component comparison figures
│   └── reports/                   # Performance spreadsheet & report
└── visualizations/                # Rendered simulation videos (.ogv, .mp4)
```

## Build & Run

Build any implementation from its own directory:

```bash
# Example: Serial CPU or OpenMP CPU
cd implementations/serial-cpu   # or implementations/openmp-cpu
make
./initialVTKmaker 1000 500
./md ../../common/configs/config.txt

# Example: Native CUDA (requires NVIDIA GPU + nvcc)
cd implementations/cuda
make
./md ../../common/configs/config.txt
```

To regenerate the benchmark comparison plots from `benchmarks/results/`:

```bash
python3 benchmarks/scripts/performance_comparison.py
```
