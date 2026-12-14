# HESP – High-End Simulation in Practice

Course projects and high-performance computing implementations in C++, OpenMP, OpenACC, C++17 parallel algorithms (`stdpar`), CUDA, and Thrust.

## Projects

| Project | Description | Technologies |
| :--- | :--- | :--- |
| [`01-stream-benchmark`](01-stream-benchmark/) | Memory bandwidth STREAM benchmark comparing serial, multi-threaded CPU, and GPU throughput | C++, OpenMP, CUDA, Python |
| [`02-julia-set`](02-julia-set/) | 2D Julia set fractal PNG renderer with serial CPU and CUDA GPU implementations | C++, CUDA, LodePNG |
| [`03-molecular-dynamics`](03-molecular-dynamics/) | 3D Lennard-Jones Molecular Dynamics with Velocity Verlet integration and linked-cell lists across 8 CPU/GPU backends, plus scaling benchmarks and visualizations | C++, OpenMP (CPU & GPU), OpenACC, C++17 `stdpar`, CUDA, Thrust, Python |
| [`04-dem-cuda-simulation`](04-dem-cuda-simulation/) | GPU-accelerated Discrete Element Method (DEM) & Molecular Dynamics framework supporting Lennard-Jones, Spring-Dashpot, and Gravity models with periodic/fixed boundaries | C++, CUDA |

## Notes

- Each project is self-contained with its own `Makefile` and `README.md`.
- Config and VTK parsers strip Windows `\r` line endings automatically, and `.gitattributes` enforces LF endings for all source and configuration files.
- Compiled binaries, temporary VTK outputs, and IDE metadata are excluded via `.gitignore`.
