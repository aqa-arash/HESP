# DEM/MD CUDA Simulation

A GPU-accelerated 3D particle simulation framework supporting both the **Discrete Element Method (DEM)** and **Molecular Dynamics (MD)**, implemented in C++ and CUDA.

## Features

- **GPU Acceleration:** Force computation, linked-cell construction, and Velocity Verlet integration run on NVIDIA GPUs via CUDA kernels.
- **Force Models:**
  - `0` — Lennard-Jones potential
  - `1` — Spring-Dashpot (Hertz-Mindlin normal contact model)
  - `2` — Spring-Dashpot + Gravity (`-9.81 m/s^2` along `-z`)
- **Boundary Conditions:**
  - `0` — Periodic (wrap-around)
  - `1` — Fixed (clamped walls respecting particle radii)
- **Linked-Cell Neighbor List:** Spatial grid subdivision avoids $O(N^2)$ brute-force neighbor checks.
- **Asynchronous VTK Output:** Writes `.vtk` snapshots to `output/` on a background thread for visualization in ParaView or VisIt.

## Structure

```text
04-dem-cuda-simulation/
├── Makefile
├── src/
│   ├── md.cu                   # Main CUDA simulation driver
│   ├── cudafuncs.hpp           # CUDA kernels & contact/LJ force models
│   ├── cpufuncs.hpp            # Host grid-subdivision & helper utilities
│   ├── parser.hpp              # Config and VTK I/O (with particle radii)
│   ├── initial_vtk_maker.cpp   # Cubic-grid particle generator
│   └── sphere_initializer.cpp  # Fibonacci-sphere particle generator
├── configs/                    # Sample simulation configuration files
└── inputs/                     # Sample initial .vtk particle configurations
```

## Build & Run

```bash
# Build all targets (CUDA simulator + CPU initializers)
make all

# Build CPU initializer utilities only (no CUDA required)
make tools

# Run with a configuration file (default: config.txt)
./build/md configs/configCircle.txt
```
