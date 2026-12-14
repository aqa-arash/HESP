# STREAM Memory Bandwidth Benchmark

Measures sustained memory bandwidth (`GB/s`) and throughput (`MLUP/s`) for a simple element-wise stream kernel (`dest[i] = src[i] + 1.0`) across three execution backends:

- **Serial CPU** (`src/stream_base.cpp`)
- **OpenMP CPU** (`src/stream_omp_host.cpp`)
- **CUDA GPU** (`src/stream_cuda.cu`)

## Structure

```text
01-stream-benchmark/
├── Makefile
├── src/
│   ├── util.h               # CLI parsing and performance statistics
│   ├── stream_util.h        # Array initialization and verification
│   ├── stream_base.cpp      # Serial baseline
│   ├── stream_omp_host.cpp  # OpenMP CPU implementation
│   └── stream_cuda.cu       # CUDA GPU implementation
├── scripts/
│   ├── run_benchmarks.sh    # Sweeps buffer sizes across all backends
│   └── plot_results.py      # Plots bandwidth comparison
└── results/
    ├── benchmark_results.txt
    └── comp_bandwidth.png
```

## Build & Run

```bash
# Build CPU targets only (no CUDA required)
make cpu

# Build all targets (CPU + CUDA)
make all

# Run an individual executable: <binary> [nx] [nItWarmUp] [nIt]
./build/stream-base 67108864 2 10
./build/stream-omp-host 67108864 2 10
./build/stream-cuda 67108864 2 10

# Run full benchmark sweep and plot
bash scripts/run_benchmarks.sh
python3 scripts/plot_results.py
```
