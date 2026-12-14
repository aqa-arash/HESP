#!/usr/bin/env python3
"""Plot STREAM memory bandwidth comparison for Serial, OpenMP, and CUDA runs."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    results_path = project_dir / "results" / "benchmark_results.txt"

    data = pd.read_csv(results_path, comment="/", skipinitialspace=True)
    data.columns = data.columns.str.strip()

    serial_data = data[data["Version"] == "Serial"]
    openmp_data = data[data["Version"] == "OpenMP"]
    cuda_data = data[data["Version"] == "CUDA"]

    plt.figure(figsize=(10, 6))
    plt.plot(serial_data["Buffer Size"], serial_data["Bandwidth (GBps)"], label="Serial", marker="o")
    plt.plot(openmp_data["Buffer Size"], openmp_data["Bandwidth (GBps)"], label="OpenMP", marker="s")
    plt.plot(cuda_data["Buffer Size"], cuda_data["Bandwidth (GBps)"], label="CUDA", marker="^")

    plt.xscale("log")
    plt.xlabel("Buffer Size (elements)", fontsize=12)
    plt.ylabel("Bandwidth (GB/s)", fontsize=12)
    plt.title("Bandwidth Comparison: Serial vs OpenMP vs CUDA", fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
