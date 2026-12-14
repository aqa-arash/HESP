#!/usr/bin/env python3
"""
Performance analysis plotter for the Molecular Dynamics simulation backends.
Compares total simulation runtime and per-kernel timings across CUDA, Thrust,
OpenMP GPU, OpenMP CPU, OpenACC GPU, and Serial CPU runs.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BENCHMARKS_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BENCHMARKS_DIR / "results"
PLOTS_DIR = BENCHMARKS_DIR / "plots"

# Result CSV files for each implementation
BACKEND_FILES = {
    "CUDA": RESULTS_DIR / "cudaGPU_performance_results_alex.txt",
    "OpenMPgpu": RESULTS_DIR / "ompGPU_performance_results_alex.txt",
    "OpenMPcpu": RESULTS_DIR / "ompCPU_performance_results_fritz.txt",
    "CPU Only": RESULTS_DIR / "decudafied_performance_results.txt",
    "OpenACCgpu": RESULTS_DIR / "oaccGPU_performance_results_alex.txt",
    "Thrust": RESULTS_DIR / "thrust_performance_results.txt",
}

# Toggle which backends and scaling reference lines appear in the plots
ENABLED_BACKENDS = {name: True for name in BACKEND_FILES}
SHOW_ON = False
SHOW_ON2 = False

COLORS = {
    "CUDA": "#1f77b4",
    "OpenMPgpu": "#ff7f0e",
    "OpenMPcpu": "#9467bd",
    "CPU Only": "#2ca02c",
    "OpenACCgpu": "#d62728",
    "Thrust": "#000514",
}

MARKERS = {
    "CUDA": "o",
    "OpenMPgpu": "s",
    "OpenMPcpu": "D",
    "CPU Only": "^",
    "OpenACCgpu": "v",
    "Thrust": "*",
}


def get_next_filename(output_dir: Path, base_name: str, extension: str = ".png") -> Path:
    """Return the next available sequential filename inside output_dir."""
    counter = 1
    while True:
        filepath = output_dir / f"{base_name}_{counter:03d}{extension}"
        if not filepath.exists():
            return filepath
        counter += 1


def load_all_datasets() -> dict[str, pd.DataFrame]:
    """Load CSV benchmark results for all enabled backends."""
    datasets: dict[str, pd.DataFrame] = {}
    for label, file_path in BACKEND_FILES.items():
        if not ENABLED_BACKENDS.get(label, False):
            continue
        if not file_path.exists():
            print(f"File not found: {file_path}")
            continue
        try:
            df = pd.read_csv(file_path)
            print(f"Loaded {len(df)} data points from {file_path.name}")
            datasets[label] = df
        except Exception as exc:
            print(f"Error loading {file_path}: {exc}")
    return datasets


def total_time_column(df: pd.DataFrame) -> str:
    """Select the appropriate total-time column name for a benchmark dataframe."""
    return "Total_GPU_Time_s" if "Total_GPU_Time_s" in df.columns else "Total_Time_s"


def create_performance_plot(data: dict[str, pd.DataFrame]) -> None:
    """Generate a log-log total runtime comparison plot across all loaded backends."""
    if not data:
        print("No data files could be loaded. Please check file paths.")
        return

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 8))

    all_particles: list[float] = []
    all_times: list[float] = []

    for label, df in data.items():
        col = total_time_column(df)
        plt.loglog(
            df["Particles"],
            df[col],
            marker=MARKERS[label],
            color=COLORS[label],
            linewidth=2,
            markersize=8,
            label=label,
            alpha=0.8,
        )
        all_particles.extend(df["Particles"].tolist())
        all_times.extend(df[col].tolist())
        print(f"{label}: {len(df)} points, max particles: {df['Particles'].max()}")

    plt.xlabel("Number of Particles", fontsize=14, fontweight="bold")
    plt.ylabel("Running Time [s]", fontsize=14, fontweight="bold")
    plt.title(
        "MD Simulation Performance Comparison - Total Time\n(Log-Log Scale)",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.grid(True, which="minor", ls=":", alpha=0.2)
    plt.xlim(min(all_particles) * 0.8, max(all_particles) * 1.2)
    plt.ylim(min(all_times) * 0.8, max(all_times) * 1.2)

    x_ref = np.array([10, 50000])
    if SHOW_ON:
        plt.loglog(x_ref, x_ref / 10.0, "--", color="gray", alpha=0.6, linewidth=1, label="O(N)")
    if SHOW_ON2:
        plt.loglog(x_ref, (x_ref**2) / 100.0, "--", color="red", alpha=0.6, linewidth=1, label="O(N^2)")

    plt.legend(fontsize=12, loc="upper left", framealpha=0.9)
    plt.tight_layout()

    output_file = get_next_filename(PLOTS_DIR, "total_time_comparison")
    plt.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"\nTotal time plot saved as: {output_file}")
    plt.show()


def create_detailed_performance_plots(data: dict[str, pd.DataFrame]) -> None:
    """Generate a 3-panel log-log breakdown for position, velocity, and force updates."""
    if not data:
        print("No data files could be loaded for detailed plots.")
        return

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    components = {
        "Update_Pos_s": "Position Update Time",
        "Update_Vel_s": "Velocity Update Time",
        "Update_Forces_Acc_s": "Forces & Acceleration Time",
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        "MD Simulation Performance Comparison - Component Analysis\n(Log-Log Scale)",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )

    for idx, (component, title) in enumerate(components.items()):
        ax = axes[idx]
        all_particles: list[float] = []
        all_times: list[float] = []

        for label, df in data.items():
            if component in df.columns:
                ax.loglog(
                    df["Particles"],
                    df[component],
                    marker=MARKERS[label],
                    color=COLORS[label],
                    linewidth=2,
                    markersize=6,
                    label=label,
                    alpha=0.8,
                )
                all_particles.extend(df["Particles"].tolist())
                all_times.extend(df[component].tolist())

        ax.set_xlabel("Number of Particles", fontsize=12, fontweight="bold")
        ax.set_ylabel("Running Time [s]", fontsize=12, fontweight="bold")
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.grid(True, which="both", ls="-", alpha=0.3)
        ax.grid(True, which="minor", ls=":", alpha=0.2)

        if idx == 0:
            ax.legend(fontsize=10, loc="upper left", framealpha=0.9)

        if all_particles and all_times:
            x_ref = np.array([min(all_particles), max(all_particles)])
            if SHOW_ON:
                ax.loglog(
                    x_ref,
                    x_ref * (min(all_times) / min(all_particles)),
                    "--",
                    color="gray",
                    alpha=0.5,
                    linewidth=1,
                    label="O(N)" if idx == 2 else None,
                )
            if SHOW_ON2:
                ax.loglog(
                    x_ref,
                    (x_ref**2) * (min(all_times) / (min(all_particles) ** 2)),
                    "--",
                    color="red",
                    alpha=0.5,
                    linewidth=1,
                    label="O(N^2)" if idx == 2 else None,
                )
            if idx == 2 and (SHOW_ON or SHOW_ON2):
                ax.legend(fontsize=10, loc="upper left", framealpha=0.9)

    plt.tight_layout()
    output_file = get_next_filename(PLOTS_DIR, "component_analysis_comparison")
    plt.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Component analysis plot saved as: {output_file}")
    plt.show()


def print_performance_summary(data: dict[str, pd.DataFrame]) -> None:
    """Print summary statistics for all loaded benchmark datasets."""
    print("\n" + "=" * 60)
    print("PERFORMANCE SUMMARY")
    print("=" * 60)

    for label, df in data.items():
        col = total_time_column(df)
        print(f"\n{label}:")
        print(f"  Particle range: {df['Particles'].min()} - {df['Particles'].max()}")
        print(f"  Time range: {df[col].min():.3f}s - {df[col].max():.3f}s")
        print(f"  Data points: {len(df)}")
        for n in (1000, 10000):
            row = df[df["Particles"] == n]
            if not row.empty:
                print(f"  Time at {n} particles: {row[col].iloc[0]:.3f}s")


def main() -> None:
    print("MD Simulation Performance Analysis")
    print("=" * 40)

    data = load_all_datasets()
    print_performance_summary(data)

    print("\nCreating total time comparison plot...")
    create_performance_plot(data)

    print("\nCreating detailed component analysis plots...")
    create_detailed_performance_plots(data)

    print(f"\nAnalysis complete! Plots saved to '{PLOTS_DIR}'.")


if __name__ == "__main__":
    main()
