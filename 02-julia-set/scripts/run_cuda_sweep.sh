#!/bin/bash
# Builds the CUDA Julia set generator and sweeps across a grid of complex
# constants, iteration limits, domains, and escape thresholds.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"
make cuda
mkdir -p images

# Parameter combinations to explore
RE_VALUES=(-0.8 -0.9 -0.70176 -0.4 -0.835 -0.123 -0.70176)
IM_VALUES=(0.156 0.4 0.3842 0.6 -0.2321 0.745 -0.3842)
ITER_VALUES=(16 32 64 128)
X_DOMAINS=("-1 1" "-2.0 2.0" "-5.0 5.0")
Y_DOMAINS=("-1 1" "-2.0 2.0" "-5.0 5.0")
THRESHOLDS=(2.5 5 10 20 40 80)
COLOR_MAPS=(0)

for i in "${!RE_VALUES[@]}"; do
    re="${RE_VALUES[$i]}"
    im="${IM_VALUES[$i]}"
    for iter in "${ITER_VALUES[@]}"; do
        for j in "${!X_DOMAINS[@]}"; do
            read -r x_min x_max <<< "${X_DOMAINS[$j]}"
            read -r y_min y_max <<< "${Y_DOMAINS[$j]}"
            for th in "${THRESHOLDS[@]}"; do
                for cmap in "${COLOR_MAPS[@]}"; do
                    echo "Running: c=($re,$im), iter=$iter, x=[$x_min,$x_max], y=[$y_min,$y_max], cmap=$cmap, thresh=$th"
                    ./build/julia_cuda "$re" "$im" "$iter" "$x_min" "$x_max" "$y_min" "$y_max" "$cmap" "$th"
                done
            done
        done
    done
done
