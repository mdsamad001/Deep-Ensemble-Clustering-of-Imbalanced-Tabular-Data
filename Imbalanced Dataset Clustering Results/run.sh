#!/usr/bin/env bash
# Run clustering result pipelines. Comment out any step you do not need.
# set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.matplotlib-cache}"
mkdir -p "$MPLCONFIGDIR"

# ---------------------------------------------------------------------------
# Step 1: Build master_metrics.csv and per-dataset metric-over-ratio PDFs
# ---------------------------------------------------------------------------
"$PYTHON" generate_plots.py

# ---------------------------------------------------------------------------
# Step 2: Rank/value summary CSVs + multi-page error-bar PDFs
# ---------------------------------------------------------------------------
"$PYTHON" generate_rank_plots.py

# Optional: CSV summaries only (no PDFs)
# "$PYTHON" generate_rank_plots.py --skip-plots

# Optional: rank error-bar PDFs only
# "$PYTHON" generate_rank_plots.py --skip-value-plots

# Optional: value error-bar PDFs only
# "$PYTHON" generate_rank_plots.py --skip-rank-plots

# Optional: custom master metrics path
# "$PYTHON" generate_rank_plots.py --master plots/master_metrics.csv

# Optional: custom output directory for summaries/plots
# "$PYTHON" generate_rank_plots.py --output-dir plots
