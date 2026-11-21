#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Optional: activate your Python environment first, e.g.
# source /path/to/venv/bin/activate

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/matplotlib-qgrl}"
mkdir -p "$MPLCONFIGDIR"
PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python3"
fi

if [[ "${1:-}" == "--plot-only" ]]; then
    echo "Regenerating plots from existing results (no training)..."
else
    echo "Running imbalance-ratio sweep from run_imbalanced.py..."
fi
"$PYTHON_BIN" run_imbalanced.py "$@"

echo "Done."
echo "Results:  ${SCRIPT_DIR}/results_imbalanced.csv"
echo "Labels:   ${SCRIPT_DIR}/labels_imbalanced/"
echo "Plots:    ${SCRIPT_DIR}/plots_imbalanced/  (PDF, one per dataset)"
echo "Failures: ${SCRIPT_DIR}/failed_imbalanced.txt"

echo ""
echo "To regenerate plots only (without retraining):"
echo "bash run_imbalanced.sh --plot-only"
