#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ -z "${PYTHON:-}" ]; then
  if [ -x "${HOME}/.conda/envs/idc/bin/python" ]; then
    PYTHON="${HOME}/.conda/envs/idc/bin/python"
  elif command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
    # shellcheck disable=SC1091
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    conda activate idc
    PYTHON="$(command -v python)"
  else
    PYTHON="python3"
  fi
fi

echo "Using Python: ${PYTHON}"
"${PYTHON}" -c "import omegaconf" 2>/dev/null || {
  echo "Error: omegaconf is not installed for ${PYTHON}"
  echo "Activate your idc environment first, for example:"
  echo "  conda activate idc"
  echo "Or run with:"
  echo "  PYTHON=\$HOME/.conda/envs/idc/bin/python ./run_imbalanced_study.sh"
  exit 1
}

echo "Running imbalanced clustering study..."
"${PYTHON}" run_imbalanced_study.py --cfg cfg/cfg_1510.yaml

echo "Generating PDF plots..."
"${PYTHON}" plot_imbalanced_results.py

echo "Done."
echo "Results: outputs/imbalanced/results_imbalanced.csv"
echo "Plots:   outputs/imbalanced/plots/"
