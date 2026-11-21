#!/usr/bin/env bash

ENV_NAME="${ENV_NAME:-imbalance-repro}"
VENV_DIR="${VENV_DIR:-.venv-imbalance-repro}"

activate_conda_env() {
  source "$(conda info --base)/etc/profile.d/conda.sh"
  set +u
  conda activate "$ENV_NAME"
  set -u
}

if command -v conda >/dev/null 2>&1; then
  if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    activate_conda_env
    return 0 2>/dev/null || exit 0
  fi

  echo "Conda env '$ENV_NAME' not found. Trying lightweight conda create..."
  set +e
  conda create -y -n "$ENV_NAME" python=3.10 pip
  CONDA_CREATE_STATUS=$?
  set -e

  if [ "$CONDA_CREATE_STATUS" -eq 0 ]; then
    activate_conda_env
    python -m pip install -r reproducible_pipeline/requirements.txt
    return 0 2>/dev/null || exit 0
  fi

  echo "Conda create failed or was killed. Falling back to Python venv."
fi

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r reproducible_pipeline/requirements.txt
