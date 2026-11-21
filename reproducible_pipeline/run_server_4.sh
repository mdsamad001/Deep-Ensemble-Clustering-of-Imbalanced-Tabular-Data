#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

ENV_NAME="imbalance-repro"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda env create -f reproducible_pipeline/env.yml
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
set +u
conda activate "$ENV_NAME"
set -u

IDS=(1464 1480 1510 40994)

python reproducible_pipeline/prepare_ratio_datasets.py --dataset-ids "${IDS[@]}"
python reproducible_pipeline/run_all.py --dataset-ids "${IDS[@]}" --methods kmeans gmm
python reproducible_pipeline/run_all.py --dataset-ids "${IDS[@]}" --methods gceals
python reproducible_pipeline/run_all.py --dataset-ids "${IDS[@]}" --methods kgg
python reproducible_pipeline/run_all.py --dataset-ids "${IDS[@]}" --methods tabclustpfn
python reproducible_pipeline/run_all.py --dataset-ids "${IDS[@]}" --methods idc
python reproducible_pipeline/run_all.py --dataset-ids "${IDS[@]}" --methods soft_silhouette
python reproducible_pipeline/run_all.py --dataset-ids "${IDS[@]}" --methods qgrl --continue-on-error || true
python reproducible_pipeline/repair_missing_silhouette.py --dataset-ids "${IDS[@]}"
python reproducible_pipeline/collect_results.py
