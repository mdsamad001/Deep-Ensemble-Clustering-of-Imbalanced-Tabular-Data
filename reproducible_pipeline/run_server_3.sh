#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

source reproducible_pipeline/activate_runtime.sh

IDS=(1050 1063 1067 1068)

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
