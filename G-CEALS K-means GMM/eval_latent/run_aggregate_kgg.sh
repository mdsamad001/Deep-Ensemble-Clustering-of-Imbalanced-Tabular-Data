#!/usr/bin/env bash
# Majority-vote ensemble metrics across imbalance ratios.
#   KGG = KMeans + GMM + GCEALS-EE        (default)
#   KGT = KMeans + GCEALS-EE + TabClustPFN (--method kgt, the paper's ensemble)
#
# Usage:
#   bash eval_latent/run_aggregate_kgg.sh
#   bash eval_latent/run_aggregate_kgg.sh --method kgt
#   bash eval_latent/run_aggregate_kgg.sh --method kgt --tabclust_dir ../TabClustPFN/run_pdk/results/imbalanced
#   bash eval_latent/run_aggregate_kgg.sh --skip_silhouette

cd "$(dirname "$0")/.."

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip_silhouette) EXTRA_ARGS+=(--skip_silhouette); shift ;;
        --no_predictions)  EXTRA_ARGS+=(--no_predictions); shift ;;
        --method)          EXTRA_ARGS+=(--method "$2"); shift 2 ;;
        --tabclust_dir)    EXTRA_ARGS+=(--tabclust_dir "$2"); shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

python eval_latent/aggregate_kgg.py \
    --results_dir "Combined Results" \
    "${EXTRA_ARGS[@]}"
