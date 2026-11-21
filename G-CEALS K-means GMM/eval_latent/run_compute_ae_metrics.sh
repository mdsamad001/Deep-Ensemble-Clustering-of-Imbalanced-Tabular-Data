#!/usr/bin/env bash
# Compute KMeans-X and GMM-X metrics from saved label files in Combined Results.
#
# Usage:
#   bash eval_latent/run_compute_ae_metrics.sh
#   bash eval_latent/run_compute_ae_metrics.sh --skip_silhouette

cd "$(dirname "$0")/.."

python eval_latent/compute_ae_metrics.py \
    --results_dir "Combined Results" \
    "$@"
