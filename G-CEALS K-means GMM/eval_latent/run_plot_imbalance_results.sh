#!/usr/bin/env bash
cd "$(dirname "$0")/.."

python eval_latent/plot_imbalance_results.py \
    --results_dir binary_class_result
