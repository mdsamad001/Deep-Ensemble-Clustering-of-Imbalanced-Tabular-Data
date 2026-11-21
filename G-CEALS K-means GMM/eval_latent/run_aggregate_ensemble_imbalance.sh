#!/usr/bin/env bash
cd "$(dirname "$0")/.."

RATIOS=(
    ratio_1.0_1.0
    ratio_1.0_2.0
    ratio_1.0_3.0
    ratio_1.0_5.0
    ratio_1.0_7.0
    ratio_1.0_10.0
    ratio_1.0_15.0
)

for RATIO in "${RATIOS[@]}"; do
    echo "========================================"
    echo "Processing: $RATIO"
    echo "========================================"
    python eval_latent/aggregate_ensemble.py \
        --scores_dir binary_class_result/${RATIO}/scores \
        --exclude_lds 12 \
        --out_dir     binary_class_result/${RATIO}/ensemble
done
