#!/usr/bin/env bash
# Evaluate G-CEALS across latent dimensions for a given dataset.
#
# Usage:
#   bash run_eval_latent_dims.sh
#
# Latent dims: seq <start> <step> <stop_inclusive>
#   e.g. seq 2 3 32  →  2 5 8 11 14 17 20 23 26 29 32

# Always run from the project root so imports work correctly
cd "$(dirname "$0")/.."
DATASETS=(1480 1510 37 40994 1049)

DEVICE=cuda:0

PRETRAIN_EPOCHS=10000
FINETUNE_EPOCHS=10000
L_RATE=1e-5
BATCH_SIZE=256
BATCH_SIZE_PRETRAIN=256
STOP_W_FACTOR=0.1
GAMMA=0.1

for DATASET in "${DATASETS[@]}"; do
    echo "========================================"
    echo "Running dataset: $DATASET"
    echo "========================================"
    python eval_latent/eval_latent_dims.py \
        --dataset          "$DATASET" \
        --save_file_name   "binary_class_result" \
        --device           "$DEVICE" \
        --pretrain_epochs  "$PRETRAIN_EPOCHS" \
        --finetune_epochs  "$FINETUNE_EPOCHS" \
        --l_rate           "$L_RATE" \
        --batch_size       "$BATCH_SIZE" \
        --batch_size_pretrain "$BATCH_SIZE_PRETRAIN" \
        --stop_w_factor    "$STOP_W_FACTOR" \
        --gamma            "$GAMMA"
done

for DATASET in "${DATASETS[@]}"; do
    echo "========================================"
    echo "Running dataset: $DATASET  [latent_dim=12]"
    echo "========================================"
    python eval_latent/eval_latent_dims.py \
        --dataset          "$DATASET" \
        --save_file_name   "binary_class_result" \
        --device           "$DEVICE" \
        --pretrain_epochs  "$PRETRAIN_EPOCHS" \
        --finetune_epochs  "$FINETUNE_EPOCHS" \
        --l_rate           "$L_RATE" \
        --batch_size       "$BATCH_SIZE" \
        --batch_size_pretrain "$BATCH_SIZE_PRETRAIN" \
        --stop_w_factor    "$STOP_W_FACTOR" \
        --gamma            "$GAMMA" \
        --latent_dims      12
done
