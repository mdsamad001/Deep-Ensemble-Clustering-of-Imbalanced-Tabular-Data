#!/usr/bin/env bash
# Evaluate G-CEALS across latent dimensions with class-imbalance ratio sweep.
#
# Usage:
#   bash eval_latent/run_eval_imbalance.sh
#
# For each dataset × ratio combination, runs eval_latent_dims.py with
# --ratio_a / --ratio_b so the dataset is subsampled to the requested
# minority:majority ratio before clustering.
# Results land in: binary_class_result/ratio_{a}_{b}/scores/

# Always run from the project root so imports work correctly
cd "$(dirname "$0")/.."

# DATASETS=(1480 1510 37 40994 1049)
# DATASETS=(1050 1067 3 31 1049 1068 1464 44 50 151 1485 1063 1480 1510 37 40994)
DATASETS=(1510 40994) # 37 done

DEVICE=cuda:0

PRETRAIN_EPOCHS=10000
FINETUNE_EPOCHS=10000
L_RATE=1e-5
BATCH_SIZE=256
BATCH_SIZE_PRETRAIN=256
STOP_W_FACTOR=0.1
GAMMA=0.1

# Each entry is "a b" (minority:majority)
RATIOS=("1 1" "1 2" "1 3" "1 5" "1 7" "1 10" "1 15")

for RATIO in "${RATIOS[@]}"; do
    read -r A B <<< "$RATIO"
    for DATASET in "${DATASETS[@]}"; do
        echo "========================================"
        echo "Running dataset: $DATASET  [ratio=${A}:${B}]"
        echo "========================================"
        python eval_latent/eval_latent_dims.py \
            --dataset             "$DATASET" \
            --save_file_name      "binary_class_result" \
            --device              "$DEVICE" \
            --pretrain_epochs     "$PRETRAIN_EPOCHS" \
            --finetune_epochs     "$FINETUNE_EPOCHS" \
            --l_rate              "$L_RATE" \
            --batch_size          "$BATCH_SIZE" \
            --batch_size_pretrain "$BATCH_SIZE_PRETRAIN" \
            --stop_w_factor       "$STOP_W_FACTOR" \
            --gamma               "$GAMMA" \
            --ratio_a             "$A" \
            --ratio_b             "$B"
    done
done
