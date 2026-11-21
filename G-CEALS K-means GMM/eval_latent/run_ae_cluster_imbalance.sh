#!/usr/bin/env bash
# Run KMeans and GMM (on AE latent space) across imbalance ratios.
#
# Results saved to (project root):
#   ./other_predictions_save_pdk/ratio_{a}_{b}/   — labels (.npz + .csv)
#   ./other_results_save_pdk/ratio_{a}_{b}/        — per-run metrics (.json)
#   ./other_cluster_model_pdk/ratio_{a}_{b}/       — aggregated metrics CSV
#
# Usage:
#   bash eval_latent/run_ae_cluster_imbalance.sh
#   bash eval_latent/run_ae_cluster_imbalance.sh --device cuda:0

cd "$(dirname "$0")/.."

DATASETS=(50 151 15 1063 1480 1510 37 40994)

DEVICE=cpu
PRETRAIN_EPOCHS=1000
LATENT_DIM=10
BATCH_SIZE=256

# Allow overriding device from CLI
while [[ $# -gt 0 ]]; do
    case "$1" in
        --device) DEVICE="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# Each entry is "a b" (minority:majority)
RATIOS=("1 1" "1 2" "1 3" "1 5" "1 7" "1 10" "1 15")

echo "Device          : $DEVICE"
echo "Pretrain epochs : $PRETRAIN_EPOCHS"
echo "Latent dim      : $LATENT_DIM"
echo "Datasets        : ${DATASETS[*]}"
echo "Ratios          : ${RATIOS[*]}"
echo ""

for RATIO in "${RATIOS[@]}"; do
    read -r A B <<< "$RATIO"

    # -----------------------------------------------------------------
    # KMeans
    # -----------------------------------------------------------------
    echo "========================================"
    echo "  METHOD: KMeans  [ratio=${A}:${B}]"
    echo "========================================"
    for DS in "${DATASETS[@]}"; do
        echo "--- KMeans | dataset=$DS | ratio=${A}:${B} ---"
        python ae_cluster_pdk.py \
            --dataset         "$DS" \
            --device          "$DEVICE" \
            --pretrain_epochs "$PRETRAIN_EPOCHS" \
            --latent_dim      "$LATENT_DIM" \
            --batch_size      "$BATCH_SIZE" \
            --ratio_a         "$A" \
            --ratio_b         "$B" \
            --run_on_x
    done

    # -----------------------------------------------------------------
    # GMM
    # -----------------------------------------------------------------
    echo ""
    echo "========================================"
    echo "  METHOD: GMM  [ratio=${A}:${B}]"
    echo "========================================"
    for DS in "${DATASETS[@]}"; do
        echo "--- GMM | dataset=$DS | ratio=${A}:${B} ---"
        python ae_cluster_pdk.py \
            --dataset         "$DS" \
            --device          "$DEVICE" \
            --pretrain_epochs "$PRETRAIN_EPOCHS" \
            --latent_dim      "$LATENT_DIM" \
            --batch_size      "$BATCH_SIZE" \
            --ratio_a         "$A" \
            --ratio_b         "$B" \
            --do_gmm \
            --run_on_x
    done
    echo ""
done

echo "========================================"
echo "  All runs complete."
echo "========================================"
