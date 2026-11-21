#!/usr/bin/env bash
# Run KMeans and GMM (on AE latent space) for all binary-class datasets.
#
# Results saved to (project root):
#   ./other_predictions_save_pdk/   — y_true / y_pred labels (.npz + .csv)
#   ./other_results_save_pdk/       — per-run metrics (.json)
#   ./other_cluster_model_pdk/      — aggregated metrics CSV
#
# Usage:
#   bash eval_latent/run_ae_cluster.sh
#   bash eval_latent/run_ae_cluster.sh --device cuda:0

# Always run from the project root so imports resolve correctly
cd "$(dirname "$0")/.."

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATASETS=(1050 1067 3 31 1049 1068 1464 44 50 151 1485 1063 1480 1510 37 40994)

DEVICE=cpu
PRETRAIN_EPOCHS=1000
LATENT_DIM=10
BATCH_SIZE=256

# Allow overriding device from CLI: bash run_ae_cluster.sh --device cuda:0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --device) DEVICE="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

echo "Device          : $DEVICE"
echo "Pretrain epochs : $PRETRAIN_EPOCHS"
echo "Latent dim      : $LATENT_DIM"
echo "Datasets        : ${DATASETS[*]}"
echo ""

# ---------------------------------------------------------------------------
# KMeans (AE latent space)
# ---------------------------------------------------------------------------
echo "========================================"
echo "  METHOD: KMeans on z (AE latent space)"
echo "========================================"
for DS in "${DATASETS[@]}"; do
    echo ""
    echo "--- KMeans | dataset=$DS ---"
    python ae_cluster_pdk.py \
        --dataset        "$DS" \
        --device         "$DEVICE" \
        --pretrain_epochs "$PRETRAIN_EPOCHS" \
        --latent_dim     "$LATENT_DIM" \
        --batch_size     "$BATCH_SIZE"
done

# ---------------------------------------------------------------------------
# GMM (AE latent space)
# ---------------------------------------------------------------------------
echo ""
echo "========================================"
echo "  METHOD: GMM on z (AE latent space)"
echo "========================================"
for DS in "${DATASETS[@]}"; do
    echo ""
    echo "--- GMM | dataset=$DS ---"
    python ae_cluster_pdk.py \
        --dataset        "$DS" \
        --device         "$DEVICE" \
        --pretrain_epochs "$PRETRAIN_EPOCHS" \
        --latent_dim     "$LATENT_DIM" \
        --batch_size     "$BATCH_SIZE" \
        --do_gmm
done

echo ""
echo "========================================"
echo "  All runs complete."
echo "  Results in: binary_class_other_method_results/"
echo "========================================"
