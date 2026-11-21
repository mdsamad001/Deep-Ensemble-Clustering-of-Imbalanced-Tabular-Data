#!/usr/bin/env bash
# Run TabCluster on 15 binary OpenML datasets × 7 imbalance ratios.
# Usage: cd run_pdk && bash run_openml_imbalanced.sh

set -euo pipefail

# OPENML_IDS=(50 151 1063 1480 1510 37 40994 1050 1067 3 31 1049 1068 1464 44)
OPENML_IDS=(15)

RATIOS=(1 2 3 5 7 10 15)

OUTPUT="results/imbalanced"
CHECKPOINT="step-10000.ckpt"

mkdir -p "$OUTPUT"

for id in "${OPENML_IDS[@]}"; do
  for ratio in "${RATIOS[@]}"; do
    seed=42
    echo "=== OpenML ${id}, ratio 1:${ratio}, seed ${seed} ==="
    python cluster.py \
      --checkpoint "$CHECKPOINT" \
      --output "$OUTPUT" \
      --data openml \
      --openml "$id" \
      --imbalance_ratio "$ratio" \
      --random_state "$seed" \
      --num_clusters 2
  done
done

echo "Done. Scores: ${OUTPUT}/scores.csv"
echo "Run: python plot_imbalance_curves.py"
