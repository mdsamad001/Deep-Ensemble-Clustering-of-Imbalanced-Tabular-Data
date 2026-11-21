from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from pipeline_utils import _standardize_if_available, cfg_path, load_canonical, load_config, safe_silhouette


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill missing silhouette values from saved predictions.")
    parser.add_argument("--config", default="reproducible_pipeline/config.yaml")
    parser.add_argument("--dataset-ids", nargs="*", type=int, default=None)
    parser.add_argument("--methods", nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = cfg_path(cfg, "results")
    updated = 0
    for metrics_path in sorted(results_dir.glob("*/*/*/*/metrics.json")):
        with open(metrics_path) as f:
            metrics = json.load(f)
        if args.dataset_ids and int(metrics.get("dataset_id", -1)) not in args.dataset_ids:
            continue
        if args.methods and metrics.get("method") not in args.methods:
            continue
        current = metrics.get("silhouette")
        if current not in ("", None) and not (isinstance(current, float) and np.isnan(current)):
            continue
        pred_path = metrics_path.with_name("predictions.csv")
        if not pred_path.exists():
            continue
        preds = pd.read_csv(pred_path)
        dataset_id = int(metrics["dataset_id"])
        ratio = int(metrics["ratio_b"])
        X, _y, _sample_index, _meta = load_canonical(cfg, dataset_id, ratio, variant="ohe")
        X_scaled = _standardize_if_available(X)
        metrics["silhouette"] = safe_silhouette(X_scaled, preds["y_pred"].to_numpy(dtype=int))
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        pd.DataFrame([metrics]).to_csv(metrics_path.with_suffix(".csv"), index=False)
        updated += 1
        print(f"Updated {metrics_path}: silhouette={metrics['silhouette']}")
    print(f"Updated {updated} file(s).")


if __name__ == "__main__":
    main()
