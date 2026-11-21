from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from pipeline_utils import METRIC_KEYS, cfg_path, load_config


def load_metrics(results_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(results_dir.glob("*/*/*/*/metrics.json")):
        with open(path) as f:
            row = json.load(f)
        row["metrics_path"] = str(path)
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for col in ["dataset_id", "ratio_b", "model_seed", "n_samples", "runtime_sec", *METRIC_KEYS]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect standardized method outputs into master CSV/JSON files.")
    parser.add_argument("--config", default="reproducible_pipeline/config.yaml")
    parser.add_argument("--require-ok", action="store_true", help="Only include rows with status=ok in master_metrics.csv.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = cfg_path(cfg, "results")
    plots_dir = cfg_path(cfg, "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    df = load_metrics(results_dir)
    if df.empty:
        raise SystemExit(f"No metrics found under {results_dir}")

    all_path = plots_dir / "master_metrics_all_statuses.csv"
    df.to_csv(all_path, index=False)
    with open(all_path.with_suffix(".json"), "w") as f:
        json.dump(df.to_dict(orient="records"), f, indent=2)

    master = df.copy()
    if args.require_ok or "status" in master.columns:
        master = master[master.get("status", "ok").fillna("ok") == "ok"].copy()

    keep = [
        "dataset_id",
        "ratio_b",
        "ratio_label",
        "method",
        "method_display",
        "model_seed",
        "n_samples",
        "n_minority",
        "n_majority",
        "runtime_sec",
        *METRIC_KEYS,
    ]
    keep = [c for c in keep if c in master.columns]
    master = master[keep].sort_values(["dataset_id", "ratio_b", "method", "model_seed"])
    master_path = plots_dir / "master_metrics.csv"
    master.to_csv(master_path, index=False)
    with open(master_path.with_suffix(".json"), "w") as f:
        json.dump(master.to_dict(orient="records"), f, indent=2)

    summary = (
        master.groupby(["dataset_id", "method", "method_display"], dropna=False)
        .agg(
            completed_runs=("ratio_b", "count"),
            ratios=("ratio_b", lambda s: ",".join(str(int(x)) for x in sorted(s.dropna().unique()))),
            mean_runtime_sec=("runtime_sec", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(plots_dir / "completion_summary.csv", index=False)
    print(f"Wrote {master_path}")
    print(f"Wrote {all_path}")
    print(f"Wrote {plots_dir / 'completion_summary.csv'}")


if __name__ == "__main__":
    main()
