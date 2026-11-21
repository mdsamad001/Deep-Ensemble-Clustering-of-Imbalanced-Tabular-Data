from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


ROOT = Path(__file__).resolve().parents[1]


METHOD_DISPLAY = {
    "kmeans": "K-means",
    "gmm": "GMM",
    "gceals": "GCEALS",
    "kgg": "KGG",
    "idc": "IDC",
    "tabclustpfn": "TabClustPFN",
    "soft_silhouette": "Soft-Silhouette",
    "qgrl": "QGRL",
}

METRIC_KEYS = ["acc", "nmi", "ari", "purity", "silhouette"]
PLOT_METRICS = ["acc", "nmi", "ari", "silhouette"]


def load_config(path: str | Path = "reproducible_pipeline/config.yaml") -> dict[str, Any]:
    path = resolve_path(path)
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required. Install it or use the provided env.yml.") from exc
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def cfg_path(cfg: dict[str, Any], key: str) -> Path:
    return resolve_path(cfg["paths"][key])


def ratio_label(ratio: int | float) -> str:
    r = int(ratio) if float(ratio).is_integer() else ratio
    return f"1:{r}"


def data_seed(cfg: dict[str, Any], dataset_id: int, ratio: int) -> int:
    # Every dataset/ratio uses the same sampling seed (base_seed = 42).
    return int(cfg["base_seed"])


def canonical_dir(cfg: dict[str, Any], dataset_id: int, ratio: int) -> Path:
    return cfg_path(cfg, "canonical_data") / f"dataset_{dataset_id}" / f"ratio_1_{ratio}"


def method_run_dir(cfg: dict[str, Any], method: str, dataset_id: int, ratio: int, seed: int = 0) -> Path:
    return (
        cfg_path(cfg, "results")
        / method
        / f"dataset_{dataset_id}"
        / f"ratio_1_{ratio}"
        / f"seed_{seed}"
    )


def load_canonical(cfg: dict[str, Any], dataset_id: int, ratio: int, variant: str = "ohe") -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    d = canonical_dir(cfg, dataset_id, ratio)
    x_names = {
        "ohe": "X_ohe.npy",
        "label": "X_label.npy",
        "qgrl": "X_qgrl.npy",
    }
    x_name = x_names[variant]
    X = np.load(d / x_name, allow_pickle=False)
    y = np.load(d / "y.npy", allow_pickle=False)
    sample_index = np.load(d / "sample_index.npy", allow_pickle=False)
    with open(d / "metadata.json") as f:
        meta = json.load(f)
    return X, y, sample_index, meta


def write_dataframe_csv_json(df: pd.DataFrame, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    rows = df.to_dict(orient="records")
    with open(csv_path.with_suffix(".json"), "w") as f:
        json.dump(rows, f, indent=2)


def write_metrics_and_predictions(
    cfg: dict[str, Any],
    method: str,
    dataset_id: int,
    ratio: int,
    seed: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_index: np.ndarray,
    runtime_sec: float,
    X_for_silhouette: np.ndarray | None = None,
    extra_metrics: dict[str, Any] | None = None,
    extra_predictions: dict[str, Any] | None = None,
    status: str = "ok",
    error: str = "",
) -> dict[str, Any]:
    out_dir = method_run_dir(cfg, method, dataset_id, ratio, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    metrics = compute_metrics(y_true, y_pred, X_for_silhouette)
    meta = {
        "method": method,
        "method_display": METHOD_DISPLAY.get(method, method),
        "dataset_id": int(dataset_id),
        "ratio_a": 1,
        "ratio_b": int(ratio),
        "ratio_label": ratio_label(ratio),
        "data_seed": data_seed(cfg, dataset_id, ratio),
        "model_seed": int(seed),
        "n_samples": int(len(y_true)),
        "n_minority": int(np.min(np.unique(y_true, return_counts=True)[1])),
        "n_majority": int(np.max(np.unique(y_true, return_counts=True)[1])),
        "runtime_sec": float(runtime_sec),
        "status": status,
        "error": error,
        **metrics,
    }
    if extra_metrics:
        meta.update(extra_metrics)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(meta, f, indent=2)
    pd.DataFrame([meta]).to_csv(out_dir / "metrics.csv", index=False)

    pred_df = pd.DataFrame({
        "sample_index": sample_index,
        "y_true": y_true,
        "y_pred": y_pred,
    })
    if extra_predictions:
        for key, values in extra_predictions.items():
            pred_df[key] = values
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    return meta


def write_failed_result(
    cfg: dict[str, Any],
    method: str,
    dataset_id: int,
    ratio: int,
    seed: int,
    error: str,
    runtime_sec: float = 0.0,
) -> None:
    out_dir = method_run_dir(cfg, method, dataset_id, ratio, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    row = {
        "method": method,
        "method_display": METHOD_DISPLAY.get(method, method),
        "dataset_id": int(dataset_id),
        "ratio_a": 1,
        "ratio_b": int(ratio),
        "ratio_label": ratio_label(ratio),
        "data_seed": data_seed(cfg, dataset_id, ratio),
        "model_seed": int(seed),
        "runtime_sec": float(runtime_sec),
        "status": "failed",
        "error": error,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(row, f, indent=2)
    pd.DataFrame([row]).to_csv(out_dir / "metrics.csv", index=False)


def clustering_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    D = int(max(y_pred.max(), y_true.max()) + 1)
    w = np.zeros((D, D), dtype=np.int64)
    for pred, true in zip(y_pred, y_true):
        w[pred, true] += 1
    rows, cols = linear_sum_assignment(w.max() - w)
    return float(w[rows, cols].sum() / len(y_true))


def purity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    contingency = np.zeros((y_pred.max() + 1, y_true.max() + 1), dtype=int)
    for pred, true in zip(y_pred, y_true):
        contingency[pred, true] += 1
    return float(contingency.max(axis=1).sum() / len(y_true))


def safe_silhouette(X: np.ndarray | None, labels: np.ndarray) -> float:
    if X is None:
        return float("nan")
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(labels):
        return float("nan")
    try:
        return float(silhouette_score(X, labels))
    except Exception:
        return float("nan")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, X_for_silhouette: np.ndarray | None = None) -> dict[str, float]:
    return {
        "acc": clustering_acc(y_true, y_pred),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic")),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "purity": purity_score(y_true, y_pred),
        "silhouette": safe_silhouette(X_for_silhouette, y_pred),
    }


def _standardize_if_available(X: np.ndarray) -> np.ndarray:
    from sklearn import preprocessing

    frame = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return preprocessing.StandardScaler().fit_transform(frame.to_numpy(dtype=float))


def run_command(cmd: list[str], cwd: Path, dry_run: bool = False, env: dict[str, str] | None = None) -> int:
    printable = " ".join(str(x) for x in cmd)
    print(f"[cmd] ({cwd}) {printable}")
    if dry_run:
        return 0
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(cmd, cwd=str(cwd), env=merged_env)
    return int(proc.returncode)


def append_failure_log(cfg: dict[str, Any], row: dict[str, Any]) -> None:
    path = cfg_path(cfg, "results") / "failures.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


class Timer:
    def __enter__(self) -> "Timer":
        self.start = time.time()
        return self

    def __exit__(self, *_args: object) -> None:
        self.elapsed = time.time() - self.start
