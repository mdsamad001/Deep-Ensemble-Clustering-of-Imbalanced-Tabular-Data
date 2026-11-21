"""
aggregate_ensemble.py
---------------------
Aggregates per-latent-dim cluster CSV files (clusters_{dataset_id}_ld*.csv)
into ensemble predictions and computes clustering metrics.

Label-flip correction (binary class)
    Before aggregating, each LD file is checked independently.
    If more samples match y_true with flipped labels (0↔1) than without,
    y_pred is flipped and soft_0 ↔ soft_1 are swapped so all LDs are
    aligned to the same orientation before averaging.

Ensemble strategies
    soft  – average soft_k probabilities across all kept LD files, then argmax
    hard  – average y_pred (after flip correction) across all kept LD files, then round

Usage (CLI):
    python aggregate_ensemble.py --scores_dir binary_class_result/scores
    python aggregate_ensemble.py --scores_dir binary_class_result/scores --exclude_lds 12 15
    python aggregate_ensemble.py --scores_dir binary_class_result/scores --dataset_ids 1480 1510
    python aggregate_ensemble.py --scores_dir binary_class_result/scores --no_flip
"""

import argparse
import re
import sys
import os
from collections import defaultdict
from pathlib import Path
from functools import partial

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------------------
# Metrics helpers (self-contained, mirrors utils/metrics.py)
# ---------------------------------------------------------------------------

def _linear_assignment(cost_matrix: np.ndarray) -> np.ndarray:
    """Wrapper: try lap first (faster), fall back to scipy."""
    try:
        import lap
        _, x, y = lap.lapjv(cost_matrix, extend_cost=True)
        return np.array([[y[i], i] for i in x if i >= 0])
    except ImportError:
        x, y = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(x, y)))


def clustering_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Clustering accuracy via optimal label assignment (Hungarian)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for p, t in zip(y_pred, y_true):
        w[p, t] += 1
    ind = _linear_assignment(w.max() - w)
    return float(sum(w[i, j] for i, j in ind) / len(y_true))


def purity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    contingency = np.zeros((y_pred.max() + 1, y_true.max() + 1), dtype=int)
    for p, t in zip(y_pred, y_true):
        contingency[p, t] += 1
    return float(contingency.max(axis=1).sum() / len(y_true))


def safe_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Silhouette score; returns NaN when fewer than 2 distinct clusters."""
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan")
    try:
        return float(silhouette_score(X, labels, random_state=42))
    except Exception as exc:
        print(f"[safe_silhouette] {exc}", file=sys.stderr)
        return float("nan")


_nmi = partial(normalized_mutual_info_score, average_method="arithmetic")


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    embedding: np.ndarray,
) -> dict:
    """Return acc, nmi, ari, purity, sil_score for a prediction vector."""
    return {
        "acc":       clustering_acc(y_true, y_pred),
        "nmi":       float(_nmi(y_true, y_pred)),
        "ari":       float(adjusted_rand_score(y_true, y_pred)),
        "purity":    purity_score(y_true, y_pred),
        "sil_score": safe_silhouette(embedding, y_pred),
    }


# ---------------------------------------------------------------------------
# Label-flip correction (binary class)
# ---------------------------------------------------------------------------

def flip_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """
    For a binary-class cluster DataFrame, check whether flipping predicted
    labels (0 ↔ 1) yields more matches against y_true.  If yes, apply the
    flip in-place on a copy:
        • y_pred  : 0 → 1, 1 → 0
        • soft_k  : soft_0 ↔ soft_1  (swap probability columns)

    Works for any number of soft columns as long as there are exactly 2
    classes (soft_0 and soft_1).  For >2 classes the DataFrame is returned
    unchanged (no flip applied).

    Returns
    -------
    (df_out, was_flipped)
    """
    y_true = df["y_true"].values
    y_pred = df["y_pred"].values

    soft_cols = sorted([c for c in df.columns if c.startswith("soft_")])
    if len(soft_cols) != 2:
        return df, False

    matches_orig  = int((y_pred == y_true).sum())
    matches_flip  = int((1 - y_pred == y_true).sum())

    if matches_flip <= matches_orig:
        return df, False

    df_out = df.copy()
    df_out["y_pred"] = 1 - y_pred
    # swap soft_0 ↔ soft_1
    df_out[soft_cols[0]], df_out[soft_cols[1]] = (
        df[soft_cols[1]].values,
        df[soft_cols[0]].values,
    )
    return df_out, True


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

_CLUSTER_PATTERN = re.compile(r"clusters_(\d+)_ld(\d+)\.csv$")


def discover_files(scores_dir: str | Path) -> dict[str, list[tuple[int, Path]]]:
    """
    Scan *scores_dir* for `clusters_{dataset_id}_ld{n}.csv` files.

    Returns
    -------
    dict mapping dataset_id (str) → sorted list of (ld_value, filepath) tuples
    """
    scores_dir = Path(scores_dir)
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for f in sorted(scores_dir.glob("clusters_*_ld*.csv")):
        m = _CLUSTER_PATTERN.search(f.name)
        if m:
            dataset_id, ld = m.group(1), int(m.group(2))
            groups[dataset_id].append((ld, f))
    for key in groups:
        groups[key].sort(key=lambda t: t[0])
    return dict(groups)


# ---------------------------------------------------------------------------
# Loading & filtering
# ---------------------------------------------------------------------------

def load_ld_files(
    ld_files: list[tuple[int, Path]],
    exclude_lds: list[int] | None = None,
    apply_flip: bool = True,
) -> list[tuple[int, pd.DataFrame]]:
    """
    Load CSV files for a dataset, skipping any LD in *exclude_lds*.
    Optionally applies label-flip correction per file (binary class only).

    Parameters
    ----------
    ld_files    : sorted list of (ld_value, filepath)
    exclude_lds : LD values to skip (default: [12])
    apply_flip  : if True, flip y_pred / soft columns when flipping improves
                  match count against y_true (default: True)

    Returns
    -------
    List of (ld_value, DataFrame) for the kept files.
    """
    if exclude_lds is None:
        exclude_lds = [12]
    kept = []
    for ld, path in ld_files:
        if ld in exclude_lds:
            print(f"  [skip] ld={ld} ({path.name})")
            continue
        df = pd.read_csv(path)
        if apply_flip:
            df, flipped = flip_labels(df)
            flip_tag = " [FLIPPED]" if flipped else ""
        else:
            flip_tag = ""
        kept.append((ld, df))
        print(f"  [load] ld={ld}  shape={df.shape}{flip_tag}  ({path.name})")
    return kept


# ---------------------------------------------------------------------------
# Ensemble computation
# ---------------------------------------------------------------------------

def build_ensemble(loaded: list[tuple[int, pd.DataFrame]]) -> pd.DataFrame:
    """
    Compute soft-avg and hard-avg ensemble predictions from loaded LD DataFrames.

    Soft ensemble  : average all soft_k columns across LDs → argmax
    Hard ensemble  : average y_pred (hard labels) across LDs → round → int

    Returns a DataFrame with columns:
        y_true,
        ensemble_soft  – argmax of averaged soft probabilities
        ensemble_hard  – rounded average of hard y_pred labels
        avg_hard       – raw float average of y_pred across LDs (before rounding)
        avg_soft_0, avg_soft_1, ...  – averaged soft probabilities per class
    """
    if not loaded:
        raise ValueError("No LD files remain after filtering — nothing to ensemble.")

    base_df = loaded[0][1]
    y_true = base_df["y_true"].values

    # Identify soft columns from first file
    soft_cols = [c for c in base_df.columns if c.startswith("soft_")]

    # Stack arrays: shape (n_ld, n_samples, n_soft_cols)
    soft_stack = np.stack(
        [df[soft_cols].values for _, df in loaded], axis=0
    )  # (n_ld, n, k)
    hard_stack = np.stack(
        [df["y_pred"].values for _, df in loaded], axis=0
    )  # (n_ld, n)

    avg_soft = soft_stack.mean(axis=0)   # (n, k)
    avg_hard = hard_stack.mean(axis=0)   # (n,)  raw float average

    ensemble_soft = avg_soft.argmax(axis=1).astype(int)
    ensemble_hard = np.round(avg_hard).astype(int)

    result = pd.DataFrame({"y_true": y_true})
    result["ensemble_soft"] = ensemble_soft
    result["ensemble_hard"] = ensemble_hard
    result["avg_hard"] = avg_hard                        # raw pre-rounding average
    for i, col in enumerate(soft_cols):
        result[f"avg_{col}"] = avg_soft[:, i]

    return result


# ---------------------------------------------------------------------------
# Metrics aggregation per dataset
# ---------------------------------------------------------------------------

def aggregate_dataset(
    scores_dir: str | Path,
    dataset_id: str,
    ld_files: list[tuple[int, Path]],
    exclude_lds: list[int] | None = None,
    out_dir: str | Path | None = None,
    apply_flip: bool = True,
) -> dict:
    """
    Aggregate one dataset's LD files into ensemble predictions + metrics.

    Saves
    -----
    ensemble_{dataset_id}.csv   → per-sample predictions in *out_dir* (or *scores_dir*)

    Returns
    -------
    Metrics dict (flat, with soft_* and hard_* prefixes).
    """
    print(f"\n=== dataset_id={dataset_id} ===")
    loaded = load_ld_files(ld_files, exclude_lds=exclude_lds, apply_flip=apply_flip)

    if not loaded:
        print(f"  [warn] No files remaining for dataset {dataset_id}. Skipping.")
        return {}

    ensemble_df = build_ensemble(loaded)
    y_true = ensemble_df["y_true"].values
    soft_pred = ensemble_df["ensemble_soft"].values
    hard_pred = ensemble_df["ensemble_hard"].values

    # Use averaged soft probabilities as embedding for silhouette
    avg_soft_cols = [c for c in ensemble_df.columns if c.startswith("avg_soft_")]
    embedding = ensemble_df[avg_soft_cols].values

    soft_metrics = compute_metrics(y_true, soft_pred, embedding)
    hard_metrics = compute_metrics(y_true, hard_pred, embedding)

    print(f"  [soft] {soft_metrics}")
    print(f"  [hard] {hard_metrics}")

    # Save predictions CSV
    out_dir = Path(out_dir) if out_dir else Path(scores_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"ensemble_{dataset_id}.csv"
    ensemble_df.to_csv(pred_path, index=False)
    print(f"  Predictions saved → {pred_path}")

    metrics_row = {"dataset_id": dataset_id}
    for k, v in soft_metrics.items():
        metrics_row[f"soft_{k}"] = v
    for k, v in hard_metrics.items():
        metrics_row[f"hard_{k}"] = v
    metrics_row["n_lds_used"] = len(loaded)
    metrics_row["lds_used"] = ",".join(str(ld) for ld, _ in loaded)

    return metrics_row


# ---------------------------------------------------------------------------
# Top-level: aggregate all datasets
# ---------------------------------------------------------------------------

def aggregate_all(
    scores_dir: str | Path,
    exclude_lds: list[int] | None = None,
    dataset_ids: list[str] | None = None,
    out_dir: str | Path | None = None,
    metrics_filename: str = "ensemble_metrics.csv",
    apply_flip: bool = True,
) -> pd.DataFrame:
    """
    Discover and aggregate all `clusters_{dataset_id}_ld*.csv` files.

    Parameters
    ----------
    scores_dir       : directory containing the cluster CSV files
    exclude_lds      : LD values to exclude (default: [12])
    dataset_ids      : restrict to these dataset IDs; None → all discovered
    out_dir          : where to write outputs (default: same as scores_dir)
    metrics_filename : name for the summary metrics CSV
    apply_flip       : flip binary labels per LD file when it improves match
                       count against y_true (default: True)

    Returns
    -------
    DataFrame with one row per dataset and metrics for both ensemble strategies.
    """
    if exclude_lds is None:
        exclude_lds = [12]

    scores_dir = Path(scores_dir)
    out_dir = Path(out_dir) if out_dir else scores_dir

    all_groups = discover_files(scores_dir)
    if not all_groups:
        print(f"[warn] No cluster CSV files found in {scores_dir}")
        return pd.DataFrame()

    if dataset_ids:
        dataset_ids_str = [str(d) for d in dataset_ids]
        missing = set(dataset_ids_str) - set(all_groups.keys())
        if missing:
            print(f"[warn] Requested dataset IDs not found: {missing}")
        all_groups = {k: v for k, v in all_groups.items() if k in dataset_ids_str}

    print(f"\nFound {len(all_groups)} dataset(s): {sorted(all_groups.keys())}")
    print(f"Excluding LD values: {exclude_lds}")
    print(f"Label-flip correction: {'enabled' if apply_flip else 'disabled'}")

    rows = []
    for dataset_id, ld_files in sorted(all_groups.items()):
        row = aggregate_dataset(
            scores_dir=scores_dir,
            dataset_id=dataset_id,
            ld_files=ld_files,
            exclude_lds=exclude_lds,
            out_dir=out_dir,
            apply_flip=apply_flip,
        )
        if row:
            rows.append(row)

    if not rows:
        print("[warn] No metrics produced.")
        return pd.DataFrame()

    metrics_df = pd.DataFrame(rows)
    metrics_path = out_dir / metrics_filename
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nSummary metrics saved → {metrics_path}")
    print(metrics_df.to_string(index=False))
    return metrics_df


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ensemble aggregation of per-LD cluster CSVs"
    )
    parser.add_argument(
        "--scores_dir",
        default="binary_class_result/scores",
        help="Directory containing clusters_*_ld*.csv files",
    )
    parser.add_argument(
        "--exclude_lds",
        nargs="+",
        type=int,
        default=[12],
        help="LD values to exclude from the ensemble (default: 12)",
    )
    parser.add_argument(
        "--dataset_ids",
        nargs="+",
        default=None,
        help="Restrict to specific dataset IDs (default: all discovered)",
    )
    parser.add_argument(
        "--out_dir",
        default=None,
        help="Output directory for ensemble CSVs (default: same as scores_dir)",
    )
    parser.add_argument(
        "--metrics_filename",
        default="ensemble_metrics.csv",
        help="Filename for the summary metrics CSV",
    )
    parser.add_argument(
        "--no_flip",
        action="store_true",
        default=False,
        help="Disable per-LD label-flip correction (enabled by default)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    aggregate_all(
        scores_dir=args.scores_dir,
        exclude_lds=args.exclude_lds,
        dataset_ids=args.dataset_ids,
        out_dir=args.out_dir,
        metrics_filename=args.metrics_filename,
        apply_flip=not args.no_flip,
    )
