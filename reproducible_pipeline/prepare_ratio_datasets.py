from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder

from pipeline_utils import canonical_dir, data_seed, load_config


def select_ratio_indices(y: np.ndarray, a: int, b: int, random_state: int) -> np.ndarray:
    if a > b:
        a, b = b, a
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError(f"Expected a binary dataset, got {len(classes)} classes.")

    min_cls = classes[np.argmin(counts)]
    maj_cls = classes[np.argmax(counts)]
    min_idx = np.where(y == min_cls)[0]
    maj_idx = np.where(y == maj_cls)[0]
    p, q = len(min_idx), len(maj_idx)
    n_maj_target = int(round(p * b / a))
    if n_maj_target <= q:
        n_min_new, n_maj_new = p, n_maj_target
    else:
        n_maj_new = q
        n_min_new = min(int(round(q * a / b)), p)

    rng = np.random.default_rng(random_state)
    sel_min = rng.choice(min_idx, size=n_min_new, replace=False)
    sel_maj = rng.choice(maj_idx, size=n_maj_new, replace=False)
    selected = np.concatenate([sel_min, sel_maj])
    rng.shuffle(selected)
    return selected


def fetch_openml_frame(dataset_id: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    try:
        ds = fetch_openml(data_id=dataset_id, as_frame=True, parser="auto")
    except TypeError:
        ds = fetch_openml(data_id=dataset_id, as_frame=True)
    df = ds.data.copy()
    y = LabelEncoder().fit_transform(pd.Series(ds.target).astype("string").fillna("__missing__"))
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    cat_mask = np.array([c in cat_cols for c in df.columns], dtype=bool)
    return df, y.astype(int), cat_mask, list(df.columns)


def build_ohe(df: pd.DataFrame, cat_mask: np.ndarray) -> np.ndarray:
    df = df.copy()
    cat_cols = list(df.columns[cat_mask])
    num_cols = list(df.columns[~cat_mask])
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in cat_cols:
        df[col] = df[col].astype("string").fillna("__missing__")

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    transformer = ColumnTransformer(
        transformers=[
            ("cat", Pipeline([("ohe", encoder)]), cat_cols),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop",
    )
    X = transformer.fit_transform(df)
    X = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    return X


def build_label_encoded(df: pd.DataFrame, cat_mask: np.ndarray) -> np.ndarray:
    out = df.copy()
    for col, is_cat in zip(out.columns, cat_mask):
        if is_cat:
            out[col] = LabelEncoder().fit_transform(out[col].astype("string").fillna("__missing__"))
        else:
            vals = pd.to_numeric(out[col], errors="coerce")
            median = vals.median()
            out[col] = vals.fillna(0.0 if pd.isna(median) else median)
    X = out.to_numpy(dtype=np.float32)
    if X.shape[1] > 0:
        X = MinMaxScaler().fit_transform(X).astype(np.float32)
    return X


def build_qgrl_input(df: pd.DataFrame, cat_mask: np.ndarray) -> tuple[np.ndarray, int, int]:
    out = df.copy()
    cat_cols = list(out.columns[cat_mask])
    num_cols = list(out.columns[~cat_mask])
    for col in cat_cols:
        out[col] = pd.factorize(out[col].astype("string").fillna("__missing__"))[0]
    for col in num_cols:
        vals = pd.to_numeric(out[col], errors="coerce")
        median = vals.median()
        out[col] = vals.fillna(0.0 if pd.isna(median) else median)
    ordered = out[cat_cols + num_cols].to_numpy(dtype=np.float32)
    return ordered, len(cat_cols), len(num_cols)


def save_dataset(cfg: dict, dataset_id: int, ratio: int, overwrite: bool) -> None:
    out_dir = canonical_dir(cfg, dataset_id, ratio)
    done = out_dir / "metadata.json"
    if done.exists() and not overwrite:
        print(f"[skip] dataset={dataset_id} ratio=1:{ratio} already prepared")
        return

    df, y, cat_mask, attribute_names = fetch_openml_frame(dataset_id)
    seed = data_seed(cfg, dataset_id, ratio)
    idx = select_ratio_indices(y, 1, ratio, seed)
    df_ratio = df.iloc[idx].reset_index(drop=True)
    y_ratio = y[idx]

    X_ohe = build_ohe(df_ratio, cat_mask)
    X_label = build_label_encoded(df_ratio, cat_mask)
    X_qgrl, qgrl_nominal_features, qgrl_numeric_features = build_qgrl_input(df_ratio, cat_mask)
    classes, counts = np.unique(y_ratio, return_counts=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X_ohe.npy", X_ohe)
    np.save(out_dir / "X_label.npy", X_label)
    np.save(out_dir / "X_qgrl.npy", X_qgrl)
    np.save(out_dir / "y.npy", y_ratio.astype(int))
    np.save(out_dir / "sample_index.npy", idx.astype(int))
    pd.DataFrame(X_ohe).assign(class_=y_ratio).rename(columns={"class_": "class"}).to_csv(
        out_dir / "data_ohe.csv", index=False
    )
    pd.DataFrame(X_label).assign(class_=y_ratio).rename(columns={"class_": "class"}).to_csv(
        out_dir / "data_label.csv", index=False
    )
    metadata = {
        "dataset_id": dataset_id,
        "ratio_a": 1,
        "ratio_b": ratio,
        "data_seed": seed,
        "n_samples": int(len(y_ratio)),
        "n_minority": int(counts.min()),
        "n_majority": int(counts.max()),
        "classes": [int(c) for c in classes],
        "source_sample_indices": idx.astype(int).tolist(),
        "categorical_indicator": cat_mask.astype(bool).tolist(),
        "attribute_names": attribute_names,
        "feature_variant_ohe": "OneHotEncoder categoricals, numeric passthrough, NaN filled with 0 after transform",
        "feature_variant_label": "LabelEncoder categoricals, numeric median imputation, MinMaxScaler",
        "feature_variant_qgrl": "Categorical columns factorized first, then numeric columns with median imputation",
        "qgrl_nominal_features": qgrl_nominal_features,
        "qgrl_numeric_features": qgrl_numeric_features,
    }
    with open(done, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[ok] dataset={dataset_id} ratio=1:{ratio} n={len(y_ratio)} seed={seed}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare canonical OpenML ratio samples.")
    parser.add_argument("--config", default="reproducible_pipeline/config.yaml")
    parser.add_argument("--dataset-ids", nargs="*", type=int, default=None)
    parser.add_argument("--ratios", nargs="*", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Prepare only the first N jobs for smoke tests.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset_ids = args.dataset_ids or cfg["openml_ids"]
    ratios = args.ratios or cfg["ratios"]
    jobs = [(int(ds), int(r)) for ds in dataset_ids for r in ratios]
    if args.limit is not None:
        jobs = jobs[: args.limit]

    failed = 0
    for dataset_id, ratio in jobs:
        try:
            save_dataset(cfg, dataset_id, ratio, overwrite=args.overwrite)
        except Exception as exc:
            failed += 1
            print(f"[failed] dataset={dataset_id} ratio=1:{ratio}: {exc}", file=sys.stderr)
    if failed:
        raise SystemExit(f"{failed} dataset preparation job(s) failed")


if __name__ == "__main__":
    main()
