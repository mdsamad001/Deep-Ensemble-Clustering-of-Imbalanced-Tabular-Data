"""
aggregate_kgg.py
----------------
Majority-vote cluster ensembles over three methods' binary labels, with
clustering metrics.

    KGG = K-means + GMM        + GCEALS-EE   (--method kgg, default)
    KGT = K-means + GCEALS-EE  + TabClustPFN (--method kgt, the paper's ensemble)

Label alignment (binary): the second and third methods are flipped to best
match K-means (the reference) before averaging, following avg_rank.ipynb.

Expected input layout (default: Combined Results/):

    <results_dir>/
        ratio_1.0_1.0/
            other_predictions_save_pdk/kmeans-x_{id}_labels.csv
            other_predictions_save_pdk/gmm-x_{id}_labels.csv          (KGG)
            binary_class_result/ensemble/ensemble_{id}.csv
            tabclustpfn/results_label_openml_{id}_ratio_{b}.csv        (KGT)
        ...

TabClustPFN label files are what TabClustPFN/run_pdk/cluster.py writes to
its --output folder (run_openml_imbalanced.sh -> results/imbalanced/). Either
copy them into <ratio_dir>/tabclustpfn/, or point --tabclust_dir at that
output folder directly (one flat folder; the ratio is read from the filename).

Outputs (default: <results_dir>/<method>/):

    <method>/ratio_1.0_1.0/<method>_metrics.csv
    <method>/ratio_1.0_1.0/predictions/<method>_{id}.csv   (optional detail)
    <method>/<method>_metrics_all.csv

Usage (run from the G-CEALS K-means GMM folder):
    python eval_latent/aggregate_kgg.py
    python eval_latent/aggregate_kgg.py --method kgt
    python eval_latent/aggregate_kgg.py --method kgt \
        --tabclust_dir ../TabClustPFN/run_pdk/results/imbalanced
    python eval_latent/aggregate_kgg.py --skip_silhouette
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.metrics import acc, safe_silhouette
from utils.openml import get_data, make_synthetic_ratio

_RATIO_DIR_RE = re.compile(r'ratio_([\d.]+)_([\d.]+)')
_KMEANS_RE = re.compile(r'^kmeans-x_(\d+)_labels\.csv$')

_nmi = partial(normalized_mutual_info_score, average_method='arithmetic')

# Members of each ensemble, in vote order. The first one is the alignment
# reference and is also where the true labels come from.
METHODS = {
    'kgg': ('kmeans', 'gmm', 'gceals'),
    'kgt': ('kmeans', 'gceals', 'tabclustpfn'),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt(x: float) -> str:
    return str(int(x)) if x == int(x) else str(x)


def parse_ratio_tag(dirname: str) -> tuple[float, float, str] | None:
    m = _RATIO_DIR_RE.fullmatch(dirname)
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(2))
    return a, b, f'{_fmt(a)}:{_fmt(b)}'


def align_labels(ref: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Flip binary labels if flipping improves agreement with ref."""
    labels = np.asarray(labels)
    ref = np.asarray(ref)
    if len(np.unique(labels)) > 2:
        return labels
    if int((labels == ref).sum()) >= int(((1 - labels) == ref).sum()):
        return labels
    return 1 - labels


def purity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    contingency = np.zeros((y_pred.max() + 1, y_true.max() + 1), dtype=int)
    for p, t in zip(y_pred, y_true):
        contingency[p, t] += 1
    return float(contingency.max(axis=1).sum() / len(y_true))


def load_X(dataset_id: int, ratio_a: float, ratio_b: float) -> np.ndarray:
    """Scaled OpenML features, subsampled to match the imbalance ratio."""
    X_raw, y = get_data(dataset_id)
    X = preprocessing.StandardScaler().fit_transform(np.asarray(X_raw, dtype=float))
    X, _ = make_synthetic_ratio(X, y, ratio_a, ratio_b, random_state=42)
    return X


def discover_datasets(predictions_dir: Path) -> list[str]:
    if not predictions_dir.is_dir():
        return []
    return sorted({
        m.group(1)
        for p in predictions_dir.glob('kmeans-x_*_labels.csv')
        if (m := _KMEANS_RE.match(p.name))
    })


def label_paths(
    ratio_dir: Path,
    dataset_id: str,
    ratio_b: float,
    members: tuple[str, ...],
    tabclust_dir: Path | None,
) -> dict[str, Path]:
    tc_dir = tabclust_dir if tabclust_dir is not None else ratio_dir / 'tabclustpfn'
    all_paths = {
        'kmeans':      ratio_dir / 'other_predictions_save_pdk' / f'kmeans-x_{dataset_id}_labels.csv',
        'gmm':         ratio_dir / 'other_predictions_save_pdk' / f'gmm-x_{dataset_id}_labels.csv',
        'gceals':      ratio_dir / 'binary_class_result' / 'ensemble' / f'ensemble_{dataset_id}.csv',
        'tabclustpfn': tc_dir / f'results_label_openml_{dataset_id}_ratio_{_fmt(ratio_b)}.csv',
    }
    return {m: all_paths[m] for m in members}


def _read_member(name: str, path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (y_pred, y_true or None) for one member's label file."""
    df = pd.read_csv(path)
    if name in ('kmeans', 'gmm'):
        return df['y_pred'].values.astype(int), df['y_actual'].values.astype(int)
    if name == 'gceals':
        return df['ensemble_hard'].values.astype(int), None
    if name == 'tabclustpfn':
        y_true = df['true_label'].values.astype(int) if 'true_label' in df else None
        return df['cluster_label'].values.astype(int), y_true
    raise ValueError(f'Unknown member: {name}')


def load_labels(paths: dict[str, Path]) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
    """Load (y_true, {member: y_pred}). Returns None if anything is unusable."""
    missing = [f'{k} ({p})' for k, p in paths.items() if not p.exists()]
    if missing:
        print(f'  [warn] missing label file(s): {", ".join(missing)}')
        return None

    preds: dict[str, np.ndarray] = {}
    y_true = None
    for name, path in paths.items():
        y_pred, y_member_true = _read_member(name, path)
        if y_true is None:
            # The first member (K-means) carries the reference true labels.
            y_true = y_member_true
        elif y_member_true is not None and len(y_member_true) == len(y_true):
            # Sanity-check that rows refer to the same samples in the same order.
            if not (np.array_equal(y_member_true, y_true)
                    or np.array_equal(1 - y_member_true, y_true)):
                print(f'  [warn] {name}: true labels do not match K-means rows '
                      f'(different sample order?)')
                return None
        preds[name] = y_pred

    n = len(y_true)
    lengths = {k: len(v) for k, v in preds.items()}
    if any(L != n for L in lengths.values()):
        print(f'  [warn] row count mismatch: {lengths}')
        return None

    non_binary = [k for k, v in preds.items() if len(np.unique(v)) > 2]
    if non_binary:
        print(f'  [warn] non-binary predictions from {non_binary}; '
              f'majority vote needs 2 clusters (run TabClustPFN with --num_clusters 2)')
        return None

    return y_true, preds


def majority_vote(preds: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Align every member to the first one, then majority-vote the three."""
    names = list(preds)
    ref = preds[names[0]]
    aligned = {names[0]: ref}
    for name in names[1:]:
        aligned[name] = align_labels(ref, preds[name])
    vote = np.round(np.mean(list(aligned.values()), axis=0)).astype(int)
    return vote, aligned


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    X: np.ndarray | None,
) -> dict[str, float]:
    out = {
        'acc':    float(acc(y_true, y_pred)),
        'nmi':    float(_nmi(y_true, y_pred)),
        'ari':    float(adjusted_rand_score(y_true, y_pred)),
        'purity': purity_score(y_true, y_pred),
    }
    if X is not None:
        out['sil_score'] = float(safe_silhouette(X, y_pred))
    else:
        out['sil_score'] = float('nan')
    return out


# ---------------------------------------------------------------------------
# Per-ratio processing
# ---------------------------------------------------------------------------

def process_ratio(
    ratio_dir: Path,
    ratio_a: float,
    ratio_b: float,
    ratio_label: str,
    out_dir: Path,
    method: str,
    tabclust_dir: Path | None,
    skip_silhouette: bool,
    save_predictions: bool,
) -> pd.DataFrame:
    members = METHODS[method]
    ratio_out = out_dir / ratio_dir.name
    ratio_out.mkdir(parents=True, exist_ok=True)
    pred_dir = ratio_out / 'predictions'

    dataset_ids = discover_datasets(ratio_dir / 'other_predictions_save_pdk')
    rows = []

    print(f'\n=== {method.upper()} {ratio_dir.name} ({ratio_label}) - {len(dataset_ids)} dataset(s) ===')

    for ds_id in dataset_ids:
        paths = label_paths(ratio_dir, ds_id, ratio_b, members, tabclust_dir)
        loaded = load_labels(paths)
        if loaded is None:
            print(f'  [skip] dataset {ds_id}')
            continue

        y_true, preds = loaded
        vote, aligned = majority_vote(preds)

        X = None
        if not skip_silhouette:
            try:
                X = load_X(int(ds_id), ratio_a, ratio_b)
                if len(X) != len(y_true):
                    print(f'  [warn] dataset {ds_id}: X rows ({len(X)}) != labels ({len(y_true)}); sil=NaN')
                    X = None
            except Exception as exc:
                print(f'  [warn] dataset {ds_id}: could not load X ({exc}); sil=NaN')

        metrics = compute_metrics(y_true, vote, X)
        row = {
            'dataset_id': ds_id,
            'ratio_a': ratio_a,
            'ratio_b': ratio_b,
            'ratio_label': ratio_label,
            'n_samples': len(y_true),
            **metrics,
        }
        rows.append(row)
        print(f'  dataset {ds_id:>6}  acc={metrics["acc"]:.4f}  '
              f'nmi={metrics["nmi"]:.4f}  ari={metrics["ari"]:.4f}')

        if save_predictions:
            pred_dir.mkdir(parents=True, exist_ok=True)
            detail = {'y_true': y_true, f'{method}_pred': vote}
            for i, (name, y) in enumerate(aligned.items()):
                detail[f'{name}_y' if i == 0 else f'{name}_aligned'] = y
            pd.DataFrame(detail).to_csv(pred_dir / f'{method}_{ds_id}.csv', index=False)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values('dataset_id').reset_index(drop=True)
    csv_path = ratio_out / f'{method}_metrics.csv'
    df.to_csv(csv_path, index=False)
    print(f'  Saved -> {csv_path}')
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='KGG / KGT majority-vote ensemble metrics')
    p.add_argument(
        '--method', choices=sorted(METHODS), default='kgg',
        help='kgg = K-means + GMM + GCEALS-EE; '
             'kgt = K-means + GCEALS-EE + TabClustPFN (default: kgg)',
    )
    p.add_argument(
        '--results_dir', default='Combined Results',
        help='Root with ratio_*/ subdirs (default: Combined Results)',
    )
    p.add_argument(
        '--out_dir', default=None,
        help='Output root (default: <results_dir>/<method>)',
    )
    p.add_argument(
        '--tabclust_dir', default=None,
        help='KGT only: flat folder with TabClustPFN results_label_openml_<id>_ratio_<b>.csv '
             'files (default: <results_dir>/ratio_*/tabclustpfn/)',
    )
    p.add_argument(
        '--skip_silhouette', action='store_true',
        help='Skip OpenML feature load; sil_score will be NaN',
    )
    p.add_argument(
        '--no_predictions', action='store_true',
        help='Do not write per-sample prediction CSVs',
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    method = args.method
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else results_dir / method
    tabclust_dir = Path(args.tabclust_dir) if args.tabclust_dir else None

    if not results_dir.is_dir():
        print(f'Results dir not found: {results_dir}')
        sys.exit(1)
    if tabclust_dir is not None and not tabclust_dir.is_dir():
        print(f'TabClustPFN dir not found: {tabclust_dir}')
        sys.exit(1)
    if tabclust_dir is not None and method != 'kgt':
        print('[warn] --tabclust_dir is only used with --method kgt; ignoring it.')

    out_dir.mkdir(parents=True, exist_ok=True)
    all_frames: list[pd.DataFrame] = []

    for ratio_dir in sorted(results_dir.iterdir()):
        if not ratio_dir.is_dir():
            continue
        parsed = parse_ratio_tag(ratio_dir.name)
        if parsed is None:
            continue
        ratio_a, ratio_b, ratio_label = parsed
        df = process_ratio(
            ratio_dir, ratio_a, ratio_b, ratio_label, out_dir,
            method=method,
            tabclust_dir=tabclust_dir,
            skip_silhouette=args.skip_silhouette,
            save_predictions=not args.no_predictions,
        )
        if not df.empty:
            all_frames.append(df)

    if all_frames:
        combined = pd.concat(all_frames, ignore_index=True)
        combined_path = out_dir / f'{method}_metrics_all.csv'
        combined.to_csv(combined_path, index=False)
        print(f'\nCombined metrics -> {combined_path}')
    else:
        print(f'\nNo {method.upper()} metrics produced. Check label files under <results_dir>/ratio_*/')

    print('Done.')


if __name__ == '__main__':
    main()
