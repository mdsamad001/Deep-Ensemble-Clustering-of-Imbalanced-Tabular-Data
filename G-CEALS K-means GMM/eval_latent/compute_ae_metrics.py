"""
compute_ae_metrics.py
---------------------
Compute acc, nmi, ari, purity, and sil_score for saved KMeans-X and GMM-X
label files (no model re-runs).

Reads label CSVs from Combined Results layout:

    <results_dir>/ratio_1.0_{b}.0/other_predictions_save_pdk/
        kmeans-x_{id}_labels.csv
        gmm-x_{id}_labels.csv

Label-based metrics use y_actual / y_pred from the saved files directly.
Silhouette loads OpenML X with make_synthetic_ratio(seed=42) when row counts
match; otherwise sil_score is NaN.

Outputs (default: <results_dir>/ae_metrics/):

    ae_metrics/ratio_1.0_{b}.0/kmeans_metrics.csv
    ae_metrics/ratio_1.0_{b}.0/gmm_metrics.csv
    ae_metrics/kmeans_metrics_all.csv
    ae_metrics/gmm_metrics_all.csv
    ae_metrics/ae_metrics_all.csv          # both methods, method column

Usage (run from project root):
    python eval_latent/compute_ae_metrics.py
    python eval_latent/compute_ae_metrics.py --results_dir "Combined Results"
    python eval_latent/compute_ae_metrics.py --skip_silhouette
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
_LABELS_RE = re.compile(r'^(kmeans-x|gmm-x)_(\d+)_labels\.csv$')

_nmi = partial(normalized_mutual_info_score, average_method='arithmetic')

METHODS = (
    ('kmeans-x', 'kmeans'),
    ('gmm-x', 'gmm'),
)


def _fmt(x: float) -> str:
    return str(int(x)) if x == int(x) else str(x)


def parse_ratio_tag(dirname: str) -> tuple[float, float, str] | None:
    m = _RATIO_DIR_RE.fullmatch(dirname)
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(2))
    return a, b, f'{_fmt(a)}:{_fmt(b)}'


def purity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    contingency = np.zeros((y_pred.max() + 1, y_true.max() + 1), dtype=int)
    for p, t in zip(y_pred, y_true):
        contingency[p, t] += 1
    return float(contingency.max(axis=1).sum() / len(y_true))


def load_X(dataset_id: int, ratio_a: float, ratio_b: float) -> np.ndarray:
    X_raw, y = get_data(dataset_id)
    X = preprocessing.StandardScaler().fit_transform(np.asarray(X_raw, dtype=float))
    X, _ = make_synthetic_ratio(X, y, ratio_a, ratio_b, random_state=42)
    return X


def discover_label_files(predictions_dir: Path, prefix: str) -> dict[str, Path]:
    if not predictions_dir.is_dir():
        return {}
    out: dict[str, Path] = {}
    for p in predictions_dir.glob(f'{prefix}_*_labels.csv'):
        if m := _LABELS_RE.match(p.name):
            if m.group(1) == prefix:
                out[m.group(2)] = p
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    X: np.ndarray | None,
) -> dict[str, float]:
    out = {
        'acc': float(acc(y_true, y_pred)),
        'nmi': float(_nmi(y_true, y_pred)),
        'ari': float(adjusted_rand_score(y_true, y_pred)),
        'purity': purity_score(y_true, y_pred),
    }
    if X is not None:
        out['sil_score'] = float(safe_silhouette(X, y_pred))
    else:
        out['sil_score'] = float('nan')
    return out


def process_method_ratio(
    ratio_dir: Path,
    ratio_a: float,
    ratio_b: float,
    ratio_label: str,
    prefix: str,
    method_name: str,
    out_dir: Path,
    skip_silhouette: bool,
) -> pd.DataFrame:
    predictions_dir = ratio_dir / 'other_predictions_save_pdk'
    label_files = discover_label_files(predictions_dir, prefix)
    rows = []

    print(f'\n=== {ratio_dir.name} | {method_name} — {len(label_files)} dataset(s) ===')

    for ds_id, label_path in label_files.items():
        df = pd.read_csv(label_path)
        y_true = df['y_actual'].values.astype(int)
        y_pred = df['y_pred'].values.astype(int)

        X = None
        if not skip_silhouette:
            try:
                X = load_X(int(ds_id), ratio_a, ratio_b)
                if len(X) != len(y_true):
                    print(
                        f'  [warn] dataset {ds_id}: X rows ({len(X)}) != labels ({len(y_true)}); sil=NaN'
                    )
                    X = None
            except Exception as exc:
                print(f'  [warn] dataset {ds_id}: could not load X ({exc}); sil=NaN')

        metrics = compute_metrics(y_true, y_pred, X)
        rows.append({
            'method': method_name,
            'dataset_id': ds_id,
            'ratio_a': ratio_a,
            'ratio_b': ratio_b,
            'ratio_label': ratio_label,
            'n_samples': len(y_true),
            **metrics,
        })
        sil_txt = f'{metrics["sil_score"]:.4f}' if not np.isnan(metrics['sil_score']) else 'NaN'
        print(
            f'  dataset {ds_id:>6}  acc={metrics["acc"]:.4f}  '
            f'nmi={metrics["nmi"]:.4f}  ari={metrics["ari"]:.4f}  sil={sil_txt}'
        )

    if not rows:
        return pd.DataFrame()

    out_df = pd.DataFrame(rows).sort_values('dataset_id').reset_index(drop=True)
    ratio_out = out_dir / ratio_dir.name
    ratio_out.mkdir(parents=True, exist_ok=True)
    csv_path = ratio_out / f'{method_name}_metrics.csv'
    out_df.to_csv(csv_path, index=False)
    print(f'  Saved → {csv_path}')
    return out_df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Compute KMeans/GMM metrics from saved labels')
    p.add_argument(
        '--results_dir', default='Combined Results',
        help='Root with ratio_*/ subdirs (default: Combined Results)',
    )
    p.add_argument(
        '--out_dir', default=None,
        help='Output root (default: <results_dir>/ae_metrics)',
    )
    p.add_argument(
        '--skip_silhouette', action='store_true',
        help='Skip OpenML feature load; sil_score will be NaN',
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else results_dir / 'ae_metrics'
    out_dir.mkdir(parents=True, exist_ok=True)

    if not results_dir.is_dir():
        print(f'Results dir not found: {results_dir}')
        sys.exit(1)

    by_method: dict[str, list[pd.DataFrame]] = {name: [] for _, name in METHODS}

    for ratio_dir in sorted(results_dir.iterdir()):
        if not ratio_dir.is_dir():
            continue
        parsed = parse_ratio_tag(ratio_dir.name)
        if parsed is None:
            continue
        ratio_a, ratio_b, ratio_label = parsed
        for prefix, method_name in METHODS:
            df = process_method_ratio(
                ratio_dir, ratio_a, ratio_b, ratio_label,
                prefix, method_name, out_dir, args.skip_silhouette,
            )
            if not df.empty:
                by_method[method_name].append(df)

    all_frames: list[pd.DataFrame] = []
    for method_name, frames in by_method.items():
        if not frames:
            print(f'\nNo metrics produced for {method_name}.')
            continue
        combined = pd.concat(frames, ignore_index=True)
        combined_path = out_dir / f'{method_name}_metrics_all.csv'
        combined.to_csv(combined_path, index=False)
        print(f'\n{method_name} combined → {combined_path}')
        all_frames.append(combined)

    if all_frames:
        all_combined = pd.concat(all_frames, ignore_index=True)
        all_path = out_dir / 'ae_metrics_all.csv'
        all_combined.to_csv(all_path, index=False)
        print(f'All methods combined → {all_path}')
    else:
        print('\nNo metrics produced. Check label files under <results_dir>/ratio_*/')

    print('Done.')


if __name__ == '__main__':
    main()
