"""
plot_ae_cluster_imbalance.py
----------------------------
Plot evaluation metrics vs imbalance ratio for KMeans and GMM methods.

Expected directory structure (produced by run_ae_cluster_imbalance.sh +
compute_missing_scores.py):

    other_cluster_model_pdk/
        ratio_1_1/ae_cluster_metrics_2.csv
        ratio_1_2/ae_cluster_metrics_2.csv
        ...

Output:
    other_cluster_model_pdk/plots/KMeans/dataset_<id>.pdf
    other_cluster_model_pdk/plots/GMM/dataset_<id>.pdf

Usage (run from project root):
    python eval_latent/plot_ae_cluster_imbalance.py
    python eval_latent/plot_ae_cluster_imbalance.py --metrics_dir other_cluster_model_pdk
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

_SUMMARY_CSV = os.path.join(os.path.dirname(__file__), 'openML_dataset_summary.csv')

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

METRICS = ['acc', 'nmi', 'ari', 'purity', 'sil_score']
METRIC_LABELS = {
    'acc':       'Accuracy (ACC)',
    'nmi':       'Normalized Mutual Info (NMI)',
    'ari':       'Adjusted Rand Index (ARI)',
    'purity':    'Purity',
    'sil_score': 'Silhouette Score',
}

# Maps internal method name → display label and output subdir
METHOD_META = {
    'kmeans-z': ('KMeans', dict(color='#1f77b4', marker='o', linestyle='-')),
    'kmeans-x': ('KMeans', dict(color='#1f77b4', marker='o', linestyle='-')),
    'gmm-z':    ('GMM',    dict(color='#ff7f0e', marker='s', linestyle='--')),
    'gmm-x':    ('GMM',    dict(color='#ff7f0e', marker='s', linestyle='--')),
}

_RATIO_DIR_RE = re.compile(r'ratio_(\d+)_(\d+)')


# ---------------------------------------------------------------------------
# Natural dataset ratio (from openML_dataset_summary.csv)
# ---------------------------------------------------------------------------

def get_natural_ratio_b(dataset_id: str):
    try:
        summary = pd.read_csv(_SUMMARY_CSV)
        row = summary[summary['OpenML'].astype(str) == str(dataset_id)]
        if row.empty:
            return None
        parts = [p.strip() for p in str(row.iloc[0]['Class sample ratio']).split(':')]
        return float(parts[1]) if len(parts) == 2 else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def collect_data(metrics_root: Path) -> pd.DataFrame:
    """Walk metrics_root/ratio_*/ae_cluster_metrics_2.csv → combined DataFrame."""
    frames = []
    for ratio_dir in sorted(metrics_root.iterdir()):
        if not ratio_dir.is_dir():
            continue
        m = _RATIO_DIR_RE.fullmatch(ratio_dir.name)
        if not m:
            continue
        csv_path = ratio_dir / 'ae_cluster_metrics_2.csv'
        if not csv_path.exists():
            print(f"[warn] Missing {csv_path} — skipping")
            continue
        df = pd.read_csv(csv_path)
        df['ratio_a']     = int(m.group(1))
        df['ratio_b']     = int(m.group(2))
        df['ratio_label'] = f"{m.group(1)}:{m.group(2)}"
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    return (pd.concat(frames, ignore_index=True)
              .sort_values(['dataset', 'name', 'ratio_b'])
              .reset_index(drop=True))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_pdf(dataset_id: str, method: str, df: pd.DataFrame,
             out_path: Path, natural_ratio_b=None) -> None:
    display_label, style = METHOD_META.get(method, (method, {}))

    x_labels       = df['ratio_label'].tolist()
    x_pos          = list(range(len(x_labels)))
    ratio_b_values = df['ratio_b'].tolist()

    natural_x = None
    if natural_ratio_b is not None:
        natural_x = float(np.interp(natural_ratio_b, ratio_b_values, x_pos))

    ncols, nrows = 3, 2
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5.5 * ncols, 4 * nrows),
                             constrained_layout=True)
    fig.suptitle(
        f'Dataset {dataset_id}  —  {display_label}  —  Metrics vs Imbalance Ratio',
        fontsize=13, fontweight='bold',
    )
    axes_flat = axes.flatten()

    for i, metric in enumerate(METRICS):
        ax = axes_flat[i]

        if metric not in df.columns or df[metric].isna().all():
            ax.set_title(f'{METRIC_LABELS[metric]}\n(not available)', fontsize=10)
            continue

        vals = df[metric].tolist()
        ax.plot(x_pos, vals, linewidth=2, markersize=7,
                label=display_label, **style)

        ax.set_title(METRIC_LABELS[metric], fontsize=11, fontweight='semibold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, rotation=40, ha='right', fontsize=9)
        ax.set_xlabel('Minority : Majority ratio', fontsize=9)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
        ax.grid(True, linestyle='--', alpha=0.4)

        if '1:1' in x_labels:
            ax.axvline(x_labels.index('1:1'), color='grey',
                       linewidth=0.8, linestyle=':', alpha=0.6)

        if natural_x is not None:
            ax.axvline(natural_x, color='red', linewidth=1.4,
                       linestyle='--', alpha=0.8,
                       label=f'Natural ratio (1:{natural_ratio_b:.1f})')

        ax.legend(fontsize=8, loc='best')

    for j in range(len(METRICS), ncols * nrows):
        axes_flat[j].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_path) as pdf:
        pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--metrics_dir', default='other_cluster_model_pdk',
                   help='Root dir with ratio_*/ subdirs (default: other_cluster_model_pdk)')
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.metrics_dir)

    if not root.exists():
        print(f"Metrics dir not found: {root}")
        return

    df_all = collect_data(root)
    if df_all.empty:
        print("No data found.")
        return

    datasets = sorted(df_all['dataset'].astype(str).unique())
    methods  = sorted(df_all['name'].unique())
    print(f"Datasets : {datasets}")
    print(f"Methods  : {methods}\n")

    for method in methods:
        display_label, _ = METHOD_META.get(method, (method, {}))
        for dataset_id in datasets:
            subset = (df_all[
                (df_all['dataset'].astype(str) == dataset_id) &
                (df_all['name'] == method)
            ].sort_values('ratio_b').reset_index(drop=True))

            if subset.empty:
                continue

            out_path = root / 'plots' / display_label / f'dataset_{dataset_id}.pdf'
            print(f"  [{display_label}] Dataset {dataset_id}  ({len(subset)} ratios)")
            make_pdf(dataset_id, method, subset, out_path,
                     natural_ratio_b=get_natural_ratio_b(dataset_id))

    print(f"\nDone. PDFs in {root / 'plots'}/")


if __name__ == '__main__':
    main()
