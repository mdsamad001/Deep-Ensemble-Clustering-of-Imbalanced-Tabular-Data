"""
plot_imbalance_results.py
-------------------------
For each dataset found across ratio subdirectories, generates a PDF with
line plots of every ensemble metric vs the imbalance ratio, comparing the
soft and hard ensemble strategies.

Expected directory structure (produced by run_eval_imbalance.sh +
aggregate_ensemble.py run per ratio):

    <results_dir>/
        ratio_1.0_1.0/
            ensemble/
                ensemble_metrics.csv
        ratio_1.0_2.0/
            ensemble/
                ensemble_metrics.csv
        ...

Usage (run from project root):
    python eval_latent/plot_imbalance_results.py
    python eval_latent/plot_imbalance_results.py --results_dir binary_class_result
    python eval_latent/plot_imbalance_results.py --results_dir binary_class_result --out_dir my_plots
"""

import argparse
import re
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.backends.backend_pdf import PdfPages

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

STRATEGY_STYLE = {
    'soft': dict(color='#1f77b4', marker='o', linestyle='-',  label='Soft ensemble'),
    'hard': dict(color='#ff7f0e', marker='s', linestyle='--', label='Hard ensemble'),
}

_RATIO_DIR_RE = re.compile(r'ratio_([\d.]+)_([\d.]+)')


# ---------------------------------------------------------------------------
# Natural dataset ratio
# ---------------------------------------------------------------------------

def get_natural_ratio_b(dataset_id: str) -> float | None:
    """
    Look up the natural majority:minority ratio for a binary dataset from
    the pre-computed openML_dataset_summary.csv (Class sample ratio column).

    The ratio column uses the format  "1 : X"  for binary datasets and
    "1 : X : Y : ..."  for multi-class ones — only binary datasets return
    a value; multi-class datasets return None.

    Returns ratio_b (the majority part of 1:ratio_b), or None if not found
    or not binary.
    """
    try:
        summary = pd.read_csv(_SUMMARY_CSV)
        row = summary[summary['OpenML'].astype(str) == str(dataset_id)]
        if row.empty:
            print(f"  [warn] Dataset {dataset_id} not found in summary CSV.")
            return None
        ratio_str = row.iloc[0]['Class sample ratio']
        parts = [p.strip() for p in str(ratio_str).split(':')]
        if len(parts) != 2:
            return None          # multi-class — skip
        return float(parts[1])   # ratio_b in 1:ratio_b
    except Exception as exc:
        print(f"  [warn] Could not read natural ratio for {dataset_id}: {exc}")
        return None


def interpolate_x_position(ratio_b_natural: float, ratio_b_values: list[float]) -> float:
    """
    Interpolate an x-axis position for ratio_b_natural given the discrete
    ratio_b_values used in the experiment (e.g. [1, 2, 3, 5, 7, 10, 15]).
    Uses np.interp for linear interpolation; clamps to the plotted range.
    """
    x_positions = list(range(len(ratio_b_values)))
    return float(np.interp(ratio_b_natural, ratio_b_values, x_positions))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _fmt(x: float) -> str:
    """Format a float ratio component without trailing .0."""
    return str(int(x)) if x == int(x) else str(x)


def parse_ratio_tag(dirname: str):
    """
    Extract (ratio_a, ratio_b, label) from a directory name like 'ratio_1.0_5.0'.
    Returns None if the pattern is not matched.
    """
    m = _RATIO_DIR_RE.search(dirname)
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(2))
    return a, b, f"{_fmt(a)}:{_fmt(b)}"


def collect_data(results_dir: Path) -> dict[str, pd.DataFrame]:
    """
    Walk results_dir for ratio_*/ensemble/ensemble_metrics.csv files.

    Returns
    -------
    {dataset_id: DataFrame} sorted by ratio_b, with columns:
        ratio_label, ratio_a, ratio_b, soft_<metric>, hard_<metric>, ...
    """
    records = []

    for ratio_dir in sorted(results_dir.iterdir()):
        if not ratio_dir.is_dir():
            continue
        parsed = parse_ratio_tag(ratio_dir.name)
        if parsed is None:
            continue
        a, b, label = parsed

        # Accept ensemble_metrics.csv one level down (ensemble/) or directly
        candidates = [
            ratio_dir / 'ensemble' / 'ensemble_metrics.csv',
            ratio_dir / 'ensemble_metrics.csv',
        ]
        csv_path = next((p for p in candidates if p.exists()), None)
        if csv_path is None:
            print(f"[warn] No ensemble_metrics.csv under {ratio_dir} — skipping")
            continue

        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            rec = {
                'dataset_id':  str(row['dataset_id']),
                'ratio_a':     a,
                'ratio_b':     b,
                'ratio_label': label,
            }
            for m in METRICS:
                rec[f'soft_{m}'] = row.get(f'soft_{m}', np.nan)
                rec[f'hard_{m}'] = row.get(f'hard_{m}', np.nan)
            records.append(rec)

    if not records:
        return {}

    all_df = pd.DataFrame(records).sort_values(['dataset_id', 'ratio_b'])

    return {
        ds_id: grp.reset_index(drop=True)
        for ds_id, grp in all_df.groupby('dataset_id')
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_dataset_pdf(
    dataset_id: str,
    df: pd.DataFrame,
    out_path: Path,
    natural_ratio_b: float | None = None,
) -> None:
    """
    Save a single PDF for one dataset.
    Layout: 2 rows × 3 cols — one subplot per metric, last cell empty.
    Each subplot shows soft-ensemble and hard-ensemble as separate lines.
    X-axis: ratio labels (1:1 → 1:15), sorted by increasing imbalance.

    If natural_ratio_b is provided, a dashed vertical line is drawn at the
    interpolated x position corresponding to the dataset's real class ratio.
    """
    x_labels      = df['ratio_label'].tolist()
    x_pos         = list(range(len(x_labels)))
    ratio_b_values = df['ratio_b'].tolist()

    natural_x = (
        interpolate_x_position(natural_ratio_b, ratio_b_values)
        if natural_ratio_b is not None else None
    )

    ncols, nrows = 3, 2
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(5.5 * ncols, 4 * nrows),
        constrained_layout=True,
    )
    fig.suptitle(
        f'Dataset {dataset_id}  —  Ensemble Metrics vs Imbalance Ratio',
        fontsize=14, fontweight='bold',
    )
    axes_flat = axes.flatten()

    for i, metric in enumerate(METRICS):
        ax = axes_flat[i]

        for strategy, style in STRATEGY_STYLE.items():
            vals = df[f'{strategy}_{metric}'].tolist()
            ax.plot(x_pos, vals, linewidth=2, markersize=7, **style)

        ax.set_title(METRIC_LABELS[metric], fontsize=11, fontweight='semibold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, rotation=40, ha='right', fontsize=9)
        ax.set_xlabel('Minority : Majority ratio', fontsize=9)
        ax.set_ylabel(METRIC_LABELS[metric].split('(')[-1].rstrip(')') if '(' in METRIC_LABELS[metric]
                      else METRIC_LABELS[metric], fontsize=9)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
        ax.grid(True, linestyle='--', alpha=0.4)

        # Dotted line at the balanced ratio (1:1)
        if '1:1' in x_labels:
            balanced_x = x_labels.index('1:1')
            ax.axvline(balanced_x, color='grey', linewidth=0.8,
                       linestyle=':', alpha=0.6)

        # Dashed line at the dataset's real (natural) class ratio
        if natural_x is not None:
            ax.axvline(natural_x, color='red', linewidth=1.4,
                       linestyle='--', alpha=0.8,
                       label=f'Real ratio (1:{natural_ratio_b:.1f})')

        ax.legend(fontsize=8, loc='best')

    # Hide the unused 6th cell
    for j in range(len(METRICS), ncols * nrows):
        axes_flat[j].set_visible(False)

    with PdfPages(out_path) as pdf:
        pdf.savefig(fig, bbox_inches='tight')

    plt.close(fig)
    print(f"    Saved → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Plot ensemble metrics vs imbalance ratio — one PDF per dataset'
    )
    parser.add_argument(
        '--results_dir', default='binary_class_result',
        help='Root directory containing ratio_*/ subdirectories (default: binary_class_result)',
    )
    parser.add_argument(
        '--out_dir', default=None,
        help='Where to write the PDF files (default: <results_dir>/plots)',
    )
    return parser.parse_args()


def main() -> None:
    args   = parse_args()
    root   = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else root / 'plots'
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scanning  : {root}")
    print(f"Output dir: {out_dir}\n")

    datasets = collect_data(root)
    if not datasets:
        print("No data found. Make sure ensemble_metrics.csv files exist under "
              "<results_dir>/ratio_*/ensemble/ensemble_metrics.csv")
        return

    print(f"Found {len(datasets)} dataset(s): {sorted(datasets.keys())}\n")

    for ds_id, df in sorted(datasets.items()):
        ratios_found = df['ratio_label'].tolist()
        natural_ratio_b = get_natural_ratio_b(ds_id)
        if natural_ratio_b is not None:
            print(f"  Dataset {ds_id:>6}  [{len(df)} ratios: {ratios_found}]  "
                  f"natural ratio ≈ 1:{natural_ratio_b:.2f}")
        else:
            print(f"  Dataset {ds_id:>6}  [{len(df)} ratios: {ratios_found}]  "
                  f"(natural ratio unavailable)")
        make_dataset_pdf(ds_id, df, out_dir / f'metrics_dataset_{ds_id}.pdf',
                         natural_ratio_b=natural_ratio_b)

    print(f"\nDone. PDFs written to {out_dir}/")


if __name__ == '__main__':
    main()
