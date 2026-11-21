from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from pipeline_utils import METHOD_DISPLAY, PLOT_METRICS, cfg_path, load_config


METHOD_ORDER = ["kmeans", "gmm", "gceals", "kgg", "idc", "tabclustpfn", "soft_silhouette", "qgrl"]
COLORS = {
    "kmeans": "#4477AA",
    "gmm": "#EE6677",
    "gceals": "#228833",
    "kgg": "#CCBB44",
    "idc": "#AA3377",
    "tabclustpfn": "#66CCEE",
    "soft_silhouette": "#882255",
    "qgrl": "#333333",
}
MARKERS = {
    "kmeans": "o",
    "gmm": "s",
    "gceals": "^",
    "kgg": "D",
    "idc": "v",
    "tabclustpfn": "P",
    "soft_silhouette": "X",
    "qgrl": "*",
}
LABELS = {
    "acc": "ACC",
    "nmi": "NMI",
    "ari": "ARI",
    "silhouette": "Silhouette",
}


def load_master(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run collect_results.py first.")
    df = pd.read_csv(path)
    for col in ["dataset_id", "ratio_b", *PLOT_METRICS]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def plot_dataset(df: pd.DataFrame, dataset_id: int, out_path: Path) -> None:
    sub = df[df["dataset_id"] == dataset_id].copy()
    if sub.empty:
        return
    methods = [m for m in METHOD_ORDER if m in set(sub["method"])]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ratios = sorted(sub["ratio_b"].dropna().astype(int).unique().tolist())

    with PdfPages(out_path) as pdf:
        for metric in PLOT_METRICS:
            fig, ax = plt.subplots(figsize=(11, 7.5))
            plotted = False
            for method in methods:
                mdf = sub[sub["method"] == method]
                grouped = (
                    mdf.groupby("ratio_b")[metric]
                    .agg(["mean", "std", "count"])
                    .reset_index()
                    .sort_values("ratio_b")
                    .dropna(subset=["mean"])
                )
                if grouped.empty:
                    continue
                yerr = grouped["std"].fillna(0.0).to_numpy()
                ax.errorbar(
                    grouped["ratio_b"],
                    grouped["mean"],
                    yerr=yerr,
                    marker=MARKERS.get(method, "o"),
                    markersize=8,
                    color=COLORS.get(method),
                    linewidth=1.8,
                    capsize=4,
                    label=METHOD_DISPLAY.get(method, method),
                )
                plotted = True

            ax.set_title(f"OpenML {dataset_id}: {LABELS[metric]} vs Imbalance Ratio", fontsize=15)
            ax.set_xlabel("Synthetic imbalance ratio (1:x)")
            ax.set_ylabel(LABELS[metric])
            ax.set_xticks(ratios)
            ax.set_xlim(min(ratios) - 0.5, max(ratios) + 0.5)
            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, alpha=0.25)
            if plotted:
                ax.legend(loc="best", frameon=False, ncol=2)
            else:
                ax.text(0.5, 0.5, "No non-NaN values available", ha="center", va="center", transform=ax.transAxes)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate four-panel per-dataset error-bar PDFs.")
    parser.add_argument("--config", default="reproducible_pipeline/config.yaml")
    parser.add_argument("--master", default=None)
    parser.add_argument("--dataset-ids", nargs="*", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    plots_dir = cfg_path(cfg, "plots")
    master_path = Path(args.master) if args.master else plots_dir / "master_metrics.csv"
    df = load_master(master_path)
    dataset_ids = args.dataset_ids or sorted(df["dataset_id"].dropna().astype(int).unique().tolist())
    out_dir = plots_dir / "errorbars"
    for dataset_id in dataset_ids:
        out_path = out_dir / f"dataset_{dataset_id}_errorbars.pdf"
        plot_dataset(df, dataset_id, out_path)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
