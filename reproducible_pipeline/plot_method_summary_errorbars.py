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


def ratio_level_values(df: pd.DataFrame, dataset_id: int, metric: str) -> pd.DataFrame:
    sub = df[df["dataset_id"] == dataset_id].copy()
    sub = sub.dropna(subset=[metric, "ratio_b", "method"])
    if sub.empty:
        return pd.DataFrame(columns=["dataset_id", "ratio_b", "method", "value"])
    grouped = (
        sub.groupby(["dataset_id", "ratio_b", "method"], as_index=False)[metric]
        .mean()
        .rename(columns={metric: "value"})
    )
    return grouped


def summarize_values(grouped: pd.DataFrame) -> pd.DataFrame:
    if grouped.empty:
        return pd.DataFrame(columns=["method", "mean", "std", "n_ratios"])
    summary = (
        grouped.groupby("method")["value"]
        .agg(mean="mean", std=lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0, n_ratios="count")
        .reset_index()
    )
    return summary


def summarize_ranks(grouped: pd.DataFrame) -> pd.DataFrame:
    if grouped.empty:
        return pd.DataFrame(columns=["method", "mean", "std", "n_ratios"])
    ranked = grouped.copy()
    ranked["rank"] = ranked.groupby("ratio_b")["value"].rank(method="average", ascending=False)
    summary = (
        ranked.groupby("method")["rank"]
        .agg(mean="mean", std=lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0, n_ratios="count")
        .reset_index()
    )
    return summary


def ordered_summary(summary: pd.DataFrame) -> pd.DataFrame:
    present = [m for m in METHOD_ORDER if m in set(summary["method"])]
    summary = summary.set_index("method").reindex(present).reset_index()
    return summary.dropna(subset=["mean"])


def draw_errorbar_page(
    pdf: PdfPages,
    summary: pd.DataFrame,
    dataset_id: int,
    metric: str,
    kind: str,
) -> None:
    summary = ordered_summary(summary)
    fig, ax = plt.subplots(figsize=(11.5, 7.5))
    if summary.empty:
        ax.text(0.5, 0.5, "No values available", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        pdf.savefig(fig)
        plt.close(fig)
        return

    methods = summary["method"].tolist()
    x = np.arange(1, len(methods) + 1)
    y = summary["mean"].to_numpy(dtype=float)
    yerr = summary["std"].fillna(0.0).to_numpy(dtype=float)
    colors = [COLORS.get(method, "#777777") for method in methods]

    ax.errorbar(
        x,
        y,
        yerr=yerr,
        fmt="none",
        ecolor="#444444",
        elinewidth=1.2,
        capsize=4,
        capthick=1.2,
        zorder=2,
    )
    ax.scatter(
        x,
        y,
        s=48,
        c=colors,
        edgecolors="white",
        linewidths=0.8,
        zorder=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_DISPLAY.get(m, m) for m in methods], rotation=35, ha="right")
    ax.set_xlabel("Method")
    ax.grid(True, axis="y", alpha=0.28, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    metric_label = LABELS[metric]

    if kind == "value":
        ax.set_title(f"OpenML {dataset_id}: Average {metric_label} by Method")
        ax.set_ylabel(f"Mean {metric_label} +/- std over ratios")
        ymin = float(np.nanmin(y - yerr))
        ymax = float(np.nanmax(y + yerr))
        span = max(0.001, ymax - ymin)
        pad = max(0.02, span * 0.12)
        lower = 0.0 if ymax < 0.35 else max(0.0, ymin - pad)
        ax.set_ylim(lower, min(1.05, ymax + pad))
    else:
        ax.set_title(f"OpenML {dataset_id}: Average {metric_label} Rank by Method")
        ax.set_ylabel("Mean rank +/- std over ratios (lower is better)")
        max_rank = max(8.0, float(np.nanmax(y + yerr)))
        ax.set_ylim(0.5, max_rank + 0.5)
        ax.set_yticks(np.arange(1, int(np.ceil(max_rank)) + 1))
        ax.text(
            0.99,
            0.96,
            "lower is better",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color="#666666",
        )

    for i, row in summary.iterrows():
        ax.text(x[i], y[i], f"n={int(row['n_ratios'])}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def write_summary_csv(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows = []
    for dataset_id in sorted(df["dataset_id"].dropna().astype(int).unique()):
        for metric in PLOT_METRICS:
            grouped = ratio_level_values(df, dataset_id, metric)
            values = summarize_values(grouped)
            ranks = summarize_ranks(grouped)
            for kind, summary in [("value", values), ("rank", ranks)]:
                for row in summary.to_dict(orient="records"):
                    rows.append({
                        "dataset_id": dataset_id,
                        "metric": metric,
                        "summary_kind": kind,
                        "method": row["method"],
                        "method_display": METHOD_DISPLAY.get(row["method"], row["method"]),
                        "mean": row["mean"],
                        "std": row["std"],
                        "n_ratios": row["n_ratios"],
                    })
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "method_summary_errorbars.csv", index=False)
    return summary_df


def plot_dataset(df: pd.DataFrame, dataset_id: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_path) as pdf:
        for metric in PLOT_METRICS:
            grouped = ratio_level_values(df, dataset_id, metric)
            draw_errorbar_page(pdf, summarize_values(grouped), dataset_id, metric, "value")
        for metric in PLOT_METRICS:
            grouped = ratio_level_values(df, dataset_id, metric)
            draw_errorbar_page(pdf, summarize_ranks(grouped), dataset_id, metric, "rank")
    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate per-dataset method summary error-bar PDFs: average score and rank by method."
    )
    parser.add_argument("--config", default="reproducible_pipeline/config.yaml")
    parser.add_argument("--master", default=None)
    parser.add_argument("--dataset-ids", nargs="*", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    plots_dir = cfg_path(cfg, "plots")
    master_path = Path(args.master) if args.master else plots_dir / "master_metrics.csv"
    df = load_master(master_path)
    out_dir = plots_dir / "method_summary_errorbars"
    write_summary_csv(df, out_dir)
    dataset_ids = args.dataset_ids or sorted(df["dataset_id"].dropna().astype(int).unique().tolist())
    for dataset_id in dataset_ids:
        plot_dataset(df, dataset_id, out_dir / f"dataset_{dataset_id}_method_summary.pdf")


if __name__ == "__main__":
    main()
