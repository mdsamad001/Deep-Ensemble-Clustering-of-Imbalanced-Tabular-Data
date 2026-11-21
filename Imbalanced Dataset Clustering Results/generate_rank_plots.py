#!/usr/bin/env python3
"""Summarize clustering metrics by rank and value, then plot per dataset.

Reads ``plots/master_metrics.csv`` (produce it first with ``generate_plots.py``).
Rankings at each imbalance ratio include only methods with a recorded value;
missing results are excluded rather than penalized.

Outputs
-------
- ``plots/rank_summary_long.csv`` — one row per (dataset, metric, method)
- ``plots/summary_table_{metric}.csv`` — 2-D table: rows = dataset_id,
  columns = methods, cell = formatted value/rank summary
- ``plots/summary_table_{metric}_numeric.csv`` — same layout, numeric columns
  per method (value_mean, value_std, rank_mean, rank_std)
- ``plots/rank/dataset_{id}_rank.pdf`` — multi-page rank error-bar plots
- ``plots/value/dataset_{id}_value.pdf`` — multi-page metric value error-bar plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from generate_plots import METHOD_COLORS, METHODS, METRICS, PLOTS_DIR, load_dataset_summary

ROOT = Path(__file__).resolve().parent
MASTER_CSV = PLOTS_DIR / "master_metrics.csv"

# Metrics used for rank / value summaries (exclude Purity).
SUMMARY_METRICS = [(key, label) for key, label in METRICS if key != "purity"]

STAT_COLUMNS = ["value_mean", "value_std", "rank_mean", "rank_std", "n_ratios"]

GENERATED_PLOT_DIRS = (
    Path("rank"),
    Path("value"),
    Path("summary") / "ranks",
    Path("summary") / "values",
)


def load_master_table(path: Path = MASTER_CSV) -> pd.DataFrame:
    """Load the unified metrics table and normalize dtypes."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run generate_plots.py first to build master_metrics.csv."
        )

    df = pd.read_csv(path, dtype={"dataset_id": str})
    df["ratio"] = pd.to_numeric(df["ratio"], errors="coerce").astype("Int64")
    for key, _ in SUMMARY_METRICS:
        df[key] = pd.to_numeric(df[key], errors="coerce")
    return df


def melt_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Long format with one row per (dataset_id, ratio, method, metric)."""
    metric_keys = [key for key, _ in SUMMARY_METRICS]
    long_df = df.melt(
        id_vars=["dataset_id", "ratio", "method"],
        value_vars=metric_keys,
        var_name="metric",
        value_name="value",
    )
    return long_df.dropna(subset=["value"]).reset_index(drop=True)


def assign_ranks(long_df: pd.DataFrame) -> pd.DataFrame:
    """Rank methods within each (dataset_id, ratio, metric); higher value = rank 1."""
    ranked = long_df.copy()
    ranked["rank"] = (
        ranked.groupby(["dataset_id", "ratio", "metric"], sort=False)["value"]
        .rank(method="average", ascending=False)
        .astype(float)
    )
    return ranked


def summarize_by_method(ranked: pd.DataFrame) -> pd.DataFrame:
    """Aggregate value and rank over imbalance ratios present for each method."""
    summaries: list[pd.DataFrame] = []
    group_cols = ["dataset_id", "metric", "method"]

    for _, group in ranked.groupby(group_cols, sort=True):
        values = group["value"].to_numpy(dtype=float)
        ranks = group["rank"].to_numpy(dtype=float)
        n = len(values)

        summaries.append(
            {
                "dataset_id": group["dataset_id"].iloc[0],
                "metric": group["metric"].iloc[0],
                "method": group["method"].iloc[0],
                "value_mean": float(np.mean(values)),
                "value_std": float(np.std(values, ddof=1)) if n > 1 else 0.0,
                "rank_mean": float(np.mean(ranks)),
                "rank_std": float(np.std(ranks, ddof=1)) if n > 1 else 0.0,
                "n_ratios": n,
            }
        )

    summary = pd.DataFrame(summaries)
    metric_order = {key: idx for idx, (key, _) in enumerate(SUMMARY_METRICS)}
    method_order = {method: idx for idx, method in enumerate(METHODS)}

    summary["_dataset_order"] = summary["dataset_id"].astype(int)
    summary["_metric_order"] = summary["metric"].map(metric_order)
    summary["_method_order"] = summary["method"].map(method_order)
    summary = summary.sort_values(
        ["_dataset_order", "_metric_order", "_method_order"],
    ).drop(columns=["_dataset_order", "_metric_order", "_method_order"])

    return summary.reset_index(drop=True)


def format_summary_cell(row: pd.Series) -> str:
    """Human-readable cell for wide summary tables."""
    return (
        f"val {row['value_mean']:.4f}±{row['value_std']:.4f} | "
        f"rank {row['rank_mean']:.2f}±{row['rank_std']:.2f} "
        f"(n={int(row['n_ratios'])})"
    )


def build_wide_formatted(summary: pd.DataFrame, metric_key: str) -> pd.DataFrame:
    """Rows = dataset_id, columns = methods, values = formatted summary strings."""
    subset = summary[summary["metric"] == metric_key].copy()
    if subset.empty:
        return pd.DataFrame(columns=["dataset_id", *METHODS])

    subset["cell"] = subset.apply(format_summary_cell, axis=1)
    wide = subset.pivot(index="dataset_id", columns="method", values="cell")
    wide = wide.reindex(columns=[m for m in METHODS if m in wide.columns])
    wide = wide.sort_index(key=lambda idx: pd.to_numeric(idx, errors="coerce"))
    return wide.reset_index()


def build_wide_numeric(summary: pd.DataFrame, metric_key: str) -> pd.DataFrame:
    """Rows = dataset_id; for each method, four numeric stat columns."""
    subset = summary[summary["metric"] == metric_key].copy()
    if subset.empty:
        return pd.DataFrame(columns=["dataset_id"])

    pieces: list[pd.DataFrame] = []
    for method in METHODS:
        method_rows = subset[subset["method"] == method]
        if method_rows.empty:
            continue
        frame = method_rows.set_index("dataset_id")[STAT_COLUMNS].copy()
        frame.columns = pd.Index(
            [f"{method}__{col}" for col in STAT_COLUMNS],
            name="stat",
        )
        pieces.append(frame)

    if not pieces:
        return pd.DataFrame(columns=["dataset_id"])

    wide = pd.concat(pieces, axis=1)
    wide = wide.sort_index(key=lambda idx: pd.to_numeric(idx, errors="coerce"))
    return wide.reset_index()


def write_summary_csvs(summary: pd.DataFrame, output_dir: Path) -> None:
    """Write long and per-metric wide summary tables."""
    output_dir.mkdir(parents=True, exist_ok=True)

    long_path = output_dir / "rank_summary_long.csv"
    summary.to_csv(long_path, index=False)

    for metric_key, metric_label in SUMMARY_METRICS:
        formatted = build_wide_formatted(summary, metric_key)
        numeric = build_wide_numeric(summary, metric_key)

        formatted_path = output_dir / f"summary_table_{metric_key}.csv"
        numeric_path = output_dir / f"summary_table_{metric_key}_numeric.csv"

        formatted.to_csv(formatted_path, index=False)
        numeric.to_csv(numeric_path, index=False)

        print(f"  {metric_label:11s} -> {formatted_path.name}, {numeric_path.name}")

    print(f"Wrote {long_path.name}")


def _methods_for_plot(summary: pd.DataFrame, dataset_id: str, metric_key: str) -> list[str]:
    present = summary.loc[
        (summary["dataset_id"] == dataset_id) & (summary["metric"] == metric_key),
        "method",
    ].tolist()
    return [method for method in METHODS if method in present]


def clean_generated_summary_plots(output_dir: Path) -> int:
    """Remove older generated rank/value PDFs before writing the new layout."""
    removed = 0
    for relative_dir in GENERATED_PLOT_DIRS:
        plot_dir = output_dir / relative_dir
        if not plot_dir.is_dir():
            continue
        for pdf_path in plot_dir.rglob("*.pdf"):
            try:
                pdf_path.unlink()
            except FileNotFoundError:
                continue
            removed += 1
    return removed


def clean_appledouble_plot_files(output_dir: Path) -> int:
    """Remove macOS AppleDouble files that some shared drives create for PDFs."""
    removed = 0
    for relative_dir in (Path("rank"), Path("value")):
        plot_dir = output_dir / relative_dir
        if not plot_dir.is_dir():
            continue
        for metadata_path in plot_dir.glob("._*.pdf"):
            try:
                metadata_path.unlink()
            except FileNotFoundError:
                continue
            removed += 1
    return removed


def _errorbar_axis(
    ax: plt.Axes,
    summary: pd.DataFrame,
    dataset_id: str,
    metric_key: str,
    metric_label: str,
    mean_col: str,
    std_col: str,
    y_label: str,
    rank_plot: bool,
) -> None:
    subset = summary[
        (summary["dataset_id"] == dataset_id) & (summary["metric"] == metric_key)
    ].copy()
    methods = [method for method in METHODS if method in set(subset["method"])]

    if not methods:
        ax.set_visible(False)
        return

    subset = subset.set_index("method")
    if rank_plot:
        methods = sorted(methods, key=lambda method: subset.loc[method, mean_col])
    else:
        methods = sorted(
            methods,
            key=lambda method: subset.loc[method, mean_col],
            reverse=True,
        )

    positions = np.arange(1, len(methods) + 1)
    means = subset.loc[methods, mean_col].to_numpy(dtype=float)
    stds = subset.loc[methods, std_col].fillna(0.0).to_numpy(dtype=float)
    colors = [METHOD_COLORS.get(method, "#888888") for method in methods]

    ax.errorbar(
        positions,
        means,
        yerr=stds,
        fmt="none",
        ecolor="#444444",
        elinewidth=1.2,
        capsize=4,
        capthick=1.2,
        zorder=2,
    )
    ax.scatter(
        positions,
        means,
        s=42,
        c=colors,
        edgecolors="white",
        linewidths=0.8,
        zorder=3,
    )

    ax.set_title(metric_label, fontsize=13, fontweight="bold", pad=8)
    ax.set_xticks(positions)
    ax.set_xticklabels(methods, rotation=35, ha="right", fontsize=9)
    ax.set_xlabel("Method", fontsize=10)
    ax.set_ylabel(y_label, fontsize=10)
    ax.grid(True, axis="y", alpha=0.28, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ymin = float(np.nanmin(means - stds))
    ymax = float(np.nanmax(means + stds))
    if rank_plot:
        max_rank = max(8.0, ymax)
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
    elif metric_key == "sil":
        span = max(0.001, ymax - ymin)
        pad = max(0.02, span * 0.12)
        ax.set_ylim(min(-0.05, ymin - pad), min(1.05, ymax + pad))
    else:
        span = max(0.001, ymax - ymin)
        pad = max(0.02, span * 0.12)
        lower = 0.0 if ymax < 0.35 else max(0.0, ymin - pad)
        ax.set_ylim(lower, min(1.05, ymax + pad))


def _errorbar_pdf(
    summary: pd.DataFrame,
    dataset_id: str,
    dataset_name: str,
    *,
    mean_col: str,
    std_col: str,
    y_label: str,
    title_suffix: str,
    output_path: Path,
    rank_plot: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metric_pages = [SUMMARY_METRICS[:2], SUMMARY_METRICS[2:]]
    wrote_page = False

    with PdfPages(output_path) as pdf:
        for page_number, metric_group in enumerate(metric_pages, start=1):
            fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
            fig.suptitle(
                f"Dataset {dataset_id} ({dataset_name}) - {title_suffix}",
                fontsize=15,
                fontweight="bold",
                y=0.98,
            )

            for ax, (metric_key, metric_label) in zip(axes, metric_group):
                _errorbar_axis(
                    ax,
                    summary,
                    dataset_id,
                    metric_key,
                    metric_label,
                    mean_col,
                    std_col,
                    y_label,
                    rank_plot,
                )

            fig.text(
                0.5,
                0.015,
                f"Page {page_number} of {len(metric_pages)}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#666666",
            )
            fig.tight_layout(rect=(0.02, 0.04, 0.98, 0.93), w_pad=2.5)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            wrote_page = True

    if not wrote_page and output_path.is_file():
        output_path.unlink()


def plot_rank_summaries(
    summary: pd.DataFrame,
    dataset_summary: dict[str, dict],
    output_dir: Path,
) -> int:
    count = 0
    for dataset_id in sorted(summary["dataset_id"].unique(), key=lambda x: int(x)):
        meta = dataset_summary.get(dataset_id, {})
        dataset_name = str(meta.get("name", "Unknown"))

        output_path = output_dir / f"dataset_{dataset_id}_rank.pdf"
        _errorbar_pdf(
            summary,
            dataset_id,
            dataset_name,
            mean_col="rank_mean",
            std_col="rank_std",
            y_label="Average rank +/- std across imbalance ratios",
            title_suffix="Rank Error Bars",
            output_path=output_path,
            rank_plot=True,
        )
        if output_path.is_file():
            count += 1
            print(f"  rank  {output_path.name}")

    return count


def plot_value_summaries(
    summary: pd.DataFrame,
    dataset_summary: dict[str, dict],
    output_dir: Path,
) -> int:
    count = 0
    for dataset_id in sorted(summary["dataset_id"].unique(), key=lambda x: int(x)):
        meta = dataset_summary.get(dataset_id, {})
        dataset_name = str(meta.get("name", "Unknown"))

        output_path = output_dir / f"dataset_{dataset_id}_value.pdf"
        _errorbar_pdf(
            summary,
            dataset_id,
            dataset_name,
            mean_col="value_mean",
            std_col="value_std",
            y_label="Average value +/- std across imbalance ratios",
            title_suffix="Metric Value Error Bars",
            output_path=output_path,
            rank_plot=False,
        )
        if output_path.is_file():
            count += 1
            print(f"  value {output_path.name}")

    return count


def build_summary_table(master_path: Path = MASTER_CSV) -> pd.DataFrame:
    """Load master metrics and return the long summary dataframe."""
    ranked = build_ranked_table(master_path)
    return summarize_by_method(ranked)


def build_ranked_table(master_path: Path = MASTER_CSV) -> pd.DataFrame:
    """Load master metrics and return one ranked row per dataset/ratio/method/metric."""
    master = load_master_table(master_path)
    long_df = melt_metrics(master)
    return assign_ranks(long_df)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build rank/value summary tables and plots from master_metrics.csv.",
    )
    parser.add_argument(
        "--master",
        type=Path,
        default=MASTER_CSV,
        help=f"Path to master metrics CSV (default: {MASTER_CSV})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PLOTS_DIR,
        help=f"Directory for CSV outputs (default: {PLOTS_DIR})",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Only write CSV summaries, skip PDF generation.",
    )
    parser.add_argument(
        "--skip-rank-plots",
        action="store_true",
        help="Skip rank error-bar PDFs.",
    )
    parser.add_argument(
        "--skip-value-plots",
        action="store_true",
        help="Skip value error-bar PDFs.",
    )
    parser.add_argument(
        "--no-clean-old-summary-plots",
        action="store_true",
        help="Keep older generated rank/value PDFs instead of removing them first.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Loading {args.master}")
    ranked = build_ranked_table(args.master)
    summary = summarize_by_method(ranked)

    print("\nWriting summary CSVs:")
    write_summary_csvs(summary, args.output_dir)

    if args.skip_plots:
        print("\nSkipping plots (--skip-plots).")
        return

    try:
        dataset_summary = load_dataset_summary()
    except FileNotFoundError:
        dataset_summary = {}

    rank_dir = args.output_dir / "rank"
    value_dir = args.output_dir / "value"

    if not args.no_clean_old_summary_plots:
        removed = clean_generated_summary_plots(args.output_dir)
        if removed:
            print(f"\nRemoved {removed} older generated rank/value PDFs.")

    if not args.skip_rank_plots:
        print(f"\nWriting rank plots to {rank_dir}/")
        n_rank = plot_rank_summaries(summary, dataset_summary, rank_dir)
        print(f"  {n_rank} rank PDFs")

    if not args.skip_value_plots:
        print(f"\nWriting value plots to {value_dir}/")
        n_value = plot_value_summaries(summary, dataset_summary, value_dir)
        print(f"  {n_value} value PDFs")

    removed_metadata = clean_appledouble_plot_files(args.output_dir)
    if removed_metadata:
        print(f"\nRemoved {removed_metadata} generated metadata PDF files.")

    print("\nDone.")


if __name__ == "__main__":
    main()
