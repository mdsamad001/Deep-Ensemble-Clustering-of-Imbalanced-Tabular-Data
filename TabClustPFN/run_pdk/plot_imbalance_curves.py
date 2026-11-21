#!/usr/bin/env python3
"""Plot clustering metrics vs synthetic imbalance ratio, one PDF per OpenML dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

METRICS = ["ARI", "NMI", "ACC", "Purity", "Silhouette"]
DEFAULT_RATIOS = [1, 2, 3, 5, 7, 10, 15]
OPENML_IDS = [50, 151, 1063, 1480, 1510, 37, 40994, 1050, 1067, 3, 31, 1049, 1068, 1464, 44]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot imbalance experiment curves per OpenML dataset.")
    parser.add_argument(
        "--scores",
        default="results/imbalanced/scores.csv",
        help="Scores CSV from imbalanced runs.",
    )
    parser.add_argument(
        "--summary",
        default="openml_40_dataset_summary.csv",
        help="Dataset summary CSV with natural class ratios.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/imbalanced/plots",
        help="Directory for output PDF files.",
    )
    parser.add_argument(
        "--openml-ids",
        nargs="+",
        type=int,
        default=OPENML_IDS,
        help="OpenML dataset IDs to plot.",
    )
    return parser.parse_args()


def parse_natural_ratio(ratio_str: str) -> float | None:
    """Parse '1 : 3.88' or '1 : 1.87' into majority/minority ratio (max/min of parts)."""
    if not isinstance(ratio_str, str) or not ratio_str.strip():
        return None
    parts = [float(x.strip()) for x in ratio_str.split(":") if x.strip()]
    if len(parts) < 2:
        return None
    return max(parts) / min(parts)


def load_natural_ratios(summary_path: Path) -> dict[int, float]:
    df = pd.read_csv(summary_path)
    id_col = "OpenML" if "OpenML" in df.columns else df.columns[0]
    ratio_col = "Class sample ratio"
    if ratio_col not in df.columns:
        raise ValueError(f"Column '{ratio_col}' not found in {summary_path}")

    ratios: dict[int, float] = {}
    for _, row in df.iterrows():
        try:
            openml_id = int(row[id_col])
        except (TypeError, ValueError):
            continue
        natural = parse_natural_ratio(str(row[ratio_col]))
        if natural is not None:
            ratios[openml_id] = natural
    return ratios


def load_dataset_names(summary_path: Path) -> dict[int, str]:
    df = pd.read_csv(summary_path)
    id_col = "OpenML" if "OpenML" in df.columns else df.columns[0]
    name_col = "Name" if "Name" in df.columns else None
    if name_col is None:
        return {}
    names: dict[int, str] = {}
    for _, row in df.iterrows():
        try:
            names[int(row[id_col])] = str(row[name_col])
        except (TypeError, ValueError):
            continue
    return names


def plot_dataset(
    scores: pd.DataFrame,
    openml_id: int,
    natural_ratio: float | None,
    dataset_name: str | None,
    output_path: Path,
) -> None:
    subset = scores[scores["dataset_name"].astype(str) == str(openml_id)].copy()
    if subset.empty:
        print(f"  Skipping OpenML {openml_id}: no scores found")
        return

    subset["imbalance_ratio"] = pd.to_numeric(subset["imbalance_ratio"], errors="coerce")
    subset = subset.dropna(subset=["imbalance_ratio"])
    subset = subset.sort_values("imbalance_ratio")
    # Keep latest row per ratio if reruns exist
    subset = subset.drop_duplicates(subset=["imbalance_ratio"], keep="last")

    x = subset["imbalance_ratio"].values
    fig, ax = plt.subplots(figsize=(8, 5))

    for metric in METRICS:
        if metric not in subset.columns:
            continue
        y = pd.to_numeric(subset[metric], errors="coerce").values
        ax.plot(x, y, marker="o", linewidth=1.5, label=metric)

    if natural_ratio is not None:
        ax.axvline(
            natural_ratio,
            color="gray",
            linestyle="--",
            linewidth=1.5,
            label=f"natural ratio ({natural_ratio:.2f})",
        )

    ax.set_xlabel("Imbalance ratio (1 : x)")
    ax.set_ylabel("Metric value")
    title_name = dataset_name or f"OpenML {openml_id}"
    ax.set_title(f"{title_name} (OpenML {openml_id})")
    ax.set_xticks(DEFAULT_RATIOS)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, format="pdf")
    plt.close(fig)
    print(f"  Wrote {output_path}")


def main() -> None:
    args = parse_args()
    scores_path = Path(args.scores)
    summary_path = Path(args.summary)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not scores_path.exists():
        raise FileNotFoundError(f"Scores file not found: {scores_path}")

    scores = pd.read_csv(scores_path)
    natural_ratios = load_natural_ratios(summary_path)
    dataset_names = load_dataset_names(summary_path)

    print(f"Plotting {len(args.openml_ids)} datasets from {scores_path}")
    for openml_id in args.openml_ids:
        plot_dataset(
            scores=scores,
            openml_id=openml_id,
            natural_ratio=natural_ratios.get(openml_id),
            dataset_name=dataset_names.get(openml_id),
            output_path=output_dir / f"openml_{openml_id}.pdf",
        )

    print(f"Done. PDFs in {output_dir}")


if __name__ == "__main__":
    main()
