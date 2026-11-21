#!/usr/bin/env python3
"""Build unified metrics table and generate per-dataset PDF plots."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
GCEALS_DIR = ROOT / "GCEALS Ensemble and Kmeans, GMM"
PLOTS_DIR = ROOT / "plots"
SUMMARY_PATH = ROOT / "openML_dataset_summary.csv"

RATIOS = [1, 2, 3, 5, 7, 10, 15]
METRICS = [
    ("acc", "ACC"),
    ("nmi", "NMI"),
    ("ari", "ARI"),
    ("purity", "Purity"),
    ("sil", "Silhouette"),
]

METHODS = [
    "K-means",
    "GMM",
    "GCEALS",
    "KGG",
    "IDC",
    "TabClustPFN",
    "Soft-Silhouette",
    "QGRL",
]

METHOD_COLORS = {
    "K-means": "#4477AA",
    "GMM": "#EE6677",
    "GCEALS": "#228833",
    "KGG": "#CCBB44",
    "IDC": "#AA3377",
    "TabClustPFN": "#66CCEE",
    "Soft-Silhouette": "#882255",
    "QGRL": "#333333",
}

METHOD_MARKERS = {
    "K-means": "o",
    "GMM": "s",
    "GCEALS": "^",
    "KGG": "D",
    "IDC": "v",
    "TabClustPFN": "P",
    "Soft-Silhouette": "X",
    "QGRL": "*",
}

METHOD_LINESTYLES = {
    "K-means": "-",
    "GMM": "--",
    "GCEALS": "-.",
    "KGG": ":",
    "IDC": (0, (3, 1, 1, 1)),
    "TabClustPFN": (0, (5, 1)),
    "Soft-Silhouette": (0, (3, 3)),
    "QGRL": (0, (1, 1)),
}

# Total horizontal spread (in ratio units) for dodging markers at the same x.
DODGE_SPAN = 0.28


def _float(value: str | None) -> float | None:
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_real_ratio(ratio_str: str) -> float:
    """Return majority/minority ratio from a Class sample ratio string."""
    parts = [float(x.strip()) for x in ratio_str.split(":")]
    if len(parts) < 2:
        raise ValueError(f"Cannot parse ratio string: {ratio_str!r}")
    return max(parts) / min(parts)


def load_dataset_summary() -> dict[str, dict[str, str | float]]:
    summary: dict[str, dict[str, str | float]] = {}
    with open(SUMMARY_PATH, newline="") as handle:
        for row in csv.DictReader(handle):
            dataset_id = str(row["OpenML"]).strip()
            if dataset_id in summary:
                continue
            summary[dataset_id] = {
                "name": row["Name"].strip(),
                "real_ratio": parse_real_ratio(row["Class sample ratio"]),
            }
    return summary


def add_row(rows: list[dict], dataset_id: str, ratio: int, method: str, metrics: dict[str, float | None]) -> None:
    rows.append(
        {
            "dataset_id": str(dataset_id),
            "ratio": ratio,
            "method": method,
            **metrics,
        }
    )


def load_kmeans_gmm(path: Path, method: str) -> list[dict]:
    rows: list[dict] = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            add_row(
                rows,
                row["dataset_id"],
                int(float(row["ratio_b"])),
                method,
                {
                    "acc": _float(row["acc"]),
                    "nmi": _float(row["nmi"]),
                    "ari": _float(row["ari"]),
                    "purity": _float(row["purity"]),
                    "sil": _float(row["sil_score"]),
                },
            )
    return rows


def load_gceals() -> list[dict]:
    rows: list[dict] = []
    for ratio in RATIOS:
        metrics_path = (
            GCEALS_DIR
            / f"ratio_1.0_{ratio}.0"
            / "binary_class_result"
            / "ensemble"
            / "ensemble_metrics.csv"
        )
        with open(metrics_path, newline="") as handle:
            for row in csv.DictReader(handle):
                add_row(
                    rows,
                    row["dataset_id"],
                    ratio,
                    "GCEALS",
                    {
                        "acc": _float(row["hard_acc"]),
                        "nmi": _float(row["hard_nmi"]),
                        "ari": _float(row["hard_ari"]),
                        "purity": _float(row["hard_purity"]),
                        "sil": _float(row["hard_sil_score"]),
                    },
                )
    return rows


def load_kgg() -> list[dict]:
    rows: list[dict] = []
    with open(ROOT / "KGG" / "kgg_metrics_all.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            add_row(
                rows,
                row["dataset_id"],
                int(float(row["ratio_b"])),
                "KGG",
                {
                    "acc": _float(row["acc"]),
                    "nmi": _float(row["nmi"]),
                    "ari": _float(row["ari"]),
                    "purity": _float(row["purity"]),
                    "sil": _float(row["sil_score"]),
                },
            )
    return rows


def load_idc() -> list[dict]:
    rows: list[dict] = []
    with open(ROOT / "IDC" / "results_imbalanced.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            add_row(
                rows,
                row["openml_id"],
                int(row["ratio"]),
                "IDC",
                {
                    "acc": _float(row["acc"]),
                    "nmi": _float(row["nmi"]),
                    "ari": _float(row["ari"]),
                    "purity": _float(row["purity_score"]),
                    "sil": _float(row["sil_score"]),
                },
            )
    return rows


def load_tabclustpfn() -> list[dict]:
    rows: list[dict] = []
    with open(ROOT / "TabClustPFN" / "scores.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            add_row(
                rows,
                row["dataset_name"],
                int(row["imbalance_ratio"]),
                "TabClustPFN",
                {
                    "acc": _float(row["ACC"]),
                    "nmi": _float(row["NMI"]),
                    "ari": _float(row["ARI"]),
                    "purity": _float(row["Purity"]),
                    "sil": _float(row["Silhouette"]),
                },
            )
    return rows


def load_soft_silhouette() -> list[dict]:
    latest: dict[tuple[str, int], dict] = {}
    with open(ROOT / "Soft-Silhouette" / "all_results.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (str(row["openml_id"]), int(row["ratio"]))
            timestamp = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S")
            current = latest.get(key)
            if current is None or timestamp > current["timestamp"]:
                latest[key] = {"timestamp": timestamp, "row": row}

    rows: list[dict] = []
    for (dataset_id, ratio), payload in sorted(latest.items()):
        row = payload["row"]
        add_row(
            rows,
            dataset_id,
            ratio,
            "Soft-Silhouette",
            {
                "acc": _float(row["final_ACC"]),
                "nmi": _float(row["final_NMI"]),
                "ari": _float(row["final_ARI"]),
                "purity": _float(row["final_PUR"]),
                "sil": _float(row["final_SIL"]),
            },
        )
    return rows


def load_qgrl() -> list[dict]:
    rows: list[dict] = []
    with open(ROOT / "QGRL" / "results_imbalanced.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            add_row(
                rows,
                row["dataset"],
                int(row["ratio"]),
                "QGRL",
                {
                    "acc": _float(row["acc"]),
                    "nmi": _float(row["nmi"]),
                    "ari": _float(row["ari"]),
                    "purity": _float(row["purity"]),
                    "sil": _float(row["sil"]),
                },
            )
    return rows


def build_master_rows() -> list[dict]:
    rows: list[dict] = []
    rows.extend(load_kmeans_gmm(GCEALS_DIR / "kmeans_metrics_all.csv", "K-means"))
    rows.extend(load_kmeans_gmm(GCEALS_DIR / "gmm_metrics_all.csv", "GMM"))
    rows.extend(load_gceals())
    rows.extend(load_kgg())
    rows.extend(load_idc())
    rows.extend(load_tabclustpfn())
    rows.extend(load_soft_silhouette())
    rows.extend(load_qgrl())
    return rows


def write_master_csv(rows: list[dict]) -> None:
    PLOTS_DIR.mkdir(exist_ok=True)
    fieldnames = ["dataset_id", "ratio", "method", "acc", "nmi", "ari", "purity", "sil"]
    with open(PLOTS_DIR / "master_metrics.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (int(r["dataset_id"]), r["method"], r["ratio"])))


def index_rows(rows: list[dict]) -> dict[tuple[str, str, int], dict]:
    return {(row["dataset_id"], row["method"], row["ratio"]): row for row in rows}


def _methods_present(dataset_id: str, indexed_rows: dict[tuple[str, str, int], dict]) -> list[str]:
    present = []
    for method in METHODS:
        if any((dataset_id, method, ratio) in indexed_rows for ratio in RATIOS):
            present.append(method)
    return present


def _x_limits(real_ratio: float) -> tuple[float, float]:
    pad = DODGE_SPAN / 2 + 0.15
    return 1 - pad, max(max(RATIOS), real_ratio) + pad


def _dodged_x(ratio: int, method_index: int, n_methods: int) -> float:
    """Shift x slightly so markers at the same ratio do not stack."""
    if n_methods <= 1:
        return float(ratio)
    step = DODGE_SPAN / (n_methods - 1)
    offset = -DODGE_SPAN / 2 + method_index * step
    return ratio + offset


def _build_legend(methods: list[str]) -> list[Line2D]:
    elements = [
        Line2D(
            [0],
            [0],
            color=METHOD_COLORS[method],
            marker=METHOD_MARKERS[method],
            linestyle=METHOD_LINESTYLES[method],
            linewidth=2.0,
            markersize=8,
            markerfacecolor=METHOD_COLORS[method],
            markeredgecolor="white",
            markeredgewidth=0.9,
            label=method,
        )
        for method in methods
    ]
    elements.append(
        Line2D(
            [0],
            [0],
            color="#333333",
            linestyle="--",
            linewidth=1.8,
            label="Real dataset ratio",
        )
    )
    return elements


def plot_dataset(
    dataset_id: str,
    dataset_name: str,
    real_ratio: float,
    indexed_rows: dict[tuple[str, str, int], dict],
    output_path: Path,
) -> None:
    methods = _methods_present(dataset_id, indexed_rows)
    x_min, x_max = _x_limits(real_ratio)

    fig = plt.figure(figsize=(12, 14), constrained_layout=False)
    gs = fig.add_gridspec(
        nrows=6,
        ncols=1,
        height_ratios=[0.45, 1.0, 1.0, 1.0, 1.0, 1.0],
        hspace=0.28,
        top=0.94,
        bottom=0.06,
        left=0.10,
        right=0.97,
    )

    legend_ax = fig.add_subplot(gs[0, 0])
    legend_ax.axis("off")
    legend_ax.legend(
        handles=_build_legend(methods),
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=10,
        columnspacing=1.2,
        handletextpad=0.5,
    )

    metric_axes: list[plt.Axes] = []
    for i in range(5):
        if i == 0:
            metric_axes.append(fig.add_subplot(gs[i + 1, 0]))
        else:
            metric_axes.append(fig.add_subplot(gs[i + 1, 0], sharex=metric_axes[0]))

    for ax, (metric_key, metric_label) in zip(metric_axes, METRICS):
        n_methods = len(methods)
        for method_index, method in enumerate(methods):
            true_xs: list[int] = []
            ys: list[float] = []
            for ratio in RATIOS:
                row = indexed_rows.get((dataset_id, method, ratio))
                if row is None:
                    continue
                value = row.get(metric_key)
                if value is None:
                    continue
                true_xs.append(ratio)
                ys.append(value)

            if not true_xs:
                continue

            color = METHOD_COLORS[method]
            dodged_xs = [_dodged_x(x, method_index, n_methods) for x in true_xs]

            # Trend line at true ratio positions.
            ax.plot(
                true_xs,
                ys,
                color=color,
                linestyle=METHOD_LINESTYLES[method],
                linewidth=1.4,
                alpha=0.45,
                zorder=2 + method_index,
            )
            # Markers offset horizontally so they do not stack.
            ax.scatter(
                dodged_xs,
                ys,
                c=color,
                marker=METHOD_MARKERS[method],
                s=70,
                edgecolors="white",
                linewidths=1.1,
                zorder=10 + method_index,
            )

        ax.axvline(
            real_ratio,
            color="#333333",
            linestyle="--",
            linewidth=1.5,
            alpha=0.85,
            zorder=2,
        )
        ax.set_title(metric_label, fontsize=12, pad=6)
        ax.set_xlim(x_min, x_max)
        ax.set_xticks(RATIOS)
        ax.set_xticklabels([str(r) for r in RATIOS])
        ax.grid(True, axis="y", alpha=0.3, linewidth=0.8)
        ax.grid(True, axis="x", alpha=0.15, linewidth=0.6)

        if metric_key == "sil":
            values = [
                indexed_rows[(dataset_id, method, ratio)][metric_key]
                for method in methods
                for ratio in RATIOS
                if (dataset_id, method, ratio) in indexed_rows
                and indexed_rows[(dataset_id, method, ratio)].get(metric_key) is not None
            ]
            if values:
                y_min = min(min(values), 0.0)
                y_max = max(values)
                pad = max(0.05, (y_max - y_min) * 0.12)
                ax.set_ylim(y_min - pad, y_max + pad)
        else:
            ax.set_ylim(-0.02, 1.02)

    metric_axes[-1].set_xlabel("Imbalance ratio (1 : r)", fontsize=11)
    for ax in metric_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    fig.suptitle(
        f"Dataset {dataset_id} — {dataset_name}   (natural class ratio 1:{real_ratio:.2f})",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    summary = load_dataset_summary()
    rows = build_master_rows()
    write_master_csv(rows)
    indexed_rows = index_rows(rows)

    dataset_ids = sorted({row["dataset_id"] for row in rows}, key=lambda x: int(x))
    PLOTS_DIR.mkdir(exist_ok=True)

    for dataset_id in dataset_ids:
        meta = summary[dataset_id]
        output_path = PLOTS_DIR / f"dataset_{dataset_id}_metrics.pdf"
        plot_dataset(
            dataset_id,
            str(meta["name"]),
            float(meta["real_ratio"]),
            indexed_rows,
            output_path,
        )
        print(f"Wrote {output_path.name}")

    print(f"\nDone: {len(dataset_ids)} PDFs in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
