import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

METRICS = ["acc", "ari", "nmi", "sil_score", "purity_score"]
METRIC_LABELS = {
    "acc": "ACC",
    "ari": "ARI",
    "nmi": "NMI",
    "sil_score": "Silhouette",
    "purity_score": "Purity",
}


def parse_class_sample_ratio(ratio_str):
    parts = [float(part.strip()) for part in str(ratio_str).split(":")]
    if len(parts) < 2:
        raise ValueError(f"Could not parse class sample ratio: {ratio_str}")
    return parts[1] / parts[0]


def load_natural_ratios(summary_path):
    summary_df = pd.read_csv(summary_path)
    summary_df = summary_df.drop_duplicates(subset=["OpenML"], keep="first")
    return {
        int(row["OpenML"]): parse_class_sample_ratio(row["Class sample ratio"])
        for _, row in summary_df.iterrows()
    }


def plot_dataset(results_df, openml_id, natural_ratio, output_dir):
    subset = results_df[results_df["openml_id"] == openml_id].copy()
    if subset.empty:
        return

    subset = subset.sort_values("ratio")
    fig, ax = plt.subplots(figsize=(8, 5))

    for metric in METRICS:
        if metric not in subset.columns:
            continue
        ax.plot(
            subset["ratio"],
            subset[metric],
            marker="o",
            linewidth=1.8,
            label=METRIC_LABELS[metric],
        )

    ax.axvline(
        natural_ratio,
        linestyle="--",
        color="black",
        linewidth=1.5,
        label=f"natural ratio ({natural_ratio:.2f})",
    )
    ax.set_xlabel("Synthetic imbalance ratio (1 : x)")
    ax.set_ylabel("Evaluation score")
    ax.set_title(f"OpenML dataset {openml_id}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    output_path = os.path.join(output_dir, f"{openml_id}.pdf")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=str,
        default="outputs/imbalanced/results_imbalanced.csv",
    )
    parser.add_argument(
        "--summary",
        type=str,
        default="openml_40_dataset_summary.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/imbalanced/plots",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    results_df = pd.read_csv(args.results)
    natural_ratios = load_natural_ratios(args.summary)

    for openml_id in sorted(results_df["openml_id"].unique()):
        if int(openml_id) not in natural_ratios:
            print(f"Skipping OpenML {openml_id}; natural ratio not found in summary CSV")
            continue
        plot_dataset(
            results_df=results_df,
            openml_id=int(openml_id),
            natural_ratio=natural_ratios[int(openml_id)],
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
