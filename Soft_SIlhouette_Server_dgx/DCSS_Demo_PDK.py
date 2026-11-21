#!/usr/bin/env python3
"""Ratio study training + imbalance metric plotting (from DCSS_Demo_PDK.ipynb)."""

import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

path_to_module = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, path_to_module)

from Autoencoder import Autoencoder, CD_Autoencoder
from Datasets.Datasets import get_dataloader_from_arrays, get_openml_np
from Evaluations.Evaluation import Evaluator
from imbalanced_func import make_synthetic_ratio
from Visualization import Visualization

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.cuda.set_device(device)

# ── Ratio study config ────────────────────────────────────────────────────────
# openml_ids = [50, 15, 151, 1063, 1480, 1510, 37, 40994, 1050, 1067, 3, 31, 1049, 1068, 1464, 44]
openml_ids = [151, 1063, 1480, 1510, 37, 40994, 1050]
ratios = [1, 2, 3, 5, 7, 10, 15]  # minority:majority = 1:N
n_runs = 1
is_mlp_ae = True
plot_tsne = False

results_dir = os.path.join(path_to_module, "Results", "ratio_study")
dataset_summary_path = os.path.join(path_to_module, "openml_40_dataset_summary.csv")

# ── Shared hyperparameters ────────────────────────────────────────────────────
batch_size = 256
latent_dim = 10
negative_slope = 0
n_pret_epochs = 1000
pret_lr = 5e-4
sil_lambda = 0.01
entr_lambda = 0.01
n_epochs = 100
lr = 5e-4
use_pretrain = True

metric_cols = ["final_SIL", "final_PUR", "final_ACC", "final_NMI", "final_ARI"]


def set_train_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_natural_ratio(openml_id, info_df):
    rows = info_df[info_df["OpenML"] == openml_id]
    if rows.empty:
        return None
    ratio_str = str(rows.iloc[0]["Class sample ratio"])
    return float(ratio_str.replace(" ", "").split(":")[1])


def run_ratio_study(visualization):
    csv_path = os.path.join(results_dir, "all_results.csv")
    data_cache_dir = os.path.join(results_dir, "data")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(data_cache_dir, exist_ok=True)

    for openml_id in openml_ids:
        X_full, y_full = get_openml_np(dataset_id=openml_id)
        print(
            f"\nLoaded openml_{openml_id}: {X_full.shape[0]} samples, "
            f"{X_full.shape[1]} features"
        )

        for ratio in ratios:
            data_seed = 42  # synthetic imbalance sampling seed (same for every dataset/ratio)
            train_seed_base = openml_id * 10000 + ratio
            X, y = make_synthetic_ratio(X_full, y_full, 1, ratio, random_state=data_seed)
            dataset_name = f"openml_{openml_id}_ratio_1_{ratio}"
            _, counts = np.unique(y, return_counts=True)
            n_minority, n_majority = int(counts.min()), int(counts.max())

            data_path = os.path.join(data_cache_dir, f"{dataset_name}.csv")
            if not os.path.exists(data_path):
                feat_df = pd.DataFrame(X, columns=[f"feat_{k}" for k in range(X.shape[1])])
                feat_df["label"] = y
                feat_df.to_csv(data_path, index=False)

            dataloader, input_dim, _, _ = get_dataloader_from_arrays(
                X, y, batch_size, shuffle=False
            )
            n_clusters = 2

            print(f'\n{"=" * 60}')
            print(f"  Dataset: {dataset_name}  ({n_minority}:{n_majority})")
            print(f'{"=" * 60}')
            print(f"input_dim={input_dim}, n_clusters={n_clusters}, n_samples={len(y)}")

            for run in range(n_runs):
                set_train_seed(train_seed_base + run)

                if is_mlp_ae:
                    autoencoder = Autoencoder(
                        device=device,
                        n_clusters=n_clusters,
                        input_dim=input_dim,
                        latent_dim=latent_dim,
                        negative_slope=negative_slope,
                    )
                else:
                    autoencoder = CD_Autoencoder(
                        device=device,
                        n_clusters=n_clusters,
                        input_dim=input_dim,
                        latent_dim=latent_dim,
                        negative_slope=negative_slope,
                    )

                autoencoder.set_general_training_variables(
                    dataloader=dataloader, batch_size=batch_size
                )
                autoencoder.set_pretraining_variables(
                    n_pret_epochs=n_pret_epochs, pret_lr=pret_lr
                )
                autoencoder.set_training_variables(
                    n_epochs=n_epochs,
                    lr=lr,
                    sil_lambda=sil_lambda,
                    entr_lambda=entr_lambda,
                )
                autoencoder.set_path_variables(
                    path_to_module=path_to_module,
                    dataset_name=f"ratio_study/{dataset_name}",
                )
                autoencoder.set_path()
                autoencoder = autoencoder.to(device)

                total_start = time.time()
                pret_start = time.time()
                if use_pretrain:
                    autoencoder.pretrain_autoencoder()
                    autoencoder.save_pretrained_weights()
                else:
                    model_save_path = (
                        autoencoder.data_dir_path + "/Weigths/autoencoder_weights.pth"
                    )
                    autoencoder.load_state_dict(torch.load(model_save_path))
                pret_time = time.time() - pret_start
                print(f"Pretrain time: {pret_time:.2f}s ({pret_time / 60:.2f} min)")

                autoencoder.kmeans_initialization()

                train_start = time.time()
                latent_data, labels, clustering = autoencoder.train_autoencoder()
                train_time = time.time() - train_start
                total_time = time.time() - total_start
                print(f"Train time: {train_time:.2f}s ({train_time / 60:.2f} min)")

                evaluator = Evaluator()
                acc, pur, nmi, ari, sil = evaluator.evaluate_model(
                    data=latent_data, labels_true=labels, labels_pred=clustering
                )
                evaluator.print_evaluation()

                if plot_tsne:
                    cluster_centers = (
                        autoencoder.get_cluster_centers().cpu().detach().numpy()
                    )
                    _, latent_vis, labels_vis = autoencoder.get_latent_data()
                    visualization.plot_tsne(
                        latent_vis,
                        labels_vis,
                        clustering,
                        cluster_centers,
                        autoencoder.data_dir_path,
                        run,
                    )

                summary = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "openml_id": openml_id,
                    "ratio": ratio,
                    "run": run,
                    "data_seed": data_seed,
                    "train_seed": train_seed_base + run,
                    "dataset_name": dataset_name,
                    "n_samples": len(y),
                    "n_minority": n_minority,
                    "n_majority": n_majority,
                    "input_dim": input_dim,
                    "n_clusters": n_clusters,
                    "latent_dim": latent_dim,
                    "is_mlp_ae": is_mlp_ae,
                    "use_pretrain": use_pretrain,
                    "n_pret_epochs": n_pret_epochs,
                    "n_epochs": n_epochs,
                    "final_ACC": round(acc, 4),
                    "final_PUR": round(pur, 4),
                    "final_NMI": round(nmi, 4),
                    "final_ARI": round(ari, 4),
                    "final_SIL": round(sil, 4),
                    "pretrain_time_sec": round(pret_time, 2),
                    "train_time_sec": round(train_time, 2),
                    "total_time_sec": round(total_time, 2),
                }
                summary_df = pd.DataFrame([summary])
                write_header = not os.path.exists(csv_path)
                summary_df.to_csv(csv_path, mode="a", header=write_header, index=False)
                print(f"Row saved to: {csv_path}")

                embeddings_df = pd.DataFrame(latent_data)
                embeddings_df.columns = [
                    f"dim_{k}" for k in range(embeddings_df.shape[1])
                ]
                embeddings_df.insert(0, "sample_idx", np.arange(len(labels)))
                embeddings_df["cluster"] = clustering
                embeddings_df["label"] = labels
                embeddings_path = os.path.join(
                    autoencoder.data_dir_path, f"embeddings_results_{run}.csv"
                )
                os.makedirs(autoencoder.data_dir_path, exist_ok=True)
                embeddings_df.to_csv(embeddings_path, index=False)
                print(f"Embeddings saved to: {embeddings_path}")

    print(f"\nAll done. Results in: {csv_path}")


def plot_ratio_metrics(visualization):
    csv_path = os.path.join(results_dir, "all_results.csv")
    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    if not os.path.exists(csv_path):
        print(f"No results found at {csv_path}")
        return

    summary_df = pd.read_csv(csv_path)
    if "timestamp" in summary_df.columns:
        summary_df = summary_df.sort_values("timestamp").drop_duplicates(
            subset=["openml_id", "ratio"], keep="last"
        )

    dataset_info = pd.read_csv(dataset_summary_path)
    dataset_ids = sorted(summary_df["openml_id"].unique())
    print(
        f"Found {len(dataset_ids)} datasets in {csv_path}: "
        f"{[int(x) for x in dataset_ids]}"
    )

    for openml_id in dataset_ids:
        openml_id = int(openml_id)
        sub = summary_df[summary_df["openml_id"] == openml_id]
        if sub.empty:
            print(f"  Skipping openml_{openml_id}: no rows")
            continue
        natural_ratio = get_natural_ratio(openml_id, dataset_info)
        out_path = os.path.join(plots_dir, f"openml_{openml_id}_metrics.pdf")
        visualization.plot_ratio_metrics_pdf(
            summary_df, openml_id, metric_cols, out_path, natural_ratio=natural_ratio
        )
        ratio_label = (
            f"1:{natural_ratio:.2f}" if natural_ratio is not None else "unknown"
        )
        print(
            f"  Plot saved: {out_path}  "
            f"(natural ratio: {ratio_label}, {len(sub)} ratio points)"
        )

    print(f"\nDone. All plots in: {plots_dir}")


def main():
    visualization = Visualization()
    run_ratio_study(visualization)
    plot_ratio_metrics(visualization)


if __name__ == "__main__":
    main()
