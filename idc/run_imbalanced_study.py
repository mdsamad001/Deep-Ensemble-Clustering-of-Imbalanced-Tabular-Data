import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor

import dataset as dataset_module
from imbalanced_func import make_synthetic_ratio
from imbalanced_trainer import ImbalancedStudyModule
from openml_loader import InMemoryDataset, load_openml_xy

OPENML_IDS = [50, 15, 151, 1063, 1480, 1510, 37, 40994, 1050, 1067, 3, 31, 1049, 1068, 1464, 44]
RATIOS = [1, 2, 3, 5, 7, 10, 15]

OUTPUT_DIR = "outputs/imbalanced"
LABELS_DIR = os.path.join(OUTPUT_DIR, "labels")
CSV_PATH = os.path.join(OUTPUT_DIR, "results_imbalanced.csv")

RESULT_COLUMNS = [
    "openml_id",
    "ratio",
    "ratio_label",
    "seed",
    "train_time_min",
    "n_samples",
    "n_minority",
    "n_majority",
    "acc",
    "ari",
    "nmi",
    "sil_score",
    "purity_score",
    "labels_path",
]


DATA_SEED = 42


def imbalance_random_state(openml_id, ratio):
    return DATA_SEED


def register_in_memory_dataset():
    dataset_module.InMemoryDataset = InMemoryDataset


def load_completed_runs(csv_path):
    if not os.path.exists(csv_path):
        return set(), []

    results_df = pd.read_csv(csv_path)
    completed_runs = {
        (int(row["openml_id"]), int(row["ratio"]), int(row["seed"]))
        for _, row in results_df.iterrows()
        if pd.notna(row.get("openml_id")) and pd.notna(row.get("ratio")) and pd.notna(row.get("seed"))
    }
    return completed_runs, results_df.to_dict("records")


def save_results_csv(results_rows):
    results_df = pd.DataFrame(results_rows, columns=RESULT_COLUMNS)
    results_df.to_csv(CSV_PATH, index=False)


def save_labels(openml_id, ratio, seed, y_true, y_pred):
    ds_dir = os.path.join(LABELS_DIR, str(openml_id))
    os.makedirs(ds_dir, exist_ok=True)
    labels_path = os.path.join(ds_dir, f"ratio_{ratio}_seed_{seed}.npz")
    np.savez(labels_path, y_true=y_true, y_pred=y_pred)
    return labels_path


def count_class_sizes(y):
    classes, counts = np.unique(y, return_counts=True)
    minority = int(counts.min())
    majority = int(counts.max())
    return minority, majority


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="cfg/cfg_1510.yaml")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LABELS_DIR, exist_ok=True)
    register_in_memory_dataset()

    completed_runs, results_rows = load_completed_runs(CSV_PATH)

    for openml_id in OPENML_IDS:
        print(f"Loading OpenML dataset {openml_id}")
        cfg = OmegaConf.load(args.cfg)
        X, y = load_openml_xy(
            openml_id=openml_id,
            scaler_name=cfg.scaler,
            max_samples=cfg.get("max_samples"),
        )

        for ratio in RATIOS:
            ratio_label = f"1:{ratio}"
            random_state = imbalance_random_state(openml_id, ratio)
            X_ratio, y_ratio = make_synthetic_ratio(
                X, y, a=1, b=ratio, random_state=random_state
            )
            n_minority, n_majority = count_class_sizes(y_ratio)

            for seed in range(cfg.seeds):
                run_key = (openml_id, ratio, seed)
                if run_key in completed_runs:
                    print(f"Skipping openml_id={openml_id}, ratio={ratio_label}, seed={seed}; already saved")
                    continue

                cfg.seed = seed
                cfg.dataset = "InMemoryDataset"
                InMemoryDataset.set_data(X_ratio, y_ratio)

                torch.use_deterministic_algorithms(True)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
                seed_everything(seed)
                np.random.seed(seed)

                model = None
                trainer = None
                try:
                    model = ImbalancedStudyModule(cfg)
                    trainer = Trainer(
                        **cfg.trainer,
                        callbacks=[LearningRateMonitor(logging_interval="step")],
                    )
                    train_start = time.time()
                    trainer.fit(model)
                    train_time = time.time() - train_start

                    final_metrics = model.evaluate_final()
                    labels_path = save_labels(
                        openml_id=openml_id,
                        ratio=ratio,
                        seed=seed,
                        y_true=final_metrics["y_true"],
                        y_pred=final_metrics["y_pred"],
                    )

                    results_rows.append({
                        "openml_id": openml_id,
                        "ratio": ratio,
                        "ratio_label": ratio_label,
                        "seed": seed,
                        "train_time_min": f"{train_time / 60:.2f}",
                        "n_samples": len(y_ratio),
                        "n_minority": n_minority,
                        "n_majority": n_majority,
                        "acc": final_metrics["acc"],
                        "ari": final_metrics["ari"],
                        "nmi": final_metrics["nmi"],
                        "sil_score": final_metrics["sil_score"],
                        "purity_score": final_metrics["purity_score"],
                        "labels_path": labels_path,
                    })
                    completed_runs.add(run_key)
                    save_results_csv(results_rows)
                except torch.OutOfMemoryError as exc:
                    print(
                        f"Skipping openml_id={openml_id}, ratio={ratio_label}, seed={seed} due to CUDA OOM: {exc}"
                    )
                finally:
                    del trainer
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
