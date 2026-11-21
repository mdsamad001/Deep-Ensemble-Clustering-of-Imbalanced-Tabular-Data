from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from pipeline_utils import (
    ROOT,
    append_failure_log,
    cfg_path,
    load_canonical,
    load_config,
    method_run_dir,
    run_command,
    write_failed_result,
    write_metrics_and_predictions,
)


def _standardize(X: np.ndarray) -> np.ndarray:
    X = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return preprocessing.StandardScaler().fit_transform(X)


def run_kmeans_or_gmm(cfg: dict, method: str, dataset_id: int, ratio: int, seed: int) -> None:
    X, y, sample_index, _meta = load_canonical(cfg, dataset_id, ratio, variant="ohe")
    X_scaled = _standardize(X)
    n_clusters = len(np.unique(y))
    t0 = time.time()
    if method == "kmeans":
        model = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=seed)
        y_pred = model.fit_predict(X_scaled.astype(np.float64))
    else:
        model = GaussianMixture(n_components=n_clusters, init_params="kmeans", random_state=seed, reg_covar=1e-3)
        y_pred = model.fit_predict(X_scaled.astype(np.float64))
    runtime = time.time() - t0
    write_metrics_and_predictions(
        cfg, method, dataset_id, ratio, seed, y, y_pred, sample_index, runtime, X_for_silhouette=X_scaled
    )
    print(f"[ok] {method} dataset={dataset_id} ratio=1:{ratio} seed={seed}")


def _copy_gceals_input(cfg: dict, dataset_id: int, ratio: int, seed: int) -> str:
    src = cfg_path(cfg, "canonical_data") / f"dataset_{dataset_id}" / f"ratio_1_{ratio}" / "data_ohe.csv"
    # GCEALS uses args.data_path inside filenames, so avoid slashes here.
    dst = cfg_path(cfg, "gceals_root") / f"repro_input_ds{dataset_id}_r{ratio}_seed{seed}.csv"
    shutil.copyfile(src, dst)
    return dst.name


def _aggregate_gceals_clusters(scores_dir: Path, dataset_id: int, exclude_lds: list[int]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    cluster_files: list[tuple[int, Path]] = []
    for path in scores_dir.glob(f"clusters_{dataset_id}_ld*.csv"):
        ld = int(path.stem.split("_ld")[-1])
        if ld not in exclude_lds:
            cluster_files.append((ld, path))
    if not cluster_files:
        raise FileNotFoundError(f"No GCEALS cluster files found in {scores_dir}")
    cluster_files.sort()
    frames = []
    for _ld, path in cluster_files:
        df = pd.read_csv(path)
        y_true = df["y_true"].to_numpy(dtype=int)
        y_pred = df["y_pred"].to_numpy(dtype=int)
        if len(np.unique(y_pred)) == 2 and (1 - y_pred == y_true).sum() > (y_pred == y_true).sum():
            df = df.copy()
            df["y_pred"] = 1 - y_pred
            soft_cols = sorted([c for c in df.columns if c.startswith("soft_")])
            if len(soft_cols) == 2:
                df[soft_cols[0]], df[soft_cols[1]] = df[soft_cols[1]].to_numpy(), df[soft_cols[0]].to_numpy()
        frames.append(df)
    y_true = frames[0]["y_true"].to_numpy(dtype=int)
    hard_stack = np.stack([df["y_pred"].to_numpy(dtype=int) for df in frames], axis=0)
    hard_pred = np.round(hard_stack.mean(axis=0)).astype(int)
    soft_cols = sorted([c for c in frames[0].columns if c.startswith("soft_")])
    extra: dict[str, np.ndarray] = {"avg_hard": hard_stack.mean(axis=0)}
    if soft_cols:
        soft_stack = np.stack([df[soft_cols].to_numpy(dtype=float) for df in frames], axis=0)
        avg_soft = soft_stack.mean(axis=0)
        for i in range(avg_soft.shape[1]):
            extra[f"avg_soft_{i}"] = avg_soft[:, i]
    extra["n_lds_used"] = np.repeat(len(frames), len(y_true))
    return y_true, hard_pred, extra


def run_gceals(cfg: dict, dataset_id: int, ratio: int, seed: int, dry_run: bool) -> None:
    method = "gceals"
    root = cfg_path(cfg, "gceals_root")
    data_path = _copy_gceals_input(cfg, dataset_id, ratio, seed)
    save_file_name = f"repro_runs/dataset_{dataset_id}/ratio_1_{ratio}/seed_{seed}/gceals"
    gcfg = cfg["gceals"]
    cmd = [
        cfg["runtime"]["python"],
        "eval_latent/eval_latent_dims.py",
        "--dataset", str(dataset_id),
        "--data_path", data_path,
        "--save_file_name", save_file_name,
        "--device", cfg["runtime"]["device"],
        "--pretrain_epochs", str(gcfg["pretrain_epochs"]),
        "--finetune_epochs", str(gcfg["finetune_epochs"]),
        "--l_rate", str(gcfg["l_rate"]),
        "--batch_size", str(gcfg["batch_size"]),
        "--batch_size_pretrain", str(gcfg["batch_size_pretrain"]),
        "--stop_w_factor", str(gcfg["stop_w_factor"]),
        "--gamma", str(gcfg["gamma"]),
        "--timed",
    ]
    t0 = time.time()
    rc = run_command(cmd, cwd=root, dry_run=dry_run)
    runtime = time.time() - t0
    if dry_run:
        return
    if rc != 0:
        raise RuntimeError(f"GCEALS command failed with exit code {rc}")
    scores_dir = root / save_file_name / "scores"
    y_true, y_pred, extra = _aggregate_gceals_clusters(scores_dir, dataset_id, gcfg.get("exclude_lds", [12]))
    X, _y, sample_index, _meta = load_canonical(cfg, dataset_id, ratio, variant="ohe")
    X_scaled = _standardize(X)
    write_metrics_and_predictions(
        cfg,
        method,
        dataset_id,
        ratio,
        seed,
        y_true,
        y_pred,
        sample_index,
        runtime,
        X_for_silhouette=X_scaled,
        extra_predictions=extra,
        extra_metrics={"source_scores_dir": str(scores_dir)},
    )
    print(f"[ok] gceals dataset={dataset_id} ratio=1:{ratio} seed={seed}")


def _align_to_reference(ref: np.ndarray, labels: np.ndarray) -> np.ndarray:
    ref = np.asarray(ref)
    labels = np.asarray(labels)
    if len(np.unique(labels)) != 2:
        return labels
    return labels if (labels == ref).sum() >= ((1 - labels) == ref).sum() else 1 - labels


def run_kgg(cfg: dict, dataset_id: int, ratio: int, seed: int) -> None:
    paths = {
        m: method_run_dir(cfg, m, dataset_id, ratio, seed) / "predictions.csv"
        for m in ("kmeans", "gmm", "gceals")
    }
    missing = [m for m, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"KGG needs completed kmeans/gmm/gceals predictions; missing: {missing}")
    km = pd.read_csv(paths["kmeans"])
    gmm = pd.read_csv(paths["gmm"])
    gceals = pd.read_csv(paths["gceals"])
    y_true = km["y_true"].to_numpy(dtype=int)
    sample_index = km["sample_index"].to_numpy(dtype=int)
    km_y = km["y_pred"].to_numpy(dtype=int)
    gmm_y = _align_to_reference(km_y, gmm["y_pred"].to_numpy(dtype=int))
    gceals_y = _align_to_reference(km_y, gceals["y_pred"].to_numpy(dtype=int))
    t0 = time.time()
    kgg_y = np.round(np.mean([km_y, gmm_y, gceals_y], axis=0)).astype(int)
    runtime = time.time() - t0
    X, _y, _sample_index, _meta = load_canonical(cfg, dataset_id, ratio, variant="ohe")
    X_scaled = _standardize(X)
    write_metrics_and_predictions(
        cfg,
        "kgg",
        dataset_id,
        ratio,
        seed,
        y_true,
        kgg_y,
        sample_index,
        runtime,
        X_for_silhouette=X_scaled,
        extra_predictions={"kmeans_y": km_y, "gmm_aligned": gmm_y, "gceals_aligned": gceals_y},
    )
    print(f"[ok] kgg dataset={dataset_id} ratio=1:{ratio} seed={seed}")


def run_tabclustpfn(cfg: dict, dataset_id: int, ratio: int, seed: int, dry_run: bool) -> None:
    root = cfg_path(cfg, "tabclustpfn_root")
    input_csv = cfg_path(cfg, "canonical_data") / f"dataset_{dataset_id}" / f"ratio_1_{ratio}" / "data_ohe.csv"
    output = root / cfg["tabclustpfn"]["output_subdir"] / f"dataset_{dataset_id}" / f"ratio_1_{ratio}" / f"seed_{seed}"
    cmd = [
        cfg["runtime"]["python"], "cluster.py",
        "--checkpoint", cfg["tabclustpfn"]["checkpoint"],
        "--data", str(input_csv),
        "--label_column", "class",
        "--output", str(output),
        "--random_state", str(seed),
        "--num_clusters", str(cfg["tabclustpfn"].get("num_clusters", 2)),
    ]
    t0 = time.time()
    rc = run_command(cmd, cwd=root, dry_run=dry_run)
    runtime = time.time() - t0
    if dry_run:
        return
    if rc != 0:
        raise RuntimeError(f"TabClustPFN command failed with exit code {rc}")
    preds = pd.read_csv(next(output.glob("results_label_*.csv")))
    _X, _y, sample_index, _meta = load_canonical(cfg, dataset_id, ratio, variant="ohe")
    y_pred = preds["cluster_label"].to_numpy(dtype=int)
    y_true = preds["true_label"].to_numpy(dtype=int)
    write_metrics_and_predictions(cfg, "tabclustpfn", dataset_id, ratio, seed, y_true, y_pred, sample_index, runtime)


def run_idc(cfg: dict, dataset_id: int, ratio: int, seed: int, dry_run: bool) -> None:
    if dry_run:
        print(f"[dry-run] idc dataset={dataset_id} ratio=1:{ratio} seed={seed}")
        return
    import torch
    from omegaconf import OmegaConf
    from pytorch_lightning import Trainer, seed_everything
    from pytorch_lightning.callbacks import LearningRateMonitor
    from sklearn.preprocessing import MinMaxScaler

    root = cfg_path(cfg, "idc_root")
    sys.path.insert(0, str(root))
    import dataset as dataset_module
    from imbalanced_trainer import ImbalancedStudyModule
    from openml_loader import InMemoryDataset

    X, y, sample_index, _meta = load_canonical(cfg, dataset_id, ratio, variant="ohe")
    X = MinMaxScaler().fit_transform(np.nan_to_num(X, nan=0.0)).astype(np.float32)
    dataset_module.InMemoryDataset = InMemoryDataset
    InMemoryDataset.set_data(X, y)
    icfg = OmegaConf.load(root / cfg["idc"]["cfg"])
    icfg.seed = seed
    icfg.dataset = "InMemoryDataset"
    icfg.openml_id = dataset_id

    seed_everything(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    t0 = time.time()
    model = ImbalancedStudyModule(icfg)
    trainer = Trainer(**icfg.trainer, callbacks=[LearningRateMonitor(logging_interval="step")])
    trainer.fit(model)
    final = model.evaluate_final()
    runtime = time.time() - t0
    write_metrics_and_predictions(
        cfg,
        "idc",
        dataset_id,
        ratio,
        seed,
        final["y_true"],
        final["y_pred"],
        sample_index,
        runtime,
        X_for_silhouette=None,
        extra_metrics={
            "train_time_min": runtime / 60.0,
            "silhouette": float(final["sil_score"]),
            "purity": float(final["purity_score"]),
            "acc": float(final["acc"]),
            "ari": float(final["ari"]),
            "nmi": float(final["nmi"]),
        },
    )


def run_soft_silhouette(cfg: dict, dataset_id: int, ratio: int, seed: int, dry_run: bool) -> None:
    if dry_run:
        print(f"[dry-run] soft_silhouette dataset={dataset_id} ratio=1:{ratio} seed={seed}")
        return
    import torch

    root = cfg_path(cfg, "soft_silhouette_root")
    sys.path.insert(0, str(root))
    from Autoencoder import Autoencoder
    from Datasets.Datasets import get_dataloader_from_arrays
    from Evaluations.Evaluation import Evaluator

    X, y, sample_index, _meta = load_canonical(cfg, dataset_id, ratio, variant="label")
    scfg = cfg["soft_silhouette"]
    device_name = cfg["runtime"]["device"] if torch.cuda.is_available() else cfg["runtime"].get("cpu_device", "cpu")
    device = torch.device(device_name)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dataloader, input_dim, _data_np, _labels_np = get_dataloader_from_arrays(
        X, y, batch_size=int(scfg["batch_size"]), shuffle=False
    )
    n_clusters = len(np.unique(y))
    autoencoder = Autoencoder(
        device=device,
        n_clusters=n_clusters,
        input_dim=input_dim,
        latent_dim=int(scfg["latent_dim"]),
        negative_slope=0,
    )
    autoencoder.set_general_training_variables(dataloader=dataloader, batch_size=int(scfg["batch_size"]))
    autoencoder.set_pretraining_variables(n_pret_epochs=int(scfg["pretrain_epochs"]), pret_lr=5e-4)
    autoencoder.set_training_variables(
        n_epochs=int(scfg["train_epochs"]),
        lr=5e-4,
        sil_lambda=0.01,
        entr_lambda=0.01,
    )
    out = method_run_dir(cfg, "soft_silhouette", dataset_id, ratio, seed)
    autoencoder.set_path_variables(path_to_module=str(out), dataset_name="model")
    autoencoder.set_path()
    autoencoder = autoencoder.to(device)

    t0 = time.time()
    autoencoder.pretrain_autoencoder()
    autoencoder.kmeans_initialization()
    latent_data, labels, clustering = autoencoder.train_autoencoder()
    runtime = time.time() - t0
    evaluator = Evaluator()
    acc, pur, nmi, ari, sil = evaluator.evaluate_model(
        data=latent_data, labels_true=labels, labels_pred=clustering
    )
    write_metrics_and_predictions(
        cfg,
        "soft_silhouette",
        dataset_id,
        ratio,
        seed,
        labels,
        clustering,
        sample_index,
        runtime,
        X_for_silhouette=latent_data,
        extra_metrics={
            "acc": float(acc),
            "purity": float(pur),
            "nmi": float(nmi),
            "ari": float(ari),
            "silhouette": float(sil),
        },
    )


def run_qgrl(cfg: dict, dataset_id: int, ratio: int, seed: int, dry_run: bool) -> None:
    if dry_run:
        print(f"[dry-run] qgrl dataset={dataset_id} ratio=1:{ratio} seed={seed}")
        return
    import gc
    import random
    import torch

    root = cfg_path(cfg, "qgrl_root")
    sys.path.insert(0, str(root))
    from Quaternion_MLdata_load import pm
    from model import QGRL

    X, y, sample_index, meta = load_canonical(cfg, dataset_id, ratio, variant="qgrl")
    max_samples = int(cfg["qgrl"]["max_pm_samples"])
    if len(y) > max_samples:
        rng = np.random.default_rng(int(cfg["base_seed"]))
        classes = np.unique(y)
        per_class = max(1, max_samples // len(classes))
        idx_parts = []
        for cls in classes:
            cls_idx = np.where(y == cls)[0]
            idx_parts.append(rng.choice(cls_idx, size=min(len(cls_idx), per_class), replace=False))
        keep = np.concatenate(idx_parts)
        if len(keep) > max_samples:
            keep = rng.choice(keep, size=max_samples, replace=False)
        rng.shuffle(keep)
        X, y, sample_index = X[keep], y[keep], sample_index[keep]

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    p = pm(
        X,
        y,
        no_nom_att=int(meta.get("qgrl_nominal_features", 0)),
        no_ord_att=0,
        no_num_att=int(meta.get("qgrl_numeric_features", X.shape[1])),
    )
    features = np.nan_to_num(p.x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    adjacency = np.nan_to_num(p.adjacent_matrix, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    layers = [512, 256, 128]
    acts = [torch.nn.functional.relu] * len(layers)
    t0 = time.time()
    gae = QGRL(
        "openml",
        features,
        adjacency,
        y,
        decomposition="symeig",
        is_norm=False,
        layers=layers,
        acts=acts,
        max_epoch=50,
        max_iter=1,
        coeff_reg=0.0001,
        learning_rate=4e-4,
        seed=seed,
        lam=np.power(2.0, 1),
    )
    if torch.cuda.is_available():
        gae.cuda()
    gae.pretrain(10, learning_rate=0.0001)
    acc, nmi, ari, _f1, purity, sil, _sil_emb, true_labels, pred_labels = gae.run(return_labels=True)
    runtime = time.time() - t0
    write_metrics_and_predictions(
        cfg,
        "qgrl",
        dataset_id,
        ratio,
        seed,
        true_labels,
        pred_labels,
        sample_index,
        runtime,
        X_for_silhouette=None,
        extra_metrics={
            "acc": float(acc),
            "nmi": float(nmi),
            "ari": float(ari),
            "purity": float(purity),
            "silhouette": float(sil),
        },
    )
    del gae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def run_one(cfg: dict, method: str, dataset_id: int, ratio: int, seed: int, dry_run: bool) -> None:
    if method in {"kmeans", "gmm"}:
        if dry_run:
            print(f"[dry-run] {method} dataset={dataset_id} ratio=1:{ratio} seed={seed}")
        else:
            run_kmeans_or_gmm(cfg, method, dataset_id, ratio, seed)
    elif method == "gceals":
        run_gceals(cfg, dataset_id, ratio, seed, dry_run=dry_run)
    elif method == "kgg":
        if dry_run:
            print(f"[dry-run] kgg dataset={dataset_id} ratio=1:{ratio} seed={seed}")
        else:
            run_kgg(cfg, dataset_id, ratio, seed)
    elif method == "tabclustpfn":
        run_tabclustpfn(cfg, dataset_id, ratio, seed, dry_run=dry_run)
    elif method == "idc":
        run_idc(cfg, dataset_id, ratio, seed, dry_run=dry_run)
    elif method == "soft_silhouette":
        run_soft_silhouette(cfg, dataset_id, ratio, seed, dry_run=dry_run)
    elif method == "qgrl":
        run_qgrl(cfg, dataset_id, ratio, seed, dry_run=dry_run)
    else:
        raise ValueError(f"Unknown method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one reproducible method job.")
    parser.add_argument("--config", default="reproducible_pipeline/config.yaml")
    parser.add_argument("--method", required=True)
    parser.add_argument("--dataset-id", type=int, required=True)
    parser.add_argument("--ratio", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    try:
        run_one(cfg, args.method, args.dataset_id, args.ratio, args.seed, dry_run=args.dry_run)
    except Exception as exc:
        append_failure_log(cfg, {
            "method": args.method,
            "dataset_id": args.dataset_id,
            "ratio": args.ratio,
            "seed": args.seed,
            "error": str(exc),
        })
        if not args.dry_run:
            write_failed_result(cfg, args.method, args.dataset_id, args.ratio, args.seed, str(exc))
        raise


if __name__ == "__main__":
    main()
