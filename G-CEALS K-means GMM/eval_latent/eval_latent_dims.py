import argparse
import os
import sys
import time

# Ensure the project root (parent of this file's directory) is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import torch
from sklearn import preprocessing

from gceals_allofus import pretrain, train
from utils.metrics import acc, nmi, ari, safe_silhouette
from utils.openml import get_data, make_synthetic_ratio


def purity_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    contingency = np.zeros((y_pred.max() + 1, y_true.max() + 1), dtype=int)
    for p, t in zip(y_pred, y_true):
        contingency[p, t] += 1
    return contingency.max(axis=1).sum() / len(y_true)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate G-CEALS across latent dimensions")
    parser.add_argument('--latent_dims', nargs='+', type=int, default=None,
                        help='List of latent dims. If omitted, uses range(2, n_features+1, 3).')
    parser.add_argument('--dataset', default=1510, type=int)
    parser.add_argument('--data_path', default=None, type=str)
    parser.add_argument('--save_file_name', default='eval_results', type=str)
    parser.add_argument('--n_clusters', default=0, type=int,
                        help='0 = infer from number of true classes')
    parser.add_argument('--batch_size', default=256, type=int)
    parser.add_argument('--batch_size_pretrain', default=256, type=int)
    parser.add_argument('--pretrain_epochs', default=1000, type=int)
    parser.add_argument('--finetune_epochs', default=1000, type=int)
    parser.add_argument('--l_rate', default=1e-3, type=float)
    parser.add_argument('--gamma', default=0.1, type=float)
    parser.add_argument('--wcss_w', default=0.001, type=float)
    parser.add_argument('--update_interval', default=1, type=int)
    parser.add_argument('--stop_w_factor', default=0.1, type=float)
    parser.add_argument('--device', default='cpu', type=str)
    parser.add_argument('--redo_pretrain', action='store_true')
    parser.add_argument('--timed', action='store_true')
    parser.add_argument('--plot_all_tsne', action='store_true')
    parser.add_argument('--plot_interval', default=100, type=int)
    parser.add_argument('--reducer', default='tsne', type=str, choices=['tsne', 'umap', 'pca'])
    parser.add_argument('--tsne_dim', default=2, type=int)
    parser.add_argument('--debug_autograd', action='store_true')
    parser.add_argument('--print', action='store_true')
    parser.add_argument('--ratio_a', default=None, type=float,
                        help='Minority class ratio (a in a:b). Both --ratio_a and --ratio_b must be set to activate imbalance.')
    parser.add_argument('--ratio_b', default=None, type=float,
                        help='Majority class ratio (b in a:b). Both --ratio_a and --ratio_b must be set to activate imbalance.')
    return parser.parse_args()


def impute(X):
    """Per-column imputation: mean for numerical, most_frequent for binary/categorical.
    Columns that are entirely NaN are dropped (nothing to impute from)."""
    if not np.isnan(X).any():
        return X
    from sklearn.impute import SimpleImputer
    # Drop columns where every value is NaN
    all_nan_cols = np.all(np.isnan(X), axis=0)
    if all_nan_cols.any():
        print(f"[impute] Dropping {all_nan_cols.sum()} fully-NaN column(s): {np.where(all_nan_cols)[0].tolist()}")
        X = X[:, ~all_nan_cols]
    X = X.copy()
    for col in range(X.shape[1]):
        col_vals = X[:, col]
        if np.isnan(col_vals).any():
            n_unique = len(np.unique(col_vals[~np.isnan(col_vals)]))
            strategy = 'most_frequent' if n_unique <= 2 else 'mean'
            X[:, col] = SimpleImputer(strategy=strategy).fit_transform(
                col_vals.reshape(-1, 1)
            ).ravel()
    return X


def load_data(args):
    if args.data_path:
        df = pd.read_csv(args.data_path)
        df = df.drop(columns=['index', 'Unnamed: 0', 'level_0'], errors='ignore')
        y_actual = df['class'].values
        X_raw = df.drop(columns=['class']).values.astype(float)
    else:
        X_raw, y_actual = get_data(args.dataset)

    X_raw = impute(np.asarray(X_raw, dtype=float))
    y_actual = np.asarray(y_actual, dtype=np.int64)

    if args.ratio_a is not None and args.ratio_b is not None:
        X_raw, y_actual = make_synthetic_ratio(
            X_raw, y_actual, args.ratio_a, args.ratio_b, random_state=42
        )
        classes, counts = np.unique(y_actual, return_counts=True)
        print(f"[imbalance] ratio={args.ratio_a}:{args.ratio_b}  "
              f"classes={classes.tolist()}  counts={counts.tolist()}  "
              f"total={len(y_actual)}")

    n_classes = len(np.unique(y_actual))
    X = preprocessing.StandardScaler().fit_transform(X_raw)
    return X, y_actual, n_classes


def run_one(X, y_actual, n_clusters, args):
    data_tensor = torch.from_numpy(X).float().to(args.device)
    args.n_clusters = n_clusters
    args.batch_count = int(np.ceil(X.shape[0] / args.batch_size))

    t0 = time.time()
    ae_model = pretrain(data_tensor, args)
    pretrain_time_s = time.time() - t0

    t0 = time.time()
    model, _ = train(ae_model, data_tensor, y_actual, args)
    finetune_time_s = time.time() - t0

    model.eval()
    with torch.no_grad():
        z, _ = model.ae(data_tensor)
        full_p, _, _ = model(data_tensor)
    z = z.cpu().numpy()
    soft_probs = full_p.cpu().numpy()
    y_pred = soft_probs.argmax(1)

    metrics = {
        'latent_dim':      args.latent_dim,
        'acc':             acc(y_actual, y_pred),
        'nmi':             nmi(y_actual, y_pred),
        'ari':             ari(y_actual, y_pred),
        'silhouette':      safe_silhouette(z, y_pred),
        'purity':          purity_score(y_actual, y_pred),
        'pretrain_time_s': pretrain_time_s,
        'finetune_time_s': finetune_time_s,
    }
    return metrics, y_actual, y_pred, soft_probs


def main():
    args = parse_args()
    args.pretrain_epochs = int(args.pretrain_epochs)
    args.finetune_epochs = int(args.finetune_epochs)
    torch.autograd.set_detect_anomaly(args.debug_autograd)

    X, y_actual, n_classes = load_data(args)
    n_clusters = n_classes if args.n_clusters == 0 else args.n_clusters

    if args.latent_dims is None:
        max_ld = min(X.shape[1], 33)
        auto_dims = set(range(2, max_ld + 1, 3)) | {10}
        args.latent_dims = sorted(auto_dims)
        print(f"[latent_dims] auto: {args.latent_dims}  (n_features={X.shape[1]}, capped at 33, +ld10)")

    # Build output sub-directory: include ratio tag when imbalance is active
    if args.ratio_a is not None and args.ratio_b is not None:
        ratio_tag = f'ratio_{args.ratio_a}_{args.ratio_b}'
        scores_dir = f'./{args.save_file_name}/{ratio_tag}/scores'
    else:
        ratio_tag = None
        scores_dir = f'./{args.save_file_name}/scores'
    os.makedirs(scores_dir, exist_ok=True)

    rows = []
    for ld in args.latent_dims:
        print(f"\n=== Latent dim: {ld} ===")
        args.latent_dim = ld
        # Include ratio in args.name so model files and plots are unique per ratio
        if ratio_tag is not None:
            args.name = f'eval_ds{args.dataset}_{ratio_tag}_ld{ld}'
        else:
            args.name = f'eval_ds{args.dataset}_ld{ld}'
        row, y_true, y_hard, y_soft = run_one(X, y_actual, n_clusters, args)
        rows.append(row)
        print(row)

        # Save per-latent-dim cluster labels
        soft_cols = {f'soft_{k}': y_soft[:, k] for k in range(y_soft.shape[1])}
        cluster_df = pd.DataFrame({'y_true': y_true, 'y_pred': y_hard, **soft_cols})
        cluster_csv = f'{scores_dir}/clusters_{args.dataset}_ld{ld}.csv'
        cluster_df.to_csv(cluster_csv, index=False)
        print(f"  Cluster labels saved to {cluster_csv}")

    df = pd.DataFrame(rows)
    print("\n=== Results ===")
    print(df.to_string(index=False))

    out_csv = f'{scores_dir}/eval_latent_dims_{args.dataset}.csv'
    if os.path.exists(out_csv):
        existing = pd.read_csv(out_csv)
        df = pd.concat([existing, df], ignore_index=True) \
               .drop_duplicates(subset=['latent_dim'], keep='last') \
               .sort_values('latent_dim') \
               .reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved to {out_csv}")


if __name__ == '__main__':
    main()
