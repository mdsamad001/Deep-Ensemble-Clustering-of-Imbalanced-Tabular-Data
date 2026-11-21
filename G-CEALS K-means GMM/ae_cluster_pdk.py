# +
##python ae-cluster.py --data_path hf_icd_female.csv --run_on_x --pretrain_epochs 1000 --do_gmm
## python ae-cluster.py --data_path hf_icd_female.csv --pretrain_epochs 1000 --do_gmm        
#### original code doesn't have time and results saving
# -

from utils import metrics
from utils.metrics import safe_silhouette
from tqdm import tqdm
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn import preprocessing
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.rcParams.update({'font.size': 12})
import time

import scipy

torch.manual_seed(42)
np.random.seed(42)

if torch.cuda.is_available():
    print("CUDA available")


# Network
# x-500-500-2000-10=2000-500-500=x_hat;
class Autoencoder(nn.Module):
    def __init__(self, input_level, output_level=10):
        super().__init__()
        level_1 = 500
        level_2 = 500
        level_3 = 2000
        self.output_level = output_level

        self.encoder = nn.Sequential(
            nn.Linear(input_level, level_1),
            nn.ReLU(),
            nn.Linear(level_1, level_2),
            nn.ReLU(),
            nn.Linear(level_2, level_3),
            nn.ReLU(),
            nn.Linear(level_3, output_level),
        )

        self.decoder = nn.Sequential(
            nn.Linear(output_level, level_3),
            nn.ReLU(),
            nn.Linear(level_3, level_2),
            nn.ReLU(),
            nn.Linear(level_2, level_1),
            nn.ReLU(),
            nn.Linear(level_1, input_level),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return z, x_hat


# <<< pretrain() now returns (ae_model, pretrain_time_s, loaded_from_cache)
# so the caller knows exactly how long training took and whether it was a cache hit.
def pretrain(data_tensor, args):
    ae_model = Autoencoder(input_level=data_tensor.size()[1],
                           output_level=args.latent_dim).to(args.device)

    ratio_tag = f'_r{args.ratio_a}_{args.ratio_b}' if (args.ratio_a is not None and args.ratio_b is not None) else ''
    file_name = f'pretrained-gmm-ae_dim-{args.latent_dim}_epoch-{args.pretrain_epochs}_{args.dataset}{ratio_tag}'
    ae_model_path = f'./models/{file_name}.pth'
    ae_model_state = False

    try:
        ae_model_state = torch.load(ae_model_path)
        ae_model.load_state_dict(ae_model_state)
        print("Using saved pretrained ae_model")

        if not args.redo_pretrain:
            # <<< Cache hit: pretrain time is effectively 0 (just a file load)
            return ae_model, 0.0, True

    except Exception as e:
        print("Pretraining from scratch")

    criterion = nn.MSELoss()
    ae_loss_list = []
    kl_loss_list = []

    lr = 1e-3
    optimizer = torch.optim.Adam(ae_model.parameters(), lr=lr)
    pretrain_loader = DataLoader(data_tensor, batch_size=args.batch_size, shuffle=True)

    ae_model.train()

    # <<< Time only the actual training loop
    pretrain_start = time.time()

    pbar = tqdm(range(args.pretrain_epochs))
    for epoch in pbar:
        for batch_x in pretrain_loader:
            _, x_hat = ae_model(batch_x)
            ae_loss = criterion(x_hat, batch_x)
            loss = ae_loss

            ae_loss_list.append(ae_loss.item())
            kl_loss_list.append(0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_description((
                f'Pretraining | ae_loss: {ae_loss.item():.5f};'
            ))

    pretrain_elapsed = time.time() - pretrain_start  # <<< training loop duration

    if not args.redo_pretrain:
        torch.save(ae_model.state_dict(), ae_model_path)
        print("Saved pretrained ae_model to save time later on")

    if not args.timed:
        plt.figure(figsize=(10, 7))
        plt.xlabel('Steps')
        plt.ylabel('Loss')
        plt.plot(range(len(ae_loss_list)), ae_loss_list, 'r',
                 label="Reconstruction loss, $L_{recon}$")
        plt.title('Pretraining')
        plt.savefig(f'./debug/{file_name}_loss.png', bbox_inches='tight')
        plt.close()

    return ae_model, pretrain_elapsed, False  # <<< (model, time, from_cache)


# +
if __name__ == "__main__":
    import argparse
    from utils.openml import get_data

    parser = argparse.ArgumentParser(description='train',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset', type=str, default='1510')
    parser.add_argument('--data_path', type=str, default=None)
    parser.add_argument('--n_clusters', default=0, type=int)
    parser.add_argument('--batch_size', default=256, type=int)
    parser.add_argument('--latent_dim', default=10, type=int)
    parser.add_argument('--pretrain_epochs', default=1e3, type=int)
    parser.add_argument('--device', default='cpu', type=str)
    parser.add_argument('--do_gmm', action='store_true')
    parser.add_argument('--name', type=str, default='model')
    parser.add_argument('--redo_pretrain', action='store_true')
    parser.add_argument('--timed', action='store_true')
    parser.add_argument('--run_on_x', action='store_true')
    parser.add_argument('--ratio_a', type=float, default=None,
                        help='Minority ratio (e.g. 1). If set, dataset is subsampled to ratio_a:ratio_b.')
    parser.add_argument('--ratio_b', type=float, default=None,
                        help='Majority ratio (e.g. 5). Used together with --ratio_a.')
    args = parser.parse_args()
    args.pretrain_epochs = int(args.pretrain_epochs)

    if args.name == 'model':
        args.name = 'kmeans' if not args.do_gmm else 'gmm'
        args.name += '-'
        args.name += 'x' if args.run_on_x else 'z'
        print('method name:', args.name)

    # ------------------------------------------------------------------
    # <<< Timing: overall experiment wall-clock (excludes nothing)
    experiment_start = time.time()

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    # <<< Time data loading separately so it is never mixed into model time
    data_load_start = time.time()

    if args.data_path:
        df = pd.read_csv(args.data_path)
        df = df.drop(columns=[c for c in ['index', 'Unnamed: 0'] if c in df.columns], errors='ignore')
        y_actual = df['class']
        X_actual = df.drop(columns=['class'])
        X_actual = X_actual.fillna(X_actual.median())
    else:
        args.dataset = int(args.dataset)
        X_actual, y_actual = get_data(args.dataset)

    n_classes = len(np.unique(y_actual))
    args.n_clusters = n_classes if args.n_clusters == 0 else args.n_clusters

    if args.ratio_a is not None and args.ratio_b is not None:
        from utils.openml import make_synthetic_ratio
        X_actual, y_actual = make_synthetic_ratio(
            X_actual, y_actual, args.ratio_a, args.ratio_b, random_state=42)
        print(f"Subsampled to ratio {args.ratio_a}:{args.ratio_b} → {X_actual.shape[0]} samples")

    scaler = preprocessing.StandardScaler()
    X = scaler.fit_transform(X_actual)
    data_tensor = torch.from_numpy(X).float().to(args.device)

    data_load_elapsed = time.time() - data_load_start  # <<<
    print(f"Data loading time  : {data_load_elapsed:.2f}s")

    # ------------------------------------------------------------------
    # Pretraining / embedding
    # ------------------------------------------------------------------
    pretrain_elapsed = 0.0
    pretrain_from_cache = False

    if not args.run_on_x:
        # <<< pretrain() returns (model, train_time, from_cache)
        ae_model, pretrain_elapsed, pretrain_from_cache = pretrain(data_tensor, args)
        print(f"Pretrain time      : {pretrain_elapsed:.2f}s"
              f"  {'(loaded from cache — not counted as training cost)' if pretrain_from_cache else ''}")

        # <<< Time inference separately
        inference_start = time.time()
        ae_model.eval()
        with torch.no_grad():
            z, x_hat = ae_model(data_tensor)
        z = z.cpu().numpy()
        inference_elapsed = time.time() - inference_start  # <<<
        print(f"Inference time     : {inference_elapsed:.2f}s")
    else:
        z = X
        inference_elapsed = 0.0
        print("Skipping AE (run_on_x=True)")

    # ------------------------------------------------------------------
    # Clustering
    # ------------------------------------------------------------------
    if np.isnan(z).any():
        from sklearn.impute import SimpleImputer
        # Numerical columns (more than 2 unique non-NaN values) → mean
        # Categorical columns (2 or fewer unique values, i.e. binary/OHE) → most_frequent
        z = z.copy()
        for col in range(z.shape[1]):
            col_vals = z[:, col]
            if np.isnan(col_vals).any():
                n_unique = len(np.unique(col_vals[~np.isnan(col_vals)]))
                strategy = 'most_frequent' if n_unique <= 2 else 'mean'
                z[:, col] = SimpleImputer(strategy=strategy).fit_transform(
                    col_vals.reshape(-1, 1)
                ).ravel()

    if not args.do_gmm:
        method = KMeans(n_clusters=n_classes, init="k-means++", n_init=10, random_state=42)
    else:
        method = GaussianMixture(n_components=n_classes, init_params="kmeans", random_state=42, reg_covar=1e-3)

    # <<< Time only the clustering step
    cluster_start = time.time()
    y_pred = method.fit_predict(z.astype(np.float64))
    cluster_elapsed = time.time() - cluster_start  # <<<
    print(f"Clustering time    : {cluster_elapsed:.2f}s")

    def dist2prob(x):
        x1 = x / x.sum(axis=1, keepdims=True)
        x1 = 1 / x1
        x2 = np.exp(x1) / np.exp(x1).sum(axis=1, keepdims=True)
        return x2

    if not args.do_gmm:
        dist = method.transform(z)
        print(dist[:3])
        probs = dist2prob(dist)
        print(probs[:3])
    else:
        probs = method.predict_proba(z)

    from utils.pickle import save_var
    save_var(probs, f'./predictions/{args.name}_{args.data_path}.pkl')

    # ------------------------------------------------------------------
    # <<< Total time = everything above (data load + pretrain + inference + cluster)
    # This is the "fair" comparable number across runs:
    #   - use pretrain_elapsed=0 when loaded from cache so cache hits don't
    #     make the run look artificially fast vs. a from-scratch run.
    # ------------------------------------------------------------------
    total_model_time = pretrain_elapsed + inference_elapsed + cluster_elapsed
    experiment_elapsed = time.time() - experiment_start  # wall-clock incl. data loading

    acc     = metrics.acc(y_actual, y_pred)
    nmi     = metrics.nmi(y_actual, y_pred)
    ari     = metrics.ari(y_actual, y_pred)
    purity  = float(np.array(
        [[(y_actual[y_pred == k] == c).sum() for c in np.unique(y_actual)]
         for k in np.unique(y_pred)]
    ).max(axis=1).sum() / len(y_actual))
    sil     = float(safe_silhouette(z, y_pred))

    print('\n--- Summary ---')
    print('Dataset:', args.dataset)
    print('n_samples:', data_tensor.shape[0])
    print('n_features:', data_tensor.shape[1])
    print('n_classes:', n_classes)
    print('n_clusters:', args.n_clusters)
    print(f"Data load time     : {data_load_elapsed:.2f}s")
    print(f"Pretrain time      : {pretrain_elapsed:.2f}s {'(cache)' if pretrain_from_cache else ''}")
    print(f"Inference time     : {inference_elapsed:.2f}s")
    print(f"Clustering time    : {cluster_elapsed:.2f}s")
    print(f"Total model time   : {total_model_time:.2f}s  (pretrain + inference + cluster)")
    print(f"Total wall-clock   : {experiment_elapsed:.2f}s  (incl. data loading)")
    print('ACC:', acc)
    print('NMI:', nmi)
    print('ARI:', ari)
    print('Purity:', purity)
    print('Silhouette:', sil)


# +
# --- Save labels and metrics ---
import os, csv, json

_ratio_subdir = f'ratio_{int(args.ratio_a)}_{int(args.ratio_b)}/' if (args.ratio_a is not None and args.ratio_b is not None) else ''
os.makedirs(f'./other_predictions_save_pdk/{_ratio_subdir}', exist_ok=True)
os.makedirs(f'./other_results_save_pdk/{_ratio_subdir}', exist_ok=True)
os.makedirs(f'./other_cluster_model_pdk/{_ratio_subdir}', exist_ok=True)

if args.data_path:
    dataset_name = os.path.splitext(args.data_path)[0]
else:
    dataset_name = args.dataset

# 1) Save labels
labels_base = f'./other_predictions_save_pdk/{_ratio_subdir}{args.name}_{dataset_name}_labels'
np.savez(f'{labels_base}.npz', y_actual=y_actual, y_pred=y_pred)

with open(f'{labels_base}.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['y_actual', 'y_pred'])
    for yt, yp in zip(y_actual, y_pred):
        w.writerow([yt, yp])

# 2) Save metrics — now includes all timing breakdowns
metrics_row = {
    'dataset': str(dataset_name),
    'name': args.name,
    'acc':       float(acc),
    'nmi':       float(nmi),
    'ari':       float(ari),
    'purity':    purity,
    'sil_score': sil,
    # <<< replaced single 'time_sec' with four granular columns
    'data_load_time_s': float(data_load_elapsed),
    'pretrain_time_s': float(pretrain_elapsed),
    'pretrain_from_cache': bool(pretrain_from_cache),
    'inference_time_s': float(inference_elapsed),
    'cluster_time_s': float(cluster_elapsed),
    'total_model_time_s': float(total_model_time),
    'total_wall_clock_s': float(experiment_elapsed),
    # rest of metadata unchanged
    'n_samples': int(data_tensor.shape[0]),
    'n_features': int(data_tensor.shape[1]),
    'n_classes': int(n_classes),
    'n_clusters': int(args.n_clusters),
    'do_gmm': bool(args.do_gmm),
    'run_on_x': bool(args.run_on_x),
    'latent_dim': int(args.latent_dim),
    'pretrain_epochs': int(args.pretrain_epochs),
    'batch_size': int(args.batch_size),
    'device': str(args.device),
}

metrics_csv = f'./other_cluster_model_pdk/{_ratio_subdir}ae_cluster_metrics_2.csv'
write_header = not os.path.exists(metrics_csv)
with open(metrics_csv, 'a', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(metrics_row.keys()))
    if write_header:
        writer.writeheader()
    writer.writerow(metrics_row)

with open(f'./other_results_save_pdk/{_ratio_subdir}{args.name}_{dataset_name}_metrics.json', 'w') as f:
    json.dump(metrics_row, f, indent=2)

print(f"Saved labels to {labels_base}.npz and {labels_base}.csv")
print(f"Appended metrics to {metrics_csv} and wrote JSON snapshot.")
