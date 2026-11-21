import os
import argparse
import gc
import random
import time
import traceback
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from imbalanced_func import make_synthetic_ratio

warnings.filterwarnings('ignore')

OPENML_IDS = [50, 15, 1063, 1480, 1510, 37, 40994, 1050, 1067, 3, 31, 1049, 1068, 1464, 44] # remove 151
RATIOS = [1, 2, 3, 5, 7, 10, 15]
# pm builds an n x n graph; cap samples so large sets (e.g. electricity/151) don't hang.
MAX_PM_SAMPLES = 2500
# Seed for the synthetic imbalance sampling (same for every dataset/ratio).
# Training seed (random_state below) is still ds_id * 1000 + ratio.
DATA_SEED = 42

# Overrides for datasets where ordinal/nominal split is known and not in OpenML metadata.
PM_PARAMS = {
    1480: dict(no_nom_att=1, no_ord_att=0, no_num_att=9),
    469: dict(no_nom_att=4, no_ord_att=0, no_num_att=0),
    23: dict(no_nom_att=2, no_ord_att=3, no_num_att=2),
    40975: dict(no_nom_att=0, no_ord_att=6, no_num_att=0),
}

METRIC_COLUMNS = ['acc', 'nmi', 'ari', 'sil', 'purity']
METRIC_LABELS = {
    'acc': 'ACC',
    'nmi': 'NMI',
    'ari': 'ARI',
    'sil': 'Silhouette',
    'purity': 'Purity',
}


def set_seed(seed):
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def load_openml_for_pm(ds_id):
    """Load OpenML data with integer-encoded categoricals (not one-hot)."""
    import openml

    dataset = openml.datasets.get_dataset(ds_id)
    X, y, categorical_indicator, attribute_names = dataset.get_data(
        dataset_format='array', target=dataset.default_target_attribute
    )
    fea = pd.DataFrame(X, columns=attribute_names if attribute_names else None)

    cat_mask = list(categorical_indicator)
    cat_cols = [col for col, is_cat in zip(fea.columns, cat_mask) if is_cat]
    num_cols = [col for col, is_cat in zip(fea.columns, cat_mask) if not is_cat]

    for col in cat_cols:
        values = fea[col].where(fea[col].notna(), '__missing__')
        fea[col], _ = pd.factorize(values)

    for col in num_cols:
        values = pd.to_numeric(fea[col], errors='coerce')
        median = values.median()
        fea[col] = values.fillna(0.0 if pd.isna(median) else median)

    # pm assumes nominal/ordinal attributes are first and numerical attributes are last.
    fea = fea[cat_cols + num_cols].values.astype(np.float32)
    labels, _ = pd.factorize(y)
    labels = labels.astype(int)
    no_nom = len(cat_cols)
    no_num = len(num_cols)
    return fea, labels, no_nom, no_num


def cap_samples(fea, lab, max_samples, random_state):
    if len(lab) <= max_samples:
        return fea, lab

    rng = np.random.default_rng(random_state)
    classes = np.unique(lab)
    per_class = max(1, max_samples // len(classes))
    idx_parts = []
    for cls in classes:
        cls_idx = np.where(lab == cls)[0]
        n = min(len(cls_idx), per_class)
        idx_parts.append(rng.choice(cls_idx, size=n, replace=False))
    idx = np.concatenate(idx_parts)
    if len(idx) > max_samples:
        idx = rng.choice(idx, size=max_samples, replace=False)
    rng.shuffle(idx)
    print(f'  Capped {len(lab)} -> {len(idx)} samples for pm graph (max={max_samples})')
    return fea[idx], lab[idx]


def load_openml_with_ratio(ds_id, ratio, random_state):
    from Quaternion_MLdata_load import pm

    print(f'loading openml {ds_id}...')
    fea, lab, no_nom, no_num = load_openml_for_pm(ds_id)
    fea, lab = make_synthetic_ratio(fea, lab, 1, ratio, random_state=random_state)
    fea, lab = cap_samples(fea, lab, MAX_PM_SAMPLES, random_state)

    if ds_id in PM_PARAMS:
        params = PM_PARAMS[ds_id]
    else:
        params = dict(no_nom_att=no_nom, no_ord_att=0, no_num_att=no_num)

    print(
        f'  pm preprocessing: n={len(lab)}, d={fea.shape[1]}, '
        f'nom={params["no_nom_att"]}, num={params["no_num_att"]}...'
    )
    p = pm(fea, lab, **params)
    features = np.nan_to_num(p.x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    adjacency = np.nan_to_num(p.adjacent_matrix, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return features, adjacency, lab


def load_natural_ratios(summary_path):
    df = pd.read_csv(summary_path)
    df = df.drop_duplicates(subset='OpenML', keep='first')
    natural_ratios = {}
    for ds_id in OPENML_IDS:
        row = df.loc[df['OpenML'] == ds_id]
        if row.empty:
            continue
        parts = str(row.iloc[0]['Class sample ratio']).split(':')
        natural_ratios[ds_id] = float(parts[1].strip())
    return natural_ratios


def load_completed_runs(csv_path):
    if not os.path.exists(csv_path):
        return [], set()

    existing = pd.read_csv(csv_path)
    existing['dataset'] = existing['dataset'].astype(int)
    existing['ratio'] = existing['ratio'].astype(int)
    existing = existing.drop_duplicates(subset=['dataset', 'ratio'], keep='last')
    results = existing.to_dict('records')
    completed = set(zip(existing['dataset'], existing['ratio']))
    return results, completed


def plot_results(results_df, natural_ratios, plots_dir):
    os.makedirs(plots_dir, exist_ok=True)
    summary_df = pd.read_csv(os.path.join(os.path.dirname(__file__), 'openml_40_dataset_summary.csv'))
    summary_df = summary_df.drop_duplicates(subset='OpenML', keep='first')

    for ds_id in OPENML_IDS:
        ds_results = results_df[results_df['dataset'] == ds_id].sort_values('ratio')
        if ds_results.empty:
            continue

        name_row = summary_df.loc[summary_df['OpenML'] == ds_id]
        ds_name = name_row.iloc[0]['Name'] if not name_row.empty else str(ds_id)
        natural_ratio = natural_ratios.get(ds_id)

        fig, ax = plt.subplots(figsize=(8, 5))
        for metric in METRIC_COLUMNS:
            ax.plot(
                ds_results['ratio'],
                ds_results[metric],
                marker='o',
                label=METRIC_LABELS[metric],
            )

        if natural_ratio is not None:
            ax.axvline(
                natural_ratio,
                color='black',
                linestyle='--',
                linewidth=1.2,
                label=f'natural ({natural_ratio:.2f})',
            )

        ax.set_xlabel('Majority : Minority ratio (1 : ratio)')
        ax.set_ylabel('Score')
        ax.set_title(f'{ds_name} (OpenML {ds_id})')
        ax.set_xticks(RATIOS)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, f'{ds_id}.pdf'))
        plt.close(fig)


def train_qgrl(features, adjacency, labels, random_state, decomposition, train_cfg):
    from model import QGRL

    gae = QGRL(
        train_cfg['name'], features, adjacency, labels,
        decomposition=decomposition,
        is_norm=train_cfg['is_norm'],
        layers=train_cfg['layers'],
        acts=train_cfg['acts'],
        max_epoch=train_cfg['max_epoch'],
        max_iter=train_cfg['max_iter'],
        coeff_reg=train_cfg['coeff_reg'],
        learning_rate=train_cfg['learning_rate'],
        seed=random_state,
        lam=train_cfg['lam_sc'],
    )
    gae.cuda()
    gae.pretrain(train_cfg['pre_iter'], learning_rate=train_cfg['pretrain_learning_rate'])
    return gae.run(return_labels=True)


def run_experiments(base_dir, plot_only=False):
    csv_path = os.path.join(base_dir, 'results_imbalanced.csv')
    labels_dir = os.path.join(base_dir, 'labels_imbalanced')
    plots_dir = os.path.join(base_dir, 'plots_imbalanced')
    failed_path = os.path.join(base_dir, 'failed_imbalanced.txt')
    summary_path = os.path.join(base_dir, 'openml_40_dataset_summary.csv')
    natural_ratios = load_natural_ratios(summary_path)

    if plot_only:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f'Missing results file: {csv_path}')
        plot_results(pd.read_csv(csv_path), natural_ratios, plots_dir)
        print(f'Plots saved to {plots_dir}')
        return

    os.makedirs(labels_dir, exist_ok=True)
    results, completed = load_completed_runs(csv_path)

    total_runs = len(OPENML_IDS) * len(RATIOS)
    remaining = [
        (ds_id, ratio)
        for ds_id in OPENML_IDS
        for ratio in RATIOS
        if (ds_id, ratio) not in completed
    ]

    print(f'Resume check: {len(completed)}/{total_runs} runs already saved in {csv_path}')
    if completed:
        pd.DataFrame(results).to_csv(csv_path, index=False)

    if not remaining:
        print('All ratio runs are already complete. Skipping training.')
        plot_results(pd.DataFrame(results), natural_ratios, plots_dir)
        print(f'Plots saved to {plots_dir}')
        return

    print(f'Will run {len(remaining)} remaining jobs.')

    import torch

    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

    layers = [512, 256, 128]
    acts = [torch.nn.functional.relu] * len(layers)
    learning_rate = 10 ** -4 * 4
    pretrain_learning_rate = 0.0001
    lam_sc = np.power(2.0, 1)
    coeff_reg = 0.0001
    max_epoch = 50
    max_iter = 1
    pre_iter = 10
    decomposition = 'symeig'
    is_norm = False
    name = 'openml'
    train_cfg = {
        'name': name,
        'is_norm': is_norm,
        'layers': layers,
        'acts': acts,
        'max_epoch': max_epoch,
        'max_iter': max_iter,
        'coeff_reg': coeff_reg,
        'learning_rate': learning_rate,
        'pretrain_learning_rate': pretrain_learning_rate,
        'pre_iter': pre_iter,
        'lam_sc': lam_sc,
    }

    for ds_id in OPENML_IDS:
        for ratio in RATIOS:
            if (ds_id, ratio) in completed:
                print(f'SKIP ds={ds_id} ratio=1:{ratio} (already in results_imbalanced.csv)')
                continue
            random_state = ds_id * 1000 + ratio
            features = adjacency = labels = None
            run_result = true_labels = pred_labels = None
            try:
                set_seed(random_state)
                features, adjacency, labels = load_openml_with_ratio(ds_id, ratio, DATA_SEED)

                train_start = time.time()
                decompositions = [decomposition, 'svd']
                last_err = None
                run_result = None
                for decomp in decompositions:
                    try:
                        if decomp != decomposition:
                            print(f'retrying ds={ds_id} ratio=1:{ratio} with decomposition={decomp}')
                            set_seed(random_state)
                        run_result = train_qgrl(
                            features, adjacency, labels, random_state, decomp, train_cfg
                        )
                        break
                    except Exception as err:
                        last_err = err
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        if decomp == decompositions[-1]:
                            raise last_err

                (acc, nmi, ari, _f1, purity, sil, _sil_emb,
                 true_labels, pred_labels) = run_result
                train_time = time.time() - train_start

                label_path = os.path.join(labels_dir, f'{ds_id}_r{ratio}.npz')
                np.savez(
                    label_path,
                    true_labels=true_labels,
                    pred_labels=pred_labels,
                    random_state=random_state,
                )

                row = {
                    'dataset': ds_id,
                    'ratio': ratio,
                    'random_state': random_state,
                    'time_min': train_time / 60,
                    'acc': acc,
                    'nmi': nmi,
                    'ari': ari,
                    'sil': sil,
                    'purity': purity,
                }
                results.append(row)
                completed.add((ds_id, ratio))
                pd.DataFrame(results).to_csv(csv_path, index=False)

                print(
                    f'ds={ds_id} ratio=1:{ratio} rs={random_state} '
                    f'acc={acc:.4f} nmi={nmi:.4f} ari={ari:.4f} sil={sil:.4f} purity={purity:.4f}'
                )
            except Exception as e:
                print(f'Dataset {ds_id} ratio 1:{ratio} failed: {e}')
                traceback.print_exc()
                with open(failed_path, mode='a') as f:
                    f.write(f'{ds_id},{ratio},{e}\n')
                    f.flush()
            finally:
                features = adjacency = labels = None
                run_result = true_labels = pred_labels = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

    if results:
        plot_results(pd.DataFrame(results), natural_ratios, plots_dir)
        print(f'Results saved to {csv_path}')
        print(f'Labels saved to {labels_dir}')
        print(f'Plots saved to {plots_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run QGRL imbalance-ratio sweep on OpenML datasets.')
    parser.add_argument(
        '--plot-only',
        action='store_true',
        help='Regenerate plots from results_imbalanced.csv without rerunning training.',
    )
    args = parser.parse_args()
    run_experiments(os.path.dirname(__file__), plot_only=args.plot_only)
