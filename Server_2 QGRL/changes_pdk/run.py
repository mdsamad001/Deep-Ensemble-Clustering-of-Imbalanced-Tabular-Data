import os
import torch
import warnings
import numpy as np
import random
import pandas as pd

from model import QGRL
from Quaternion_MLdata_load import MLload_data
from datetime import datetime
import time
# from Quaternion_MLdata_load import get_dataset

warnings.filterwarnings('ignore')

if __name__ == '__main__':
    seed = 11
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    results = []
    csv_path = os.path.join(os.path.dirname(__file__), "results_run.csv")
    failed_path = os.path.join(os.path.dirname(__file__), "failed_datasets.txt")
    with open(f"results_{os.path.basename(__file__)}.txt", mode='a') as f:
        header = '\t'.join(['dataset', 'seed','time(min)','acc', 'ari', 'nmi', 'f1', 'purity', 'silhouette_indicator', 'silhouette_embedding'])
        f.write(f"{header}\n")
        f.flush()

    name = 'openml'
    #     ''' 'zoo':7, 'iris':3, 'wine':3, 'car':4, 'heart': 2, 'ttt': 2, 'yeast': 10, 'breast':2 , 'hayes': 3, 'glass': 6'''
    # ds_list = [1063,40994,1510,1480,11,37,469,458,1464,1068,1049,23,1050,40975,40982,1067] #
    # ds_list = [31, 3, 6, 12, 14, 15, 16, 18, 22, 28, 29, 32, 36, 38, 44, 46, 50, 54, 151, 182, 188, 300, 307, 1485]

    # done_dataset_ids = [31, 12, 18, 44, 188, 300, 1485]
    ds_list = [
        1063, 40994, 1510, 1480, 11, 37, 469, 458, 1464, 1068,
        1049, 23, 1050, 40975, 40982, 1067,
        3, 6, 14, 15, 16, 22, 28, 29, 32,
        36, 38, 46, 50, 54, 151, 182, 307
    ]
    method_name = 'QGRL'
    
    for ds_id in ds_list:
        try:
    
            features, adjacency, labels = MLload_data(name, ds_id)


            layers = [512, 256, 128]
            acts = [torch.nn.functional.relu] * len(layers)
            learning_rate = 10 ** -4 * 4
            pretrain_learning_rate = 0.0001
            lamSC = np.power(2.0, 1)
            coeff_reg = 0.0001

            max_epoch = 50
            max_iter = 1
            pre_iter = 10

            decomposition = 'symeig' # symeig,svd,eigh
            is_norm = False

            acc_list = []
            nmi_list = []
            ari_list = []
            f1_list = []
            purity_list = []
            silhouette_indicator_list = []
            silhouette_embedding_list = []

            for _ in range(1):

                gae = QGRL(name, features, adjacency, labels, decomposition=decomposition, is_norm=is_norm, layers=layers,
                           acts=acts, max_epoch=max_epoch, max_iter=max_iter, coeff_reg=coeff_reg, learning_rate=learning_rate,
                           seed=seed, lam=lamSC)

                gae.cuda()

                train_start = time.time()
                gae.pretrain(pre_iter, learning_rate=pretrain_learning_rate)
                acc, nmi, ari, f1, purity, silhouette_indicator, silhouette_embedding = gae.run()
                train_time = time.time() - train_start

                acc_list.append(acc)
                nmi_list.append(nmi)
                ari_list.append(ari)
                f1_list.append(f1)
                purity_list.append(purity)
                silhouette_indicator_list.append(silhouette_indicator)
                silhouette_embedding_list.append(silhouette_embedding)

                results_str = '\t'.join(
                    [f'{ds_id}',
                     f'{seed}',
                     f'{train_time/60:.2f}',
                     f'{acc}',
                     f'{ari}',
                     f'{nmi}',
                     f'{f1}',
                     f'{purity}',
                     f'{silhouette_indicator}',
                     f'{silhouette_embedding}',
                     ])
                results.append({
                    'dataset': ds_id,
                    'seed': seed,
                    'time_min': train_time / 60,
                    'acc': acc,
                    'ari': ari,
                    'nmi': nmi,
                    'f1': f1,
                    'purity': purity,
                    'silhouette_indicator': silhouette_indicator,
                    'silhouette_embedding': silhouette_embedding,
                })
            with open(f"results_{os.path.basename(__file__)}.txt", mode='a') as f:
                f.write(f"{results_str}\n")
                f.flush()
            pd.DataFrame(results).to_csv(csv_path, index=False)

            print("\n")
            acc_list = np.array(acc_list)
            nmi_list = np.array(nmi_list)
            ari_list = np.array(ari_list)
            f1_list = np.array(f1_list)
            purity_list = np.array(purity_list)
            silhouette_indicator_list = np.array(silhouette_indicator_list)
            silhouette_embedding_list = np.array(silhouette_embedding_list)

            print('acc',acc_list.mean(), "±", acc_list.std())
            print('nmi',nmi_list.mean(), "±", nmi_list.std())
            print('ari',ari_list.mean(), "±", ari_list.std())
            print('f1',f1_list.mean(), "±", f1_list.std())
            print('purity',purity_list.mean(), "±", purity_list.std())
            print('silhouette_indicator',silhouette_indicator_list.mean(), "±", silhouette_indicator_list.std())
            print('silhouette_embedding',silhouette_embedding_list.mean(), "±", silhouette_embedding_list.std())
        except Exception as e:
            print(f"Dataset {ds_id} failed: {e}")
            with open(failed_path, mode='a') as f:
                f.write(f"{ds_id}\n")
                f.flush()
            continue