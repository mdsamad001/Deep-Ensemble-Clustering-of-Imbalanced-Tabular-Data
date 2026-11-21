# Ensemble of Unsupervised Deep Learning for Clustering Imbalanced Tabular Data

This repository contains the code and results for our paper ([arXiv:2608.00346](https://arxiv.org/abs/2608.00346)). We study how deep clustering methods perform on imbalanced tabular data, and we propose two cluster ensembles, G-CEALS-EE and KGT.

If you find this work useful, please [cite our paper](#citation).

## Methods

| Method | Folder |
|---|---|
| K-means, G-CEALS | `G-CEALS K-means GMM/` |
| TabClustPFN | `TabClustPFN/run_pdk/` |
| QGRL | `Server_2 QGRL/changes_pdk/` |
| IDC | `idc/` |
| DCSS | `Soft_SIlhouette_Server_dgx/` |
| **G-CEALS-EE**, **KGT** (ours) | `G-CEALS K-means GMM/eval_latent/` |

Results and plotting scripts are in `Imbalanced Dataset Clustering Results/`.

## Datasets

We use 16 binary datasets from [OpenML](https://www.openml.org/). The scripts download them automatically and undersample them to ratios from 1:1 to 1:15.

| OpenML ID | Name | Samples | Class ratio | Imbalance |
|---|---|---|---|---|
| 3 | kr-vs-kp | 3196 | 1:1.1 | Balanced |
| 15 | breast-w | 699 | 1:1.9 | Balanced |
| 31 | credit-g | 1000 | 1:2.3 | Mild |
| 37 | diabetes | 768 | 1:1.9 | Balanced |
| 44 | spambase | 4601 | 1:1.5 | Balanced |
| 50 | tic-tac-toe | 958 | 1:1.9 | Balanced |
| 151 | electricity | 45312 | 1:1.4 | Balanced |
| 1049 | pc4 | 1458 | 1:7.2 | High |
| 1050 | pc3 | 1563 | 1:8.8 | High |
| 1063 | kc2 | 522 | 1:3.9 | Moderate |
| 1067 | kc1 | 2109 | 1:5.5 | Moderate |
| 1068 | pc1 | 1109 | 1:13.4 | Very high |
| 1464 | blood-trans | 748 | 1:3.2 | Moderate |
| 1480 | ilpd | 583 | 1:2.5 | Mild |
| 1510 | wdbc | 569 | 1:1.7 | Balanced |
| 40994 | climate | 540 | 1:10.7 | Very high |

## Setup

Use a separate conda environment per method, with the file in each folder (`env.yml`, `env2.yml` or `requirements.txt`). You'll need a GPU.

For G-CEALS, also run `pip install "pandas<3" "setuptools<81"`.

TabClustPFN needs its checkpoint `step-10000.ckpt` in `TabClustPFN/run_pdk/`.

## Run

Set the datasets at the top of each script. Run each line from the repo root.

```bash
# 1. Individual methods
(cd "G-CEALS K-means GMM" && bash eval_latent/run_eval_imbalance.sh)        # G-CEALS
(cd "G-CEALS K-means GMM" && bash eval_latent/run_ae_cluster_imbalance.sh)  # K-means
(cd TabClustPFN/run_pdk && bash run_openml_imbalanced.sh)                   # TabClustPFN
(cd "Server_2 QGRL/changes_pdk" && bash run_imbalanced.sh)                  # QGRL
(cd idc && bash run_imbalanced_study.sh)                                    # IDC
(cd Soft_SIlhouette_Server_dgx && python DCSS_Demo_PDK.py)                  # DCSS

# 2. G-CEALS-EE
(cd "G-CEALS K-means GMM" && bash eval_latent/run_aggregate_ensemble_imbalance.sh)

# 3. KGT (copy K-means and G-CEALS-EE label files into "Combined Results/" first)
(cd "G-CEALS K-means GMM" && bash eval_latent/run_aggregate_kgg.sh --method kgt \
    --tabclust_dir ../TabClustPFN/run_pdk/results/imbalanced)

# 4. Tables and plots
(cd "Imbalanced Dataset Clustering Results" && bash run.sh)
```

`run_ae_cluster_imbalance.sh` also runs a GMM baseline, which isn't in the paper.

## Citation

```bibtex
@article{das2026ensemble,
  title={Ensemble of Unsupervised Deep Learning for Clustering Imbalanced Tabular Data},
  author={Das, Pulock and Hou, Yina and Bhuiyan, Md Kamrozzaman and Samad, Manar D},
  journal={arXiv preprint arXiv:2608.00346},
  year={2026}
}
```

## Acknowledgements

The baselines are adapted from their authors' public code. If you use them, please also cite the original papers:

- [G-CEALS](https://arxiv.org/abs/2301.00802) (Rabbani et al., 2025)
- [QGRL](https://github.com/Juny-Chen/QGRL) (Chen et al., KDD 2024)
- [IDC](https://proceedings.mlr.press/v235/svirsky24a.html) (Svirsky and Lindenbaum, 2023)
- [DCSS](https://arxiv.org/abs/2402.00608) (Vardakas et al., 2026)
- [TabClustPFN](https://arxiv.org/abs/2601.21656) (Zhao et al., 2026)
