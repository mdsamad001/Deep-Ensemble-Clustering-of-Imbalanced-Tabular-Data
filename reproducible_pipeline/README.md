# Reproducible Imbalance Pipeline

This folder is the new reproducible orchestration layer. It does not replace the original method folders. Its job is to:

1. prepare the exact same sampled OpenML rows for every method,
2. run each method on those saved samples,
3. save metrics, runtime, and per-sample predictions in one schema,
4. collect all results into a master CSV/JSON,
5. generate reproducible per-dataset PDFs.

## Important Design Choice

Every method must use the canonical samples under:

```text
reproducible_pipeline/data/dataset_<id>/ratio_1_<ratio>/
```

Do not let individual method scripts call their own `make_synthetic_ratio()` during the final experiment. That was the main fairness problem in the previous results.

## Environment

Create the shared environment:

```bash
conda env create -f reproducible_pipeline/env.yml
conda activate imbalance-repro
```

If one method still has a machine-specific dependency problem, run that method in its old environment, but keep the same canonical `data/` folder and write outputs through this pipeline.

If updating an existing environment:

```bash
conda env update -f reproducible_pipeline/env.yml --prune
conda activate imbalance-repro
```

## Smoke Test

Start with one small dataset and one ratio.

```bash
python reproducible_pipeline/prepare_ratio_datasets.py --dataset-ids 15 --ratios 1 --overwrite
```

Check the dry-run job list:

```bash
python reproducible_pipeline/run_all.py --dataset-ids 15 --ratios 1 --methods kmeans gmm gceals kgg tabclustpfn idc soft_silhouette qgrl --dry-run --continue-on-error
```

Run the lightest methods first:

```bash
python reproducible_pipeline/run_all.py --dataset-ids 15 --ratios 1 --methods kmeans gmm
```

Then run GCEALS for the same small case:

```bash
python reproducible_pipeline/run_all.py --dataset-ids 15 --ratios 1 --methods gceals
```

After K-means, GMM, and GCEALS finish, run KGG:

```bash
python reproducible_pipeline/run_all.py --dataset-ids 15 --ratios 1 --methods kgg
```

Run the remaining method smoke tests:

```bash
python reproducible_pipeline/run_all.py --dataset-ids 15 --ratios 1 --methods tabclustpfn
python reproducible_pipeline/run_all.py --dataset-ids 15 --ratios 1 --methods idc
python reproducible_pipeline/run_all.py --dataset-ids 15 --ratios 1 --methods soft_silhouette
python reproducible_pipeline/run_all.py --dataset-ids 15 --ratios 1 --methods qgrl --continue-on-error
```

Collect and plot the smoke-test result:

```bash
python reproducible_pipeline/repair_missing_silhouette.py --dataset-ids 15
python reproducible_pipeline/collect_results.py
python reproducible_pipeline/plot_errorbars.py --dataset-ids 15
python reproducible_pipeline/plot_method_summary_errorbars.py --dataset-ids 15
```

Expected smoke-test outputs:

```text
reproducible_pipeline/results/<method>/dataset_15/ratio_1_1/seed_0/metrics.json
reproducible_pipeline/results/<method>/dataset_15/ratio_1_1/seed_0/predictions.csv
reproducible_pipeline/plots/master_metrics.csv
reproducible_pipeline/plots/errorbars/dataset_15_errorbars.pdf
reproducible_pipeline/plots/method_summary_errorbars/dataset_15_method_summary.pdf
```

## Full Preparation

Prepare all canonical samples once:

```bash
python reproducible_pipeline/prepare_ratio_datasets.py --overwrite
```

This creates all `16 datasets x 7 ratios = 112` canonical sampled datasets.

## Full Run

Recommended method order:

```bash
python reproducible_pipeline/run_all.py --methods kmeans gmm
python reproducible_pipeline/run_all.py --methods gceals
python reproducible_pipeline/run_all.py --methods kgg
python reproducible_pipeline/run_all.py --methods tabclustpfn
python reproducible_pipeline/run_all.py --methods idc
python reproducible_pipeline/run_all.py --methods soft_silhouette
python reproducible_pipeline/run_all.py --methods qgrl --continue-on-error
```

KGG must run after K-means, GMM, and GCEALS because it uses their saved predictions.

After all methods finish:

```bash
python reproducible_pipeline/repair_missing_silhouette.py
python reproducible_pipeline/collect_results.py
python reproducible_pipeline/plot_errorbars.py
python reproducible_pipeline/plot_method_summary_errorbars.py
```

There are two plot families:

- `plots/errorbars/dataset_<id>_errorbars.pdf`: one metric-vs-ratio plot per PDF page. Here x = imbalance ratio.
- `plots/method_summary_errorbars/dataset_<id>_method_summary.pdf`: one summary error-bar plot per PDF page. Here x = methods, y = average score or average rank with std deviation over ratios.

## Running On Multiple Servers

Copy the whole project, including `reproducible_pipeline/config.yaml`, to each server. Either prepare canonical data on one server and copy `reproducible_pipeline/data/` everywhere, or run the preparation command on each server. Because the seed formula is fixed, the sampled rows will match.

Use dataset splits. Example four-server split:

The simplest way is to run one script per server:

```bash
bash reproducible_pipeline/run_server_1.sh
bash reproducible_pipeline/run_server_2.sh
bash reproducible_pipeline/run_server_3.sh
bash reproducible_pipeline/run_server_4.sh
```

Each script creates the `imbalance-repro` conda environment if it does not already exist, activates it, runs that server's dataset split, repairs missing silhouette values, and writes local collected result tables.

Server 1:

```bash
conda activate imbalance-repro
python reproducible_pipeline/prepare_ratio_datasets.py --dataset-ids 3 15 31 37
python reproducible_pipeline/run_all.py --dataset-ids 3 15 31 37 --methods kmeans gmm
python reproducible_pipeline/run_all.py --dataset-ids 3 15 31 37 --methods gceals
python reproducible_pipeline/run_all.py --dataset-ids 3 15 31 37 --methods kgg
python reproducible_pipeline/run_all.py --dataset-ids 3 15 31 37 --methods tabclustpfn
python reproducible_pipeline/run_all.py --dataset-ids 3 15 31 37 --methods idc
python reproducible_pipeline/run_all.py --dataset-ids 3 15 31 37 --methods soft_silhouette
python reproducible_pipeline/run_all.py --dataset-ids 3 15 31 37 --methods qgrl --continue-on-error
python reproducible_pipeline/repair_missing_silhouette.py --dataset-ids 3 15 31 37
python reproducible_pipeline/collect_results.py
```

Server 2:

```bash
conda activate imbalance-repro
python reproducible_pipeline/prepare_ratio_datasets.py --dataset-ids 44 50 151 1049
python reproducible_pipeline/run_all.py --dataset-ids 44 50 151 1049 --methods kmeans gmm
python reproducible_pipeline/run_all.py --dataset-ids 44 50 151 1049 --methods gceals
python reproducible_pipeline/run_all.py --dataset-ids 44 50 151 1049 --methods kgg
python reproducible_pipeline/run_all.py --dataset-ids 44 50 151 1049 --methods tabclustpfn
python reproducible_pipeline/run_all.py --dataset-ids 44 50 151 1049 --methods idc
python reproducible_pipeline/run_all.py --dataset-ids 44 50 151 1049 --methods soft_silhouette
python reproducible_pipeline/run_all.py --dataset-ids 44 50 151 1049 --methods qgrl --continue-on-error
python reproducible_pipeline/repair_missing_silhouette.py --dataset-ids 44 50 151 1049
python reproducible_pipeline/collect_results.py
```

Server 3:

```bash
conda activate imbalance-repro
python reproducible_pipeline/prepare_ratio_datasets.py --dataset-ids 1050 1063 1067 1068
python reproducible_pipeline/run_all.py --dataset-ids 1050 1063 1067 1068 --methods kmeans gmm
python reproducible_pipeline/run_all.py --dataset-ids 1050 1063 1067 1068 --methods gceals
python reproducible_pipeline/run_all.py --dataset-ids 1050 1063 1067 1068 --methods kgg
python reproducible_pipeline/run_all.py --dataset-ids 1050 1063 1067 1068 --methods tabclustpfn
python reproducible_pipeline/run_all.py --dataset-ids 1050 1063 1067 1068 --methods idc
python reproducible_pipeline/run_all.py --dataset-ids 1050 1063 1067 1068 --methods soft_silhouette
python reproducible_pipeline/run_all.py --dataset-ids 1050 1063 1067 1068 --methods qgrl --continue-on-error
python reproducible_pipeline/repair_missing_silhouette.py --dataset-ids 1050 1063 1067 1068
python reproducible_pipeline/collect_results.py
```

Server 4:

```bash
conda activate imbalance-repro
python reproducible_pipeline/prepare_ratio_datasets.py --dataset-ids 1464 1480 1510 40994
python reproducible_pipeline/run_all.py --dataset-ids 1464 1480 1510 40994 --methods kmeans gmm
python reproducible_pipeline/run_all.py --dataset-ids 1464 1480 1510 40994 --methods gceals
python reproducible_pipeline/run_all.py --dataset-ids 1464 1480 1510 40994 --methods kgg
python reproducible_pipeline/run_all.py --dataset-ids 1464 1480 1510 40994 --methods tabclustpfn
python reproducible_pipeline/run_all.py --dataset-ids 1464 1480 1510 40994 --methods idc
python reproducible_pipeline/run_all.py --dataset-ids 1464 1480 1510 40994 --methods soft_silhouette
python reproducible_pipeline/run_all.py --dataset-ids 1464 1480 1510 40994 --methods qgrl --continue-on-error
python reproducible_pipeline/repair_missing_silhouette.py --dataset-ids 1464 1480 1510 40994
python reproducible_pipeline/collect_results.py
```

After servers finish, copy every server's `reproducible_pipeline/results/` folders into one main project copy. Then run:

```bash
python reproducible_pipeline/repair_missing_silhouette.py
python reproducible_pipeline/collect_results.py
python reproducible_pipeline/plot_errorbars.py
python reproducible_pipeline/plot_method_summary_errorbars.py
```

## How Many Servers?

Use four GPU servers if possible. Each server gets four datasets. That is the cleanest split for 16 datasets.

If you have fewer servers:

- 2 servers: 8 datasets each.
- 3 servers: 5, 5, and 6 datasets.
- 4 servers: best balance.
- More than 4 servers: useful only if you split by method too, but then KGG coordination becomes easier to mess up.

For final publication-quality runs, I recommend four servers with dataset-based distribution.
