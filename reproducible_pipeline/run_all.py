from __future__ import annotations

import argparse
import subprocess
import sys

from pipeline_utils import ROOT, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible jobs across datasets, ratios, methods, and seeds.")
    parser.add_argument("--config", default="reproducible_pipeline/config.yaml")
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--dataset-ids", nargs="*", type=int, default=None)
    parser.add_argument("--ratios", nargs="*", type=int, default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    methods = args.methods or cfg["methods"]
    dataset_ids = args.dataset_ids or cfg["openml_ids"]
    ratios = args.ratios or cfg["ratios"]
    seeds = args.seeds or cfg["model_seeds"]

    jobs = [
        (method, int(dataset_id), int(ratio), int(seed))
        for method in methods
        for dataset_id in dataset_ids
        for ratio in ratios
        for seed in seeds
    ]
    if args.limit is not None:
        jobs = jobs[: args.limit]

    print(f"Total jobs: {len(jobs)}")
    failures = 0
    for i, (method, dataset_id, ratio, seed) in enumerate(jobs, start=1):
        print(f"\n[{i}/{len(jobs)}] {method} dataset={dataset_id} ratio=1:{ratio} seed={seed}")
        cmd = [
            sys.executable,
            "reproducible_pipeline/run_method.py",
            "--config", args.config,
            "--method", method,
            "--dataset-id", str(dataset_id),
            "--ratio", str(ratio),
            "--seed", str(seed),
        ]
        if args.dry_run:
            cmd.append("--dry-run")
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        if rc != 0:
            failures += 1
            if not args.continue_on_error:
                raise SystemExit(rc)
    if failures:
        raise SystemExit(f"{failures} job(s) failed")


if __name__ == "__main__":
    main()
