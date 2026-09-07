#!/usr/bin/env python3
"""Train a PrAda seed/dataset matrix and collect its structured results."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from prada.registry import SEGINW_DATASETS, SHOW_OR_TELL_DATASETS, resolve_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "benchmark",
        choices=["ade20k", "cityscapes", "mapillary", "seginw", "show_or_tell", "sot"],
    )
    parser.add_argument("--dataset")
    parser.add_argument("--all-datasets", action="store_true")
    parser.add_argument("--backbone", default="cnextl", choices=["cnextl", "r50"])
    parser.add_argument("--shots", default=5, type=int)
    parser.add_argument("--seeds", default=range(5), type=int, nargs="+")
    parser.add_argument("--datasets-root", default="/workspace/datasets")
    parser.add_argument("--weights-root", default="weights")
    parser.add_argument("--prototypes-root", default="prototypes")
    parser.add_argument("--output-root", default="output")
    parser.add_argument("--num-gpus", default=1, type=int)
    parser.add_argument("--wandb-project")
    return parser.parse_args()


def selected_datasets(benchmark: str, dataset: str | None, all_datasets: bool):
    if all_datasets:
        if benchmark == "seginw":
            return SEGINW_DATASETS
        if benchmark == "show_or_tell":
            return SHOW_OR_TELL_DATASETS
        raise SystemExit("--all-datasets applies only to SegInW and Show-or-Tell")
    if benchmark in {"seginw", "show_or_tell"} and not dataset:
        raise SystemExit("Use --dataset or --all-datasets for this benchmark")
    return (dataset,)


def main() -> int:
    args = parse_args()
    benchmark = "show_or_tell" if args.benchmark == "sot" else args.benchmark
    datasets = selected_datasets(benchmark, args.dataset, args.all_datasets)
    output_root = Path(args.output_root).resolve()
    dataset_label = "all" if args.all_datasets else (args.dataset or benchmark)
    summary_dir = (
        output_root
        / "matrices"
        / benchmark
        / dataset_label
        / args.backbone
        / f"{args.shots}shot"
    )
    rows, failures = [], []

    for dataset in datasets:
        for seed in args.seeds:
            spec = resolve_experiment(
                benchmark,
                dataset=dataset,
                backbone=args.backbone,
                shots=args.shots,
                seed=seed,
                prototypes_root=args.prototypes_root,
                weights_root=args.weights_root,
            )
            command = [
                sys.executable,
                str(REPO_ROOT / "tools/run_prada.py"),
                benchmark,
                "--backbone",
                args.backbone,
                "--shots",
                str(args.shots),
                "--seed",
                str(seed),
                "--datasets-root",
                args.datasets_root,
                "--weights-root",
                args.weights_root,
                "--prototypes-root",
                args.prototypes_root,
                "--output-root",
                str(output_root),
                "--num-gpus",
                str(args.num_gpus),
            ]
            if dataset:
                command[3:3] = ["--dataset", dataset]
            if args.wandb_project:
                command.extend(["--wandb-project", args.wandb_project])
            result = subprocess.run(command, cwd=REPO_ROOT, env=os.environ.copy())
            if result.returncode:
                failures.append(
                    {"experiment": spec.to_dict(), "returncode": result.returncode}
                )
                continue
            result_path = output_root / spec.output_subdir / "results.json"
            rows.append(json.loads(result_path.read_text()))

    summary_dir.mkdir(parents=True, exist_ok=True)
    summary = {"results": rows, "failures": failures}
    (summary_dir / "matrix_results.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    flat_rows = []
    for row in rows:
        experiment = row["experiment"]
        flat = {
            "benchmark": experiment["benchmark"],
            "dataset": experiment["dataset"] or experiment["benchmark"],
            "backbone": experiment["backbone"],
            "shots": experiment["shots"],
            "seed": experiment["seed"],
        }
        for task, values in row["metrics"].items():
            for metric, value in values.items():
                if isinstance(value, (int, float)):
                    flat[f"{task}.{metric}"] = value
        flat_rows.append(flat)
    columns = sorted({key for row in flat_rows for key in row})
    if columns:
        with (summary_dir / "matrix_results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(flat_rows)
    print(f"trained={len(rows)} failures={len(failures)} summary={summary_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
