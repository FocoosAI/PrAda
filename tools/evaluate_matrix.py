#!/usr/bin/env python3
"""Evaluate a seed/dataset matrix using structured PrAda adapter checkpoints."""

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


def flatten_metrics(metrics, prefix=""):
    flattened = {}
    if isinstance(metrics, dict):
        for key, value in metrics.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(flatten_metrics(value, child))
    else:
        flattened[prefix] = metrics
    return flattened


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "benchmark",
        choices=[
            "ade20k",
            "cityscapes",
            "mapillary",
            "seginw",
            "show_or_tell",
            "sot",
        ],
    )
    parser.add_argument("--dataset")
    parser.add_argument("--all-datasets", action="store_true")
    parser.add_argument("--backbone", default="cnextl", choices=["cnextl", "r50"])
    parser.add_argument("--shots", default=5, type=int)
    parser.add_argument("--seeds", default=range(5), type=int, nargs="+")
    parser.add_argument("--weights-root", default="weights")
    parser.add_argument("--prototypes-root", default="prototypes")
    parser.add_argument("--datasets-root", default="/workspace/datasets")
    parser.add_argument("--adapters-root", default="output")
    parser.add_argument("--output-root", default="evaluation")
    parser.add_argument("--num-gpus", default=1, type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    benchmark = "show_or_tell" if args.benchmark == "sot" else args.benchmark
    if args.all_datasets:
        if benchmark == "seginw":
            datasets = SEGINW_DATASETS
        elif benchmark == "show_or_tell":
            datasets = SHOW_OR_TELL_DATASETS
        else:
            raise SystemExit("--all-datasets applies only to SegInW and Show-or-Tell")
    else:
        datasets = (args.dataset,)
    if benchmark in {"seginw", "show_or_tell"} and datasets == (None,):
        raise SystemExit("Use --dataset or --all-datasets for this benchmark")

    rows = []
    failures = []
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
            adapter = Path(args.adapters_root) / spec.output_subdir / "adapter_final.pth"
            if not adapter.is_file():
                failures.append({"experiment": spec.to_dict(), "error": f"missing {adapter}"})
                continue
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
                "--weights-root",
                args.weights_root,
                "--datasets-root",
                args.datasets_root,
                "--prototypes-root",
                args.prototypes_root,
                "--output-root",
                str(output_root),
                "--adapter",
                str(adapter),
                "--eval-only",
                "--num-gpus",
                str(args.num_gpus),
            ]
            if dataset:
                command[3:3] = ["--dataset", dataset]
            result = subprocess.run(command, cwd=REPO_ROOT, env=os.environ.copy())
            if result.returncode:
                failures.append({"experiment": spec.to_dict(), "returncode": result.returncode})
                continue
            metrics_path = output_root / spec.output_subdir / "results.json"
            metrics = json.loads(metrics_path.read_text())["metrics"]
            rows.append(
                {
                    "benchmark": benchmark,
                    "dataset": spec.dataset_slug,
                    "backbone": spec.backbone,
                    "shots": spec.shots,
                    "seed": spec.seed,
                    **flatten_metrics(metrics),
                }
            )

    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "matrix_results.json").write_text(
        json.dumps({"results": rows, "failures": failures}, indent=2, sort_keys=True) + "\n"
    )
    columns = sorted({key for row in rows for key in row})
    with (summary_dir / "matrix_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"evaluated={len(rows)} failures={len(failures)} summary={summary_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
