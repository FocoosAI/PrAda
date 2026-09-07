#!/usr/bin/env python3
"""Compute and validate PrAda prototype databases without a notebook."""

from __future__ import annotations

import argparse
from itertools import groupby
import json
import logging
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prada.prototypes import build_predictor, save_extraction
from prada.registry import all_supported_experiments, resolve_experiment


RELEASE_GROUPS = (
    "ade20k/cnextl",
    "ade20k/r50",
    "cityscapes/cnextl",
    "cityscapes/r50",
    "mapillary/cnextl",
    "mapillary/r50",
    "seginw/cnextl",
    "show_or_tell/cnextl",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "benchmark",
        nargs="?",
        choices=[
            "ade20k",
            "cityscapes",
            "mapillary",
            "seginw",
            "show_or_tell",
            "sot",
            "custom",
        ],
    )
    parser.add_argument(
        "--all-supported",
        action="store_true",
        help="Regenerate the complete 245-artifact release matrix",
    )
    parser.add_argument(
        "--group",
        action="append",
        choices=RELEASE_GROUPS,
        help="With --all-supported, process only this benchmark/backbone group; repeat as needed",
    )
    parser.add_argument("--dataset", help="SegInW or Show-or-Tell dataset name")
    parser.add_argument("--backbone", default="cnextl", choices=["cnextl", "r50"])
    parser.add_argument("--shots", default=5, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--datasets-root", default="/workspace/datasets")
    parser.add_argument("--weights-root", default="weights")
    parser.add_argument("--custom-config", help="JSON definition used with benchmark=custom")
    parser.add_argument("--support-csv", help="Override the custom config's support_csv template")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-root", default="generated_prototypes", type=Path)
    parser.add_argument("--reference", type=Path, help="Compare the result with a legacy artifact")
    parser.add_argument(
        "--reference-root",
        type=Path,
        help="Reference directory used with --all-supported",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        help="All-supported JSON report (default: OUTPUT_ROOT/comparison_summary.json)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ["DETECTRON2_DATASETS"] = args.datasets_root
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.all_supported:
        if (
            args.benchmark
            or args.dataset
            or args.output
            or args.reference
            or args.custom_config
            or args.support_csv
        ):
            raise SystemExit("--all-supported cannot be combined with a single experiment/output")
        specs = list(all_supported_experiments(weights_root=args.weights_root))
        if args.group:
            selected = set(args.group)
            specs = [
                spec
                for spec in specs
                if f"{spec.benchmark}/{spec.backbone}" in selected
            ]
        failures = []
        errors = []
        reports = []
        completed = 0
        key = lambda spec: (spec.benchmark, spec.backbone)
        for _, group_iterator in groupby(specs, key=key):
            group = list(group_iterator)
            try:
                predictor = build_predictor(group[0])
            except Exception as error:
                logging.exception("Could not build predictor for %s/%s", *key(group[0]))
                errors.extend(
                    {
                        "artifact": spec.prototype_file.name,
                        "error": f"predictor construction failed: {error}",
                    }
                    for spec in group
                )
                continue
            for spec in group:
                reference = (
                    args.reference_root / spec.prototype_file.name
                    if args.reference_root
                    else None
                )
                try:
                    report = save_extraction(
                        spec,
                        args.output_root / spec.prototype_file.name,
                        datasets_root=args.datasets_root,
                        predictor=predictor,
                        reference_path=reference,
                    )
                except Exception as error:
                    logging.exception("Failed to extract %s", spec.prototype_file.name)
                    errors.append(
                        {"artifact": spec.prototype_file.name, "error": str(error)}
                    )
                    continue
                reports.append(report)
                completed += 1
                if "comparison" in report and not report["comparison"]["passed"]:
                    failures.append(spec.prototype_file.name)
            del predictor
            torch.cuda.empty_cache()
        summary = {
            "completed": completed,
            "groups": args.group or list(RELEASE_GROUPS),
            "compared": sum("comparison" in report for report in reports),
            "passed": sum(
                report.get("comparison", {}).get("passed", False) for report in reports
            ),
            "failed_comparisons": failures,
            "errors": errors,
            "results": reports,
        }
        summary_path = args.summary or args.output_root / "comparison_summary.json"
        from prada.artifacts import write_json

        write_json(summary, summary_path)
        print(
            json.dumps(
                {key: value for key, value in summary.items() if key != "results"},
                indent=2,
                sort_keys=True,
            )
        )
        return 2 if failures or errors else 0

    if args.group or args.summary or args.reference_root:
        raise SystemExit("--group, --summary, and --reference-root require --all-supported")
    if not args.benchmark:
        raise SystemExit("Specify a benchmark or use --all-supported")
    spec = resolve_experiment(
        args.benchmark,
        dataset=args.dataset,
        backbone=args.backbone,
        shots=args.shots,
        seed=args.seed,
        weights_root=args.weights_root,
        custom_config=args.custom_config,
        support_csv=args.support_csv,
    )
    output = args.output or args.output_root / spec.prototype_file.name
    report = save_extraction(
        spec,
        output,
        datasets_root=args.datasets_root,
        reference_path=args.reference,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 2 if "comparison" in report and not report["comparison"]["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
