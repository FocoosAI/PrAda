#!/usr/bin/env python3
"""Compare a regenerated prototype matrix with all 245 released artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prada.artifacts import compare_prototype_files, write_json
from prada.registry import all_supported_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-root", default="generated_prototypes", type=Path)
    parser.add_argument("--reference-root", default="prototypes", type=Path)
    parser.add_argument(
        "--report",
        default="validation/prototype_comparison.json",
        type=Path,
    )
    parser.add_argument(
        "--csv",
        default="validation/prototype_comparison.csv",
        type=Path,
    )
    parser.add_argument("--minimum-cosine", default=0.99999, type=float)
    parser.add_argument("--atol", default=1e-6, type=float)
    parser.add_argument("--rtol", default=1e-5, type=float)
    return parser.parse_args()


def comparison_failures(comparison: dict) -> list[str]:
    failures = []
    if not comparison["shape_equal"]:
        failures.append("shape")
    if not comparison["classes_equal"]:
        failures.append("class_sequence")
    if not comparison["class_counts_equal"]:
        failures.append("class_counts")
    minimum_row_cosine = comparison["minimum_row_cosine"]
    threshold = comparison["minimum_cosine_threshold"]
    if minimum_row_cosine is None or minimum_row_cosine < threshold:
        failures.append("row_cosine")
    if not comparison["equivalent_for_prada"]:
        failures.append("class_mean_cosine")
    return failures


def main() -> int:
    args = parse_args()
    rows: list[dict] = []
    missing: list[str] = []
    errors: list[dict[str, str]] = []
    specs = list(all_supported_experiments())

    for spec in specs:
        name = spec.prototype_file.name
        generated = args.generated_root / name
        reference = args.reference_root / name
        if not generated.is_file() or not reference.is_file():
            missing.append(name)
            continue
        try:
            comparison = compare_prototype_files(
                generated,
                reference,
                atol=args.atol,
                rtol=args.rtol,
                minimum_cosine=args.minimum_cosine,
            )
        except Exception as error:  # report every artifact instead of stopping at the first
            errors.append({"artifact": name, "error": str(error)})
            continue
        rows.append(
            {
                "artifact": name,
                "benchmark": spec.benchmark,
                "dataset": spec.dataset or "",
                "backbone": spec.backbone,
                "shots": spec.shots,
                "seed": spec.seed,
                **comparison,
                "row_count_delta": comparison["shape"][0]
                - comparison["reference_shape"][0],
                "failure_reasons": comparison_failures(comparison),
            }
        )

    failed = [row["artifact"] for row in rows if not row["passed"]]
    groups: dict[str, dict[str, int]] = {}
    for row in rows:
        group_name = f'{row["benchmark"]}/{row["backbone"]}'
        group = groups.setdefault(
            group_name,
            {
                "compared": 0,
                "passed": 0,
                "failed": 0,
                "bitwise_equal": 0,
                "allclose": 0,
                "equivalent_for_prada": 0,
                "shape_mismatches": 0,
                "class_sequence_mismatches": 0,
            },
        )
        group["compared"] += 1
        group["passed" if row["passed"] else "failed"] += 1
        group["bitwise_equal"] += int(row["bitwise_equal"])
        group["allclose"] += int(row["allclose"])
        group["equivalent_for_prada"] += int(row["equivalent_for_prada"])
        group["shape_mismatches"] += int(not row["shape_equal"])
        group["class_sequence_mismatches"] += int(not row["classes_equal"])
    failure_categories: dict[str, int] = {}
    for row in rows:
        for reason in row["failure_reasons"]:
            failure_categories[reason] = failure_categories.get(reason, 0) + 1
    report = {
        "format_version": 2,
        "generated_root": str(args.generated_root),
        "reference_root": str(args.reference_root),
        "comparison_settings": {
            "minimum_cosine": args.minimum_cosine,
            "atol": args.atol,
            "rtol": args.rtol,
            "strict_pass": (
                "equal shape and class sequence, minimum row cosine >= minimum_cosine, "
                "and normalized class-mean cosine >= minimum_cosine"
            ),
        },
        "expected": len(specs),
        "compared": len(rows),
        "passed": sum(bool(row["passed"]) for row in rows),
        "bitwise_equal": sum(bool(row["bitwise_equal"]) for row in rows),
        "allclose": sum(bool(row["allclose"]) for row in rows),
        "equivalent_for_prada": sum(
            bool(row["equivalent_for_prada"]) for row in rows
        ),
        "failed": len(failed),
        "missing": missing,
        "errors": errors,
        "failed_artifacts": failed,
        "failure_categories": failure_categories,
        "groups": groups,
        "results": rows,
    }
    write_json(report, args.report)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "artifact",
        "benchmark",
        "dataset",
        "backbone",
        "shots",
        "seed",
        "failure_reasons",
        "passed",
        "shape_equal",
        "classes_equal",
        "class_sets_equal",
        "class_counts_equal",
        "equivalent_for_prada",
        "bitwise_equal",
        "allclose",
        "minimum_row_cosine",
        "aggregate_minimum_cosine",
        "max_absolute_error",
        "aggregate_max_absolute_error",
        "row_count_delta",
    ]
    with args.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(
            {
                **row,
                "failure_reasons": ";".join(row["failure_reasons"]),
            }
            for row in rows
        )

    print(
        json.dumps(
            {
                "expected": report["expected"],
                "compared": report["compared"],
                "passed": report["passed"],
                "bitwise_equal": report["bitwise_equal"],
                "allclose": report["allclose"],
                "equivalent_for_prada": report["equivalent_for_prada"],
                "failed": report["failed"],
                "missing": len(missing),
                "errors": len(errors),
                "failure_categories": failure_categories,
                "groups": groups,
                "report": str(args.report),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 2 if failed or missing or errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
