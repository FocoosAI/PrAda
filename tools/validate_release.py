#!/usr/bin/env python3
"""Validate the released prototype matrix and optionally write its checksum manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prada.artifacts import load_prototypes, sha256_file, write_json
from prada.registry import all_supported_experiments

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_WEIGHTS = {
    "fcclip_cocopan.pth": "241c141e0fec7f3be7e06915daee60807502de3b7ae8b8cbef2560d6df346257",
    "fcclip_cocopan_r50.pth": "0a8afb5424ea54b573c61a0bd26ce8f9e8fa60eb19f33f088da09daab82a5ee5",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prototypes-root", default="prototypes", type=Path)
    parser.add_argument("--weights-root", default="weights", type=Path)
    parser.add_argument(
        "--skip-weights",
        action="store_true",
        help="Do not verify the two upstream FC-CLIP checkpoints",
    )
    parser.add_argument(
        "--manifest",
        default=REPO_ROOT / "artifacts_manifest.json",
        type=Path,
        help="Checksum manifest to verify (default: artifacts_manifest.json)",
    )
    parser.add_argument(
        "--skip-manifest",
        action="store_true",
        help="Run schema/matrix checks without verifying a checksum manifest",
    )
    parser.add_argument(
        "--write-manifest",
        type=Path,
        help="Write the observed matrix to this path after validation",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    expected = list(all_supported_experiments(prototypes_root=args.prototypes_root))
    expected_names = {spec.prototype_file.name for spec in expected}
    actual_names = {
        path.name
        for path in args.prototypes_root.glob("*_maskembed.pth")
    }
    errors: list[str] = []
    verified_weights = 0
    if not args.skip_weights:
        for name, expected_sha256 in EXPECTED_WEIGHTS.items():
            path = args.weights_root / name
            if not path.is_file():
                errors.append(f"missing base checkpoint: {path}")
                continue
            actual_sha256 = sha256_file(path)
            if actual_sha256 != expected_sha256:
                errors.append(
                    f"{path}: checksum {actual_sha256}, expected {expected_sha256}"
                )
                continue
            verified_weights += 1
    if missing := sorted(expected_names - actual_names):
        errors.append(f"missing files: {missing}")
    if extra := sorted(actual_names - expected_names):
        errors.append(f"unexpected files: {extra}")

    artifacts = []
    for spec in expected:
        if not spec.prototype_file.is_file():
            continue
        prototypes, classes = load_prototypes(spec.prototype_file)
        observed = sorted(int(value) for value in classes.unique())
        expected_classes = sorted(spec.class_ids)
        if observed != expected_classes:
            errors.append(
                f"{spec.prototype_file.name}: classes {observed}, expected {expected_classes}"
            )
        artifacts.append(
            {
                "file": spec.prototype_file.name,
                "sha256": sha256_file(spec.prototype_file),
                "shape": list(prototypes.shape),
                "classes": len(observed),
                "benchmark": spec.benchmark,
                "dataset": spec.dataset,
                "backbone": spec.backbone,
                "shots": spec.shots,
                "seed": spec.seed,
            }
        )

    report = {
        "format_version": 1,
        "expected_artifacts": len(expected),
        "validated_artifacts": len(artifacts),
        "verified_base_checkpoints": verified_weights,
        "errors": errors,
        "artifacts": artifacts,
    }
    if not args.skip_manifest:
        if not args.manifest.is_file():
            errors.append(f"missing checksum manifest: {args.manifest}")
        else:
            manifest = json.loads(args.manifest.read_text())
            recorded = {
                artifact["file"]: artifact
                for artifact in manifest.get("artifacts", [])
            }
            observed = {artifact["file"]: artifact for artifact in artifacts}
            if missing := sorted(set(observed) - set(recorded)):
                errors.append(f"manifest is missing files: {missing}")
            if extra := sorted(set(recorded) - set(observed)):
                errors.append(f"manifest has unexpected files: {extra}")
            fields = (
                "sha256",
                "shape",
                "classes",
                "benchmark",
                "dataset",
                "backbone",
                "shots",
                "seed",
            )
            for name in sorted(set(observed) & set(recorded)):
                changed = [
                    field
                    for field in fields
                    if observed[name].get(field) != recorded[name].get(field)
                ]
                if changed:
                    errors.append(f"{name}: manifest mismatch in {changed}")
    report["errors"] = errors
    report["manifest_verified"] = not args.skip_manifest and not errors
    if args.write_manifest:
        write_json(report, args.write_manifest)
    print(json.dumps({key: value for key, value in report.items() if key != "artifacts"}, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
