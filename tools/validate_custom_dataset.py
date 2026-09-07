#!/usr/bin/env python3
"""Validate a manifest-driven semantic dataset before using a GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prada.custom_dataset import (
    load_custom_definition,
    paths_for_stem,
    read_support_entries,
    semantic_records,
)
from prada.registry import resolve_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--custom-config", required=True)
    parser.add_argument("--datasets-root", default="/workspace/datasets")
    parser.add_argument("--support-csv")
    parser.add_argument("--shots", default=5, type=int)
    parser.add_argument("--seed", default=0, type=int)
    return parser.parse_args()


def validate_mask(path: str | Path, valid_labels: set[int]) -> set[int]:
    array = np.asarray(Image.open(path))
    if array.ndim != 2:
        raise ValueError(f"Semantic mask must be single-channel: {path}")
    labels = {int(value) for value in np.unique(array)}
    unexpected = sorted(labels - valid_labels)
    if unexpected:
        raise ValueError(f"Mask {path} contains unknown labels: {unexpected}")
    return labels


def main() -> int:
    args = parse_args()
    spec = resolve_experiment(
        "custom",
        custom_config=args.custom_config,
        support_csv=args.support_csv,
        shots=args.shots,
        seed=args.seed,
    )
    definition = load_custom_definition(spec.custom_config_file)
    support = read_support_entries(
        spec.support_file,
        definition.image_extension,
        class_ids=definition.class_ids,
        shots=spec.shots,
    )
    support_stems = {stem for stem, _ in support}
    train_records = semantic_records(
        definition, args.datasets_root, "train", allowed_stems=support_stems
    )
    val_records = semantic_records(definition, args.datasets_root, "val")
    valid_labels = set(definition.class_ids) | {definition.ignore_label}

    seen_masks: set[str] = set()
    observed_labels: set[int] = set()
    for record in (*train_records, *val_records):
        with Image.open(record["file_name"]) as image:
            image.verify()
        mask_path = record["sem_seg_file_name"]
        if mask_path not in seen_masks:
            observed_labels.update(validate_mask(mask_path, valid_labels))
            seen_masks.add(mask_path)

    for stem, class_id in support:
        _, mask_path = paths_for_stem(definition, args.datasets_root, "train", stem)
        labels = validate_mask(mask_path, valid_labels)
        if class_id not in labels:
            raise ValueError(
                f"Support class {class_id} is absent from its selected mask: {mask_path}"
            )

    print(
        json.dumps(
            {
                "dataset": definition.name,
                "classes": len(definition.classes),
                "support_entries": len(support),
                "support_images": len(train_records),
                "validation_images": len(val_records),
                "observed_labels": sorted(observed_labels),
                "status": "ok",
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
