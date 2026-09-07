"""Validation and comparison helpers for PrAda prototype databases."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F


PROTOTYPE_KEYS = {"prototypes", "prototype_classes"}


def _cosine_with_matching_zeros(
    actual: torch.Tensor, reference: torch.Tensor
) -> torch.Tensor:
    cosine = F.cosine_similarity(actual, reference, dim=-1)
    both_zero = (actual.norm(dim=-1) == 0) & (reference.norm(dim=-1) == 0)
    return torch.where(both_zero, torch.ones_like(cosine), cosine)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_prototypes(path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    path = Path(path)
    database = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(database, dict) or set(database) != PROTOTYPE_KEYS:
        found = sorted(database) if isinstance(database, dict) else type(database).__name__
        raise ValueError(f"{path}: expected keys {sorted(PROTOTYPE_KEYS)}, found {found}")
    prototypes = database["prototypes"]
    classes = database["prototype_classes"]
    if not isinstance(prototypes, torch.Tensor) or not isinstance(classes, torch.Tensor):
        raise TypeError(f"{path}: prototype values must be tensors")
    if prototypes.dtype != torch.float32 or prototypes.ndim != 2:
        raise ValueError(f"{path}: expected float32 [N, C] prototypes, got {prototypes}")
    if classes.dtype != torch.int64 or classes.ndim != 1:
        raise ValueError(f"{path}: expected int64 [N] classes, got {classes}")
    if len(prototypes) != len(classes):
        raise ValueError(f"{path}: feature/class row count mismatch")
    if prototypes.shape[1] != 256:
        raise ValueError(f"{path}: expected 256-dimensional features")
    if not torch.isfinite(prototypes).all():
        raise ValueError(f"{path}: non-finite prototype values")
    return prototypes, classes


def aggregate_prototypes(
    prototypes: torch.Tensor,
    classes: torch.Tensor,
    ordered_class_ids: tuple[int, ...] | list[int],
) -> torch.Tensor:
    observed = sorted(int(value) for value in classes.unique())
    expected = sorted(int(value) for value in ordered_class_ids)
    if observed != expected:
        raise ValueError(f"Observed classes {observed} do not match expected classes {expected}")
    means = torch.stack(
        [prototypes[classes == int(class_id)].mean(0) for class_id in ordered_class_ids]
    )
    return F.normalize(means, p=2, dim=-1)


def compare_prototype_files(
    actual_path: str | Path,
    reference_path: str | Path,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-5,
    minimum_cosine: float = 0.99999,
) -> dict[str, Any]:
    actual, actual_classes = load_prototypes(actual_path)
    reference, reference_classes = load_prototypes(reference_path)
    shape_equal = tuple(actual.shape) == tuple(reference.shape)
    classes_equal = torch.equal(actual_classes, reference_classes)
    actual_class_ids = sorted(int(value) for value in actual_classes.unique())
    reference_class_ids = sorted(int(value) for value in reference_classes.unique())
    class_sets_equal = actual_class_ids == reference_class_ids
    if shape_equal:
        bitwise_equal = torch.equal(actual, reference)
        allclose = torch.allclose(actual, reference, atol=atol, rtol=rtol)
        difference = (actual - reference).abs()
        max_absolute_error = float(difference.max()) if difference.numel() else 0.0
        relative = difference / reference.abs().clamp_min(torch.finfo(reference.dtype).eps)
        max_relative_error = float(relative.max()) if relative.numel() else 0.0
        cosine = _cosine_with_matching_zeros(actual, reference)
        min_cosine = float(cosine.min()) if cosine.numel() else 1.0
    else:
        bitwise_equal = allclose = False
        max_absolute_error = max_relative_error = None
        min_cosine = None
    counts_equal = False
    aggregate_min_cosine = None
    aggregate_max_absolute_error = None
    equivalent_for_prada = False
    if class_sets_equal:
        actual_means = aggregate_prototypes(actual, actual_classes, actual_class_ids)
        reference_means = aggregate_prototypes(
            reference, reference_classes, actual_class_ids
        )
        aggregate_cosine = _cosine_with_matching_zeros(actual_means, reference_means)
        aggregate_min_cosine = float(aggregate_cosine.min())
        aggregate_max_absolute_error = float((actual_means - reference_means).abs().max())
        counts_equal = all(
            int((actual_classes == class_id).sum())
            == int((reference_classes == class_id).sum())
            for class_id in actual_class_ids
        )
        # PrAda consumes normalized per-class means. Counts and row order can
        # differ without changing that initialized classifier.
        equivalent_for_prada = aggregate_min_cosine >= minimum_cosine
    # Require both row-level reproducibility and equivalence of the normalized
    # class means consumed by PrAda. This catches stale rows even when their
    # errors happen to cancel during aggregation.
    passed = (
        shape_equal
        and classes_equal
        and min_cosine is not None
        and min_cosine >= minimum_cosine
        and equivalent_for_prada
    )
    return {
        "actual": str(Path(actual_path)),
        "reference": str(Path(reference_path)),
        "actual_sha256": sha256_file(actual_path),
        "reference_sha256": sha256_file(reference_path),
        "shape": list(actual.shape),
        "reference_shape": list(reference.shape),
        "shape_equal": shape_equal,
        "classes_equal": classes_equal,
        "class_sets_equal": class_sets_equal,
        "bitwise_equal": bitwise_equal,
        "allclose": allclose,
        "max_absolute_error": max_absolute_error,
        "max_relative_error": max_relative_error,
        "minimum_row_cosine": min_cosine,
        "class_counts_equal": counts_equal,
        "aggregate_minimum_cosine": aggregate_min_cosine,
        "aggregate_max_absolute_error": aggregate_max_absolute_error,
        "equivalent_for_prada": equivalent_for_prada,
        "atol": atol,
        "rtol": rtol,
        "minimum_cosine_threshold": minimum_cosine,
        "passed": passed,
    }


def write_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)
