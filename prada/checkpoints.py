"""Compact PrAda-only checkpoint I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


ADAPTER_FORMAT_VERSION = 1


def _unwrap(model):
    return model.module if hasattr(model, "module") else model


def prada_module(model):
    predictor = _unwrap(model).sem_seg_head.predictor
    for name in ("prototypes", "alpha", "prototype_class_ids"):
        if not hasattr(predictor, name):
            raise ValueError(f"Model is not configured for PrAda: missing {name}")
    return predictor


def freeze_for_prada(model) -> tuple[str, ...]:
    model = _unwrap(model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    predictor = prada_module(model)
    predictor.prototypes.requires_grad_(True)
    predictor.alpha.requires_grad_(True)
    names = tuple(name for name, parameter in model.named_parameters() if parameter.requires_grad)
    expected = (
        "sem_seg_head.predictor.alpha",
        "sem_seg_head.predictor.prototypes",
    )
    if tuple(sorted(names)) != tuple(sorted(expected)):
        raise RuntimeError(f"Unexpected trainable parameters: {names}")
    return names


def adapter_payload(
    model,
    *,
    metadata: dict[str, Any],
    iteration: int | None = None,
    optimizer=None,
    scheduler=None,
) -> dict[str, Any]:
    predictor = prada_module(model)
    payload: dict[str, Any] = {
        "format": "prada-adapter",
        "format_version": ADAPTER_FORMAT_VERSION,
        "state_dict": {
            "prototypes": predictor.prototypes.detach().cpu(),
            "alpha": predictor.alpha.detach().cpu(),
        },
        "class_ids": predictor.prototype_class_ids.detach().cpu(),
        "metadata": metadata,
    }
    if iteration is not None:
        payload["iteration"] = int(iteration)
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    return payload


def save_adapter(
    path: str | Path,
    model,
    *,
    metadata: dict[str, Any],
    iteration: int | None = None,
    optimizer=None,
    scheduler=None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        adapter_payload(
            model,
            metadata=metadata,
            iteration=iteration,
            optimizer=optimizer,
            scheduler=scheduler,
        ),
        temporary,
    )
    temporary.replace(path)


def _validate_metadata(payload: dict[str, Any], expected: dict[str, Any]) -> None:
    saved = payload.get("metadata")
    if not isinstance(saved, dict):
        raise ValueError("Adapter checkpoint has no experiment metadata")
    for key in (
        "prototype_sha256",
        "base_weights_name",
        "base_weights_sha256",
        "custom_config_sha256",
        "support_csv_sha256",
    ):
        if key not in expected:
            continue
        if saved.get(key) != expected.get(key):
            raise ValueError(f"Adapter {key} does not match the configured experiment")
    saved_experiment = saved.get("experiment", {})
    expected_experiment = expected.get("experiment", {})
    for key in (
        "benchmark",
        "dataset",
        "backbone",
        "shots",
        "seed",
        "class_ids",
        "ignore_label",
    ):
        if saved_experiment.get(key) != expected_experiment.get(key):
            raise ValueError(f"Adapter experiment field {key!r} does not match")


def load_adapter(
    path: str | Path,
    model,
    *,
    optimizer=None,
    scheduler=None,
    expected_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "prada-adapter":
        raise ValueError(f"{path} is not a PrAda adapter checkpoint")
    if payload.get("format_version") != ADAPTER_FORMAT_VERSION:
        raise ValueError(f"Unsupported adapter version: {payload.get('format_version')}")
    if expected_metadata is not None:
        _validate_metadata(payload, expected_metadata)
    predictor = prada_module(model)
    class_ids = payload["class_ids"].long()
    if not torch.equal(class_ids, predictor.prototype_class_ids.cpu()):
        raise ValueError("Adapter class IDs do not match the configured experiment")
    state = payload["state_dict"]
    if tuple(state["prototypes"].shape) != tuple(predictor.prototypes.shape):
        raise ValueError("Adapter prototype shape does not match the configured model")
    with torch.no_grad():
        predictor.prototypes.copy_(state["prototypes"].to(predictor.prototypes))
        predictor.alpha.copy_(state["alpha"].to(predictor.alpha))
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and "scheduler" in payload:
        scheduler.load_state_dict(payload["scheduler"])
    return payload
