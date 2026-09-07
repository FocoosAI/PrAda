"""Configuration-driven semantic datasets for PrAda users."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from prada.registry import ExperimentSpec


@dataclass(frozen=True)
class SplitDefinition:
    images: str
    masks: str


@dataclass(frozen=True)
class CustomDatasetDefinition:
    name: str
    slug: str
    dataset_root: str
    classes: tuple[dict[str, Any], ...]
    train: SplitDefinition
    val: SplitDefinition
    support_csv: str
    image_extension: str
    mask_extension: str
    ignore_label: int
    learning_rate: float
    max_iter: int
    batch_size: int

    @property
    def class_ids(self) -> tuple[int, ...]:
        return tuple(int(item["id"]) for item in self.classes)

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(str(item["name"]) for item in self.classes)

    @property
    def class_colors(self) -> tuple[tuple[int, int, int], ...]:
        colors = []
        for index, item in enumerate(self.classes):
            color = item.get("color", _default_color(index))
            colors.append(tuple(int(channel) for channel in color))
        return tuple(colors)


def _default_color(index: int) -> list[int]:
    # Stable, visually separated colors; color does not affect training.
    return [(37 * index + 29) % 256, (17 * index + 71) % 256, (97 * index + 11) % 256]


def _extension(value: str, field: str) -> str:
    extension = str(value).lstrip(".")
    if not extension or "/" in extension:
        raise ValueError(f"{field} must be a file extension such as 'jpg' or 'png'")
    return extension


def _split(data: dict[str, Any], key: str) -> SplitDefinition:
    value = data.get(key)
    if not isinstance(value, dict) or not value.get("images") or not value.get("masks"):
        raise ValueError(f"Custom dataset field {key!r} requires 'images' and 'masks'")
    return SplitDefinition(images=str(value["images"]), masks=str(value["masks"]))


def load_custom_definition(path: str | Path) -> CustomDatasetDefinition:
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"Custom dataset config does not exist: {path}") from None
    if data.get("format", "semantic") != "semantic":
        raise ValueError("The built-in custom path currently supports format='semantic'")
    name = str(data.get("name", "")).strip()
    if not name:
        raise ValueError("Custom dataset config requires a non-empty 'name'")
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    classes = data.get("classes")
    if not isinstance(classes, list) or not classes:
        raise ValueError("Custom dataset config requires a non-empty 'classes' list")
    class_ids = [item.get("id") for item in classes if isinstance(item, dict)]
    if class_ids != list(range(len(classes))):
        raise ValueError(
            "Custom semantic class IDs must be contiguous, ordered, and start at 0"
        )
    for item in classes:
        if not str(item.get("name", "")).strip():
            raise ValueError("Every custom class requires a non-empty 'name'")
        if "color" in item and (
            not isinstance(item["color"], list)
            or len(item["color"]) != 3
            or any(not isinstance(value, int) or not 0 <= value <= 255 for value in item["color"])
        ):
            raise ValueError("Class colors must contain three integers in [0, 255]")
    support_csv = str(data.get("support_csv", "")).strip()
    if not support_csv:
        raise ValueError("Custom dataset config requires 'support_csv'")
    dataset_root = str(data.get("dataset_root", name)).strip()
    if not dataset_root:
        raise ValueError("Custom dataset config requires a non-empty 'dataset_root'")
    ignore_label = int(data.get("ignore_label", 255))
    if ignore_label in class_ids:
        raise ValueError("ignore_label must not overlap a configured class ID")
    learning_rate = float(data.get("learning_rate", 0.008))
    max_iter = int(data.get("max_iter", 500))
    batch_size = int(data.get("batch_size", 8))
    if learning_rate <= 0 or max_iter < 1 or batch_size < 1:
        raise ValueError("learning_rate, max_iter, and batch_size must be positive")
    return CustomDatasetDefinition(
        name=name,
        slug=slug,
        dataset_root=dataset_root,
        classes=tuple(classes),
        train=_split(data, "train"),
        val=_split(data, "val"),
        support_csv=support_csv,
        image_extension=_extension(data.get("image_extension", "jpg"), "image_extension"),
        mask_extension=_extension(data.get("mask_extension", "png"), "mask_extension"),
        ignore_label=ignore_label,
        learning_rate=learning_rate,
        max_iter=max_iter,
        batch_size=batch_size,
    )


def resolve_support_file(
    definition: CustomDatasetDefinition,
    config_path: str | Path,
    *,
    shots: int,
    seed: int,
    override: str | Path | None = None,
) -> Path:
    value = str(override) if override is not None else definition.support_csv.format(
        shots=shots, seed=seed
    )
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(config_path).resolve().parent / path
    return path.resolve()


def resolve_dataset_root(
    definition: CustomDatasetDefinition, datasets_root: str | Path
) -> Path:
    path = Path(definition.dataset_root).expanduser()
    if not path.is_absolute():
        path = Path(datasets_root) / path
    return path.resolve()


def custom_dataset_names(
    definition: CustomDatasetDefinition,
    config_path: str | Path,
    shots: int,
    seed: int,
) -> tuple[str, str]:
    fingerprint = hashlib.sha256(str(Path(config_path).resolve()).encode()).hexdigest()[:8]
    prefix = f"prada_custom_{definition.slug}_{fingerprint}"
    return f"{prefix}_train_{shots}shot_seed{seed}", f"{prefix}_val"


def normalize_stem(value: str, extension: str) -> str:
    value = value.split("|", maxsplit=1)[0].strip().replace("\\", "/")
    suffix = f".{extension.lower()}"
    if value.lower().endswith(suffix):
        value = value[: -len(suffix)]
    return value


def read_support_entries(
    path: str | Path,
    image_extension: str,
    *,
    class_ids: tuple[int, ...],
    shots: int,
) -> list[tuple[str, int]]:
    entries: list[tuple[str, int]] = []
    counts = {class_id: 0 for class_id in class_ids}
    with Path(path).open(newline="") as handle:
        reader = csv.reader(handle)
        try:
            next(reader)
        except StopIteration:
            raise ValueError(f"Empty support CSV: {path}") from None
        for row in reader:
            if not row or not row[0].strip():
                raise ValueError(f"Support CSV contains a row without a class ID: {path}")
            class_id = int(row[0])
            if class_id not in counts:
                raise ValueError(f"Support CSV class {class_id} is not configured in {path}")
            for value in row[1:]:
                if value.strip():
                    entries.append((normalize_stem(value, image_extension), class_id))
                    counts[class_id] += 1
    missing = sorted(class_id for class_id, count in counts.items() if count == 0)
    wrong_count = {
        class_id: count for class_id, count in counts.items() if count != shots
    }
    if missing:
        raise ValueError(f"Support CSV has no images for configured classes: {missing}")
    if wrong_count:
        raise ValueError(
            f"Support CSV must contain exactly {shots} images per class; "
            f"found {wrong_count}"
        )
    return entries


def split_paths(
    definition: CustomDatasetDefinition,
    datasets_root: str | Path,
    split: str,
) -> tuple[Path, Path]:
    base = resolve_dataset_root(definition, datasets_root)
    value = definition.train if split == "train" else definition.val
    return base / value.images, base / value.masks


def paths_for_stem(
    definition: CustomDatasetDefinition,
    datasets_root: str | Path,
    split: str,
    stem: str,
) -> tuple[Path, Path]:
    images, masks = split_paths(definition, datasets_root, split)
    normalized = normalize_stem(stem, definition.image_extension)
    return (
        images / f"{normalized}.{definition.image_extension}",
        masks / f"{normalized}.{definition.mask_extension}",
    )


def semantic_records(
    definition: CustomDatasetDefinition,
    datasets_root: str | Path,
    split: str,
    *,
    allowed_stems: set[str] | None = None,
) -> list[dict[str, str]]:
    image_root, mask_root = split_paths(definition, datasets_root, split)
    if not image_root.is_dir() or not mask_root.is_dir():
        raise FileNotFoundError(
            f"Missing custom {split} directories: {image_root} and/or {mask_root}"
        )
    records = []
    pattern = f"*.{definition.image_extension}"
    for image_path in sorted(image_root.rglob(pattern)):
        stem = image_path.relative_to(image_root).with_suffix("").as_posix()
        if allowed_stems is not None and stem not in allowed_stems:
            continue
        mask_path = mask_root / f"{stem}.{definition.mask_extension}"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing mask paired with {image_path}: {mask_path}")
        records.append(
            {"file_name": str(image_path), "sem_seg_file_name": str(mask_path)}
        )
    if not records:
        raise ValueError(f"No paired images found for custom {split} split in {image_root}")
    if allowed_stems is not None:
        found = {
            Path(record["file_name"])
            .relative_to(image_root)
            .with_suffix("")
            .as_posix()
            for record in records
        }
        missing = sorted(allowed_stems - found)
        if missing:
            raise FileNotFoundError(f"Support images not found in custom train split: {missing}")
    return records


def register_custom_dataset(spec: "ExperimentSpec", datasets_root: str | Path) -> None:
    if spec.custom_config_file is None or spec.support_file is None:
        raise ValueError("Custom experiment is missing its config or support CSV")
    from detectron2.data import DatasetCatalog, MetadataCatalog

    definition = load_custom_definition(spec.custom_config_file)
    train_name, val_name = spec.train_dataset, spec.test_dataset
    support_stems = {
        stem
        for stem, _ in read_support_entries(
            spec.support_file,
            definition.image_extension,
            class_ids=definition.class_ids,
            shots=spec.shots,
        )
    }
    if train_name not in DatasetCatalog.list():
        DatasetCatalog.register(
            train_name,
            lambda: semantic_records(
                definition, datasets_root, "train", allowed_stems=support_stems
            ),
        )
    if val_name not in DatasetCatalog.list():
        DatasetCatalog.register(
            val_name, lambda: semantic_records(definition, datasets_root, "val")
        )

    metadata = {
        "stuff_classes": list(definition.class_names),
        "stuff_colors": [list(color) for color in definition.class_colors],
        "thing_dataset_id_to_contiguous_id": {},
        "stuff_dataset_id_to_contiguous_id": {
            class_id: class_id for class_id in definition.class_ids
        },
        "evaluator_type": "sem_seg",
        "ignore_label": definition.ignore_label,
    }
    for name, split in ((train_name, "train"), (val_name, "val")):
        image_root, mask_root = split_paths(definition, datasets_root, split)
        MetadataCatalog.get(name).set(
            image_root=str(image_root),
            sem_seg_root=str(mask_root),
            **metadata,
        )
