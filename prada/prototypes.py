"""Notebook-free construction and validation of PrAda prototype databases."""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from prada.artifacts import compare_prototype_files, sha256_file, write_json
from prada.registry import ExperimentSpec, REPO_ROOT


LOGGER = logging.getLogger("prada.prototypes")
IOU_THRESHOLD = 0.2

SHOW_OR_TELL_EXTENSIONS = {
    "House-Parts": ("jpg", "png"),
    "Toolkits": ("jpg", "png"),
    "Trash": ("jpg", "png"),
    "Pizza": ("jpg", "png"),
    "LoveDA-Rural": ("png", "png"),
    "LoveDA-Urban": ("png", "png"),
    "MHPv1": ("jpg", "png"),
    "uavid": ("png", "png"),
    "UECFOOD": ("png", "png"),
    "zerowaste": ("png", "png"),
    "VOCdevkit": ("jpg", "png"),
    "PIDray": ("png", "png"),
}


@dataclass(frozen=True)
class SupportEntry:
    image_id: str
    class_id: int


@dataclass
class ExtractionStats:
    support_entries: int = 0
    processed_images: int = 0
    ground_truth_objects: int = 0
    matched_objects: int = 0
    fallback_objects: int = 0
    dropped_objects_in_mixed_images: int = 0
    skipped_images: int = 0

    def to_dict(self) -> dict[str, int]:
        return vars(self).copy()


def support_csv_path(spec: ExperimentSpec) -> Path:
    if spec.support_file is not None:
        return spec.support_file
    prefix = {
        "ade20k": "ade",
        "cityscapes": "cityscapes",
        "mapillary": "mapillary_vistas",
        "seginw": f"seginw_{spec.dataset}",
        "show_or_tell": f"sot_{spec.dataset}",
    }[spec.benchmark]
    return (
        REPO_ROOT
        / "fcclip/data/datasets/fewshot_files"
        / f"{prefix}_support_{spec.shots}prompts_{spec.seed}seed.csv"
    )


def read_support_entries(spec: ExperimentSpec) -> list[SupportEntry]:
    """Read support rows in the exact class-major and column-major notebook order."""
    path = support_csv_path(spec)
    if spec.benchmark == "custom":
        if spec.custom_config_file is None:
            raise ValueError("Custom experiment has no dataset configuration")
        from prada.custom_dataset import (
            load_custom_definition,
            read_support_entries as read_custom_entries,
        )

        definition = load_custom_definition(spec.custom_config_file)
        return [
            SupportEntry(image_id, class_id)
            for image_id, class_id in read_custom_entries(
                path,
                definition.image_extension,
                class_ids=spec.class_ids,
                shots=spec.shots,
            )
        ]
    entries: list[SupportEntry] = []
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        try:
            next(reader)
        except StopIteration:
            raise ValueError(f"Empty support CSV: {path}") from None
        for row in reader:
            if not row or not row[0].strip():
                continue
            class_id = int(row[0])
            for value in row[1:]:
                image_name = value.split("|", maxsplit=1)[0].strip()
                if spec.benchmark != "show_or_tell":
                    image_name = image_name.split(".", maxsplit=1)[0]
                entries.append(SupportEntry(image_name, class_id))
    return entries


def _load_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def _rgb2id(image: np.ndarray) -> np.ndarray:
    # Equivalent to panopticapi.utils.rgb2id without depending on its install path.
    if image.ndim == 2:
        return image.astype(np.int64)
    image = image.astype(np.int64)
    return image[..., 0] + 256 * image[..., 1] + 256 * 256 * image[..., 2]


class GroundTruthLoader:
    """Loads the support masks while preserving every legacy ordering decision."""

    def __init__(self, spec: ExperimentSpec, datasets_root: str | Path):
        self.spec = spec
        self.root = Path(datasets_root)
        self._images: dict[int, dict[str, Any]] = {}
        self._annotations: dict[Any, list[dict[str, Any]]] = defaultdict(list)

        if spec.benchmark == "ade20k":
            data = _load_json(
                self.root / "ADEChallengeData2016/ade20k_panoptic_train.json"
            )
            for annotation in data["annotations"]:
                self._annotations[annotation["image_id"]].append(annotation)
        elif spec.benchmark == "cityscapes":
            data = _load_json(
                self.root / "cityscapes/gtFine/cityscapes_panoptic_train.json"
            )
            for annotation in data["annotations"]:
                self._annotations[annotation["image_id"]].append(annotation)
            from cityscapesscripts.helpers.labels import labels

            self._city_train_id = {label.id: label.trainId for label in labels}
        elif spec.benchmark == "mapillary":
            data = _load_json(
                self.root / "mapillary_vistas/training/panoptic/panoptic_2018.json"
            )
            for annotation in data["annotations"]:
                self._annotations[annotation["image_id"]].append(annotation)
        elif spec.benchmark == "seginw":
            data = _load_json(
                self.root
                / "seginw"
                / str(spec.dataset)
                / "train/_annotations_min1cat.coco.json"
            )
            self._images = {int(image["id"]): image for image in data["images"]}
            for annotation in data["annotations"]:
                self._annotations[int(annotation["image_id"])].append(annotation)
        elif spec.benchmark == "custom":
            if spec.custom_config_file is None:
                raise ValueError("Custom experiment has no dataset configuration")
            from prada.custom_dataset import load_custom_definition

            self._custom_definition = load_custom_definition(spec.custom_config_file)

    def load(self, entry: SupportEntry) -> tuple[Path, torch.Tensor, torch.Tensor]:
        benchmark = self.spec.benchmark
        if benchmark in {"ade20k", "cityscapes", "mapillary"}:
            return self._load_panoptic(entry)
        if benchmark == "seginw":
            return self._load_seginw(entry)
        if benchmark == "custom":
            return self._load_custom(entry)
        return self._load_show_or_tell(entry)

    def _load_panoptic(
        self, entry: SupportEntry
    ) -> tuple[Path, torch.Tensor, torch.Tensor]:
        if self.spec.benchmark == "ade20k":
            numeric_id = int(entry.image_id.split("_")[-1])
            image_id = f"ADE_train_{numeric_id:08d}"
            image_path = (
                self.root
                / "ADEChallengeData2016/images/training"
                / f"{image_id}.jpg"
            )
            panoptic_path = (
                self.root
                / "ADEChallengeData2016/ade20k_panoptic_train"
                / f"{image_id}.png"
            )
        elif self.spec.benchmark == "cityscapes":
            image_id = entry.image_id
            city = image_id.split("_", maxsplit=1)[0]
            image_path = (
                self.root
                / "cityscapes/leftImg8bit/train"
                / city
                / f"{image_id}_leftImg8bit.png"
            )
            panoptic_path = (
                self.root
                / "cityscapes/gtFine/cityscapes_panoptic_train"
                / f"{image_id}_gtFine_panoptic.png"
            )
        else:
            image_id = entry.image_id
            image_path = (
                self.root / "mapillary_vistas/training/images" / f"{image_id}.jpg"
            )
            panoptic_path = (
                self.root / "mapillary_vistas/training/panoptic" / f"{image_id}.png"
            )

        annotations = self._annotations.get(image_id)
        if not annotations:
            raise KeyError(f"No panoptic annotation for support image {image_id}")
        segments = annotations[0]["segments_info"]
        panoptic = _rgb2id(np.asarray(Image.open(panoptic_path)))
        masks: list[np.ndarray] = []
        classes: list[int] = []
        for segment in segments:
            if segment.get("iscrowd", 0):
                continue
            class_id = int(segment["category_id"])
            if self.spec.benchmark == "cityscapes":
                class_id = int(self._city_train_id[class_id])
            if class_id == entry.class_id:
                masks.append(panoptic == int(segment["id"]))
                classes.append(class_id)
        return image_path, _stack_masks(masks, panoptic.shape), torch.tensor(classes)

    def _load_seginw(
        self, entry: SupportEntry
    ) -> tuple[Path, torch.Tensor, torch.Tensor]:
        from pycocotools import mask as mask_util

        image_id = int(entry.image_id)
        image_info = self._images.get(image_id)
        if image_info is None:
            raise KeyError(f"No SegInW image with ID {image_id}")
        height, width = int(image_info["height"]), int(image_info["width"])
        masks: list[np.ndarray] = []
        classes: list[int] = []
        for annotation in self._annotations.get(image_id, []):
            if int(annotation["category_id"]) != entry.class_id:
                continue
            if annotation.get("iscrowd", 0) or "segmentation" not in annotation:
                continue
            segmentation = annotation["segmentation"]
            if isinstance(segmentation, list):
                rle = mask_util.merge(mask_util.frPyObjects(segmentation, height, width))
            else:
                rle = segmentation
            mask = mask_util.decode(rle)
            if mask.ndim == 3:
                mask = np.any(mask, axis=2)
            masks.append(mask.astype(bool))
            classes.append(entry.class_id)
        image_path = (
            self.root / "seginw" / str(self.spec.dataset) / "train" / image_info["file_name"]
        )
        return image_path, _stack_masks(masks, (height, width)), torch.tensor(classes)

    def _load_show_or_tell(
        self, entry: SupportEntry
    ) -> tuple[Path, torch.Tensor, torch.Tensor]:
        image_ext, annotation_ext = SHOW_OR_TELL_EXTENSIONS[str(self.spec.dataset)]
        base = self.root / "ShowOrTell" / str(self.spec.dataset)
        image_path = base / "train" / f"{entry.image_id}.{image_ext}"
        annotation_path = (
            base / "annotations/train" / f"{entry.image_id}.{annotation_ext}"
        )
        annotation = np.asarray(Image.open(annotation_path))
        mask = annotation == entry.class_id
        return image_path, torch.from_numpy(mask[None].copy()), torch.tensor([entry.class_id])

    def _load_custom(
        self, entry: SupportEntry
    ) -> tuple[Path, torch.Tensor, torch.Tensor]:
        from prada.custom_dataset import paths_for_stem

        image_path, annotation_path = paths_for_stem(
            self._custom_definition, self.root, "train", entry.image_id
        )
        if not image_path.is_file() or not annotation_path.is_file():
            raise FileNotFoundError(
                f"Missing custom support pair: {image_path} and/or {annotation_path}"
            )
        annotation = np.asarray(Image.open(annotation_path))
        if annotation.ndim != 2:
            raise ValueError(
                f"Custom semantic mask must be single-channel integer labels: {annotation_path}"
            )
        mask = annotation == entry.class_id
        if not mask.any():
            raise ValueError(
                f"Class {entry.class_id} is absent from custom support mask {annotation_path}"
            )
        return (
            image_path,
            torch.from_numpy(mask[None].copy()),
            torch.tensor([entry.class_id], dtype=torch.int64),
        )


def _stack_masks(masks: list[np.ndarray], shape: tuple[int, int]) -> torch.Tensor:
    if not masks:
        return torch.zeros((0, *shape), dtype=torch.bool)
    return torch.from_numpy(np.stack(masks)).bool()


def mask_matching_batched(
    predicted_masks: torch.Tensor,
    ground_truth_masks: torch.Tensor,
    *,
    chunk_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the best query and IoU for each GT mask, using bounded memory."""
    predicted_flat = predicted_masks.reshape(len(predicted_masks), -1)
    predicted_areas = predicted_flat.sum(1)
    all_ious, all_indices = [], []
    for start in range(0, len(ground_truth_masks), chunk_size):
        ground_truth_flat = ground_truth_masks[start : start + chunk_size].reshape(
            -1, predicted_flat.shape[1]
        )
        intersection = torch.mm(
            ground_truth_flat.float(), predicted_flat.float().transpose(0, 1)
        )
        union = ground_truth_flat.sum(1, keepdim=True) + predicted_areas[None] - intersection
        iou = intersection / (union + 1e-6)
        values, indices = torch.topk(iou, k=1, dim=1)
        all_ious.append(values[:, 0])
        all_indices.append(indices[:, 0])
    return torch.cat(all_ious), torch.cat(all_indices)


def build_predictor(spec: ExperimentSpec):
    """Build an FC-CLIP predictor that exposes only prototype extraction tensors."""
    from detectron2.config import get_cfg
    from detectron2.engine.defaults import DefaultPredictor
    from detectron2.projects.deeplab import add_deeplab_config
    from fcclip import add_fcclip_config, add_maskformer2_config

    if spec.benchmark == "custom":
        from prada.custom_dataset import register_custom_dataset

        register_custom_dataset(
            spec, __import__("os").environ.get("DETECTRON2_DATASETS", "/workspace/datasets")
        )

    if not spec.base_weights_file.is_file():
        raise FileNotFoundError(
            f"Missing FC-CLIP base weights: {spec.base_weights_file}. "
            "Pass --weights-root or place the checkpoint under weights/."
        )
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    add_fcclip_config(cfg)
    cfg.merge_from_file(str(spec.config_file))
    cfg.defrost()
    cfg.MODEL.WEIGHTS = str(spec.base_weights_file)
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = spec.num_classes
    cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE = spec.ignore_label
    cfg.DATASETS.TEST = (spec.test_dataset,)
    cfg.MODEL.FC_CLIP.PROTOTYPE_EXTRACTION = True
    cfg.MODEL.FC_CLIP.ONLY_IN_VOC = True
    cfg.MODEL.FC_CLIP.PRADA.ENABLED = False
    cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON = False
    cfg.MODEL.MASK_FORMER.TEST.PANOPTIC_ON = False
    cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON = False
    cfg.SEED = spec.random_seed
    cfg.freeze()
    return DefaultPredictor(cfg)


def _resize_masks(masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if tuple(masks.shape[-2:]) == tuple(size):
        return masks.bool()
    return (
        F.interpolate(masks[None].float(), size=size, mode="bilinear", align_corners=False)[0]
        >= 0.5
    )


@torch.no_grad()
def extract_prototypes(
    spec: ExperimentSpec,
    *,
    datasets_root: str | Path,
    predictor=None,
    iou_threshold: float = IOU_THRESHOLD,
) -> tuple[torch.Tensor, torch.Tensor, ExtractionStats]:
    """Extract raw prototypes with the exact legacy per-support-image behavior."""
    from detectron2.data.detection_utils import read_image
    from fcclip.modeling.transformer_decoder.fcclip_transformer_decoder import MaskPooling

    entries = read_support_entries(spec)
    stats = ExtractionStats(support_entries=len(entries))
    loader = GroundTruthLoader(spec, datasets_root)
    predictor = predictor or build_predictor(spec)
    metadata_catalog = __import__(
        "detectron2.data", fromlist=["MetadataCatalog"]
    ).MetadataCatalog
    predictor.model.set_metadata(metadata_catalog.get(spec.test_dataset))
    mask_pooling = MaskPooling()
    prototype_batches: list[torch.Tensor] = []
    class_batches: list[torch.Tensor] = []

    for index, entry in enumerate(entries, start=1):
        # This was an explicit legacy notebook exception and is retained for parity.
        if spec.benchmark == "show_or_tell" and entry.image_id == "3492":
            stats.skipped_images += 1
            continue
        image_path, masks, classes = loader.load(entry)
        if len(masks) == 0:
            raise ValueError(f"No class-{entry.class_id} mask in support image {image_path}")
        image = read_image(str(image_path), format="BGR")
        prediction = predictor(image)["prototype_features"]
        image_size = tuple(int(value) for value in prediction["image_size"])
        query_masks = prediction["query_masks"][0, :, : image_size[0], : image_size[1]].sigmoid()
        queries = prediction["query_embeddings"].squeeze(1)
        mask_features = prediction["mask_features"]
        masks = _resize_masks(masks.to(query_masks.device), image_size)
        ious, indices = mask_matching_batched(query_masks >= 0.5, masks)
        pooled_masks = _resize_masks(masks, tuple(mask_features.shape[-2:]))[None]
        pooled = mask_pooling(mask_features, pooled_masks).squeeze(0)
        matched = ious > iou_threshold

        stats.processed_images += 1
        stats.ground_truth_objects += len(classes)
        if matched.any():
            chosen = queries[indices[matched]] + pooled[matched]
            prototype_batches.append(chosen.float().cpu())
            class_batches.append(classes[matched.cpu()].long().cpu())
            count = int(matched.sum())
            stats.matched_objects += count
            stats.dropped_objects_in_mixed_images += len(classes) - count
        else:
            prototype_batches.append(pooled.float().cpu())
            class_batches.append(classes.long().cpu())
            stats.fallback_objects += len(classes)

        if index % 25 == 0 or index == len(entries):
            LOGGER.info(
                "%s: processed %d/%d supports",
                spec.prototype_file.name,
                index,
                len(entries),
            )

    prototypes = torch.cat(prototype_batches, dim=0).contiguous()
    prototype_classes = torch.cat(class_batches, dim=0).contiguous()
    if prototypes.dtype != torch.float32 or prototype_classes.dtype != torch.int64:
        raise AssertionError("Unexpected prototype database dtypes")
    observed = sorted(int(value) for value in prototype_classes.unique())
    if observed != sorted(spec.class_ids):
        raise ValueError(
            f"Missing prototype classes: observed {observed}, "
            f"expected {sorted(spec.class_ids)}"
        )
    return prototypes, prototype_classes, stats


def save_extraction(
    spec: ExperimentSpec,
    output_path: str | Path,
    *,
    datasets_root: str | Path,
    predictor=None,
    reference_path: str | Path | None = None,
) -> dict[str, Any]:
    output_path = Path(output_path)
    prototypes, classes, stats = extract_prototypes(
        spec, datasets_root=datasets_root, predictor=predictor
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save({"prototypes": prototypes, "prototype_classes": classes}, temporary)
    temporary.replace(output_path)
    report: dict[str, Any] = {
        "experiment": spec.to_dict(),
        "output": str(output_path),
        "sha256": sha256_file(output_path),
        "shape": list(prototypes.shape),
        "statistics": stats.to_dict(),
        "support_csv": str(support_csv_path(spec)),
        "support_csv_sha256": sha256_file(support_csv_path(spec)),
        "iou_threshold": IOU_THRESHOLD,
        "runtime": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": (
                torch.cuda.get_device_name(torch.cuda.current_device())
                if torch.cuda.is_available()
                else "cpu"
            ),
        },
    }
    if spec.custom_config_file is not None:
        report["custom_config_sha256"] = sha256_file(spec.custom_config_file)
    if reference_path is not None:
        report["comparison"] = compare_prototype_files(output_path, reference_path)
    write_json(report, output_path.with_suffix(".json"))
    return report
