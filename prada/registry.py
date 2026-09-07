"""Single source of truth for the released PrAda experiment matrix."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]

SEGINW_DATASETS = (
    "Airplane-Parts",
    "Bottles",
    "Brain-Tumor",
    "Chicken",
    "Cows",
    "Electric-Shaver",
    "Elephants",
    "Fruits",
    "Garbage",
    "Ginger-Garlic",
    "Hand",
    "Hand-Metal",
    "House-Parts",
    "HouseHold-Items",
    "Nutterfly-Squireel",
    "Phones",
    "Poles",
    "Puppies",
    "Rail",
    "Salmon-Fillet",
    "Strawberry",
    "Tablets",
    "Toolkits",
    "Trash",
    "Watermelon",
)

SHOW_OR_TELL_DATASETS = (
    "House-Parts",
    "LoveDA-Rural",
    "LoveDA-Urban",
    "MHPv1",
    "PIDray",
    "Pizza",
    "Toolkits",
    "Trash",
    "UECFOOD",
    "VOCdevkit",
    "uavid",
    "zerowaste",
)

BACKBONE_ALIASES = {
    "convnext": "cnextl",
    "convnext-l": "cnextl",
    "cnextl": "cnextl",
    "r50": "r50",
}


@dataclass(frozen=True)
class ExperimentSpec:
    benchmark: str
    dataset: str | None
    backbone: str
    shots: int
    seed: int
    config_file: Path
    train_dataset: str
    test_dataset: str
    prototype_file: Path
    base_weights_file: Path
    class_ids: tuple[int, ...]
    learning_rate: float
    max_iter: int
    batch_size: int = 8
    random_seed: int = 2025
    ignore_label: int = 255
    support_file: Path | None = None
    custom_config_file: Path | None = None

    @property
    def num_classes(self) -> int:
        return len(self.class_ids)

    @property
    def dataset_slug(self) -> str:
        return self.dataset or self.benchmark

    @property
    def output_subdir(self) -> Path:
        base = Path(self.benchmark)
        if self.dataset is not None:
            base /= self.dataset
        return base / self.backbone / f"{self.shots}shot" / f"seed_{self.seed}"

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in (
            "config_file",
            "prototype_file",
            "base_weights_file",
            "support_file",
            "custom_config_file",
        ):
            if data[key] is not None:
                data[key] = str(data[key])
        data["class_ids"] = list(self.class_ids)
        return data


def normalize_backbone(backbone: str) -> str:
    try:
        return BACKBONE_ALIASES[backbone.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported backbone {backbone!r}; choose cnextl or r50") from exc


def _category_ids(benchmark: str, dataset: str | None) -> tuple[int, ...]:
    if benchmark == "ade20k":
        return tuple(range(150))
    if benchmark == "cityscapes":
        return tuple(range(19))
    if benchmark == "mapillary":
        # Legacy artifacts intentionally store the original 1-based IDs.
        return tuple(range(1, 66))

    from fcclip.data.datasets import openseg_classes

    if benchmark == "seginw" and dataset:
        categories = openseg_classes.get_seginw_categories(f"seginw_{dataset}")
    elif benchmark == "show_or_tell" and dataset:
        categories = openseg_classes.get_showortell_categories(f"sot_{dataset}")
    else:
        raise ValueError(f"A dataset name is required for {benchmark}")
    return tuple(int(category["id"]) for category in categories)


def _validate_combination(
    benchmark: str, dataset: str | None, backbone: str, shots: int, seed: int
) -> None:
    if benchmark not in {
        "ade20k",
        "cityscapes",
        "mapillary",
        "seginw",
        "show_or_tell",
        "custom",
    }:
        raise ValueError(f"Unsupported benchmark {benchmark!r}")
    if benchmark == "custom":
        if shots < 1 or seed < 0:
            raise ValueError("Custom datasets require shots >= 1 and seed >= 0")
        return
    if seed not in range(5):
        raise ValueError("Support seed must be in [0, 4]")
    if benchmark in {"seginw", "show_or_tell"} and backbone != "cnextl":
        raise ValueError(f"{benchmark} is released for ConvNeXt-L only")
    if benchmark == "seginw" and dataset not in SEGINW_DATASETS:
        raise ValueError(f"Unknown SegInW dataset {dataset!r}")
    if benchmark == "show_or_tell" and dataset not in SHOW_OR_TELL_DATASETS:
        raise ValueError(f"Unknown Show-or-Tell dataset {dataset!r}")
    if benchmark in {"seginw", "show_or_tell", "mapillary"} and shots != 5:
        raise ValueError(f"{benchmark} has only 5-shot artifacts")
    if benchmark in {"ade20k", "cityscapes"}:
        allowed = {1, 2, 5, 10} if backbone == "cnextl" else {5}
        if shots not in allowed:
            raise ValueError(
                f"{benchmark}/{backbone} supports shot counts {sorted(allowed)}"
            )


def resolve_experiment(
    benchmark: str,
    *,
    dataset: str | None = None,
    backbone: str = "cnextl",
    shots: int = 5,
    seed: int = 0,
    prototypes_root: str | Path | None = None,
    weights_root: str | Path | None = None,
    custom_config: str | Path | None = None,
    support_csv: str | Path | None = None,
) -> ExperimentSpec:
    benchmark = benchmark.lower().replace("-", "_")
    if benchmark in {"sot", "showortell"}:
        benchmark = "show_or_tell"
    if benchmark in {"ade", "ade20k_150"}:
        benchmark = "ade20k"
    if benchmark in {"mapillary_vistas", "vistas"}:
        benchmark = "mapillary"
    backbone = normalize_backbone(backbone)
    _validate_combination(benchmark, dataset, backbone, shots, seed)

    suffix = "r50" if backbone == "r50" else "cnextl"
    config_suffix = "_r50" if backbone == "r50" else ""
    prototypes_root = Path(prototypes_root or REPO_ROOT / "prototypes").resolve()
    weights_root = Path(weights_root or REPO_ROOT / "weights").resolve()
    support_file = None
    custom_config_file = None
    batch_size = 8
    ignore_label = 255
    class_ids = None

    if benchmark == "ade20k":
        config_stem = "ade20k"
        train_dataset = f"ade20k_150_fsft_train_panoptic_{shots}prompts_{seed}_full_label"
        test_dataset = "openvocab_ade20k_panoptic_val"
        prototype_name = f"ade20k_{shots}prompts_{seed}_{suffix}_maskembed.pth"
        learning_rate, max_iter = 0.008, 1000
    elif benchmark == "cityscapes":
        config_stem = "cityscapes"
        train_dataset = (
            "openvocab_cityscapes_fine_fsft_panoptic_train_"
            f"{shots}prompts_{seed}_full_label"
        )
        test_dataset = "openvocab_cityscapes_fine_panoptic_val"
        prototype_name = f"cityscapes_{shots}prompts_{seed}_{suffix}_maskembed.pth"
        learning_rate, max_iter = 0.008, 1000
    elif benchmark == "mapillary":
        config_stem = "mapillary_vistas"
        train_dataset = (
            "openvocab_mapillary_vistas_fsft_panoptic_train_"
            f"5prompts_{seed}_full_label"
        )
        test_dataset = "openvocab_mapillary_vistas_panoptic_val"
        prototype_name = f"mapillary_vistas_5prompts_{seed}_{suffix}_maskembed.pth"
        learning_rate, max_iter = 0.008, 1000
    elif benchmark == "seginw":
        config_stem = "seginw"
        train_dataset = f"seginw_{dataset}_fsft_train_5prompts_{seed}_full_label"
        test_dataset = f"seginw_{dataset}_val"
        prototype_name = f"seginw_{dataset}_5prompts_{seed}_cnextl_maskembed.pth"
        learning_rate, max_iter = 0.0002, 50
        if dataset in {"House-Parts", "Strawberry"}:
            learning_rate, max_iter = 0.002, 100
        elif dataset == "Toolkits":
            max_iter = 400
        elif dataset == "Trash":
            max_iter = 800
    elif benchmark == "show_or_tell":
        config_stem = "sot"
        train_dataset = f"sot_{dataset}_fsft_train_5prompts_{seed}_full_label"
        test_dataset = f"sot_{dataset}_val"
        prototype_name = f"sot_{dataset}_5prompts_{seed}_cnextl_maskembed.pth"
        learning_rate = 0.008
        max_iter = 1000 if dataset in {"UECFOOD", "VOCdevkit", "zerowaste"} else 500

    else:
        if custom_config is None:
            raise ValueError("Custom datasets require --custom-config")
        from prada.custom_dataset import (
            custom_dataset_names,
            load_custom_definition,
            resolve_support_file,
        )

        custom_config_file = Path(custom_config).expanduser().resolve()
        definition = load_custom_definition(custom_config_file)
        dataset = definition.name
        train_dataset, test_dataset = custom_dataset_names(
            definition, custom_config_file, shots, seed
        )
        support_file = resolve_support_file(
            definition,
            custom_config_file,
            shots=shots,
            seed=seed,
            override=support_csv,
        )
        suffix = "r50" if backbone == "r50" else "cnextl"
        config_stem = "custom_semantic"
        prototype_name = (
            f"custom_{definition.slug}_{shots}prompts_{seed}_{suffix}_maskembed.pth"
        )
        learning_rate = definition.learning_rate
        max_iter = definition.max_iter
        batch_size = definition.batch_size
        ignore_label = definition.ignore_label
        class_ids = definition.class_ids

    config_file = (
        REPO_ROOT
        / "configs"
        / f"fcclip_convnext_large_eval_{config_stem}{config_suffix}.yaml"
    )
    base_name = "fcclip_cocopan_r50.pth" if backbone == "r50" else "fcclip_cocopan.pth"
    return ExperimentSpec(
        benchmark=benchmark,
        dataset=dataset,
        backbone=backbone,
        shots=shots,
        seed=seed,
        config_file=config_file,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        prototype_file=prototypes_root / prototype_name,
        base_weights_file=weights_root / base_name,
        class_ids=class_ids or _category_ids(benchmark, dataset),
        learning_rate=learning_rate,
        max_iter=max_iter,
        batch_size=batch_size,
        ignore_label=ignore_label,
        support_file=support_file,
        custom_config_file=custom_config_file,
    )


def all_supported_experiments(
    *, prototypes_root: str | Path | None = None, weights_root: str | Path | None = None
) -> Iterable[ExperimentSpec]:
    for benchmark in ("ade20k", "cityscapes"):
        for shots in (1, 2, 5, 10):
            for seed in range(5):
                yield resolve_experiment(
                    benchmark,
                    backbone="cnextl",
                    shots=shots,
                    seed=seed,
                    prototypes_root=prototypes_root,
                    weights_root=weights_root,
                )
        for seed in range(5):
            yield resolve_experiment(
                benchmark,
                backbone="r50",
                shots=5,
                seed=seed,
                prototypes_root=prototypes_root,
                weights_root=weights_root,
            )
    for backbone in ("cnextl", "r50"):
        for seed in range(5):
            yield resolve_experiment(
                "mapillary",
                backbone=backbone,
                shots=5,
                seed=seed,
                prototypes_root=prototypes_root,
                weights_root=weights_root,
            )
    for dataset in SEGINW_DATASETS:
        for seed in range(5):
            yield resolve_experiment(
                "seginw",
                dataset=dataset,
                seed=seed,
                prototypes_root=prototypes_root,
                weights_root=weights_root,
            )
    for dataset in SHOW_OR_TELL_DATASETS:
        for seed in range(5):
            yield resolve_experiment(
                "show_or_tell",
                dataset=dataset,
                seed=seed,
                prototypes_root=prototypes_root,
                weights_root=weights_root,
            )
