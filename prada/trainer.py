"""Unified PrAda training and evaluation implementation."""

from __future__ import annotations

import csv
import logging
import math
import os
from pathlib import Path
from typing import Any

import detectron2.utils.comm as comm
import torch
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, build_detection_train_loader
from detectron2.engine import DefaultTrainer, default_setup, hooks
from detectron2.evaluation import COCOEvaluator, COCOPanopticEvaluator, DatasetEvaluators
from detectron2.projects.deeplab import add_deeplab_config, build_lr_scheduler

from fcclip import (
    COCOPanopticNewBaselineDatasetMapper,
    InstanceSegEvaluator,
    MaskFormerSemanticDatasetMapper,
    SeginWDatasetMapper,
    add_fcclip_config,
    add_maskformer2_config,
)
from fcclip.evaluation.cityscapes_evaluation import (
    CityscapesInstanceEvaluator,
    CityscapesSemSegEvaluator,
)
from fcclip.evaluation.semantic_evaluation import CustomSemSegEvaluator
from prada.artifacts import sha256_file, write_json
from prada.checkpoints import freeze_for_prada, load_adapter, save_adapter
from prada.registry import ExperimentSpec


LOGGER = logging.getLogger("prada.trainer")


def experiment_metadata(spec: ExperimentSpec) -> dict[str, Any]:
    metadata = {
        "experiment": spec.to_dict(),
        "prototype_sha256": sha256_file(spec.prototype_file),
        "base_weights_name": spec.base_weights_file.name,
        "base_weights_sha256": sha256_file(spec.base_weights_file),
    }
    if spec.custom_config_file is not None:
        metadata["custom_config_sha256"] = sha256_file(spec.custom_config_file)
    if spec.support_file is not None:
        metadata["support_csv_sha256"] = sha256_file(spec.support_file)
    return metadata


class AdapterCheckpointHook(hooks.HookBase):
    def __init__(self, output_dir: str | Path, period: int, metadata: dict[str, Any]):
        self.output_dir = Path(output_dir)
        self.period = int(period)
        self.metadata = metadata

    def _save(self, name: str, *, resumable: bool) -> None:
        if not comm.is_main_process():
            return
        save_adapter(
            self.output_dir / name,
            self.trainer.model,
            metadata=self.metadata,
            iteration=self.trainer.iter,
            optimizer=self.trainer.optimizer if resumable else None,
            scheduler=self.trainer.scheduler if resumable else None,
        )

    def after_step(self) -> None:
        next_iteration = self.trainer.iter + 1
        if self.period > 0 and next_iteration % self.period == 0:
            self._save(f"adapter_{next_iteration:07d}.pth", resumable=True)

    def after_train(self) -> None:
        self._save("adapter_final.pth", resumable=False)


class PrAdaTrainer(DefaultTrainer):
    adapter_metadata: dict[str, Any] = {}

    @classmethod
    def build_model(cls, cfg):
        model = super().build_model(cfg)
        trainable = freeze_for_prada(model)
        LOGGER.info("Trainable parameters: %s", ", ".join(trainable))
        LOGGER.info(
            "Trainable parameter count: %d",
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        )
        return model

    @classmethod
    def build_optimizer(cls, cfg, model):
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise RuntimeError("PrAda has no trainable parameters")
        if cfg.SOLVER.OPTIMIZER != "ADAMW":
            raise ValueError("The released PrAda recipe uses ADAMW")
        optimizer_class = torch.optim.AdamW
        clip = cfg.SOLVER.CLIP_GRADIENTS
        if clip.ENABLED and clip.CLIP_TYPE == "full_model" and clip.CLIP_VALUE > 0:
            clip_value = float(clip.CLIP_VALUE)

            class FullModelGradientClippingAdamW(torch.optim.AdamW):
                def step(self, closure=None):
                    all_parameters = (
                        parameter
                        for group in self.param_groups
                        for parameter in group["params"]
                    )
                    torch.nn.utils.clip_grad_norm_(all_parameters, clip_value)
                    return super().step(closure=closure)

            optimizer_class = FullModelGradientClippingAdamW
        return optimizer_class(
            parameters,
            lr=cfg.SOLVER.BASE_LR,
            weight_decay=cfg.SOLVER.WEIGHT_DECAY,
        )

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        return build_lr_scheduler(cfg, optimizer)

    @classmethod
    def build_train_loader(cls, cfg):
        name = cfg.INPUT.DATASET_MAPPER_NAME
        if name == "coco_panoptic_lsj":
            mapper = COCOPanopticNewBaselineDatasetMapper(cfg, True)
        elif name == "seginw_lsj":
            mapper = SeginWDatasetMapper(cfg, True)
        elif name == "mask_former_semantic":
            mapper = MaskFormerSemanticDatasetMapper(cfg, True)
        else:
            raise ValueError(f"Unsupported PrAda training mapper: {name}")
        return build_detection_train_loader(cfg, mapper=mapper)

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        output_folder = output_folder or os.path.join(cfg.OUTPUT_DIR, "inference")
        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
        evaluators = []

        if evaluator_type in {"sem_seg", "ade20k_panoptic_seg"}:
            evaluators.append(
                CustomSemSegEvaluator(dataset_name, distributed=True, output_dir=output_folder)
            )
        if evaluator_type == "coco":
            evaluators.append(COCOEvaluator(dataset_name, output_dir=output_folder))
        if evaluator_type in {
            "coco_panoptic_seg",
            "ade20k_panoptic_seg",
            "cityscapes_panoptic_seg",
            "mapillary_vistas_panoptic_seg",
        } and cfg.MODEL.MASK_FORMER.TEST.PANOPTIC_ON:
            evaluators.append(COCOPanopticEvaluator(dataset_name, output_folder))
        if evaluator_type == "coco_panoptic_seg":
            if cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON:
                evaluators.append(COCOEvaluator(dataset_name, output_dir=output_folder))
            if cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON:
                evaluators.append(
                    CustomSemSegEvaluator(dataset_name, distributed=True, output_dir=output_folder)
                )
        if evaluator_type == "mapillary_vistas_panoptic_seg":
            if cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON:
                evaluators.append(InstanceSegEvaluator(dataset_name, output_dir=output_folder))
            if cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON:
                evaluators.append(
                    CustomSemSegEvaluator(dataset_name, distributed=True, output_dir=output_folder)
                )
        if evaluator_type == "cityscapes_panoptic_seg":
            if cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON:
                evaluators.append(CityscapesSemSegEvaluator(dataset_name))
            if cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON:
                evaluators.append(CityscapesInstanceEvaluator(dataset_name))
        if evaluator_type == "ade20k_panoptic_seg" and cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON:
            evaluators.append(InstanceSegEvaluator(dataset_name, output_dir=output_folder))
        if evaluator_type == "seginw" and cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON:
            evaluators.append(InstanceSegEvaluator(dataset_name, output_dir=output_folder))
        if not evaluators:
            raise NotImplementedError(
                f"No evaluator for {dataset_name!r} (type {evaluator_type!r})"
            )
        return evaluators[0] if len(evaluators) == 1 else DatasetEvaluators(evaluators)

    def build_hooks(self):
        built = super().build_hooks()
        built = [hook for hook in built if not isinstance(hook, hooks.PeriodicCheckpointer)]
        # Evaluation is run explicitly after training. Some Detectron2 versions
        # execute EvalHook at the final iteration but do not return its results
        # from train(), which otherwise causes an accidental second full pass.
        built = [hook for hook in built if not isinstance(hook, hooks.EvalHook)]
        built.insert(
            -1,
            AdapterCheckpointHook(
                self.cfg.OUTPUT_DIR,
                self.cfg.SOLVER.CHECKPOINT_PERIOD,
                self.adapter_metadata,
            ),
        )
        return built


def setup_config(spec: ExperimentSpec, args):
    for required in (spec.config_file, spec.prototype_file, spec.base_weights_file):
        if not required.is_file():
            raise FileNotFoundError(required)
    if spec.benchmark == "custom":
        from prada.custom_dataset import register_custom_dataset

        register_custom_dataset(spec, args.datasets_root)
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    add_fcclip_config(cfg)
    cfg.merge_from_file(str(spec.config_file))
    cfg.defrost()
    cfg.MODEL.WEIGHTS = str(spec.base_weights_file)
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = spec.num_classes
    cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE = spec.ignore_label
    cfg.MODEL.FC_CLIP.PRADA.ENABLED = True
    cfg.MODEL.FC_CLIP.PRADA.PROTOTYPES_PATH = str(spec.prototype_file)
    cfg.MODEL.FC_CLIP.PRADA.ALPHA_INIT = float(args.alpha_init)
    cfg.MODEL.FC_CLIP.PRADA.CLASS_IDS = list(spec.class_ids)
    cfg.MODEL.FC_CLIP.ONLY_IN_VOC = True
    cfg.MODEL.FC_CLIP.PROTOTYPE_EXTRACTION = False
    cfg.DATASETS.TRAIN = (spec.train_dataset,)
    cfg.DATASETS.TEST = (spec.test_dataset,)
    cfg.INPUT.DATASET_MAPPER_NAME = (
        "seginw_lsj"
        if spec.benchmark == "seginw"
        else "mask_former_semantic"
        if spec.benchmark in {"show_or_tell", "custom"}
        else "coco_panoptic_lsj"
    )
    cfg.SOLVER.BASE_LR = args.learning_rate or spec.learning_rate
    cfg.SOLVER.MAX_ITER = args.max_iter or spec.max_iter
    cfg.SOLVER.IMS_PER_BATCH = args.batch_size or spec.batch_size
    cfg.SOLVER.OPTIMIZER = "ADAMW"
    cfg.SOLVER.LR_SCHEDULER_NAME = "WarmupCosineLR"
    cfg.SOLVER.CHECKPOINT_PERIOD = args.checkpoint_period
    cfg.TEST.EVAL_PERIOD = 0
    cfg.SEED = spec.random_seed
    cfg.OUTPUT_DIR = str(Path(args.output_root) / spec.output_subdir)
    if args.opts:
        cfg.merge_from_list(args.opts)
    cfg.freeze()
    args.config_file = str(spec.config_file)
    default_setup(cfg, args)
    return cfg


def flatten_metrics(metrics: Any, prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    if isinstance(metrics, dict):
        for key, value in metrics.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(flatten_metrics(value, child))
    else:
        flattened[prefix] = metrics
    return flattened


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(child) for child in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return json_safe(value.item())
    return value


def write_metrics(metrics: dict[str, Any], spec: ExperimentSpec, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"experiment": spec.to_dict(), "metrics": metrics}
    # Detectron2 reserves metrics.json for its JSON-lines training history.
    # Keep the final evaluation in separate, strict JSON/CSV files.
    write_json(payload, output_dir / "results.json")
    flattened = {"experiment": spec.dataset_slug, "seed": spec.seed, **flatten_metrics(metrics)}
    with (output_dir / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flattened))
        writer.writeheader()
        writer.writerow(flattened)


def run_experiment(spec: ExperimentSpec, args):
    cfg = setup_config(spec, args)
    metadata = experiment_metadata(spec)
    PrAdaTrainer.adapter_metadata = metadata

    if args.eval_only:
        model = PrAdaTrainer.build_model(cfg)
        DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
        if args.adapter:
            load_adapter(args.adapter, model, expected_metadata=metadata)
        results = PrAdaTrainer.test(cfg, model)
    else:
        trainer = PrAdaTrainer(cfg)
        trainer.resume_or_load(resume=False)
        if args.adapter:
            payload = load_adapter(
                args.adapter,
                trainer.model,
                optimizer=trainer.optimizer if args.resume_adapter else None,
                scheduler=trainer.scheduler if args.resume_adapter else None,
                expected_metadata=metadata,
            )
            if args.resume_adapter:
                trainer.start_iter = int(payload.get("iteration", -1)) + 1
        trainer.train()
        results = (
            PrAdaTrainer.test(cfg, trainer.model) if not args.skip_final_eval else {}
        )

    if comm.is_main_process():
        serializable = json_safe(results)
        write_metrics(serializable, spec, cfg.OUTPUT_DIR)
        if args.wandb_project:
            import wandb

            run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_name,
                config=spec.to_dict(),
                dir=cfg.OUTPUT_DIR,
            )
            run.log(flatten_metrics(serializable))
            run.finish()
    return results
