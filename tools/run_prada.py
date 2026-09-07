#!/usr/bin/env python3
"""Train or evaluate one PrAda experiment with structured outputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from detectron2.engine import launch

from prada.registry import resolve_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "benchmark",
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
    parser.add_argument("--dataset")
    parser.add_argument("--backbone", default="cnextl", choices=["cnextl", "r50"])
    parser.add_argument("--shots", default=5, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--weights-root", default="weights")
    parser.add_argument("--prototypes-root", default="prototypes")
    parser.add_argument("--datasets-root", default="/workspace/datasets")
    parser.add_argument("--custom-config", help="JSON definition used with benchmark=custom")
    parser.add_argument("--support-csv", help="Override the custom config's support_csv template")
    parser.add_argument("--output-root", default="output")
    parser.add_argument("--adapter", help="Adapter checkpoint to load")
    parser.add_argument(
        "--resume-adapter",
        action="store_true",
        help="Also restore optimizer, scheduler, and iteration",
    )
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--skip-final-eval",
        action="store_true",
        help="Train without the final validation pass",
    )
    parser.add_argument("--num-gpus", default=1, type=int)
    parser.add_argument("--num-machines", default=1, type=int)
    parser.add_argument("--machine-rank", default=0, type=int)
    parser.add_argument("--dist-url", default="auto")
    parser.add_argument("--alpha-init", default=80.0, type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--max-iter", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--checkpoint-period", default=250, type=int)
    parser.add_argument("--wandb-project", help="Enable W&B by setting a project")
    parser.add_argument("--wandb-name")
    parser.add_argument(
        "--opts",
        nargs=argparse.REMAINDER,
        default=[],
        help="Additional Detectron2 KEY VALUE overrides; this must be the final option",
    )
    args = parser.parse_args()
    # Attributes expected by Detectron2's generic setup helper.
    args.resume = False
    args.config_file = "resolved by prada.registry"
    return args


def worker(args):
    os.environ["DETECTRON2_DATASETS"] = args.datasets_root
    # Import after setting the dataset root because FC-CLIP registers its
    # built-in datasets during import.
    from prada.trainer import run_experiment

    spec = resolve_experiment(
        args.benchmark,
        dataset=args.dataset,
        backbone=args.backbone,
        shots=args.shots,
        seed=args.seed,
        weights_root=args.weights_root,
        prototypes_root=args.prototypes_root,
        custom_config=args.custom_config,
        support_csv=args.support_csv,
    )
    return run_experiment(spec, args)


def main() -> None:
    args = parse_args()
    launch(
        worker,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )


if __name__ == "__main__":
    main()
