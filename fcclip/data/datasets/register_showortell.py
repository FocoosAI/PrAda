# Copyright (c) Facebook, Inc. and its affiliates.
import os

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import load_sem_seg

from . import openseg_classes

_DATASETS_NAMES = {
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

_PREDEFINED_SPLITS_SHOWORTELL = {
    "sot_{}_val".format(cat): (
        "valid",
        img_ext,
        gt_ext,
        "ShowOrTell/{}/valid".format(cat),  # image_root
        "ShowOrTell/{}/annotations/valid".format(cat),  # ann_root
    )
    for cat, (img_ext, gt_ext) in _DATASETS_NAMES.items()
}
# _PREDEFINED_SPLITS_SHOWORTELL.update(
#     {
#         "sot_{}_train".format(cat): (
#             "train",
#             img_ext, gt_ext,
#             "ShowOrTell/{}/train".format(cat),  # image_root
#             "ShowOrTell/{}/annotations/train".format(cat),  # ann_root
#         )
#         for cat, (img_ext, gt_ext) in _DATASETS_NAMES.items()
#     }
# )


def get_metadata(dataset_name):
    parts = dataset_name.split("_")
    dataset_name = "_".join(parts[:2])  # Keep only "sot_NAME"

    SOT_CATEGORIES = openseg_classes.get_showortell_categories(dataset_name)
    stuff_ids = [k["id"] for k in SOT_CATEGORIES]

    # For semantic segmentation, this mapping maps from contiguous stuff id
    # (in [0, 91], used in models) to ids in the dataset (used for processing results)
    stuff_dataset_id_to_contiguous_id = {k: i for i, k in enumerate(stuff_ids)}
    stuff_classes = [k["name"] for k in SOT_CATEGORIES]
    stuff_colors = [k["color"] for k in SOT_CATEGORIES]

    ret = {
        "stuff_dataset_id_to_contiguous_id": stuff_dataset_id_to_contiguous_id,
        "stuff_classes": stuff_classes,
        "stuff_colors": stuff_colors,
    }

    return ret


def register_all_showortell(root):
    for (
        prefix,
        (split, img_ext, gt_ext, image_dir, gt_dir),
    ) in _PREDEFINED_SPLITS_SHOWORTELL.items():
        image_dir = os.path.join(root, image_dir)
        gt_dir = os.path.join(root, gt_dir)

        metadata = get_metadata(prefix)
        DatasetCatalog.register(
            prefix,
            lambda x=image_dir, y=gt_dir, img_e=img_ext, gt_e=gt_ext: load_sem_seg(
                y, x, gt_ext=gt_e, image_ext=img_e
            ),
        )
        MetadataCatalog.get(prefix).set(
            stuff_classes=metadata["stuff_classes"][:],
            thing_dataset_id_to_contiguous_id={},  # to make Mask2Former happy
            stuff_dataset_id_to_contiguous_id=metadata[
                "stuff_dataset_id_to_contiguous_id"
            ],
            image_root=image_dir,
            sem_seg_root=gt_dir,
            evaluator_type="sem_seg",
            ignore_label=255,
            gt_ext=gt_ext,
            img_ext=img_ext,
            stuff_colors=metadata["stuff_colors"],
        )


_root = os.getenv("DETECTRON2_DATASETS", "datasets")
register_all_showortell(_root)
