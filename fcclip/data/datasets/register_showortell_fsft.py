# Copyright (c) Facebook, Inc. and its affiliates.
import csv
import logging
import os

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.file_io import PathManager

from . import openseg_classes

logger = logging.getLogger(__name__)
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
    "sot_{}_fsft_train".format(cat): (
        "train",
        img_ext,
        gt_ext,
        "ShowOrTell/{}/train".format(cat),  # image_root
        "ShowOrTell/{}/annotations/train".format(cat),  # ann_root
    )
    for cat, (img_ext, gt_ext) in _DATASETS_NAMES.items()
}


def load_sem_seg(
    gt_root, image_root, gt_ext="png", image_ext="jpg", image_ids_list=None
):
    """
    Load semantic segmentation datasets. All files under "gt_root" with "gt_ext" extension are
    treated as ground truth annotations and all files under "image_root" with "image_ext" extension
    as input images. Ground truth and input images are matched using file paths relative to
    "gt_root" and "image_root" respectively without taking into account file extensions.
    This works for COCO as well as some other datasets.

    Args:
        gt_root (str): full path to ground truth semantic segmentation files. Semantic segmentation
            annotations are stored as images with integer values in pixels that represent
            corresponding semantic labels.
        image_root (str): the directory where the input images are.
        gt_ext (str): file extension for ground truth annotations.
        image_ext (str): file extension for input images.

    Returns:
        list[dict]:
            a list of dicts in detectron2 standard format without instance-level
            annotation.

    Notes:
        1. This function does not read the image and ground truth files.
           The results do not have the "image" and "sem_seg" fields.
    """

    # We match input images with ground truth based on their relative filepaths (without file
    # extensions) starting from 'image_root' and 'gt_root' respectively.
    def file2id(folder_path, file_path):
        # extract relative path starting from `folder_path`
        image_id = os.path.normpath(os.path.relpath(file_path, start=folder_path))
        # remove file extension
        image_id = os.path.splitext(image_id)[0]
        return image_id

    input_files = sorted(
        (
            os.path.join(image_root, f)
            for f in PathManager.ls(image_root)
            if f.endswith(image_ext)
        ),
        key=lambda file_path: file2id(image_root, file_path),
    )
    gt_files = sorted(
        (
            os.path.join(gt_root, f)
            for f in PathManager.ls(gt_root)
            if f.endswith(gt_ext)
        ),
        key=lambda file_path: file2id(gt_root, file_path),
    )
    if image_ids_list is not None:
        # filter input_files and gt_files based on image_ids_list
        input_files = [
            f
            for f in input_files
            if os.path.splitext(os.path.basename(f))[0] in image_ids_list
        ]
        gt_files = [
            f
            for f in gt_files
            if os.path.splitext(os.path.basename(f))[0] in image_ids_list
        ]

    assert len(gt_files) > 0, "No annotations found in {}.".format(gt_root)

    # Use the intersection, so that val2017_100 annotations can run smoothly with val2017 images
    if len(input_files) != len(gt_files):
        logger.warn(
            "Directory {} and {} has {} and {} files, respectively.".format(
                image_root, gt_root, len(input_files), len(gt_files)
            )
        )
        input_basenames = [os.path.basename(f)[: -len(image_ext)] for f in input_files]
        gt_basenames = [os.path.basename(f)[: -len(gt_ext)] for f in gt_files]
        intersect = list(set(input_basenames) & set(gt_basenames))
        # sort, otherwise each worker may obtain a list[dict] in different order
        intersect = sorted(intersect)
        logger.warn("Will use their intersection of {} files.".format(len(intersect)))
        input_files = [os.path.join(image_root, f + image_ext) for f in intersect]
        gt_files = [os.path.join(gt_root, f + gt_ext) for f in intersect]

    logger.info(
        "Loaded {} images with semantic segmentation from {}".format(
            len(input_files), image_root
        )
    )

    dataset_dicts = []
    for img_path, gt_path in zip(input_files, gt_files):
        record = {}
        record["file_name"] = img_path
        record["sem_seg_file_name"] = gt_path
        dataset_dicts.append(record)

    return dataset_dicts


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


def read_fewshot_info(dataset_name, nprompts, seed):
    current_file_path = os.path.abspath(__file__)
    csv_file_path = os.path.join(
        os.path.dirname(current_file_path),
        "fewshot_files",
        f"{dataset_name}_support_{nprompts}prompts_{seed}seed.csv",
    )

    imgs = []
    classes = []
    with open(csv_file_path, "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            class_id = row[0]
            for columns in row[1:]:
                if "|" in columns:
                    img_name, _ = columns.split("|")
                else:
                    img_name = columns

                imgs.append(img_name)
                classes.append(int(class_id))

    return imgs, classes


def register_all_showortell(root, nprompts, seed, ann_type):
    for (
        prefix,
        (split, img_ext, gt_ext, image_dir, gt_dir),
    ) in _PREDEFINED_SPLITS_SHOWORTELL.items():
        image_dir = os.path.join(root, image_dir)
        gt_dir = os.path.join(root, gt_dir)

        parts = prefix.split("_")
        dataset_name = "_".join(parts[:2])
        imgs_ids, classes = read_fewshot_info(dataset_name, nprompts, seed)

        metadata = get_metadata(prefix)

        prefix = prefix + f"_{nprompts}prompts_{seed}"
        if ann_type == "full":
            prefix = prefix + "_full_label"
        DatasetCatalog.register(
            prefix,
            lambda x=image_dir,
            y=gt_dir,
            img_e=img_ext,
            gt_e=gt_ext,
            img_list=imgs_ids: load_sem_seg(
                y, x, gt_ext=gt_e, image_ext=img_e, image_ids_list=img_list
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
            stuff_colors=metadata['stuff_colors'],
        )


_root = os.getenv("DETECTRON2_DATASETS", "datasets")

for seed in range(5):
    register_all_showortell(_root, nprompts=5, seed=seed, ann_type="partial")
    register_all_showortell(_root, nprompts=5, seed=seed, ann_type="full")
