# Copyright (c) Facebook, Inc. and its affiliates.
import collections
import json
import os
import csv

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.file_io import PathManager

from . import openseg_classes

_DATASETS_NAMES = [
    "Elephants",
    "Hand-Metal",
    "Watermelon",
    "House-Parts",
    "HouseHold-Items",
    "Strawberry",
    "Fruits",
    "Nutterfly-Squireel",
    "Hand",
    "Garbage",
    "Chicken",
    "Rail",
    "Airplane-Parts",
    "Brain-Tumor",
    "Poles",
    "Electric-Shaver",
    "Bottles",
    "Toolkits",
    "Trash",
    "Salmon-Fillet",
    "Puppies",
    "Tablets",
    "Phones",
    "Cows",
    "Ginger-Garlic",
]


def get_metadata(dataset_name):
    parts = dataset_name.split("_")
    dataset_name = "_".join(parts[:2])  # Keep only "seginw_NAME"

    SEGINW_CATEGORIES = openseg_classes.get_seginw_categories(dataset_name)
    thing_classes = [k["name"] for k in SEGINW_CATEGORIES if k["isthing"] == 1]
    meta = {
        "thing_classes": thing_classes,
    }
    return meta


def load_seginw_json(name, image_root, annot_json, metadata, nprompts, seed, ann_type):
    """
    Args:
        image_dir (str): path to the raw dataset. e.g., "~/coco/train2017".
        gt_dir (str): path to the raw annotations. e.g., "~/coco/panoptic_train2017".
        json_file (str): path to the json file. e.g., "~/coco/annotations/panoptic_train2017.json".
    Returns:
        list[dict]: a list of dicts in Detectron2 standard format. (See
        `Using Custom Datasets </tutorials/datasets.html>`_ )
    """

    with PathManager.open(annot_json) as f:
        json_info = json.load(f)

    dataset_name = name.split("_")[1]
    imgs_ids, classes = read_fewshot_info(dataset_name, nprompts, seed)

    # build dictionary for grounding
    grd_dict = collections.defaultdict(list)
    for grd_ann in json_info["annotations"]:
        image_id = int(grd_ann["image_id"])
        if image_id not in imgs_ids:
            continue
        grd_dict[image_id].append(grd_ann)

    ret = []
    for image in json_info["images"]:
        image_id = int(image["id"])
        if image_id not in imgs_ids:
            continue
        image_file = os.path.join(image_root, image["file_name"])
        grounding_anno = grd_dict[image_id]

        img_id_index = imgs_ids.index(image_id)
        class_id = classes[img_id_index]

        del imgs_ids[img_id_index]
        del classes[img_id_index]

        if ann_type == "partial":
            grounding_anno = [
                ann for ann in grounding_anno if ann["category_id"] == class_id
            ]

        if "train" in name and len(grounding_anno) == 0:
            continue

        ret.append(
            {
                "file_name": image_file,
                "image_id": image_id,
                "inst_info": grounding_anno,
                "class_id": class_id,
            }
        )

    assert len(ret), f"No images found in {image_root}!"
    assert PathManager.isfile(ret[0]["file_name"]), ret[0]["file_name"]
    return ret


def read_fewshot_info(dataset_name, nprompts, seed):
    current_file_path = os.path.abspath(__file__)
    csv_file_path = os.path.join(
        os.path.dirname(current_file_path),
        "fewshot_files",
        f"seginw_{dataset_name}_support_{nprompts}prompts_{seed}seed.csv",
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
                img_id = img_name.split(".")[0]

                imgs.append(int(img_id))
                classes.append(int(class_id))

    return imgs, classes

def register_seginw(name, metadata, image_root, annot_json, nprompts, seed, ann_type):
    DatasetCatalog.register(
        name,
        lambda: load_seginw_json(name, image_root, annot_json, metadata, nprompts, seed, ann_type),
    )
    MetadataCatalog.get(name).set(
        image_root=image_root,
        json_file=annot_json,
        evaluator_type="seginw",
        ignore_label=255,
        label_divisor=1000,
        **metadata,
    )


def register_all_seginw(root, nprompts, seed, ann_type="partial"):
    _PREDEFINED_SPLITS_SEGINW = {
        "seginw_{}_fsft_train".format(cat): (
            "train",
            "seginw/{}".format(cat),  # image_root
            # "_annotations_min1cat.coco.json",  # annot_root
            f"fsft/_annotations_min1cat_{nprompts}prompts_{seed}.coco.json"
        )
        for cat in _DATASETS_NAMES
    }
    for (
        prefix,
        (split, folder_name, annot_name),
    ) in _PREDEFINED_SPLITS_SEGINW.items():
        prefix = prefix + f"_{nprompts}prompts_{seed}"
        if ann_type == "full":
            prefix = prefix + "_full_label"
        register_seginw(
            prefix,
            get_metadata(prefix),
            os.path.join(root, folder_name, split),
            os.path.join(root, folder_name, split, annot_name),
            nprompts, seed, ann_type
        )


_root = os.getenv("DETECTRON2_DATASETS", "datasets")

for seed in range(5):
    register_all_seginw(_root, nprompts=5, seed=seed, ann_type="partial")
    register_all_seginw(_root, nprompts=5, seed=seed, ann_type="full")
