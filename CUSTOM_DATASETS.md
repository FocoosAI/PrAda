# Using PrAda on a custom dataset

The built-in custom-dataset path supports semantic segmentation datasets through one JSON file. You do not need to edit the experiment registry, FC-CLIP, or a Detectron2 registration module.

## 1. Prepare the dataset

Masks must be single-channel PNG images whose pixels contain integer class IDs. Class IDs must be contiguous and ordered from `0` to `K - 1`; use `255` for ignored pixels. Images and masks must have matching relative names.

```text
/workspace/datasets/MyDataset/
├── train/
│   ├── images/
│   │   ├── scene_001.jpg
│   │   └── nested/scene_002.jpg
│   └── masks/
│       ├── scene_001.png
│       └── nested/scene_002.png
└── val/
    ├── images/...
    └── masks/...
```

Nested directories are supported. An image such as `train/images/nested/scene_002.jpg` is paired with `train/masks/nested/scene_002.png`.

## 2. Describe it once

Copy [examples/custom_semantic_dataset.json](examples/custom_semantic_dataset.json) and edit it:

```json
{
  "format": "semantic",
  "name": "MyDataset",
  "dataset_root": "MyDataset",
  "image_extension": "jpg",
  "mask_extension": "png",
  "ignore_label": 255,
  "classes": [
    {"id": 0, "name": "road", "color": [128, 64, 128]},
    {"id": 1, "name": "car, automobile", "color": [0, 0, 142]}
  ],
  "train": {"images": "train/images", "masks": "train/masks"},
  "val": {"images": "val/images", "masks": "val/masks"},
  "support_csv": "support_{shots}shot_seed{seed}.csv",
  "learning_rate": 0.008,
  "max_iter": 500,
  "batch_size": 8
}
```

`dataset_root` is resolved relative to `--datasets-root`; it may also be absolute. The support CSV is resolved relative to this JSON file. `{shots}` and `{seed}` are replaced from the command line, so multiple few-shot splits require no code changes. Comma-separated synonyms in a class name, such as `car, automobile`, are passed to FC-CLIP's text prompts.

## 3. Select support images

Create one CSV for each shot/seed combination. Each row starts with a class ID followed by image stems. Values may include the image extension and `|...` metadata; both are ignored. Relative nested stems are supported.

```csv
class_id,image_1,image_2,image_3,image_4,image_5
0,scene_001,scene_002,scene_003,scene_004,scene_005
1,scene_006,scene_007,scene_008,scene_009,scene_010
```

The runner checks that every configured class is present, that class IDs are valid, and that every class has exactly the requested number of support images. Empty trailing cells are ignored.

The training loader takes the union of these images and uses their complete semantic masks, matching the paper's full-label few-shot protocol. Prototype extraction uses the class associated with each CSV row. Every configured class must yield at least one prototype.

## 4. Validate and compute prototypes

Run the CPU-only preflight first. It checks all used image/mask pairs, mask dimensionality,
label ranges, support counts, and whether each requested class occurs in its selected mask:

```bash
python tools/validate_custom_dataset.py \
  --custom-config examples/custom_semantic_dataset.json \
  --datasets-root "$DETECTRON2_DATASETS" \
  --shots 5 --seed 0
```

Then compute the prototypes:

From the repository root:

```bash
export DETECTRON2_DATASETS=/workspace/datasets

python tools/compute_prototypes.py custom \
  --custom-config examples/custom_semantic_dataset.json \
  --datasets-root "$DETECTRON2_DATASETS" \
  --backbone cnextl --shots 5 --seed 0 \
  --weights-root weights \
  --output-root prototypes
```

Use `--backbone r50` in both prototype and training commands to use the released
R50 base model instead of ConvNeXt-L.

The derived artifact name is deterministic, for example:

```text
prototypes/custom_mydataset_5prompts_0_cnextl_maskembed.pth
```

The adjacent JSON records the support-file checksum, extraction counts, artifact checksum, and exact resolved experiment configuration.

## 5. Train and evaluate

```bash
python tools/run_prada.py custom \
  --custom-config examples/custom_semantic_dataset.json \
  --datasets-root "$DETECTRON2_DATASETS" \
  --backbone cnextl --shots 5 --seed 0 \
  --weights-root weights --prototypes-root prototypes \
  --num-gpus 2
```

This trains only the class prototypes and scalar `alpha`, then evaluates the validation split. Outputs are written under:

```text
output/custom/MyDataset/cnextl/5shot/seed_0/
├── adapter_final.pth
├── metrics.json
├── results.json
└── results.csv
```

To evaluate the saved adapter without retraining:

```bash
python tools/run_prada.py custom \
  --custom-config examples/custom_semantic_dataset.json \
  --datasets-root "$DETECTRON2_DATASETS" \
  --backbone cnextl --shots 5 --seed 0 \
  --weights-root weights --prototypes-root prototypes \
  --adapter output/custom/MyDataset/cnextl/5shot/seed_0/adapter_final.pth \
  --eval-only --num-gpus 2
```

Adapter metadata includes checksums of the dataset definition, support CSV, base checkpoint, and prototype artifact, along with the support seed and class IDs. Loading an adapter with different inputs fails rather than silently evaluating the wrong experiment.

## Other annotation formats

The no-code manifest currently targets semantic masks. COCO instance JSON and panoptic PNG/JSON datasets can still be added through Detectron2's `DatasetCatalog`, but they require a loader and evaluator appropriate to that annotation format. The clean integration points are:

1. Register support and validation names before `setup_config()` in `prada/trainer.py`.
2. Add ground-truth mask loading in `GroundTruthLoader` in `prada/prototypes.py`.
3. Return the names, class IDs, mapper, and schedule from `resolve_experiment()` in `prada/registry.py`.

Keeping these three responsibilities separate prevents dataset-specific logic from entering the PrAda model itself.
