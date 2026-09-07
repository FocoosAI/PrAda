import json
import tempfile
import unittest
from pathlib import Path

from prada.custom_dataset import (
    load_custom_definition,
    semantic_records,
)
from prada.prototypes import read_support_entries
from prada.registry import resolve_experiment


def definition_payload():
    return {
        "format": "semantic",
        "name": "Tiny Dataset",
        "dataset_root": "tiny",
        "image_extension": "jpg",
        "mask_extension": "png",
        "classes": [
            {"id": 0, "name": "road"},
            {"id": 1, "name": "car, automobile"},
        ],
        "train": {"images": "train/images", "masks": "train/masks"},
        "val": {"images": "val/images", "masks": "val/masks"},
        "support_csv": "support_{shots}shot_seed{seed}.csv",
    }


class CustomDatasetTests(unittest.TestCase):
    def test_custom_experiment_is_resolved_without_code_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "dataset.json"
            config.write_text(json.dumps(definition_payload()))
            support = root / "support_5shot_seed3.csv"
            support.write_text("class_id,image_1\n0,a\n1,b\n")

            spec = resolve_experiment(
                "custom",
                custom_config=config,
                shots=5,
                seed=3,
                prototypes_root=root / "prototypes",
                weights_root=root / "weights",
            )
            self.assertEqual(spec.dataset, "Tiny Dataset")
            self.assertEqual(spec.class_ids, (0, 1))
            self.assertEqual(spec.support_file, support)
            self.assertIn("custom_tiny_dataset_5prompts_3", spec.prototype_file.name)
            self.assertIn("train_5shot_seed3", spec.train_dataset)

    def test_nested_semantic_pairs_and_support_filter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "dataset.json"
            config.write_text(json.dumps(definition_payload()))
            definition = load_custom_definition(config)
            image = root / "tiny/train/images/nested/example.jpg"
            mask = root / "tiny/train/masks/nested/example.png"
            image.parent.mkdir(parents=True)
            mask.parent.mkdir(parents=True)
            image.write_bytes(b"image")
            mask.write_bytes(b"mask")

            records = semantic_records(
                definition, root, "train", allowed_stems={"nested/example"}
            )
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["file_name"], str(image))
            self.assertEqual(records[0]["sem_seg_file_name"], str(mask))

    def test_class_ids_must_be_contiguous(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "dataset.json"
            payload = definition_payload()
            payload["classes"][1]["id"] = 4
            config.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "contiguous"):
                load_custom_definition(config)

    def test_support_csv_validates_shots_and_ignores_empty_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "dataset.json"
            config.write_text(json.dumps(definition_payload()))
            support = root / "support_2shot_seed0.csv"
            support.write_text(
                "class_id,image_1,image_2,image_3\n"
                "0,a.jpg,b.jpg,\n"
                "1,c.jpg,d.jpg,\n"
            )
            spec = resolve_experiment(
                "custom", custom_config=config, shots=2, seed=0
            )
            entries = read_support_entries(spec)
            self.assertEqual(
                [(entry.image_id, entry.class_id) for entry in entries],
                [("a", 0), ("b", 0), ("c", 1), ("d", 1)],
            )

            support.write_text(
                "class_id,image_1,image_2\n0,a.jpg,b.jpg\n1,c.jpg,\n"
            )
            with self.assertRaisesRegex(ValueError, "exactly 2 images per class"):
                read_support_entries(spec)


if __name__ == "__main__":
    unittest.main()
