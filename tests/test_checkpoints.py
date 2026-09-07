import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from prada.checkpoints import freeze_for_prada, load_adapter, save_adapter


class _PrAdaModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone_parameter = nn.Parameter(torch.ones(1))
        self.sem_seg_head = nn.Module()
        self.sem_seg_head.predictor = nn.Module()
        self.sem_seg_head.predictor.prototypes = nn.Parameter(torch.randn(3, 4))
        self.sem_seg_head.predictor.alpha = nn.Parameter(torch.tensor(80.0))
        self.sem_seg_head.predictor.register_buffer(
            "prototype_class_ids", torch.tensor([0, 1], dtype=torch.int64)
        )


class CheckpointTests(unittest.TestCase):
    def test_final_adapter_is_compact_and_round_trips(self):
        model = _PrAdaModel()
        expected_prototypes = model.sem_seg_head.predictor.prototypes.detach().clone()
        names = freeze_for_prada(model)
        self.assertEqual(
            set(names),
            {
                "sem_seg_head.predictor.prototypes",
                "sem_seg_head.predictor.alpha",
            },
        )
        self.assertFalse(model.backbone_parameter.requires_grad)
        metadata = {
            "prototype_sha256": "abc",
            "base_weights_name": "fcclip.pth",
            "base_weights_sha256": "base-abc",
            "experiment": {
                "benchmark": "test",
                "dataset": None,
                "backbone": "tiny",
                "shots": 1,
                "seed": 0,
                "class_ids": [0, 1],
            },
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pth"
            save_adapter(path, model, metadata=metadata, iteration=7)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(payload["format"], "prada-adapter")
            self.assertNotIn("optimizer", payload)
            self.assertNotIn("scheduler", payload)

            with torch.no_grad():
                model.sem_seg_head.predictor.prototypes.zero_()
            load_adapter(path, model, expected_metadata=metadata)
            self.assertTrue(
                torch.equal(
                    model.sem_seg_head.predictor.prototypes, expected_prototypes
                )
            )
            wrong_metadata = {**metadata, "prototype_sha256": "different"}
            with self.assertRaisesRegex(ValueError, "prototype_sha256"):
                load_adapter(path, model, expected_metadata=wrong_metadata)
            wrong_base = {**metadata, "base_weights_sha256": "different"}
            with self.assertRaisesRegex(ValueError, "base_weights_sha256"):
                load_adapter(path, model, expected_metadata=wrong_base)
