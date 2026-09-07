import tempfile
import unittest
from pathlib import Path

import torch

from prada.artifacts import aggregate_prototypes, compare_prototype_files, load_prototypes


class ArtifactTests(unittest.TestCase):
    def test_artifact_round_trip_and_aggregation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prototypes.pth"
            torch.save(
                {
                    "prototypes": torch.tensor([[1.0, 0.0] * 128, [3.0, 0.0] * 128]),
                    "prototype_classes": torch.tensor([4, 4], dtype=torch.int64),
                },
                path,
            )
            prototypes, classes = load_prototypes(path)
            aggregated = aggregate_prototypes(prototypes, classes, [4])
            self.assertEqual(aggregated.shape, (1, 256))
            self.assertTrue(torch.allclose(aggregated.norm(dim=1), torch.ones(1)))
            self.assertTrue(compare_prototype_files(path, path)["passed"])

    def test_identical_zero_rows_are_not_false_mismatches(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "zero.pth"
            torch.save(
                {
                    "prototypes": torch.zeros(1, 256),
                    "prototype_classes": torch.tensor([0]),
                },
                path,
            )
            comparison = compare_prototype_files(path, path)
            self.assertEqual(comparison["minimum_row_cosine"], 1.0)
            self.assertTrue(comparison["passed"])

    def test_comparison_rejects_stale_rows_even_if_class_mean_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            reference = torch.zeros(2, 256)
            reference[:, 0] = 1.0
            actual = reference.clone()
            actual[0, 0], actual[0, 1] = 0.0, 1.0
            actual[1, 0], actual[1, 1] = 2.0, -1.0
            classes = torch.tensor([4, 4], dtype=torch.int64)
            reference_path = directory / "reference.pth"
            actual_path = directory / "actual.pth"
            torch.save(
                {"prototypes": reference, "prototype_classes": classes},
                reference_path,
            )
            torch.save(
                {"prototypes": actual, "prototype_classes": classes}, actual_path
            )
            comparison = compare_prototype_files(actual_path, reference_path)
            self.assertGreater(comparison["aggregate_minimum_cosine"], 0.99999)
            self.assertFalse(comparison["passed"])

    def test_comparison_reports_prada_equivalence_when_only_counts_differ(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            reference = torch.zeros(2, 256)
            reference[:, 0] = 1.0
            actual = torch.zeros(3, 256)
            actual[:, 0] = 1.0
            reference_path = directory / "reference.pth"
            actual_path = directory / "actual.pth"
            torch.save(
                {
                    "prototypes": reference,
                    "prototype_classes": torch.tensor([0, 1]),
                },
                reference_path,
            )
            torch.save(
                {
                    "prototypes": actual,
                    "prototype_classes": torch.tensor([0, 0, 1]),
                },
                actual_path,
            )
            comparison = compare_prototype_files(actual_path, reference_path)
            self.assertTrue(comparison["class_sets_equal"])
            self.assertFalse(comparison["class_counts_equal"])
            self.assertTrue(comparison["equivalent_for_prada"])
            self.assertFalse(comparison["passed"])
