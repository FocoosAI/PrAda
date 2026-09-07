import unittest

import torch

from prada.prototypes import mask_matching_batched


class PrototypeLogicTests(unittest.TestCase):
    def test_mask_matching_returns_best_query_for_each_object(self):
        predictions = torch.tensor(
            [[[1, 1], [0, 0]], [[0, 0], [1, 1]]], dtype=torch.bool
        )
        ground_truth = torch.tensor(
            [[[1, 0], [0, 0]], [[0, 0], [0, 1]]], dtype=torch.bool
        )
        ious, indices = mask_matching_batched(predictions, ground_truth, chunk_size=1)
        self.assertTrue(torch.equal(indices, torch.tensor([0, 1])))
        self.assertTrue(torch.allclose(ious, torch.tensor([0.5, 0.5])))
