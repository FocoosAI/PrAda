import unittest

from prada.registry import all_supported_experiments, resolve_experiment


class RegistryTests(unittest.TestCase):
    def test_release_matrix_has_245_unique_artifacts(self):
        experiments = list(all_supported_experiments())
        self.assertEqual(len(experiments), 245)
        self.assertEqual(len({spec.prototype_file.name for spec in experiments}), 245)

    def test_mapillary_uses_legacy_one_based_ids_and_seeded_split(self):
        spec = resolve_experiment("mapillary", seed=3)
        self.assertEqual(spec.class_ids, tuple(range(1, 66)))
        self.assertIn("5prompts_3_full_label", spec.train_dataset)

    def test_requested_seed_is_used_for_sot_and_seginw(self):
        sot = resolve_experiment("sot", dataset="Pizza", seed=4)
        seginw = resolve_experiment("seginw", dataset="Chicken", seed=2)
        self.assertIn("5prompts_4_full_label", sot.train_dataset)
        self.assertIn("5prompts_2_full_label", seginw.train_dataset)

    def test_output_paths_include_every_experiment_axis(self):
        one_shot = resolve_experiment("ade20k", shots=1, seed=0)
        five_shot = resolve_experiment("ade20k", shots=5, seed=0)
        self.assertNotEqual(one_shot.output_subdir, five_shot.output_subdir)
        self.assertEqual(
            five_shot.output_subdir.as_posix(), "ade20k/cnextl/5shot/seed_0"
        )
