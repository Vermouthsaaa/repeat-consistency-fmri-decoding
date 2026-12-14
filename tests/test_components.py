"""Small component fixtures only. No NSD, pretrained weights or experiment run."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from dataset import Dataset
from prepare_nsd import design_ids


class DatasetTest(unittest.TestCase):
    def test_split_and_repeat_sampling_stay_within_stimulus(self):
        rows = {1: [0, 1], 2: [2, 3], 3: [4, 5], 4: [6], 5: [7]}
        data = Dataset(np.arange(8)[:, None], np.empty(0), rows, {}, {4})
        split = data.splits(7, train_limit=5, validation_limit=1)
        self.assertEqual(set(split["train"] + split["validation"]), {1, 2, 3})
        self.assertEqual(split["test"], [4])
        for image_id, pair in zip(split["train"], data.pairs(split["train"], np.random.default_rng(2))):
            self.assertEqual(set(pair), set(rows[image_id]))

    def test_normalization_uses_only_selected_training_voxels(self):
        betas = np.array([[1, 0], [3, 0], [1_000, 1_000]], dtype=np.float32)
        data = Dataset(betas, np.empty(0), {1: [0, 1], 4: [2]}, {}, {4})
        mean, scale = data.voxel_stats([1])
        np.testing.assert_array_equal(mean, [2, 0])
        np.testing.assert_array_equal(scale, [1, 1])

    def test_native_matlab_ids_convert_once(self):
        source = {"masterordering": np.tile(np.arange(1, 10001), 3),
                  "subjectim": np.tile(np.arange(1, 10001), (8, 1)),
                  "sharedix": np.arange(1, 1001)}
        ids, shared = design_ids(source, 1)
        np.testing.assert_array_equal(ids[:3], [0, 1, 2])
        self.assertEqual(ids[10000], 0)
        self.assertEqual(shared[-1], 999)


try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch unavailable")
class ModelTest(unittest.TestCase):
    def test_paired_objective_has_gradients_and_zero_identical_repeat_penalty(self):
        from prior import BrainPrior, paired_objective

        class NoiseFixture:
            def add_noise(self, inputs, noise, timestep):
                return inputs + noise

        model = BrainPrior(4, 6, hidden=8)
        generator = torch.Generator().manual_seed(3)
        voxels = torch.randn((3, 1, 4), generator=generator).expand(-1, 2, -1)
        targets = torch.randn((3, 6), generator=generator)
        loss, penalty = paired_objective(model, NoiseFixture(), voxels, targets, generator)
        self.assertLess(abs(penalty.item()), 1e-5)
        loss.backward()
        self.assertTrue(torch.isfinite(model.encoder[0].weight.grad).all())

    def test_ddim_sampling_repeats_at_fixed_seed(self):
        from prior import BrainPrior, sample_prior

        model = BrainPrior(4, 6, hidden=8).eval()
        voxels = torch.ones((2, 4))
        first = sample_prior(model, voxels, 3, torch.Generator().manual_seed(12))
        second = sample_prior(model, voxels, 3, torch.Generator().manual_seed(12))
        self.assertEqual(first.shape, (2, 6))
        torch.testing.assert_close(first, second)


if __name__ == "__main__":
    unittest.main()
