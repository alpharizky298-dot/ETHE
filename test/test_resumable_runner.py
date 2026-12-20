import tempfile
import unittest
from pathlib import Path

import torch

from training.resumable_runner import atomic_save_checkpoint, load_checkpoint, make_windows


class ResumableRunnerTests(unittest.TestCase):
    def test_atomic_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latest.pt"
            payload = {
                "format_version": 1,
                "global_step": 17,
                "model_state_dict": {"weight": torch.tensor([1.0, 2.0])},
                "torch_rng_state": torch.get_rng_state(),
            }
            atomic_save_checkpoint(path, payload)
            loaded = load_checkpoint(path, "cpu")
            self.assertEqual(loaded["global_step"], 17)
            self.assertTrue(torch.equal(loaded["model_state_dict"]["weight"], payload["model_state_dict"]["weight"]))
            self.assertFalse(path.with_name("latest.pt.tmp").exists())

    def test_window_count_and_short_data(self):
        self.assertEqual(make_windows(torch.arange(10), 4), 6)
        with self.assertRaises(ValueError):
            make_windows(torch.arange(4), 4)


if __name__ == "__main__":
    unittest.main()
