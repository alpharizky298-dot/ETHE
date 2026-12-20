import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from training.resumable_runner import atomic_save_checkpoint, load_checkpoint, make_windows, main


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

    def test_one_step_training_then_resume(self):
        tokenizer_path = Path("releases/v0.6/tokenizer/tokenizer.model")
        if not tokenizer_path.is_file():
            self.skipTest("v0.6 SentencePiece tokenizer is not present in this checkout")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.jsonl"
            validation_path = root / "validation.jsonl"
            output_dir = root / "checkpoints"
            sample = (
                "ETHE is an experimental language model. "
                "This sample contains enough tokens for a short training smoke test. "
            ) * 20
            row = json.dumps({"text": sample}, ensure_ascii=False) + "\\n"
            train_path.write_text(row, encoding="utf-8")
            validation_path.write_text(row, encoding="utf-8")

            common = [
                "--train", str(train_path),
                "--validation", str(validation_path),
                "--tokenizer", str(tokenizer_path),
                "--output-dir", str(output_dir),
                "--steps-per-session", "1",
                "--max-minutes", "2",
                "--epochs", "1",
                "--batch-size", "2",
                "--context-length", "8",
                "--embedding-dim", "16",
                "--layers", "1",
                "--heads", "2",
                "--checkpoint-every", "1",
                "--seed", "123",
            ]
            with patch("sys.argv", ["resumable_runner"] + common):
                with contextlib.redirect_stdout(io.StringIO()):
                    main()

            latest = output_dir / "latest.pt"
            first = load_checkpoint(latest, "cpu")
            self.assertEqual(first["global_step"], 1)
            self.assertEqual(first["batch_offset"], 1)
            self.assertTrue((output_dir / "best.pt").is_file())

            resume_args = common + ["--resume", str(latest)]
            with patch("sys.argv", ["resumable_runner"] + resume_args):
                with contextlib.redirect_stdout(io.StringIO()):
                    main()
            second = load_checkpoint(latest, "cpu")
            self.assertEqual(second["global_step"], 2)
            self.assertEqual(second["batch_offset"], 2)


if __name__ == "__main__":
    unittest.main()
