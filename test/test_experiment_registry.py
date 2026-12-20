import json
import tempfile
import unittest
from pathlib import Path

from training.experiment_registry import load_registry, register_experiment


class ExperimentRegistryTests(unittest.TestCase):
    def make_inputs(self, root):
        checkpoint = root / "model.pt"
        tokenizer = root / "tokenizer.model"
        manifest = root / "manifest.json"
        config = root / "config.json"
        metrics = root / "metrics.json"
        checkpoint.write_bytes(b"test-checkpoint-bytes")
        tokenizer.write_bytes(b"test-tokenizer-bytes")
        manifest.write_text(json.dumps({
            "dataset_sha256": "abc123", "records_total": 12
        }), encoding="utf-8")
        config.write_text(json.dumps({"seed": 42, "context_length": 128}), encoding="utf-8")
        metrics.write_text(json.dumps({"validation_cross_entropy": 2.5}), encoding="utf-8")
        return checkpoint, manifest, tokenizer, config, metrics

    def test_registers_hashes_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, manifest, tokenizer, config, metrics = self.make_inputs(root)
            registry = root / "experiments" / "registry.jsonl"
            result = register_experiment(
                "baseline", checkpoint, manifest, tokenizer, config, metrics, registry
            )
            rows = load_registry(registry)
            self.assertEqual(result["status"], "registered")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["name"], "baseline")
            self.assertEqual(len(rows[0]["artifacts"]["checkpoint"]["sha256"]), 64)
            self.assertEqual(rows[0]["dataset"]["records_total"], 12)

    def test_duplicate_registration_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.make_inputs(root)
            registry = root / "registry.jsonl"
            first = register_experiment("same", *args, registry)
            second = register_experiment("same", *args, registry)
            self.assertEqual(first["experiment_id"], second["experiment_id"])
            self.assertEqual(second["status"], "already_registered")
            self.assertEqual(len(load_registry(registry)), 1)

    def test_corrupt_registry_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.make_inputs(root)
            registry = root / "registry.jsonl"
            registry.write_text("{broken json\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                register_experiment("baseline", *args, registry)
            self.assertEqual(registry.read_text(encoding="utf-8"), "{broken json\n")


if __name__ == "__main__":
    unittest.main()
