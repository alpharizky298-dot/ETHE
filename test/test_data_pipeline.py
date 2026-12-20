import json
import tempfile
import unittest
from pathlib import Path

from training.data_pipeline import load_records, prepare_dataset


class DataPipelineTests(unittest.TestCase):
    def test_normalizes_and_removes_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.txt"
            source.write_text(
                "Alpha   beta\n\nalpha beta\n\nGamma delta\n\nEpsilon zeta",
                encoding="utf-8",
            )
            records, duplicates = load_records(source)
            self.assertEqual(len(records), 3)
            self.assertEqual(duplicates, 1)

    def test_split_is_deterministic_and_disjoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.txt"
            # Use enough records to populate each deterministic split.
            source.write_text(
                "\n\n".join(f"Record number {index} with unique content." for index in range(100)),
                encoding="utf-8",
            )
            first = prepare_dataset(source, root / "first")
            second = prepare_dataset(source, root / "second")
            self.assertEqual(first["splits"], second["splits"])
            sets = {}
            for split in ("train", "validation", "test"):
                rows = [json.loads(line) for line in (root / "first" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
                sets[split] = {row["id"] for row in rows}
            self.assertTrue(sets["train"].isdisjoint(sets["validation"]))
            self.assertTrue(sets["train"].isdisjoint(sets["test"]))
            self.assertTrue(sets["validation"].isdisjoint(sets["test"]))

    def test_too_small_corpus_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.txt"
            source.write_text("Only one record.", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_records(source)


if __name__ == "__main__":
    unittest.main()
