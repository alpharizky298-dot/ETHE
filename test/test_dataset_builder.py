import json
import tempfile
import unittest
from pathlib import Path

from training.dataset_builder import build_dataset, detect_language, normalize_text


class DatasetBuilderTests(unittest.TestCase):
    def test_normalize_html_unicode_and_whitespace(self):
        self.assertEqual(normalize_text("  A&nbsp; <b>Ｂ</b>\n C "), "A B C")

    def test_language_detection(self):
        self.assertEqual(detect_language("Ini adalah teks yang dibuat untuk pembelajaran."), "id")
        self.assertEqual(detect_language("This is a useful text for learning."), "en")

    def test_builds_dataset_and_provenance_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "corpus.txt"
            source.write_text(
                "\n\n".join([
                    "Matematika adalah ilmu yang mempelajari pola dan hubungan dalam kehidupan sehari-hari.",
                    "This is an educational document that explains useful concepts in computer science.",
                    "Fisika adalah ilmu yang mempelajari alam, energi, gerak, dan berbagai fenomena.",
                    "Programming is the process of creating instructions that computers can execute.",
                    "Biologi adalah ilmu tentang makhluk hidup dan interaksi mereka dengan lingkungan.",
                    "A computer system processes information using hardware and software components.",
                ]),
                encoding="utf-8",
            )
            config = root / "sources.json"
            config.write_text(json.dumps({
                "sources": [{
                    "name": "Local test corpus",
                    "path": "corpus.txt",
                    "url": "https://example.org/test-corpus",
                    "license": "CC0-1.0",
                    "language": "auto",
                    "domain": "education",
                    "format": "txt"
                }]
            }), encoding="utf-8")
            report = build_dataset(config, root / "built")
            dataset = (root / "built" / "dataset.txt").read_text(encoding="utf-8")
            manifest = json.loads((root / "built" / "dataset_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(report["records_total"], 6)
            self.assertEqual(manifest["records_total"], 6)
            self.assertEqual(len(manifest["records"]), 6)
            self.assertIn("dataset_sha256", manifest)
            self.assertEqual(dataset.count("\n\n"), 5)
            with self.assertRaises(FileExistsError):
                build_dataset(config, root / "built")
            rebuilt = build_dataset(config, root / "built", overwrite=True)
            self.assertEqual(rebuilt["records_total"], 6)

    def test_rejects_missing_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "corpus.txt").write_text("This is a long enough educational record for the test suite.\n\n" * 4, encoding="utf-8")
            config = root / "sources.json"
            config.write_text(json.dumps({"sources": [{
                "name": "Missing license", "path": "corpus.txt", "url": "https://example.org",
                "language": "en", "domain": "education", "format": "txt"
            }]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_dataset(config, root / "built")


if __name__ == "__main__":
    unittest.main()
