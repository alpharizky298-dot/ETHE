import json
import tempfile
import unittest
from pathlib import Path

from evaluation.run_benchmark import load_tasks, run_benchmark


class FakeEngine:
    ready = True
    load_error = None

    def __init__(self):
        self.temperatures = []

    def reply(self, prompt, history=None, max_new_tokens=160, temperature=0.0):
        self.temperatures.append(temperature)
        return "response to: " + prompt


class BenchmarkTests(unittest.TestCase):
    def test_loads_valid_tasks_and_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.jsonl"
            task = {"id": "one", "category": "test", "prompt": "Hello?", "rubric": ["Relevant answer"]}
            path.write_text(json.dumps(task) + "\n", encoding="utf-8")
            self.assertEqual(load_tasks(path)[0]["id"], "one")
            path.write_text(json.dumps(task) + "\n" + json.dumps(task) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_tasks(path)

    def test_writes_human_review_report_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.pt"
            tokenizer = root / "tokenizer.model"
            checkpoint.write_bytes(b"checkpoint")
            tokenizer.write_bytes(b"tokenizer")
            output = root / "report.json"
            tasks = [{"id": "one", "category": "test", "prompt": "Hello?", "rubric": ["Relevant answer"]}]
            engine = FakeEngine()
            report = run_benchmark(engine, tasks, output, checkpoint, tokenizer)
            self.assertEqual(engine.temperatures, [0.0])
            self.assertEqual(report["generation"]["temperature"], 0.0)
            self.assertEqual(report["task_count"], 1)
            self.assertIsNone(report["results"][0]["human_score"])
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(saved["scoring_policy"]["type"], "human_review")
            with self.assertRaises(FileExistsError):
                run_benchmark(FakeEngine(), tasks, output, checkpoint, tokenizer)
            with self.assertRaises(ValueError):
                run_benchmark(FakeEngine(), tasks, checkpoint, checkpoint, tokenizer, overwrite=True)

    def test_rejects_unready_engine(self):
        class BrokenEngine:
            ready = False
            load_error = "missing model"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "c"
            tokenizer = root / "t"
            checkpoint.write_text("x")
            tokenizer.write_text("y")
            with self.assertRaises(RuntimeError):
                run_benchmark(BrokenEngine(), [], root / "out.json", checkpoint, tokenizer)


if __name__ == "__main__":
    unittest.main()
