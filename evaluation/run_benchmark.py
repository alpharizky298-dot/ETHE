"""Run versioned prompt/rubric tasks and collect outputs for human review.

This runner does not auto-grade model quality. Human scoring is deliberately
separate because exact-match/keyword heuristics are not reliable measures of
reasoning, factuality, or instruction following.
"""
import argparse
import hashlib
import json
import os
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch

from inference.engine import ETHEChatEngine


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_tasks(path):
    tasks = []
    seen = set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSONL benchmark tidak valid pada baris {line_no}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"Task pada baris {line_no} harus berupa objek.")
        task_id = item.get("id")
        category = item.get("category")
        prompt = item.get("prompt")
        rubric = item.get("rubric")
        if not all(isinstance(value, str) and value.strip() for value in (task_id, category, prompt)):
            raise ValueError(f"id, category, dan prompt wajib berupa teks pada baris {line_no}")
        if task_id in seen:
            raise ValueError(f"ID task duplikat: {task_id}")
        if not isinstance(rubric, list) or not rubric or not all(
            isinstance(point, str) and point.strip() for point in rubric
        ):
            raise ValueError(f"rubric harus berupa array teks pada baris {line_no}")
        seen.add(task_id)
        tasks.append({
            "id": task_id.strip(),
            "category": category.strip(),
            "prompt": prompt.strip(),
            "rubric": [point.strip() for point in rubric],
        })
    if not tasks:
        raise ValueError("File benchmark tidak memiliki task.")
    return tasks


def run_benchmark(engine, tasks, output_path, checkpoint_path, tokenizer_path,
                  seed=42, max_new_tokens=160, temperature=0.0, overwrite=False):
    output_path = Path(output_path)
    checkpoint_path = Path(checkpoint_path)
    tokenizer_path = Path(tokenizer_path)
    protected_inputs = {checkpoint_path.resolve(), tokenizer_path.resolve()}
    if output_path.resolve() in protected_inputs:
        raise ValueError("Output benchmark tidak boleh menimpa checkpoint atau tokenizer.")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output sudah ada: {output_path}. Gunakan --overwrite jika memang ingin mengganti.")
    if not engine.ready:
        raise RuntimeError(engine.load_error or "Engine ETHE belum siap.")

    results = []
    checkpoint_hash = sha256_file(checkpoint_path)
    tokenizer_hash = sha256_file(tokenizer_path)
    for index, task in enumerate(tasks):
        item_seed = int(seed) + index
        random.seed(item_seed)
        torch.manual_seed(item_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(item_seed)
        response = engine.reply(
            task["prompt"],
            history=[],
            max_new_tokens=max_new_tokens,
            temperature=float(temperature),
        )
        results.append({
            "task_id": task["id"],
            "category": task["category"],
            "prompt": task["prompt"],
            "rubric": task["rubric"],
            "response": response,
            "human_score": None,
            "reviewer_notes": "",
            "seed": item_seed,
        })

    run_identity = {
        "checkpoint_sha256": checkpoint_hash,
        "tokenizer_sha256": tokenizer_hash,
        "tasks": tasks,
        "seed": int(seed),
        "generation": {"max_new_tokens": int(max_new_tokens), "temperature": float(temperature)},
    }
    report = {
        "schema_version": 1,
        "benchmark_id": hashlib.sha256(
            json.dumps(run_identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:20],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {"path": str(checkpoint_path), "sha256": checkpoint_hash},
        "tokenizer": {"path": str(tokenizer_path), "sha256": tokenizer_hash},
        "device": str(getattr(engine, "device", "unknown")),
        "task_count": len(results),
        "seed": int(seed),
        "generation": {"max_new_tokens": int(max_new_tokens), "temperature": float(temperature)},
        "scoring_policy": {
            "type": "human_review",
            "scale": {"0": "Tidak memenuhi", "1": "Sebagian memenuhi", "2": "Memenuhi"},
            "note": "Score must be assigned by a reviewer using the task rubric. No automatic capability score is produced.",
        },
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=output_path.name + ".", suffix=".tmp", dir=output_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, output_path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="evaluation/benchmarks/core_v1.jsonl")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="releases/v0.6/tokenizer/tokenizer.model")
    parser.add_argument("--output", default="evaluation/results/benchmark_v1.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 300:
        parser.error("--max-new-tokens harus 1..300")
    if not 0.0 <= args.temperature <= 1.5:
        parser.error("--temperature harus 0..1.5")

    tasks = load_tasks(args.tasks)
    engine = ETHEChatEngine(args.checkpoint, args.tokenizer, args.device)
    report = run_benchmark(
        engine, tasks, args.output, args.checkpoint, args.tokenizer,
        args.seed, args.max_new_tokens, args.temperature, args.overwrite,
    )
    print(json.dumps({
        "benchmark_id": report["benchmark_id"],
        "task_count": report["task_count"],
        "output": args.output,
        "scoring": "human review required",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
