"""Append-only, content-addressed registry for ETHE training experiments.

The registry records metadata and artifact hashes; it does not execute training,
modify checkpoints, or decide that a model is better.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json_object(path, label):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} harus berupa JSON valid: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} harus berupa objek JSON.")
    return value


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_registry(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Registry rusak pada baris {line_no}; file tidak diubah.") from exc
        if not isinstance(row, dict) or not isinstance(row.get("experiment_id"), str):
            raise ValueError(f"Entri registry tidak valid pada baris {line_no}.")
        rows.append(row)
    return rows


def register_experiment(name, checkpoint, dataset_manifest, tokenizer, config_path,
                        metrics_path, registry_path="experiments/registry.jsonl",
                        notes=""):
    name = str(name).strip()
    if not name:
        raise ValueError("Nama eksperimen wajib diisi.")

    paths = {
        "checkpoint": Path(checkpoint),
        "dataset_manifest": Path(dataset_manifest),
        "tokenizer": Path(tokenizer),
        "config": Path(config_path),
        "metrics": Path(metrics_path),
    }
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"File {label} tidak ditemukan: {path}")

    config = read_json_object(paths["config"], "Config")
    metrics = read_json_object(paths["metrics"], "Metrics")
    manifest = read_json_object(paths["dataset_manifest"], "Dataset manifest")

    artifact_hashes = {key: sha256_file(path) for key, path in paths.items()}
    identity = {
        "name": name,
        "artifacts": artifact_hashes,
        "config": config,
        "metrics": metrics,
    }
    experiment_id = hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()[:20]

    try:
        import torch
        torch_version = torch.__version__
    except ImportError:
        torch_version = None

    entry = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "name": name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": {
            key: {"path": str(path), "sha256": artifact_hashes[key]}
            for key, path in paths.items()
        },
        "dataset": {
            "sha256": manifest.get("dataset_sha256"),
            "records_total": manifest.get("records_total"),
        },
        "config": config,
        "metrics": metrics,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch_version,
            "git_commit": os.environ.get("GITHUB_SHA", "unknown"),
        },
        "notes": str(notes),
        "interpretation": (
            "Registry entry only. Compare experiments using the same held-out "
            "evaluation protocol; metrics alone do not establish general capability."
        ),
    }

    registry = Path(registry_path)
    if registry.resolve() in {path.resolve() for path in paths.values()}:
        raise ValueError("Lokasi registry tidak boleh menimpa file artefak input.")
    registry.parent.mkdir(parents=True, exist_ok=True)
    rows = load_registry(registry)
    if any(row["experiment_id"] == experiment_id for row in rows):
        return {"status": "already_registered", "experiment_id": experiment_id,
                "registry": str(registry), "entries": len(rows)}

    rows.append(entry)
    serialized = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    fd, temporary_name = tempfile.mkstemp(prefix=registry.name + ".", suffix=".tmp", dir=registry.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, registry)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)

    return {"status": "registered", "experiment_id": experiment_id,
            "registry": str(registry), "entries": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--config", required=True, help="JSON model/training config")
    parser.add_argument("--metrics", required=True, help="JSON evaluation/training metrics")
    parser.add_argument("--registry", default="experiments/registry.jsonl")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()
    result = register_experiment(
        args.name, args.checkpoint, args.dataset_manifest, args.tokenizer,
        args.config, args.metrics, args.registry, args.notes,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
