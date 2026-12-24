"""Download a bounded, provenance-tagged sample from Hugging Face datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

SOURCES = {
    "metamath40k": {
        "dataset_id": "meta-math/MetaMathQA-40K",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/meta-math/MetaMathQA-40K",
        "description": "English math reasoning; query/response fields.",
    },
    "smol-smoltalk": {
        "dataset_id": "HuggingFaceTB/smol-smoltalk",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk",
        "description": "English synthetic conversational SFT; messages field.",
    },
}


def normalise_row(source: str, row: dict[str, Any]) -> list[dict[str, str]] | None:
    if source == "metamath40k":
        question, answer = row.get("query"), row.get("response")
        if (
            isinstance(question, str)
            and question.strip()
            and isinstance(answer, str)
            and answer.strip()
        ):
            return [
                {"role": "user", "content": question.strip()},
                {"role": "assistant", "content": answer.strip()},
            ]
        return None

    raw_messages = row.get("messages")
    if not isinstance(raw_messages, list):
        return None
    messages = []
    for item in raw_messages:
        if not isinstance(item, dict):
            return None
        role, content = item.get("role"), item.get("content")
        if role not in {"system", "user", "assistant"}:
            return None
        if not isinstance(content, str) or not content.strip():
            return None
        messages.append({"role": role, "content": content.strip()})
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        return None
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=sorted(SOURCES), required=True)
    parser.add_argument(
        "--revision",
        required=True,
        help="Immutable 40-character dataset commit SHA",
    )
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, help="Output interim JSONL path")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
        parser.error("--revision must be an immutable 40-character commit SHA")
    if args.max_samples < 1:
        parser.error("--max-samples must be at least 1")

    output = Path(args.output)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if (
        output.exists()
        or output.is_symlink()
        or manifest_path.exists()
        or manifest_path.is_symlink()
    ):
        parser.error(
            "refusing to overwrite an existing output or manifest; choose new paths"
        )

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit('Install the data extra: python -m pip install -e ".[data]"') from exc

    source = SOURCES[args.source]
    dataset = load_dataset(
        source["dataset_id"], split="train", revision=args.revision, streaming=True
    ).shuffle(seed=args.seed, buffer_size=min(args.max_samples * 10, 10000))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for row in dataset:
            messages = normalise_row(args.source, row)
            if messages is None:
                skipped += 1
                continue
            canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True)
            digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            upstream_source = row.get("source")
            provenance = source["dataset_id"]
            if isinstance(upstream_source, str) and upstream_source.strip():
                provenance = f"{provenance}:{upstream_source.strip()}"
            record = {
                "id": f"{args.source}-{digest[:20]}",
                "source": provenance,
                "license": f"REVIEW_REQUIRED:{source['license']}",
                "messages": messages,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if written >= args.max_samples:
                break

    manifest = {
        "dataset_id": source["dataset_id"],
        "dataset_url": source["url"],
        "revision": args.revision,
        "split": "train",
        "license_metadata_from_dataset_card": source["license"],
        "license_status": "REVIEW_REQUIRED",
        "seed": args.seed,
        "max_samples": args.max_samples,
        "written": written,
        "skipped_invalid_rows": skipped,
        "output": output.name,
        "description": source["description"],
        "warning": (
            "Interim import only. Review original and upstream terms, privacy, "
            "quality, and intended use before training."
        ),
    }
    output.with_suffix(output.suffix + ".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
