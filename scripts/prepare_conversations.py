"""Prepare validated conversation JSONL datasets for ETHE SFT."""

import argparse
import json

from ethe.data.conversations import prepare_conversation_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input conversation JSONL file")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument(
        "--allow-missing-license",
        action="store_true",
        help="Allow records without explicit license metadata (not recommended)",
    )
    args = parser.parse_args()

    manifest = prepare_conversation_dataset(
        args.input,
        args.output_dir,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        require_license=not args.allow_missing_license,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
