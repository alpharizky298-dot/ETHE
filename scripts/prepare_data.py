"""Command-line interface for preparing ETHE datasets."""

import argparse
import json

from ethe.data.pipeline import prepare_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clean, deduplicate, split, and audit a TXT/JSONL/CSV dataset."
    )
    parser.add_argument("--input", required=True, help="Input .txt, .jsonl, or .csv file")
    parser.add_argument("--output-dir", default="data/processed", help="Output directory")
    parser.add_argument("--text-column", default="text", help="Text field/CSV column name")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--require-license",
        action="store_true",
        help="Fail if any unique record lacks explicit license metadata",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest = prepare_dataset(
        args.input,
        args.output_dir,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        text_column=args.text_column,
        require_license=args.require_license,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
