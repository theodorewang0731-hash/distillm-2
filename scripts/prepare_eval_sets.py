#!/usr/bin/env python3
"""Prepare held-out evaluation sets into the common Mercator JSONL schema."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from datasets import load_dataset

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data_pipeline import (  # noqa: E402
    normalize_gpqa_row,
    normalize_math500_row,
    normalize_records,
    write_jsonl,
    write_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare MATH-500 and GPQA evaluation sets.")
    parser.add_argument("--math-dataset", default="HuggingFaceH4/MATH-500")
    parser.add_argument("--math-config", default="default")
    parser.add_argument("--math-split", default="test")
    parser.add_argument("--gpqa-dataset", default="ankner/gpqa")
    parser.add_argument("--gpqa-config", default="default")
    parser.add_argument("--gpqa-split", default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/eval"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    math_ds = load_dataset(args.math_dataset, args.math_config, split=args.math_split)
    math_records, math_skipped = normalize_records(math_ds, normalize_math500_row)
    write_jsonl(math_records, args.output_dir / "math_500_test.jsonl")

    gpqa_ds = load_dataset(args.gpqa_dataset, args.gpqa_config, split=args.gpqa_split)
    gpqa_records, gpqa_skipped = normalize_records(gpqa_ds, normalize_gpqa_row, args.seed, pass_index=True)
    write_jsonl(gpqa_records, args.output_dir / "gpqa_eval.jsonl")

    write_manifest(
        args.output_dir / "manifest.json",
        {
            "math_dataset": args.math_dataset,
            "math_config": args.math_config,
            "math_split": args.math_split,
            "math_count": len(math_records),
            "math_skipped": math_skipped,
            "gpqa_dataset": args.gpqa_dataset,
            "gpqa_config": args.gpqa_config,
            "gpqa_split": args.gpqa_split,
            "gpqa_count": len(gpqa_records),
            "gpqa_skipped": gpqa_skipped,
            "common_schema_fields": ["prompt", "response", "source", "task_type"],
            "note": "GPQA uses the public ankner/gpqa mirror because the canonical Idavidrein/gpqa dataset is gated on Hugging Face.",
        },
    )
    print(
        f"Prepared eval sets to {args.output_dir} "
        f"(math={len(math_records)}, gpqa={len(gpqa_records)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
