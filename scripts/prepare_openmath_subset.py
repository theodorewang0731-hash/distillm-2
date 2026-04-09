#!/usr/bin/env python3
"""Prepare an OpenMathReasoning subset into the common Mercator JSONL schema."""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

from datasets import load_dataset

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data_pipeline import (  # noqa: E402
    deterministic_train_val_split,
    iter_dataset_server_rows,
    normalize_openmath_row,
    normalize_records,
    write_jsonl,
    write_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare an OpenMathReasoning subset into normalized JSONL.")
    parser.add_argument("--dataset-name", default="nvidia/OpenMathReasoning")
    parser.add_argument("--dataset-config", default="default")
    parser.add_argument("--split", default="cot")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/openmath_reasoning_subset"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--max-train-samples", type=int, default=20000)
    parser.add_argument("--backend", choices=["dataset_server", "hf"], default="dataset_server")
    parser.add_argument("--streaming", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(
        f"[prepare_openmath_subset] dataset={args.dataset_name} config={args.dataset_config} "
        f"split={args.split} backend={args.backend} streaming={args.streaming}"
    )
    if args.backend == "dataset_server":
        records = []
        skipped = 0
        target_total = args.max_train_samples + max(args.val_size, 0) if args.max_train_samples > 0 else None
        for row_index, row in enumerate(iter_dataset_server_rows(args.dataset_name, args.dataset_config, args.split), start=1):
            record = normalize_openmath_row(row, args.split)
            if record is None:
                skipped += 1
                continue
            records.append(record)
            if target_total and len(records) >= target_total:
                break
            if row_index % 2000 == 0:
                print(f"[prepare_openmath_subset] scanned={row_index} kept={len(records)} skipped={skipped}")
        print(f"[prepare_openmath_subset] collected={len(records)} skipped={skipped}")
    else:
        dataset = load_dataset(args.dataset_name, args.dataset_config, split=args.split, streaming=args.streaming)
        if args.streaming:
            records = []
            skipped = 0
            target_total = args.max_train_samples + max(args.val_size, 0) if args.max_train_samples > 0 else None
            for row in dataset:
                record = normalize_openmath_row(row, args.split)
                if record is None:
                    skipped += 1
                    continue
                records.append(record)
                if target_total and len(records) >= target_total:
                    break
            print(f"[prepare_openmath_subset] collected={len(records)} skipped={skipped}")
        else:
            records, skipped = normalize_records(dataset, normalize_openmath_row, args.split)
            print(f"[prepare_openmath_subset] normalized={len(records)} skipped={skipped}")
    rng = random.Random(args.seed)
    rng.shuffle(records)

    if args.max_train_samples > 0:
        total_target = min(len(records), args.max_train_samples + max(args.val_size, 0))
        records = records[:total_target]

    train_records, val_records = deterministic_train_val_split(records, args.val_size, args.seed)
    if args.max_train_samples > 0:
        train_records = train_records[: args.max_train_samples]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(train_records, args.output_dir / "train.jsonl")
    write_jsonl(val_records, args.output_dir / "val.jsonl")
    write_manifest(
        args.output_dir / "manifest.json",
        {
            "dataset_name": args.dataset_name,
            "dataset_config": args.dataset_config,
            "source_split": args.split,
            "train_count": len(train_records),
            "val_count": len(val_records),
            "skipped_count": skipped,
            "max_train_samples": args.max_train_samples,
            "backend": args.backend,
            "streaming": args.streaming,
            "common_schema_fields": ["prompt", "response", "source", "task_type"],
            "note": "This subset defaults to the OpenMathReasoning cot split because the spec requested a math augmentation subset.",
        },
    )
    print(
        f"Prepared OpenMathReasoning subset to {args.output_dir} "
        f"(train={len(train_records)}, val={len(val_records)}, skipped={skipped})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
