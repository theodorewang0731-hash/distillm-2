#!/usr/bin/env python3
"""Prepare OpenThoughts-114k into the common Mercator JSONL schema."""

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
    deterministic_train_val_split,
    iter_dataset_server_rows,
    normalize_openthoughts_row,
    normalize_records,
    write_jsonl,
    write_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare OpenThoughts-114k into normalized JSONL.")
    parser.add_argument("--dataset-name", default="open-thoughts/OpenThoughts-114k")
    parser.add_argument("--dataset-config", default="default")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/openthoughts_114k"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--backend", choices=["dataset_server", "hf"], default="dataset_server")
    parser.add_argument("--streaming", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(
        f"[prepare_openthoughts] dataset={args.dataset_name} config={args.dataset_config} "
        f"split={args.split} backend={args.backend} streaming={args.streaming}"
    )
    if args.backend == "dataset_server":
        records = []
        skipped = 0
        max_rows = args.max_samples if args.max_samples > 0 else None
        for row_index, row in enumerate(iter_dataset_server_rows(args.dataset_name, args.dataset_config, args.split, max_rows=max_rows), start=1):
            record = normalize_openthoughts_row(row)
            if record is None:
                skipped += 1
                continue
            records.append(record)
            if row_index % 2000 == 0:
                print(f"[prepare_openthoughts] scanned={row_index} kept={len(records)} skipped={skipped}")
        print(f"[prepare_openthoughts] collected={len(records)} skipped={skipped}")
    else:
        dataset = load_dataset(args.dataset_name, args.dataset_config, split=args.split, streaming=args.streaming)
        if args.streaming:
            records = []
            skipped = 0
            for row in dataset:
                record = normalize_openthoughts_row(row)
                if record is None:
                    skipped += 1
                    continue
                records.append(record)
                if args.max_samples > 0 and len(records) >= args.max_samples:
                    break
            print(f"[prepare_openthoughts] collected={len(records)} skipped={skipped}")
        else:
            if args.max_samples > 0:
                dataset = dataset.shuffle(seed=args.seed).select(range(min(args.max_samples, len(dataset))))
            records, skipped = normalize_records(dataset, normalize_openthoughts_row)
            print(f"[prepare_openthoughts] normalized={len(records)} skipped={skipped}")
    train_records, val_records = deterministic_train_val_split(records, args.val_size, args.seed)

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
            "max_samples": args.max_samples,
            "backend": args.backend,
            "streaming": args.streaming,
            "common_schema_fields": ["prompt", "response", "source", "task_type"],
        },
    )
    print(
        f"Prepared OpenThoughts-114k to {args.output_dir} "
        f"(train={len(train_records)}, val={len(val_records)}, skipped={skipped})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
