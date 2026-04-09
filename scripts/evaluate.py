"""Evaluate Mercator V1 checkpoints on prepared held-out datasets."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from train import load_config, resolve_device, resolve_dtype, resolve_model_loader  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Mercator V1 student model on prepared eval datasets.")
    parser.add_argument("--config", type=Path, default=Path("configs/mercator.yaml"), help="Path to YAML config.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional direct model path. If omitted, use --checkpoint or cfg.student_model_name.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint directory produced by src/train.py. If set, loads checkpoint_dir/student_model.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for eval outputs. Defaults to <cfg.output_dir>/eval.",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Optional eval batch size override.")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Optional generation length override.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    device = resolve_device(getattr(cfg, "device", "cuda"))
    model_path = resolve_model_path(args.model_path, args.checkpoint, cfg)
    output_dir = args.output_dir or Path(cfg.output_dir) / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
        trust_remote_code=getattr(cfg, "trust_remote_code", False),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_loader = resolve_model_loader(str(model_path), getattr(cfg, "trust_remote_code", False))
    model = model_loader.from_pretrained(
        model_path,
        torch_dtype=resolve_dtype(getattr(cfg, "dtype_forward", "float32"), device),
        trust_remote_code=getattr(cfg, "trust_remote_code", False),
    ).to(device)
    model.eval()

    eval_paths = dict(getattr(cfg, "eval_datasets", {}))
    if not eval_paths:
        raise ValueError("No eval_datasets were configured.")

    batch_size = int(args.batch_size or getattr(cfg, "eval_batch_size", 1) or 1)
    max_new_tokens = int(args.max_new_tokens or getattr(cfg, "eval_max_new_tokens", 128) or 128)
    max_seq_len = int(getattr(cfg, "max_seq_len", 512) or 512)

    summary: Dict[str, Any] = {
        "model_path": str(model_path),
        "config_path": str(args.config),
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "datasets": {},
    }

    for dataset_name, dataset_path in eval_paths.items():
        records = load_jsonl_records(Path(dataset_path))
        predictions = generate_predictions(
            model=model,
            tokenizer=tokenizer,
            prompts=[str(record["prompt"]) for record in records],
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            max_seq_len=max_seq_len,
            device=device,
        )

        if len(predictions) != len(records):
            raise RuntimeError(f"Prediction count mismatch for {dataset_name}: {len(predictions)} vs {len(records)}")

        dataset_metrics = score_dataset(dataset_name, records, predictions)
        summary["datasets"][dataset_name] = dataset_metrics

        prediction_path = output_dir / f"{dataset_name}_predictions.jsonl"
        write_prediction_records(prediction_path, records, predictions, dataset_name)

    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def resolve_model_path(model_path: Path | None, checkpoint: Path | None, cfg: Any) -> Path:
    if model_path is not None:
        return model_path
    if checkpoint is not None:
        checkpoint = checkpoint.expanduser()
        student_dir = checkpoint / "student_model"
        return student_dir if student_dir.is_dir() else checkpoint
    return Path(str(cfg.student_model_name))


def load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    dataset = load_dataset("json", data_files={"eval": str(path)})["eval"]
    return [dict(item) for item in dataset]


def generate_predictions(
    *,
    model,
    tokenizer,
    prompts: Sequence[str],
    batch_size: int,
    max_new_tokens: int,
    max_seq_len: int,
    device: torch.device,
) -> List[str]:
    predictions: List[str] = []
    for start in range(0, len(prompts), batch_size):
        prompt_batch = list(prompts[start : start + batch_size])
        encoded = tokenizer(
            prompt_batch,
            padding=True,
            truncation=True,
            max_length=max_seq_len,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            generated = model.generate(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[:, encoded["input_ids"].shape[1] :]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        predictions.extend(item.strip() for item in decoded)
    return predictions


def score_dataset(dataset_name: str, records: Sequence[Mapping[str, Any]], predictions: Sequence[str]) -> Dict[str, Any]:
    normalized = dataset_name.lower()
    if normalized == "math500":
        return score_math500(records, predictions)
    if normalized == "gpqa":
        return score_gpqa(records, predictions)
    raise ValueError(f"Unsupported eval dataset: {dataset_name}")


def score_math500(records: Sequence[Mapping[str, Any]], predictions: Sequence[str]) -> Dict[str, Any]:
    correct = 0
    details: List[bool] = []
    for record, prediction in zip(records, predictions):
        gold = normalize_math_answer(str(record["response"]))
        pred = normalize_math_answer(extract_math_answer(prediction))
        hit = bool(gold) and pred == gold
        correct += int(hit)
        details.append(hit)
    total = len(records)
    return {
        "metric": "answer_accuracy",
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 0.0,
        "per_example_correct": details,
    }


def score_gpqa(records: Sequence[Mapping[str, Any]], predictions: Sequence[str]) -> Dict[str, Any]:
    correct = 0
    details: List[bool] = []
    for record, prediction in zip(records, predictions):
        predicted_key = extract_gpqa_choice(prediction, record.get("choices", {}))
        gold_key = str(record.get("answer_key", "")).strip().upper()
        hit = predicted_key == gold_key and gold_key in {"A", "B", "C", "D"}
        correct += int(hit)
        details.append(hit)
    total = len(records)
    return {
        "metric": "choice_accuracy",
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 0.0,
        "per_example_correct": details,
    }


def extract_math_answer(text: str) -> str:
    candidates = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if candidates:
        return candidates[-1]

    lowered = text.lower()
    markers = ["final answer", "answer is", "answer:", "therefore", "thus"]
    for marker in markers:
        index = lowered.rfind(marker)
        if index >= 0:
            snippet = text[index + len(marker) :]
            return snippet.strip().strip(":").strip()

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        return lines[-1]
    return text.strip()


def normalize_math_answer(text: str) -> str:
    normalized = text.strip()
    normalized = normalized.replace("$", "")
    normalized = re.sub(r"\\left|\\right", "", normalized)
    normalized = re.sub(r"\s+", "", normalized)
    normalized = normalized.strip(".,;:()[]")
    return normalized.lower()


def extract_gpqa_choice(prediction: str, choices: Mapping[str, Any]) -> str:
    uppercase = prediction.upper()
    match = re.search(r"\b([ABCD])\b", uppercase)
    if match:
        return match.group(1)

    normalized_prediction = " ".join(prediction.lower().split())
    matched_labels = []
    for label, choice in choices.items():
        choice_text = " ".join(str(choice).lower().split())
        if choice_text and choice_text in normalized_prediction:
            matched_labels.append(str(label).strip().upper())
    if len(matched_labels) == 1:
        return matched_labels[0]
    return ""


def write_prediction_records(
    output_path: Path,
    records: Sequence[Mapping[str, Any]],
    predictions: Sequence[str],
    dataset_name: str,
) -> None:
    with output_path.open("w", encoding="utf-8") as handle:
        for record, prediction in zip(records, predictions):
            payload = {
                "dataset": dataset_name,
                "prompt": record.get("prompt", ""),
                "gold_response": record.get("response", ""),
                "prediction": prediction,
            }
            if dataset_name.lower() == "math500":
                payload["normalized_gold"] = normalize_math_answer(str(record.get("response", "")))
                payload["normalized_prediction"] = normalize_math_answer(extract_math_answer(prediction))
            if dataset_name.lower() == "gpqa":
                payload["answer_key"] = record.get("answer_key", "")
                payload["predicted_key"] = extract_gpqa_choice(prediction, record.get("choices", {}))
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
