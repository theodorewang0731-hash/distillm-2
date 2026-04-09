"""Dataset preparation and loading helpers for the Mercator MVP.

This module keeps dataset normalization separate from the distillation logic.
It defines a common schema used by prepared JSONL files:

{
    "prompt": str,
    "response": str,
    "source": str,
    "task_type": Optional[str]
}
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import requests
from datasets import Dataset, concatenate_datasets, load_dataset

COMMON_SCHEMA_FIELDS = ("prompt", "response", "source", "task_type")
DATASETS_SERVER_ROWS_URL = "https://datasets-server.huggingface.co/rows"


def normalize_openthoughts_row(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Normalize an OpenThoughts conversation into the common prompt/response schema."""

    turns = row.get("conversations") or []
    if not isinstance(turns, Sequence) or not turns:
        return None

    cleaned_turns: List[Tuple[str, str]] = []
    for turn in turns:
        if not isinstance(turn, Mapping):
            continue
        role = str(turn.get("from", "")).strip().lower()
        value = _clean_text(turn.get("value"))
        if role and value:
            cleaned_turns.append((role, value))

    if len(cleaned_turns) < 2:
        return None

    last_assistant_idx = None
    for index in range(len(cleaned_turns) - 1, -1, -1):
        if cleaned_turns[index][0] == "assistant":
            last_assistant_idx = index
            break
    if last_assistant_idx is None or last_assistant_idx == 0:
        return None

    prompt_parts: List[str] = []
    system_prompt = _clean_text(row.get("system"))
    if system_prompt:
        prompt_parts.append(f"System: {system_prompt}")

    for role, text in cleaned_turns[:last_assistant_idx]:
        prompt_parts.append(f"{_pretty_role(role)}: {text}")

    response = cleaned_turns[last_assistant_idx][1]
    prompt = "\n\n".join(part for part in prompt_parts if part).strip()
    if not prompt or not response:
        return None

    return ensure_common_schema(
        {
            "prompt": prompt,
            "response": response,
            "source": "open-thoughts/OpenThoughts-114k",
            "task_type": "reasoning",
        }
    )


def normalize_openmath_row(row: Mapping[str, Any], source_split: str) -> Optional[Dict[str, Any]]:
    """Normalize an OpenMathReasoning row into the common schema."""

    prompt = _clean_text(row.get("problem"))
    response = _clean_text(row.get("generated_solution"))
    if not prompt or not response:
        return None

    task_type = _clean_text(row.get("problem_type")) or "math_reasoning"
    return ensure_common_schema(
        {
            "prompt": prompt,
            "response": response,
            "source": f"nvidia/OpenMathReasoning:{source_split}",
            "task_type": task_type,
        }
    )


def normalize_math500_row(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Normalize a MATH-500 example into the common schema."""

    prompt = _clean_text(row.get("problem"))
    answer = _clean_text(row.get("answer"))
    if not prompt or not answer:
        return None

    record = ensure_common_schema(
        {
            "prompt": prompt,
            "response": answer,
            "source": "HuggingFaceH4/MATH-500",
            "task_type": _clean_text(row.get("subject")) or "math_eval",
        }
    )
    solution = _clean_text(row.get("solution"))
    if solution:
        record["reference_solution"] = solution
    unique_id = _clean_text(row.get("unique_id"))
    if unique_id:
        record["example_id"] = unique_id
    return record


def normalize_gpqa_row(row: Mapping[str, Any], seed: int, index: int) -> Optional[Dict[str, Any]]:
    """Normalize a GPQA multiple-choice row into the common schema."""

    question = _clean_text(row.get("Question")) or _clean_text(row.get("question"))
    correct_answer = _clean_text(row.get("Correct Answer"))
    incorrect_answers = [
        _clean_text(row.get("Incorrect Answer 1")),
        _clean_text(row.get("Incorrect Answer 2")),
        _clean_text(row.get("Incorrect Answer 3")),
    ]
    if not question or not correct_answer or any(not item for item in incorrect_answers):
        return None

    choices = [correct_answer, *incorrect_answers]
    rng = random.Random(_stable_seed(f"{seed}:{row.get('Record ID', index)}"))
    rng.shuffle(choices)

    labels = ["A", "B", "C", "D"]
    choice_pairs = list(zip(labels, choices))
    answer_key = labels[choices.index(correct_answer)]
    prompt_lines = [f"Question: {question}", "", "Choices:"]
    prompt_lines.extend(f"{label}. {choice}" for label, choice in choice_pairs)
    prompt_lines.extend(["", "Select the single best answer."])

    record = ensure_common_schema(
        {
            "prompt": "\n".join(prompt_lines),
            "response": correct_answer,
            "source": "ankner/gpqa",
            "task_type": _clean_text(row.get("High-level domain")) or _clean_text(row.get("Subdomain")) or "gpqa",
        }
    )
    record["answer_key"] = answer_key
    record["choices"] = {label: choice for label, choice in choice_pairs}
    record["example_id"] = _clean_text(row.get("Record ID")) or str(index)
    return record


def ensure_common_schema(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate the required common-schema fields and return a normalized dict."""

    normalized: Dict[str, Any] = {}
    for field in COMMON_SCHEMA_FIELDS:
        if field not in record:
            raise KeyError(f"Missing required common-schema field: {field}")
        value = record[field]
        if field == "task_type":
            normalized[field] = None if value in {None, ""} else str(value)
        else:
            text = _clean_text(value)
            if not text:
                raise ValueError(f"Field {field} must be a non-empty string.")
            normalized[field] = text
    for key, value in record.items():
        if key not in normalized:
            normalized[key] = value
    return normalized


def normalize_records(
    rows: Iterable[Mapping[str, Any]],
    normalizer: Callable[..., Optional[Dict[str, Any]]],
    *args: Any,
    pass_index: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Normalize records with a row-level normalizer and count skipped rows."""

    normalized: List[Dict[str, Any]] = []
    skipped = 0
    for index, row in enumerate(rows):
        record = normalizer(row, *args, index) if pass_index else normalizer(row, *args)
        if record is None:
            skipped += 1
            continue
        normalized.append(record)
    return normalized, skipped


def deterministic_train_val_split(
    records: Sequence[Mapping[str, Any]],
    val_size: int | float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Create a deterministic train/val split."""

    items = [dict(record) for record in records]
    if not items:
        return [], []

    if isinstance(val_size, float):
        if not 0.0 <= val_size < 1.0:
            raise ValueError("Float val_size must be in [0.0, 1.0).")
        val_count = int(round(len(items) * val_size))
    else:
        val_count = int(val_size)

    if len(items) == 1:
        return items, []

    max_val = len(items) - 1
    val_count = max(0, min(val_count, max_val))
    rng = random.Random(seed)
    rng.shuffle(items)
    if val_count == 0:
        return items, []
    return items[val_count:], items[:val_count]


def write_jsonl(records: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    """Write normalized records to JSONL."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_manifest(output_path: Path, payload: Mapping[str, Any]) -> None:
    """Write a small dataset manifest next to prepared files."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def iter_dataset_server_rows(
    dataset_name: str,
    config_name: Optional[str],
    split: str,
    *,
    max_rows: Optional[int] = None,
    request_timeout: int = 60,
    max_retries: int = 8,
) -> Iterable[Dict[str, Any]]:
    """Iterate dataset rows via the Hugging Face datasets-server API."""

    session = requests.Session()
    offset = 0
    while True:
        if max_rows is None:
            length = 100
        else:
            remaining = max_rows - offset
            if remaining <= 0:
                break
            length = min(100, remaining)

        params = {
            "dataset": dataset_name,
            "config": config_name or "default",
            "split": split,
            "offset": offset,
            "length": length,
        }
        response = None
        for attempt in range(max_retries):
            response = session.get(DATASETS_SERVER_ROWS_URL, params=params, timeout=request_timeout)
            if response.status_code not in {429, 500, 502, 503, 504}:
                break
            retry_after = response.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                sleep_seconds = max(1, int(retry_after))
            else:
                sleep_seconds = min(30, 2 ** attempt)
            time.sleep(sleep_seconds)
        if response is None:
            raise RuntimeError("datasets-server request did not produce a response.")
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("rows", [])
        if not rows:
            break
        for row in rows:
            yield row["row"]
        offset += len(rows)
        if len(rows) < length:
            break


def load_prepared_training_dataset(
    main_path: str | Path | None,
    math_aug_path: str | Path | None = None,
    *,
    seed: int = 42,
    main_ratio: float = 1.0,
    math_aug_ratio: float = 0.0,
    split: str = "train",
    shuffle: bool = True,
) -> Dataset:
    """Load prepared JSONL datasets and mix them with deterministic ratios."""

    datasets_to_mix: List[Dataset] = []

    main_dataset = _load_prepared_split(main_path, split) if main_path else None
    math_dataset = _load_prepared_split(math_aug_path, split) if math_aug_path else None

    if main_dataset is None and math_dataset is None:
        raise ValueError("At least one prepared training dataset path must be provided.")

    if main_dataset is not None:
        if math_dataset is None or math_aug_ratio <= 0:
            datasets_to_mix.append(main_dataset)
        else:
            sampled_main, sampled_math = _sample_datasets_by_ratio(
                main_dataset=main_dataset,
                math_dataset=math_dataset,
                main_ratio=main_ratio,
                math_aug_ratio=math_aug_ratio,
                seed=seed,
            )
            datasets_to_mix.extend([sampled_main, sampled_math])
    elif math_dataset is not None:
        datasets_to_mix.append(math_dataset)

    mixed = datasets_to_mix[0] if len(datasets_to_mix) == 1 else concatenate_datasets(datasets_to_mix)
    return mixed.shuffle(seed=seed) if shuffle else mixed


def _load_prepared_split(path_or_dir: str | Path, split: str) -> Dataset:
    split_path = resolve_prepared_split_path(path_or_dir, split)
    suffix = split_path.suffix.lower()
    if suffix in {".json", ".jsonl"}:
        return load_dataset("json", data_files={split: str(split_path)})[split]
    raise ValueError(f"Unsupported prepared dataset suffix: {suffix}")


def resolve_prepared_split_path(path_or_dir: str | Path, split: str) -> Path:
    path = Path(path_or_dir)
    if path.is_dir():
        for candidate in (path / f"{split}.jsonl", path / f"{split}.json"):
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Could not find {split}.jsonl under {path}")
    return path


def _sample_datasets_by_ratio(
    *,
    main_dataset: Dataset,
    math_dataset: Dataset,
    main_ratio: float,
    math_aug_ratio: float,
    seed: int,
) -> Tuple[Dataset, Dataset]:
    if main_ratio <= 0 or math_aug_ratio <= 0:
        raise ValueError("main_ratio and math_aug_ratio must be positive when both datasets are used.")

    scaling = min(len(main_dataset) / main_ratio, len(math_dataset) / math_aug_ratio)
    main_count = max(1, min(len(main_dataset), int(round(scaling * main_ratio))))
    math_count = max(1, min(len(math_dataset), int(round(scaling * math_aug_ratio))))

    sampled_main = main_dataset.shuffle(seed=seed).select(range(main_count))
    sampled_math = math_dataset.shuffle(seed=seed + 1).select(range(math_count))
    return sampled_main, sampled_math


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _pretty_role(role: str) -> str:
    role_map = {
        "human": "User",
        "user": "User",
        "assistant": "Assistant",
        "system": "System",
        "tool": "Tool",
    }
    return role_map.get(role.lower(), role.title())


def _stable_seed(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)
