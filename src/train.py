import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import torch
import yaml
from datasets import Dataset, load_dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText as AutoConditionalGenerationModel
except ImportError:  # transformers<4.45 compatibility
    from transformers import AutoModelForVision2Seq as AutoConditionalGenerationModel

from baseline_linear import build_linear_projectors
from baseline_reduced_procrustes import build_reduced_procrustes_projectors
from baseline_semi_orthogonal import build_semiorth_projectors, retract_all_q
from data_pipeline import load_prepared_training_dataset
from layer_mapping import map_layers
from student_latitude_head import build_latitude_heads
from trainer import VALID_MODES, compute_total_loss, save_debug_tensors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mercator/Five-Mode structural distillation entry.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/mercator.yaml"),
        help="Path to the YAML config.",
    )
    return parser.parse_args()


def load_config(config_path: Path) -> SimpleNamespace:
    with config_path.open("r", encoding="utf-8") as handle:
        raw_cfg = yaml.safe_load(handle)
    return canonicalize_config(raw_cfg)


def canonicalize_config(raw_cfg: Mapping[str, Any]) -> SimpleNamespace:
    cfg = dict(raw_cfg)
    cfg.setdefault("mode", "mercator")
    cfg["mode"] = str(cfg["mode"]).lower()
    if cfg["mode"] not in VALID_MODES:
        raise ValueError(f"Unknown mode: {cfg['mode']}")

    if "student_anchor_blocks" not in cfg:
        cfg["student_anchor_blocks"] = list(cfg.get("anchor_layers_student", []))
    if not cfg["student_anchor_blocks"]:
        raise ValueError("student_anchor_blocks must be provided.")

    cfg.setdefault("dtype_forward", cfg.get("dtype", "float32"))
    cfg.setdefault("dtype_chart", "fp32")
    cfg.setdefault("c_phi", cfg.get("phi_temperature", 1.0))
    cfg.setdefault("feature_norm", "none")
    cfg.setdefault("semiorth_retraction", "qr")
    cfg.setdefault("procrustes_detach_rotation", True)
    cfg.setdefault("procrustes_compute_dtype", "fp32")
    cfg.setdefault("lambda_task", 1.0)
    cfg.setdefault("lambda_linear", 1.0)
    cfg.setdefault("lambda_semiorth", 1.0)
    cfg.setdefault("lambda_proc", 1.0)
    cfg.setdefault("lambda_y", 1.0)
    cfg.setdefault("lambda_angle", 0.5)
    cfg.setdefault("lambda_slope", 0.25)
    cfg.setdefault("enable_y_loss", True)
    cfg.setdefault("enable_angle_loss", True)
    cfg.setdefault("enable_slope_loss", True)
    cfg.setdefault("device", "cuda")
    cfg.setdefault("seed", 42)
    cfg.setdefault("max_seq_len", cfg.get("max_length", 512))
    cfg["max_length"] = cfg.get("max_seq_len", cfg.get("max_length", 512))
    cfg.setdefault("train_batch_size", cfg.get("batch_size", 1))
    cfg["batch_size"] = cfg.get("train_batch_size", cfg.get("batch_size", 1))
    cfg.setdefault("num_workers", 0)
    cfg.setdefault("shuffle", True)
    cfg.setdefault("learning_rate", 5e-5)
    cfg.setdefault("weight_decay", 0.0)
    cfg.setdefault("eval_batch_size", 1)
    cfg.setdefault("eval_max_new_tokens", 128)
    cfg.setdefault("num_epochs", 1)
    cfg.setdefault("max_steps", 0)
    cfg.setdefault("gradient_accumulation_steps", 1)
    cfg.setdefault("max_grad_norm", 1.0)
    cfg.setdefault("log_every", 1)
    cfg.setdefault("debug_every", 1)
    cfg.setdefault("save_every", 0)
    cfg.setdefault("save_debug_tensors", True)
    cfg.setdefault("train_split", "train")
    cfg.setdefault("text_field", "text")
    cfg.setdefault("prompt_field", "prompt")
    cfg.setdefault("target_field", "response")
    cfg.setdefault("train_dataset_main", None)
    cfg.setdefault("train_dataset_math_aug", None)
    cfg.setdefault("eval_datasets", {})
    cfg.setdefault("main_ratio", 1.0)
    cfg.setdefault("math_aug_ratio", 0.0)
    cfg.setdefault("demo_texts", [])
    cfg.setdefault("trust_remote_code", False)

    if str(cfg["dtype_chart"]).lower() not in {"float32", "fp32"}:
        raise ValueError("dtype_chart must stay fp32 for v5 chart math.")

    return SimpleNamespace(**cfg)


class TextDataset(TorchDataset):
    def __init__(self, records: Iterable[Mapping[str, Any]], cfg: SimpleNamespace) -> None:
        if hasattr(records, "__len__") and hasattr(records, "__getitem__"):
            self.records = records
        else:
            self.records = list(records)
        self.cfg = cfg

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> str:
        return extract_text(self.records[index], self.cfg)


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(getattr(cfg, "seed", 42))

    device = resolve_device(getattr(cfg, "device", "cuda"))
    output_dir = Path(cfg.output_dir)
    debug_dir = Path(cfg.debug_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_and_validate_tokenizer(cfg)
    teacher_model, student_model = load_models(cfg, device)
    modules, extra_parameters = build_training_modules(cfg, teacher_model, student_model, device)

    dataset = load_text_dataset(cfg)
    dataloader = build_dataloader(dataset, tokenizer, cfg)

    optimizer = AdamW(
        list(student_model.parameters()) + extra_parameters,
        lr=getattr(cfg, "learning_rate"),
        weight_decay=getattr(cfg, "weight_decay", 0.0),
    )

    log_path = output_dir / "train_log.jsonl"
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(getattr(cfg, "num_epochs", 1)):
        for batch in dataloader:
            global_step += 1
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}

            teacher_outputs: Dict[str, Any] = {}
            if teacher_model is not None:
                with torch.no_grad():
                    teacher_outputs = teacher_model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        output_hidden_states=True,
                        use_cache=False,
                    )

            student_outputs = student_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                output_hidden_states=True,
                use_cache=False,
            )

            losses = compute_total_loss(
                mode=cfg.mode,
                batch=batch,
                teacher_out={"hidden_states": teacher_outputs.hidden_states} if teacher_model is not None else {},
                student_out={"hidden_states": student_outputs.hidden_states, "loss": student_outputs.loss},
                modules=modules,
                cfg=cfg,
            )

            scaled_loss = losses["loss_total"] / getattr(cfg, "gradient_accumulation_steps", 1)
            scaled_loss.backward()

            if global_step % getattr(cfg, "gradient_accumulation_steps", 1) == 0:
                torch.nn.utils.clip_grad_norm_(
                    list(student_model.parameters()) + extra_parameters,
                    max_norm=getattr(cfg, "max_grad_norm", 1.0),
                )
                optimizer.step()
                if cfg.mode == "semi_orthogonal_kd":
                    retract_all_q(modules["semiorth_projectors"], method=getattr(cfg, "semiorth_retraction", "qr"))
                if cfg.mode == "reduced_procrustes_kd":
                    retract_all_q(modules["procrustes_projectors"], method=getattr(cfg, "semiorth_retraction", "qr"))
                optimizer.zero_grad(set_to_none=True)

            if global_step % getattr(cfg, "log_every", 1) == 0:
                record = {"epoch": epoch, "step": global_step, **losses["metrics"]}
                append_log_record(log_path, record)
                print(json.dumps(record, ensure_ascii=False))

            if getattr(cfg, "save_debug_tensors", True) and global_step % getattr(cfg, "debug_every", 1) == 0:
                save_debug_tensors(
                    debug_dir,
                    global_step,
                    {
                        "mode": cfg.mode,
                        "losses": detach_to_cpu({key: value for key, value in losses.items() if key not in {"metrics"}}),
                        "metrics": losses["metrics"],
                        "artifacts": detach_to_cpu(losses.get("artifacts", {})),
                    },
                )

            if getattr(cfg, "save_every", 0) and global_step % getattr(cfg, "save_every") == 0:
                save_checkpoint(output_dir, global_step, student_model, tokenizer, modules, cfg.mode)

            max_steps = getattr(cfg, "max_steps", 0)
            if max_steps and global_step >= max_steps:
                save_checkpoint(output_dir, global_step, student_model, tokenizer, modules, cfg.mode)
                return 0

    save_checkpoint(output_dir, global_step, student_model, tokenizer, modules, cfg.mode)
    return 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    dtype_map = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    resolved = dtype_map.get(dtype_name.lower(), torch.float32)
    if device.type == "cpu" and resolved == torch.float16:
        return torch.float32
    return resolved


def load_and_validate_tokenizer(cfg: SimpleNamespace):
    student_tokenizer = AutoTokenizer.from_pretrained(
        cfg.student_model_name,
        use_fast=True,
        trust_remote_code=getattr(cfg, "trust_remote_code", False),
    )

    if getattr(cfg, "mode", "mercator") == "sft":
        if student_tokenizer.pad_token is None:
            student_tokenizer.pad_token = student_tokenizer.eos_token
        return student_tokenizer

    teacher_tokenizer = AutoTokenizer.from_pretrained(
        cfg.teacher_model_name,
        use_fast=True,
        trust_remote_code=getattr(cfg, "trust_remote_code", False),
    )

    if student_tokenizer.__class__ is not teacher_tokenizer.__class__:
        raise ValueError("Pure Mercator v5 requires the teacher and student tokenizers to use the same tokenizer class.")
    if student_tokenizer.vocab_size != teacher_tokenizer.vocab_size:
        raise ValueError("Pure Mercator v5 requires the teacher and student tokenizers to share the same vocab size.")

    if student_tokenizer.pad_token is None:
        student_tokenizer.pad_token = student_tokenizer.eos_token
    return student_tokenizer


def load_models(cfg: SimpleNamespace, device: torch.device):
    dtype = resolve_dtype(getattr(cfg, "dtype_forward", "float32"), device)
    student_loader = resolve_model_loader(cfg.student_model_name, getattr(cfg, "trust_remote_code", False))
    student_model = student_loader.from_pretrained(
        cfg.student_model_name,
        torch_dtype=dtype,
        trust_remote_code=getattr(cfg, "trust_remote_code", False),
    ).to(device)

    teacher_model = None
    if getattr(cfg, "mode", "mercator") != "sft":
        teacher_loader = resolve_model_loader(cfg.teacher_model_name, getattr(cfg, "trust_remote_code", False))
        teacher_model = teacher_loader.from_pretrained(
            cfg.teacher_model_name,
            torch_dtype=dtype,
            trust_remote_code=getattr(cfg, "trust_remote_code", False),
        ).to(device)
        teacher_model.eval()
        for parameter in teacher_model.parameters():
            parameter.requires_grad = False

    student_model.train()
    return teacher_model, student_model


def build_training_modules(
    cfg: SimpleNamespace,
    teacher_model,
    student_model,
    device: torch.device,
) -> Tuple[Dict[str, Any], List[torch.nn.Parameter]]:
    if getattr(cfg, "mode", "mercator") == "sft":
        return {}, []

    if teacher_model is None:
        raise ValueError(f"Teacher model is required for mode={cfg.mode}.")

    teacher_blocks = resolve_num_hidden_layers(teacher_model.config)
    student_blocks = resolve_num_hidden_layers(student_model.config)
    anchor_map = map_layers(
        num_teacher_blocks=teacher_blocks,
        num_student_blocks=student_blocks,
        student_anchor_blocks=cfg.student_anchor_blocks,
    )
    modules: Dict[str, Any] = {"anchor_map": anchor_map}
    extra_parameters: List[torch.nn.Parameter] = []

    teacher_hidden = resolve_hidden_size(teacher_model.config)
    student_hidden = resolve_hidden_size(student_model.config)
    anchor_count = len(cfg.student_anchor_blocks)

    if cfg.mode == "mercator":
        latitude_heads = build_latitude_heads(student_hidden, anchor_count).to(device)
        modules["latitude_heads"] = latitude_heads
        extra_parameters.extend(list(latitude_heads.parameters()))
    elif cfg.mode == "linear_kd":
        linear_projectors = build_linear_projectors(teacher_hidden, student_hidden, anchor_count).to(device)
        modules["linear_projectors"] = linear_projectors
        extra_parameters.extend(list(linear_projectors.parameters()))
    elif cfg.mode == "semi_orthogonal_kd":
        semiorth_projectors = build_semiorth_projectors(teacher_hidden, student_hidden, anchor_count).to(device)
        modules["semiorth_projectors"] = semiorth_projectors
        extra_parameters.extend(list(semiorth_projectors.parameters()))
    elif cfg.mode == "reduced_procrustes_kd":
        procrustes_projectors = build_reduced_procrustes_projectors(teacher_hidden, student_hidden, anchor_count).to(
            device
        )
        modules["procrustes_projectors"] = procrustes_projectors
        extra_parameters.extend(list(procrustes_projectors.parameters()))

    return modules, extra_parameters


def load_text_dataset(cfg: SimpleNamespace) -> TorchDataset:
    if getattr(cfg, "train_dataset_main", None) or getattr(cfg, "train_dataset_math_aug", None):
        dataset = load_prepared_training_dataset(
            getattr(cfg, "train_dataset_main", None),
            getattr(cfg, "train_dataset_math_aug", None),
            seed=getattr(cfg, "seed", 42),
            main_ratio=float(getattr(cfg, "main_ratio", 1.0)),
            math_aug_ratio=float(getattr(cfg, "math_aug_ratio", 0.0)),
            split=getattr(cfg, "train_split", "train"),
            shuffle=getattr(cfg, "shuffle", True),
        )
        return TextDataset(dataset, cfg)

    if getattr(cfg, "train_data_path", None):
        data_path = str(cfg.train_data_path)
        path_obj = Path(data_path)
        if path_obj.is_dir():
            for candidate in (path_obj / "train.jsonl", path_obj / "train.json"):
                if candidate.exists():
                    data_path = str(candidate)
                    break
            else:
                raise ValueError(f"Could not find train split under {data_path}")
        suffix = Path(data_path).suffix.lower()
        if suffix in {".json", ".jsonl"}:
            dataset = load_dataset("json", data_files={"train": data_path})["train"]
        elif suffix == ".txt":
            dataset = load_dataset("text", data_files={"train": data_path})["train"]
        else:
            raise ValueError(f"Unsupported train_data_path suffix: {suffix}")
        return TextDataset(dataset, cfg)

    if getattr(cfg, "dataset_name", None):
        dataset = load_dataset(
            cfg.dataset_name,
            getattr(cfg, "dataset_config_name", None),
            split=getattr(cfg, "train_split", "train"),
        )
        return TextDataset(dataset, cfg)

    demo_texts = list(getattr(cfg, "demo_texts", []))
    if not demo_texts:
        raise ValueError("Provide train_data_path, dataset_name, or demo_texts in the config.")
    return TextDataset(Dataset.from_dict({"text": demo_texts}), cfg)


def build_dataloader(dataset: TorchDataset, tokenizer, cfg: SimpleNamespace) -> DataLoader:
    def collate_fn(texts: List[str]) -> Dict[str, torch.Tensor]:
        batch = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=getattr(cfg, "max_length", 512),
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch

    return DataLoader(
        dataset,
        batch_size=getattr(cfg, "batch_size", 1),
        shuffle=getattr(cfg, "shuffle", True),
        num_workers=getattr(cfg, "num_workers", 0),
        collate_fn=collate_fn,
    )


def extract_text(record: Mapping[str, Any], cfg: SimpleNamespace) -> str:
    text_field = getattr(cfg, "text_field", "text")
    if text_field in record and record[text_field] is not None:
        return str(record[text_field])

    prompt_field = getattr(cfg, "prompt_field", None)
    target_field = getattr(cfg, "target_field", None)
    if prompt_field and target_field and prompt_field in record and target_field in record:
        return f"{record[prompt_field]}{record[target_field]}"

    if "prompt" in record and "response" in record:
        return f"{record['prompt']}{record['response']}"

    if "prompt" in record and "chosen" in record:
        return f"{record['prompt']}{record['chosen']}"

    for value in record.values():
        if isinstance(value, str) and value.strip():
            return value

    raise ValueError(f"Unable to extract text from record keys: {list(record.keys())}")


def resolve_num_hidden_layers(config) -> int:
    for field in ("num_hidden_layers", "n_layer", "num_layers", "text_num_hidden_layers"):
        if hasattr(config, field):
            return int(getattr(config, field))
    for nested_name in ("text_config", "language_config"):
        nested = getattr(config, nested_name, None)
        if nested is None:
            continue
        for field in ("num_hidden_layers", "n_layer", "num_layers"):
            if hasattr(nested, field):
                return int(getattr(nested, field))
    raise ValueError("Could not resolve the number of hidden layers from the model config.")


def resolve_hidden_size(config) -> int:
    for field in ("hidden_size", "n_embd", "d_model", "text_hidden_size"):
        if hasattr(config, field):
            return int(getattr(config, field))
    for nested_name in ("text_config", "language_config"):
        nested = getattr(config, nested_name, None)
        if nested is None:
            continue
        for field in ("hidden_size", "n_embd", "d_model"):
            if hasattr(nested, field):
                return int(getattr(nested, field))
    raise ValueError("Could not resolve hidden size from the model config.")


def resolve_model_loader(model_name_or_path: str, trust_remote_code: bool):
    config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    architectures = list(getattr(config, "architectures", []) or [])
    model_type = str(getattr(config, "model_type", "") or "").lower()
    text_tower_conditional_families = {"qwen3_5", "mistral3"}
    architecture_prefixes = ("Qwen3_5", "Mistral3")
    if model_type in text_tower_conditional_families and (
        not architectures
        or any(name.startswith(architecture_prefixes) and "ConditionalGeneration" in name for name in architectures)
    ):
        return AutoConditionalGenerationModel
    return AutoModelForCausalLM


def append_log_record(log_path: Path, record: Mapping[str, Any]) -> None:
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_checkpoint(output_dir: Path, step: int, student_model, tokenizer, modules: Mapping[str, Any], mode: str) -> None:
    checkpoint_dir = output_dir / f"checkpoint-{step:06d}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    student_model.save_pretrained(checkpoint_dir / "student_model")
    tokenizer.save_pretrained(checkpoint_dir / "tokenizer")

    trainable_modules = {key: value.state_dict() for key, value in modules.items() if hasattr(value, "state_dict")}
    torch.save({"mode": mode, "state_dicts": trainable_modules}, checkpoint_dir / "distillation_modules.pt")

    if "latitude_heads" in modules:
        torch.save(modules["latitude_heads"].state_dict(), checkpoint_dir / "latitude_heads.pt")
    if "linear_projectors" in modules:
        torch.save(modules["linear_projectors"].state_dict(), checkpoint_dir / "linear_projectors.pt")
    if "semiorth_projectors" in modules:
        torch.save(modules["semiorth_projectors"].state_dict(), checkpoint_dir / "semiorth_projectors.pt")
    if "procrustes_projectors" in modules:
        torch.save(modules["procrustes_projectors"].state_dict(), checkpoint_dir / "procrustes_projectors.pt")


def detach_to_cpu(value: Any):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: detach_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [detach_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(detach_to_cpu(item) for item in value)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
