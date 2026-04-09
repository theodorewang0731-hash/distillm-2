from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F

from loss_baselines import masked_feature_mse
from loss_mercator import local_angle_loss, slope_loss, y_alignment_loss
from teacher_mercator_chart import build_teacher_chart
from student_latitude_head import predict_student_chart

VALID_MODES = {
    "sft",
    "linear_kd",
    "semi_orthogonal_kd",
    "reduced_procrustes_kd",
    "mercator",
}


def compute_total_loss(
    mode: str,
    batch: Mapping[str, Any],
    teacher_out: Mapping[str, Any],
    student_out: Mapping[str, Any],
    modules: Mapping[str, Any],
    cfg: Any,
) -> Dict[str, torch.Tensor]:
    """Route to the requested distillation mode and return mode-specific losses."""

    normalized_mode = _normalize_mode(mode)
    loss_task = _resolve_task_loss(batch, student_out)
    loss_total = getattr(cfg, "lambda_task", 1.0) * loss_task

    if normalized_mode == "sft":
        metrics = {
            "mode": normalized_mode,
            "loss_task": float(loss_task.detach().cpu()),
            "loss_total": float(loss_total.detach().cpu()),
        }
        return {"loss_task": loss_task, "loss_total": loss_total, "metrics": metrics, "artifacts": {}}

    if normalized_mode == "mercator":
        return _compute_mercator_losses(batch, teacher_out, student_out, modules, cfg, loss_task)
    if normalized_mode == "linear_kd":
        return _compute_linear_kd_losses(batch, teacher_out, student_out, modules, cfg, loss_task)
    if normalized_mode == "semi_orthogonal_kd":
        return _compute_semiorth_kd_losses(batch, teacher_out, student_out, modules, cfg, loss_task)
    if normalized_mode == "reduced_procrustes_kd":
        return _compute_reduced_procrustes_losses(batch, teacher_out, student_out, modules, cfg, loss_task)

    raise ValueError(f"Unknown mode: {mode}")


def compute_losses(
    batch: Mapping[str, Any],
    teacher_out: Mapping[str, Any],
    student_out: Mapping[str, Any],
    cfg: Any,
) -> Dict[str, torch.Tensor]:
    """Backward-compatible wrapper for the earlier Mercator-only scaffold."""

    mode = getattr(cfg, "mode", "mercator")
    modules = {"anchor_map": teacher_out.get("anchor_map", student_out.get("anchor_map", {}))}
    if "chart" in teacher_out and "chart" in student_out:
        return _assemble_mercator_output(
            loss_task=_resolve_task_loss(batch, student_out),
            teacher_chart=teacher_out["chart"],
            student_chart=student_out["chart"],
            cfg=cfg,
        )
    return compute_total_loss(mode, batch, teacher_out, student_out, modules, cfg)


def summarize_chart(chart: Mapping[str, Any], prefix: str) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    mask = chart.get("mask")
    metrics.update(_summarize_tensor(chart["phi"], f"{prefix}_phi", mask))
    metrics.update(_summarize_tensor(chart["y"], f"{prefix}_y", mask))
    if "weight" in chart:
        metrics.update(_summarize_tensor(chart["weight"], f"{prefix}_weight", mask))
    return metrics


def save_debug_tensors(debug_dir: Path, step: int, payload: Mapping[str, Any]) -> Path:
    debug_dir.mkdir(parents=True, exist_ok=True)
    path = debug_dir / f"step_{step:06d}.pt"
    torch.save(payload, path)
    return path


def _compute_mercator_losses(
    batch: Mapping[str, Any],
    teacher_out: Mapping[str, Any],
    student_out: Mapping[str, Any],
    modules: Mapping[str, Any],
    cfg: Any,
    loss_task: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    teacher_chart = build_teacher_chart(
        teacher_out["hidden_states"],
        batch.get("attention_mask"),
        modules["anchor_map"],
        cfg,
    )
    student_chart = predict_student_chart(
        student_out["hidden_states"],
        batch.get("attention_mask"),
        modules["latitude_heads"],
        cfg,
    )
    output = _assemble_mercator_output(loss_task, teacher_chart, student_chart, cfg)
    output["artifacts"] = {"teacher_chart": teacher_chart, "student_chart": student_chart}
    return output


def _assemble_mercator_output(
    loss_task: torch.Tensor,
    teacher_chart: Mapping[str, torch.Tensor],
    student_chart: Mapping[str, torch.Tensor],
    cfg: Any,
) -> Dict[str, torch.Tensor]:
    zero = loss_task.new_zeros(())
    loss_y = zero
    if getattr(cfg, "enable_y_loss", True):
        loss_y = y_alignment_loss(
            teacher_chart["y"],
            student_chart["y"],
            weight=teacher_chart["weight"],
            mask=teacher_chart["mask"],
        )

    loss_angle = zero
    if getattr(cfg, "enable_angle_loss", True):
        loss_angle = local_angle_loss(
            teacher_chart["lambda"],
            teacher_chart["y"],
            student_chart["y"],
            weight=teacher_chart["weight"],
            mask=teacher_chart["mask"],
            window=getattr(cfg, "local_window"),
        )

    loss_slope = zero
    if getattr(cfg, "enable_slope_loss", True):
        loss_slope = slope_loss(
            teacher_chart["lambda"],
            teacher_chart["y"],
            student_chart["y"],
            weight=teacher_chart["weight"],
            mask=teacher_chart["mask"],
        )

    loss_total = (
        getattr(cfg, "lambda_task", 1.0) * loss_task
        + getattr(cfg, "lambda_y", 1.0) * loss_y
        + getattr(cfg, "lambda_angle", 0.5) * loss_angle
        + getattr(cfg, "lambda_slope", 0.25) * loss_slope
    )
    metrics = {
        "mode": "mercator",
        "loss_task": float(loss_task.detach().cpu()),
        "loss_y": float(loss_y.detach().cpu()),
        "loss_angle": float(loss_angle.detach().cpu()),
        "loss_slope": float(loss_slope.detach().cpu()),
        "loss_total": float(loss_total.detach().cpu()),
    }
    metrics.update(summarize_chart(teacher_chart, "teacher"))
    metrics.update(summarize_chart(student_chart, "student"))

    return {
        "loss_task": loss_task,
        "loss_y": loss_y,
        "loss_angle": loss_angle,
        "loss_slope": loss_slope,
        "loss_total": loss_total,
        "metrics": metrics,
    }


def _compute_linear_kd_losses(
    batch: Mapping[str, Any],
    teacher_out: Mapping[str, Any],
    student_out: Mapping[str, Any],
    modules: Mapping[str, Any],
    cfg: Any,
    loss_task: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    predictions, targets, mask = _compute_linear_features(
        teacher_out["hidden_states"],
        student_out["hidden_states"],
        modules["anchor_map"],
        modules["linear_projectors"],
        batch["attention_mask"],
        getattr(cfg, "feature_norm", "none"),
    )
    loss_linear = masked_feature_mse(predictions, targets, mask)
    loss_total = getattr(cfg, "lambda_task", 1.0) * loss_task + getattr(cfg, "lambda_linear", 1.0) * loss_linear
    metrics = {
        "mode": "linear_kd",
        "loss_task": float(loss_task.detach().cpu()),
        "loss_linear": float(loss_linear.detach().cpu()),
        "loss_total": float(loss_total.detach().cpu()),
    }
    return {
        "loss_task": loss_task,
        "loss_linear": loss_linear,
        "loss_total": loss_total,
        "metrics": metrics,
        "artifacts": {"pred_features": predictions, "target_features": targets, "mask": mask},
    }


def _compute_semiorth_kd_losses(
    batch: Mapping[str, Any],
    teacher_out: Mapping[str, Any],
    student_out: Mapping[str, Any],
    modules: Mapping[str, Any],
    cfg: Any,
    loss_task: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    predictions, targets, mask = _compute_linear_features(
        teacher_out["hidden_states"],
        student_out["hidden_states"],
        modules["anchor_map"],
        modules["semiorth_projectors"],
        batch["attention_mask"],
        getattr(cfg, "feature_norm", "none"),
    )
    loss_semiorth = masked_feature_mse(predictions, targets, mask)
    orth_errors = torch.stack([projector.orthogonality_error() for projector in modules["semiorth_projectors"]])
    orthogonality_error = orth_errors.mean()
    loss_total = (
        getattr(cfg, "lambda_task", 1.0) * loss_task
        + getattr(cfg, "lambda_semiorth", 1.0) * loss_semiorth
    )
    metrics = {
        "mode": "semi_orthogonal_kd",
        "loss_task": float(loss_task.detach().cpu()),
        "loss_semiorth": float(loss_semiorth.detach().cpu()),
        "orthogonality_error": float(orthogonality_error.detach().cpu()),
        "loss_total": float(loss_total.detach().cpu()),
    }
    return {
        "loss_task": loss_task,
        "loss_semiorth": loss_semiorth,
        "orthogonality_error": orthogonality_error,
        "loss_total": loss_total,
        "metrics": metrics,
        "artifacts": {"pred_features": predictions, "target_features": targets, "mask": mask},
    }


def _compute_reduced_procrustes_losses(
    batch: Mapping[str, Any],
    teacher_out: Mapping[str, Any],
    student_out: Mapping[str, Any],
    modules: Mapping[str, Any],
    cfg: Any,
    loss_task: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    attention_mask = batch["attention_mask"].bool()
    student_blocks = list(modules["anchor_map"].keys())
    teacher_blocks = [modules["anchor_map"][block] for block in student_blocks]

    pred_layers = []
    target_layers = []
    skipped_layers = 0
    rotation_errors = []
    for teacher_block, student_block, projector in zip(teacher_blocks, student_blocks, modules["procrustes_projectors"]):
        teacher_hidden = _resolve_hidden_state(teacher_out["hidden_states"], teacher_block)
        student_hidden = _resolve_hidden_state(student_out["hidden_states"], student_block)
        student_hidden = _normalize_feature_tensor(student_hidden.to(torch.float32), getattr(cfg, "feature_norm", "none"))

        result = projector(
            teacher_hidden,
            student_hidden,
            attention_mask,
            detach_rotation=getattr(cfg, "procrustes_detach_rotation", True),
            compute_dtype=_resolve_compute_dtype(getattr(cfg, "procrustes_compute_dtype", "fp32")),
        )
        pred = _normalize_feature_tensor(result["pred"], getattr(cfg, "feature_norm", "none"))
        pred_layers.append(pred)
        target_layers.append(student_hidden)
        skipped_layers += int(result["skipped"])

        rotation = result["rotation"].to(torch.float32)
        identity = torch.eye(rotation.size(0), device=rotation.device, dtype=rotation.dtype)
        rotation_errors.append(torch.linalg.matrix_norm(rotation.transpose(0, 1) @ rotation - identity))

    predictions = torch.stack(pred_layers, dim=1)
    targets = torch.stack(target_layers, dim=1)
    mask = attention_mask.unsqueeze(1).expand(-1, len(student_blocks), -1)
    loss_proc = masked_feature_mse(predictions, targets, mask)
    rotation_orth_error = torch.stack(rotation_errors).mean() if rotation_errors else loss_task.new_zeros(())
    loss_total = getattr(cfg, "lambda_task", 1.0) * loss_task + getattr(cfg, "lambda_proc", 1.0) * loss_proc
    metrics = {
        "mode": "reduced_procrustes_kd",
        "loss_task": float(loss_task.detach().cpu()),
        "loss_proc": float(loss_proc.detach().cpu()),
        "rotation_orth_error": float(rotation_orth_error.detach().cpu()),
        "procrustes_skipped_layers": float(skipped_layers),
        "loss_total": float(loss_total.detach().cpu()),
    }
    return {
        "loss_task": loss_task,
        "loss_proc": loss_proc,
        "rotation_orth_error": rotation_orth_error,
        "loss_total": loss_total,
        "metrics": metrics,
        "artifacts": {"pred_features": predictions, "target_features": targets, "mask": mask},
    }


def _compute_linear_features(
    teacher_hidden_list: Sequence[torch.Tensor],
    student_hidden_list: Sequence[torch.Tensor],
    anchor_map: Mapping[int, int],
    projectors: Sequence,
    attention_mask: torch.Tensor,
    feature_norm: str,
):
    student_blocks = list(anchor_map.keys())
    teacher_blocks = [anchor_map[block] for block in student_blocks]
    pred_layers = []
    target_layers = []
    for teacher_block, student_block, projector in zip(teacher_blocks, student_blocks, projectors):
        teacher_hidden = _resolve_hidden_state(teacher_hidden_list, teacher_block)
        student_hidden = _resolve_hidden_state(student_hidden_list, student_block).to(torch.float32)
        pred = projector(teacher_hidden)
        pred_layers.append(_normalize_feature_tensor(pred, feature_norm))
        target_layers.append(_normalize_feature_tensor(student_hidden, feature_norm))
    predictions = torch.stack(pred_layers, dim=1)
    targets = torch.stack(target_layers, dim=1)
    mask = attention_mask.bool().unsqueeze(1).expand(-1, len(student_blocks), -1)
    return predictions, targets, mask


def _resolve_hidden_state(hidden_list: Sequence[torch.Tensor], block_id: int) -> torch.Tensor:
    hidden_index = block_id + 1
    if 0 <= hidden_index < len(hidden_list):
        return hidden_list[hidden_index]
    raise IndexError(f"hidden_states[{hidden_index}] is out of range for a list of length {len(hidden_list)}.")


def _normalize_feature_tensor(tensor: torch.Tensor, feature_norm: str) -> torch.Tensor:
    feature_norm = feature_norm.lower()
    tensor = tensor.to(torch.float32)
    if feature_norm == "none":
        return tensor
    if feature_norm == "layernorm":
        return F.layer_norm(tensor, (tensor.size(-1),))
    if feature_norm == "l2":
        return F.normalize(tensor, dim=-1)
    raise ValueError(f"Unknown feature_norm: {feature_norm}")


def _normalize_mode(mode: str) -> str:
    normalized = mode.lower()
    if normalized not in VALID_MODES:
        raise ValueError(f"Unknown mode: {mode}")
    return normalized


def _resolve_task_loss(batch: Mapping[str, Any], student_out: Mapping[str, Any]) -> torch.Tensor:
    candidate = student_out.get("loss", batch.get("task_loss"))
    if candidate is None:
        raise ValueError("A task loss is required in student_out['loss'] or batch['task_loss'].")
    if not torch.is_tensor(candidate):
        candidate = torch.tensor(candidate, dtype=torch.float32)
    return candidate.to(torch.float32)


def _resolve_compute_dtype(dtype_name: str) -> torch.dtype:
    dtype_map = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if dtype_name.lower() not in dtype_map:
        raise ValueError(f"Unknown compute dtype: {dtype_name}")
    return dtype_map[dtype_name.lower()]


def _summarize_tensor(
    tensor: torch.Tensor,
    name: str,
    mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    detached = tensor.detach().float().cpu()
    if mask is not None:
        detached = detached[mask.detach().cpu().bool()]
    if detached.numel() == 0:
        return {f"{name}_min": 0.0, f"{name}_max": 0.0, f"{name}_mean": 0.0}
    return {
        f"{name}_min": float(detached.min()),
        f"{name}_max": float(detached.max()),
        f"{name}_mean": float(detached.mean()),
    }
