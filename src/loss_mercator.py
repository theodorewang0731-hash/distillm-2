from typing import Optional

import torch
import torch.nn.functional as F


def y_alignment_loss(
    teacher_y: torch.Tensor,
    student_y: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Weighted Mercator vertical alignment on valid tokens only."""

    diff_sq = (student_y.to(torch.float32) - teacher_y.to(torch.float32)).pow(2)
    effective_weight = _effective_weight(weight, mask, teacher_y)
    return _weighted_mean(diff_sq, effective_weight)


def local_angle_loss(
    lam: torch.Tensor,
    teacher_y: torch.Tensor,
    student_y: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    window: int = 4,
) -> torch.Tensor:
    """Conformality loss based on local angle preservation in chart space."""

    if window <= 0:
        raise ValueError("window must be positive.")

    valid_mask = _resolve_mask(mask, teacher_y)
    effective_weight = _effective_weight(weight, valid_mask, teacher_y)

    num_tokens = teacher_y.size(-1)
    total = teacher_y.new_zeros(())
    total_weight = teacher_y.new_zeros(())

    for center in range(num_tokens):
        neighbor_indices = [
            idx
            for idx in range(max(0, center - window), min(num_tokens, center + window + 1))
            if idx != center
        ]
        if len(neighbor_indices) < 2:
            continue

        center_weight = effective_weight[..., center]
        center_valid = valid_mask[..., center]
        for left_offset in range(len(neighbor_indices) - 1):
            for right_offset in range(left_offset + 1, len(neighbor_indices)):
                left_idx = neighbor_indices[left_offset]
                right_idx = neighbor_indices[right_offset]

                pair_valid = center_valid & valid_mask[..., left_idx] & valid_mask[..., right_idx]
                if not pair_valid.any():
                    continue

                teacher_left = _displacement_vector(lam, teacher_y, center, left_idx)
                teacher_right = _displacement_vector(lam, teacher_y, center, right_idx)
                student_left = _displacement_vector(lam, student_y, center, left_idx)
                student_right = _displacement_vector(lam, student_y, center, right_idx)

                teacher_cos = F.cosine_similarity(teacher_left, teacher_right, dim=-1, eps=1e-8)
                student_cos = F.cosine_similarity(student_left, student_right, dim=-1, eps=1e-8)
                pair_loss = (student_cos - teacher_cos).pow(2)
                pair_weight = center_weight * pair_valid.to(center_weight.dtype)

                total = total + (pair_loss * pair_weight).sum()
                total_weight = total_weight + pair_weight.sum()

    if total_weight.item() == 0:
        return teacher_y.new_zeros(())
    return total / total_weight


def slope_loss(
    lam: torch.Tensor,
    teacher_y: torch.Tensor,
    student_y: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Slope alignment on adjacent valid tokens only."""

    if teacher_y.size(-1) < 2:
        return teacher_y.new_zeros(())

    delta_lambda = _delta_lambda(lam)
    teacher_slope = (teacher_y[..., 1:] - teacher_y[..., :-1]) / delta_lambda
    student_slope = (student_y[..., 1:] - student_y[..., :-1]) / delta_lambda

    valid_mask = _resolve_mask(mask, teacher_y)
    pair_valid = valid_mask[..., 1:] & valid_mask[..., :-1]
    slope_weight = pair_valid.to(torch.float32)
    if weight is not None:
        slope_weight = slope_weight * weight[..., :-1].to(torch.float32)
    return _weighted_mean((student_slope - teacher_slope).pow(2), slope_weight)


def _effective_weight(
    weight: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    reference: torch.Tensor,
) -> torch.Tensor:
    valid_mask = _resolve_mask(mask, reference).to(torch.float32)
    if weight is None:
        return valid_mask
    return weight.to(torch.float32) * valid_mask


def _resolve_mask(mask: Optional[torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
    if mask is None:
        return torch.ones_like(reference, dtype=torch.bool)
    valid_mask = mask.to(device=reference.device).bool()
    while valid_mask.dim() < reference.dim():
        valid_mask = valid_mask.unsqueeze(1)
    return valid_mask.expand_as(reference)


def _weighted_mean(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    total_weight = weight.sum().clamp_min(1e-8)
    return (values.to(torch.float32) * weight.to(torch.float32)).sum() / total_weight


def _displacement_vector(lam: torch.Tensor, y: torch.Tensor, center: int, other: int) -> torch.Tensor:
    delta_lambda = _select_lambda_delta(lam, center, other, y)
    delta_y = y[..., other] - y[..., center]
    return torch.stack((delta_lambda, delta_y), dim=-1)


def _delta_lambda(lam: torch.Tensor) -> torch.Tensor:
    lam = lam.to(torch.float32)
    if lam.dim() == 1:
        return (lam[1:] - lam[:-1]).view(1, 1, -1)
    if lam.dim() == 2:
        return (lam[:, 1:] - lam[:, :-1]).unsqueeze(1)
    raise ValueError(f"lam must have shape [T] or [B, T], got {tuple(lam.shape)}.")


def _select_lambda_delta(lam: torch.Tensor, center: int, other: int, y: torch.Tensor) -> torch.Tensor:
    lam = lam.to(device=y.device, dtype=torch.float32)
    if lam.dim() == 1:
        return torch.full_like(y[..., center], lam[other] - lam[center], dtype=torch.float32)
    if lam.dim() == 2:
        delta = lam[:, other] - lam[:, center]
        return delta.unsqueeze(-1).expand_as(y[..., center])
    raise ValueError(f"lam must have shape [T] or [B, T], got {tuple(lam.shape)}.")
