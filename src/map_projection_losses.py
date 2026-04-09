from typing import Tuple

import torch
import torch.nn.functional as F


def _validate_hidden_inputs(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if student_hidden.shape != teacher_hidden.shape:
        raise ValueError(
            "Student and teacher hidden states must share the same shape after projection, "
            f"got {student_hidden.shape} and {teacher_hidden.shape}."
        )

    if student_hidden.ndim != 3:
        raise ValueError(
            "Hidden states must be rank-3 tensors shaped [batch, seq, hidden], "
            f"got rank {student_hidden.ndim}."
        )

    if attention_mask.shape != student_hidden.shape[:2]:
        raise ValueError(
            "Attention mask must match the hidden-state batch and sequence dimensions, "
            f"got {attention_mask.shape} and {student_hidden.shape[:2]}."
        )

    valid_mask = attention_mask.to(dtype=torch.bool)
    return student_hidden, teacher_hidden, valid_mask


def masked_mse_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    student_hidden, teacher_hidden, valid_mask = _validate_hidden_inputs(
        student_hidden, teacher_hidden, attention_mask
    )
    if not valid_mask.any():
        return student_hidden.new_zeros(())

    student_valid = student_hidden[valid_mask]
    teacher_valid = teacher_hidden[valid_mask]
    return F.mse_loss(student_valid, teacher_valid, reduction="mean")


def masked_cosine_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    student_hidden, teacher_hidden, valid_mask = _validate_hidden_inputs(
        student_hidden, teacher_hidden, attention_mask
    )
    if not valid_mask.any():
        return student_hidden.new_zeros(())

    student_valid = student_hidden[valid_mask]
    teacher_valid = teacher_hidden[valid_mask]
    cosine_similarity = F.cosine_similarity(student_valid, teacher_valid, dim=-1)
    return (1.0 - cosine_similarity).mean()
