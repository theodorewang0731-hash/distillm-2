from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn

from layer_mapping import block_to_hidden_idx
from mercator_math import latitude_from_raw, mercator_y


class LatitudeHead(nn.Module):
    """Independent latitude head for one student anchor block."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.to(self.layer_norm.weight.dtype)
        normalized = self.layer_norm(hidden_states)
        return self.linear(normalized).squeeze(-1).to(torch.float32)


def build_latitude_heads(hidden_size: int, num_anchor_layers: int) -> nn.ModuleList:
    if hidden_size <= 0:
        raise ValueError("hidden_size must be positive.")
    if num_anchor_layers <= 0:
        raise ValueError("num_anchor_layers must be positive.")
    return nn.ModuleList(LatitudeHead(hidden_size) for _ in range(num_anchor_layers))


def predict_student_chart(
    hidden_list: Sequence[torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    latitude_heads: Sequence[nn.Module],
    cfg: Any,
) -> Dict[str, torch.Tensor]:
    """Predict student Mercator chart coordinates at the anchor blocks."""

    anchor_blocks = _resolve_anchor_blocks(cfg)
    if len(anchor_blocks) != len(latitude_heads):
        raise ValueError("latitude_heads must align one-to-one with student_anchor_blocks.")

    sample_hidden = _resolve_hidden_state(hidden_list, anchor_blocks[0])
    valid_mask = _resolve_attention_mask(attention_mask, sample_hidden.shape[:2], sample_hidden.device)
    c_phi = _resolve_c_phi(cfg)

    phi_outputs = []
    y_outputs = []
    raw_outputs = []
    mask_float = valid_mask.to(torch.float32)

    for anchor_block, head in zip(anchor_blocks, latitude_heads):
        hidden_states = _resolve_hidden_state(hidden_list, anchor_block)
        raw_latitude = head(hidden_states)
        phi = latitude_from_raw(raw_latitude, getattr(cfg, "pole_eps"), c_phi)
        y = mercator_y(phi)

        phi_outputs.append(phi * mask_float)
        y_outputs.append(y * mask_float)
        raw_outputs.append(raw_latitude * mask_float)

    return {
        "phi": torch.stack(phi_outputs, dim=1).to(torch.float32),
        "y": torch.stack(y_outputs, dim=1).to(torch.float32),
        "raw_u": torch.stack(raw_outputs, dim=1).to(torch.float32),
        "mask": valid_mask.unsqueeze(1).expand(-1, len(anchor_blocks), -1),
    }


def _resolve_hidden_state(hidden_list: Sequence[torch.Tensor], block_id: int) -> torch.Tensor:
    if not hidden_list:
        raise ValueError("hidden_list must be non-empty.")

    hidden_index = block_to_hidden_idx(block_id)
    if 0 <= hidden_index < len(hidden_list):
        return hidden_list[hidden_index]
    raise IndexError(
        f"Block id {block_id} resolves to hidden_states[{hidden_index}], "
        f"but hidden_list has length {len(hidden_list)}."
    )


def _resolve_attention_mask(
    attention_mask: Optional[torch.Tensor],
    shape: torch.Size,
    device: torch.device,
) -> torch.Tensor:
    batch_size, seq_len = shape
    if attention_mask is None:
        return torch.ones(batch_size, seq_len, device=device, dtype=torch.bool)
    mask = attention_mask.to(device=device)
    if mask.shape != (batch_size, seq_len):
        raise ValueError(f"attention_mask must have shape {(batch_size, seq_len)}, got {tuple(mask.shape)}.")
    return mask.bool()


def _resolve_anchor_blocks(cfg: Any):
    if hasattr(cfg, "student_anchor_blocks"):
        return list(getattr(cfg, "student_anchor_blocks"))
    if hasattr(cfg, "anchor_layers_student"):
        return list(getattr(cfg, "anchor_layers_student"))
    raise AttributeError("cfg must define student_anchor_blocks or anchor_layers_student.")


def _resolve_c_phi(cfg: Any) -> float:
    if hasattr(cfg, "c_phi"):
        return float(getattr(cfg, "c_phi"))
    if hasattr(cfg, "phi_temperature"):
        return float(getattr(cfg, "phi_temperature"))
    raise AttributeError("cfg must define c_phi or phi_temperature.")
