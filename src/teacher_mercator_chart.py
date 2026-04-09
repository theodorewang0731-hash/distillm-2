from typing import Any, Dict, Mapping, Optional, Sequence

import torch

from layer_mapping import block_to_hidden_idx
from mercator_math import build_longitude, latitude_from_raw, mercator_secant_weight, mercator_y


def build_teacher_chart(
    hidden_list: Sequence[torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    anchor_map,
    cfg: Any,
) -> Dict[str, torch.Tensor]:
    """Build the teacher Mercator chart online from hidden states.

    `hidden_states[0]` is the embedding output, so every block id is converted
    to a hidden-state index explicitly before access.
    """

    teacher_blocks = _resolve_teacher_blocks(anchor_map)
    if not hidden_list:
        raise ValueError("hidden_list must be non-empty.")
    if not teacher_blocks:
        raise ValueError("anchor_map must resolve to at least one teacher block.")

    sample_hidden = _resolve_hidden_state(hidden_list, teacher_blocks[0]).to(torch.float32)
    batch_size, seq_len, _ = sample_hidden.shape
    valid_mask = _resolve_attention_mask(attention_mask, batch_size, seq_len, sample_hidden.device)
    longitude = _build_batched_longitude(valid_mask)

    phi_layers = []
    y_layers = []
    weight_layers = []
    for teacher_block in teacher_blocks:
        hidden_states = _resolve_hidden_state(hidden_list, teacher_block).to(torch.float32)
        phi = _build_teacher_latitude(hidden_states, valid_mask, cfg)
        y = mercator_y(phi)
        weight = mercator_secant_weight(phi, getattr(cfg, "secant_clip"), valid_mask)

        mask_float = valid_mask.to(torch.float32)
        phi_layers.append(phi * mask_float)
        y_layers.append(y * mask_float)
        weight_layers.append(weight * mask_float)

    stacked_mask = valid_mask.unsqueeze(1).expand(-1, len(teacher_blocks), -1)
    return {
        "phi": torch.stack(phi_layers, dim=1).to(torch.float32),
        "y": torch.stack(y_layers, dim=1).to(torch.float32),
        "lambda": longitude.to(torch.float32),
        "weight": torch.stack(weight_layers, dim=1).to(torch.float32),
        "mask": stacked_mask,
    }


def _build_teacher_latitude(hidden_states: torch.Tensor, valid_mask: torch.Tensor, cfg: Any) -> torch.Tensor:
    centered = hidden_states - _masked_mean(hidden_states, valid_mask, dim=1).unsqueeze(1)
    tangent = _sequence_tangent_direction(hidden_states, valid_mask)
    projected = (centered * tangent.unsqueeze(1)).sum(dim=-1, keepdim=True) * tangent.unsqueeze(1)
    orthogonal = centered - projected
    latitude_axis = _batch_first_pca_component(orthogonal, valid_mask)
    raw_latitude = (centered * latitude_axis.unsqueeze(1)).sum(dim=-1)
    raw_latitude = _fix_score_sign(raw_latitude, valid_mask)

    raw_mean = _masked_mean(raw_latitude, valid_mask, dim=1)
    raw_std = _masked_std(raw_latitude, valid_mask, dim=1)
    standardized = (raw_latitude - raw_mean.unsqueeze(1)) / raw_std.unsqueeze(1).clamp_min(1e-6)

    c_phi = _resolve_c_phi(cfg)
    return latitude_from_raw(standardized, getattr(cfg, "pole_eps"), c_phi).to(torch.float32)


def _resolve_teacher_blocks(anchor_map) -> Sequence[int]:
    if isinstance(anchor_map, Mapping):
        return [int(anchor_map[key]) for key in anchor_map]
    return [int(block_id) for block_id in anchor_map]


def _resolve_c_phi(cfg: Any) -> float:
    if hasattr(cfg, "c_phi"):
        return float(getattr(cfg, "c_phi"))
    if hasattr(cfg, "phi_temperature"):
        return float(getattr(cfg, "phi_temperature"))
    raise AttributeError("cfg must define c_phi or phi_temperature.")


def _resolve_hidden_state(hidden_list: Sequence[torch.Tensor], block_id: int) -> torch.Tensor:
    hidden_index = block_to_hidden_idx(block_id)
    if 0 <= hidden_index < len(hidden_list):
        return hidden_list[hidden_index]
    raise IndexError(
        f"Block id {block_id} resolves to hidden_states[{hidden_index}], "
        f"but hidden_list has length {len(hidden_list)}."
    )


def _resolve_attention_mask(
    attention_mask: Optional[torch.Tensor],
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    if attention_mask is None:
        return torch.ones(batch_size, seq_len, device=device, dtype=torch.bool)

    mask = attention_mask.to(device=device)
    if mask.shape != (batch_size, seq_len):
        raise ValueError(f"attention_mask must have shape {(batch_size, seq_len)}, got {tuple(mask.shape)}.")
    return mask.bool()


def _build_batched_longitude(valid_mask: torch.Tensor) -> torch.Tensor:
    batch_size, seq_len = valid_mask.shape
    longitude = torch.zeros(batch_size, seq_len, dtype=torch.float32, device=valid_mask.device)
    for batch_idx in range(batch_size):
        valid_positions = valid_mask[batch_idx].nonzero(as_tuple=False).squeeze(-1)
        valid_len = int(valid_positions.numel())
        if valid_len == 0:
            continue
        longitude[batch_idx, valid_positions] = build_longitude(valid_len, device=valid_mask.device)
    return longitude


def _sequence_tangent_direction(hidden_states: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    batch_size, _, hidden_dim = hidden_states.shape
    tangents = []
    for batch_idx in range(batch_size):
        valid_states = hidden_states[batch_idx, valid_mask[batch_idx]]
        if valid_states.size(0) < 2:
            tangents.append(_first_principal_component(valid_states, hidden_dim, hidden_states.device))
            continue

        diffs = valid_states[1:] - valid_states[:-1]
        tangent = diffs.sum(dim=0)
        if torch.linalg.norm(tangent) <= 1e-6:
            tangents.append(_first_principal_component(valid_states, hidden_dim, hidden_states.device))
        else:
            tangents.append(_safe_normalize(tangent.unsqueeze(0))[0])
    return torch.stack(tangents, dim=0)


def _batch_first_pca_component(hidden_states: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    batch_size, _, hidden_dim = hidden_states.shape
    components = []
    for batch_idx in range(batch_size):
        valid_states = hidden_states[batch_idx, valid_mask[batch_idx]]
        components.append(_first_principal_component(valid_states, hidden_dim, hidden_states.device))
    return torch.stack(components, dim=0)


def _first_principal_component(valid_states: torch.Tensor, hidden_dim: int, device: torch.device) -> torch.Tensor:
    if valid_states.numel() == 0:
        return _default_basis(1, hidden_dim, device)[0]
    if valid_states.size(0) == 1:
        return _safe_normalize(valid_states[:1])[0]

    centered = valid_states - valid_states.mean(dim=0, keepdim=True)
    if torch.allclose(centered, torch.zeros_like(centered), atol=1e-6):
        return _safe_normalize(valid_states[:1])[0]

    _, _, right_vectors = torch.linalg.svd(centered.to(torch.float32), full_matrices=False)
    return _safe_normalize(right_vectors[:1])[0]


def _fix_score_sign(raw_scores: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    fixed = raw_scores.clone()
    for batch_idx in range(raw_scores.size(0)):
        valid_scores = raw_scores[batch_idx, valid_mask[batch_idx]]
        if valid_scores.numel() < 2:
            continue
        token_index = torch.arange(valid_scores.numel(), device=valid_scores.device, dtype=torch.float32)
        score_centered = valid_scores - valid_scores.mean()
        index_centered = token_index - token_index.mean()
        denom = score_centered.norm() * index_centered.norm()
        if denom <= 1e-6:
            continue
        corr = torch.dot(score_centered, index_centered) / denom
        if corr < 0:
            fixed[batch_idx, valid_mask[batch_idx]] = -valid_scores
    return fixed


def _masked_mean(values: torch.Tensor, valid_mask: torch.Tensor, dim: int) -> torch.Tensor:
    mask = valid_mask.unsqueeze(-1) if values.dim() == valid_mask.dim() + 1 else valid_mask
    mask = mask.to(values.dtype)
    numerator = (values * mask).sum(dim=dim)
    denominator = mask.sum(dim=dim).clamp_min(1e-6)
    return numerator / denominator


def _masked_std(values: torch.Tensor, valid_mask: torch.Tensor, dim: int) -> torch.Tensor:
    mean = _masked_mean(values, valid_mask, dim=dim)
    centered = values - mean.unsqueeze(dim)
    mask = valid_mask.unsqueeze(-1) if values.dim() == valid_mask.dim() + 1 else valid_mask
    mask = mask.to(values.dtype)
    variance = (centered.pow(2) * mask).sum(dim=dim) / mask.sum(dim=dim).clamp_min(1.0)
    return variance.sqrt().clamp_min(1e-6)


def _safe_normalize(vectors: torch.Tensor) -> torch.Tensor:
    norms = torch.linalg.norm(vectors, dim=-1, keepdim=True)
    normalized = vectors / norms.clamp_min(1e-6)
    fallback = _default_basis(vectors.size(0), vectors.size(-1), vectors.device)
    use_fallback = norms.squeeze(-1) <= 1e-6
    if use_fallback.any():
        normalized = torch.where(use_fallback.unsqueeze(-1), fallback, normalized)
    return normalized.to(torch.float32)


def _default_basis(batch_size: int, hidden_dim: int, device: torch.device) -> torch.Tensor:
    basis = torch.zeros(batch_size, hidden_dim, device=device, dtype=torch.float32)
    basis[:, 0] = 1.0
    return basis
