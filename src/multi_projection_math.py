"""Mathematical helpers for the Mercator V2 (MPCCD) design scaffold.

This module is intentionally separate from the current Mercator v5 training path.
It provides pure geometric helpers for the future multi-projection Mercator V2 work.
"""

from __future__ import annotations

import math
from typing import Optional

import torch


def equal_area_y(phi: torch.Tensor) -> torch.Tensor:
    """Lambert cylindrical equal-area vertical coordinate."""

    return torch.sin(phi.to(torch.float32))


def build_equal_area_band_centers(num_bands: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Build uniformly spaced band centers on the equal-area axis [-1, 1]."""

    if num_bands <= 0:
        raise ValueError("num_bands must be positive.")
    return torch.linspace(-1.0, 1.0, steps=num_bands, dtype=torch.float32, device=device)


def soft_band_assignment(
    y_equal_area: torch.Tensor,
    num_bands: int,
    sigma: Optional[float] = None,
) -> torch.Tensor:
    """Compute soft assignment weights on equal-area latitude bands.

    Args:
        y_equal_area: Tensor[..., T] on the equal-area axis.
        num_bands: Number of bands.
        sigma: Optional Gaussian width. Defaults to half the uniform band spacing.

    Returns:
        Tensor[..., T, B] with assignments normalized over the last dimension.
    """

    y_fp32 = y_equal_area.to(torch.float32)
    centers = build_equal_area_band_centers(num_bands, device=y_fp32.device)
    if sigma is None:
        sigma = 1.0 if num_bands == 1 else (2.0 / (num_bands - 1)) / 2.0
    if sigma <= 0:
        raise ValueError("sigma must be positive.")

    diff = y_fp32.unsqueeze(-1) - centers.view(*([1] * y_fp32.dim()), num_bands)
    logits = -(diff.pow(2)) / (2.0 * sigma * sigma)
    return torch.softmax(logits, dim=-1)


def band_masses(assignments: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Aggregate token mass on equal-area bands.

    Args:
        assignments: Tensor[..., T, B].
        mask: Boolean-validity mask broadcastable to assignments[..., T].

    Returns:
        Tensor[..., B] of normalized band masses.
    """

    valid_mask = _expand_mask(mask, assignments[..., 0]).to(torch.float32)
    weighted = assignments.to(torch.float32) * valid_mask.unsqueeze(-1)
    denom = valid_mask.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return weighted.sum(dim=-2) / denom


def spherical_central_distance(
    lam: torch.Tensor,
    phi: torch.Tensor,
    center_index: int,
) -> torch.Tensor:
    """Great-circle distance to a chosen center token on the latent sphere."""

    lam_fp32 = lam.to(torch.float32)
    phi_fp32 = phi.to(torch.float32)
    center_lambda = _take_along_last(lam_fp32, center_index)
    center_phi = _take_along_last(phi_fp32, center_index)

    inner = (
        torch.sin(phi_fp32) * center_phi.sin()
        + torch.cos(phi_fp32) * center_phi.cos() * torch.cos(lam_fp32 - center_lambda)
    ).clamp(min=-1.0 + 1e-6, max=1.0 - 1e-6)
    return torch.arccos(inner)


def midpoint_center_index(valid_len: int) -> int:
    """Return the midpoint token index used by the equidistant branch."""

    if valid_len <= 0:
        raise ValueError("valid_len must be positive.")
    return (valid_len - 1) // 2


def _expand_mask(mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    expanded = mask.to(device=reference.device).bool()
    while expanded.dim() < reference.dim():
        expanded = expanded.unsqueeze(1)
    return expanded.expand_as(reference)


def _take_along_last(values: torch.Tensor, index: int) -> torch.Tensor:
    if index < 0 or index >= values.size(-1):
        raise IndexError(f"index {index} out of range for shape {tuple(values.shape)}")
    selected = values[..., index]
    return selected.unsqueeze(-1).expand_as(values)
