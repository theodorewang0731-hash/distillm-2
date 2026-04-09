import math

import torch


def build_longitude(valid_len: int, device=None) -> torch.Tensor:
    """Build a fixed Mercator longitude axis.

    Args:
        valid_len: Valid token length `T_i`.
        device: Optional torch device.

    Returns:
        Tensor[T_i]: One-dimensional longitude coordinates spanning `[-pi, pi]`.
        For `T_i == 1`, returns a single zero longitude.
    """

    if valid_len <= 0:
        raise ValueError("valid_len must be positive.")

    if valid_len == 1:
        return torch.zeros(1, dtype=torch.float32, device=device)

    positions = torch.arange(valid_len, dtype=torch.float32, device=device)
    return math.pi * (2.0 * positions / (valid_len - 1) - 1.0)


def latitude_from_raw(u: torch.Tensor, pole_eps: float, c_phi: float) -> torch.Tensor:
    """Compress raw latitude logits into the valid Mercator latitude range.

    Args:
        u: Tensor[..., T] or equivalent raw latitude scores.
        pole_eps: Positive pole safety margin in radians.
        c_phi: Positive temperature used before `tanh`.

    Returns:
        Tensor with the same shape as `u`, bounded inside `(-pi/2 + pole_eps, pi/2 - pole_eps)`.
    """

    if pole_eps <= 0 or pole_eps >= math.pi / 2:
        raise ValueError("pole_eps must lie in (0, pi/2).")
    if c_phi <= 0:
        raise ValueError("c_phi must be positive.")

    max_latitude = (math.pi / 2) - pole_eps
    return max_latitude * torch.tanh(u / c_phi)


def mercator_y(phi: torch.Tensor) -> torch.Tensor:
    """Apply the fp32-stable Mercator vertical transform.

    Args:
        phi: Tensor[..., T] of latitude values in radians.

    Returns:
        Tensor with the same shape as `phi`, computed as `atanh(sin(phi))`.
    """

    phi_fp32 = phi.to(torch.float32)
    sin_phi = torch.sin(phi_fp32).clamp(min=-1.0 + 1e-6, max=1.0 - 1e-6)
    return torch.atanh(sin_phi)


def mercator_secant_weight(phi: torch.Tensor, clip: float, mask: torch.Tensor) -> torch.Tensor:
    """Compute clipped, normalized, detached Mercator secant weights.

    Args:
        phi: Tensor[..., T] of latitude values in radians.
        clip: Positive upper bound for the secant scale factor.
        mask: Boolean-validity mask broadcastable to `phi`.

    Returns:
        Tensor with the same shape as `phi`.
    """

    if clip <= 0:
        raise ValueError("clip must be positive.")

    valid_mask = _expand_mask(mask, phi).to(dtype=torch.float32, device=phi.device)
    phi_fp32 = phi.to(torch.float32)
    cosine = torch.cos(phi_fp32).clamp_min(1e-6)
    omega_raw = torch.clamp(1.0 / cosine, max=clip) * valid_mask
    mean_valid = omega_raw.sum(dim=-1, keepdim=True) / valid_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    omega = omega_raw / mean_valid.clamp_min(1e-6)
    return (omega * valid_mask).detach()


def _expand_mask(mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    expanded = mask.to(device=reference.device).bool()
    while expanded.dim() < reference.dim():
        expanded = expanded.unsqueeze(1)
    return expanded.expand_as(reference)
