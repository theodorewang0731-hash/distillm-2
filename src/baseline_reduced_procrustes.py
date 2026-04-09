import warnings

import torch
import torch.nn as nn

from baseline_semi_orthogonal import SemiOrthProjector


def compute_procrustes_rotation(z: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute the closed-form orthogonal rotation in fp32."""

    valid_mask = mask.to(device=z.device).bool().reshape(-1)
    z_valid = z.reshape(-1, z.size(-1))[valid_mask].to(torch.float32)
    y_valid = y.reshape(-1, y.size(-1))[valid_mask].to(torch.float32)
    if z_valid.numel() == 0:
        raise ValueError("compute_procrustes_rotation requires at least one valid token.")

    covariance = z_valid.transpose(0, 1) @ y_valid
    u, _, v_t = torch.linalg.svd(covariance, full_matrices=False)
    return u @ v_t


class ReducedProcrustesProjector(SemiOrthProjector):
    """Reduced Procrustes: semi-orthogonal projection followed by closed-form rotation."""

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
        detach_rotation: bool = True,
        compute_dtype: torch.dtype = torch.float32,
    ):
        z = super().forward(x).to(compute_dtype)
        y_target = y.to(compute_dtype)
        valid_count = int(mask.to(torch.bool).sum().item())
        student_dim = y_target.size(-1)

        if valid_count < student_dim:
            warnings.warn(
                "Skipping Reduced Procrustes rotation because the valid token count is smaller than student_dim.",
                RuntimeWarning,
            )
            rotation = torch.eye(student_dim, device=z.device, dtype=compute_dtype)
            pred = z
            skipped = True
        else:
            try:
                rotation = compute_procrustes_rotation(z, y_target, mask)
                if detach_rotation:
                    rotation = rotation.detach()
                pred = z @ rotation
                skipped = False
            except RuntimeError as exc:
                warnings.warn(f"Skipping Reduced Procrustes rotation due to SVD failure: {exc}", RuntimeWarning)
                rotation = torch.eye(student_dim, device=z.device, dtype=compute_dtype)
                pred = z
                skipped = True

        return {
            "projected": z.to(torch.float32),
            "rotation": rotation.to(torch.float32),
            "pred": pred.to(torch.float32),
            "skipped": skipped,
        }


def build_reduced_procrustes_projectors(teacher_dim: int, student_dim: int, count: int) -> nn.ModuleList:
    return nn.ModuleList(ReducedProcrustesProjector(teacher_dim, student_dim) for _ in range(count))
