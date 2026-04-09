import torch
import torch.nn as nn


class SemiOrthProjector(nn.Module):
    """Semi-orthogonal projector with column-orthonormal constraint `Q^T Q = I`."""

    def __init__(self, teacher_dim: int, student_dim: int) -> None:
        super().__init__()
        if teacher_dim <= 0 or student_dim <= 0:
            raise ValueError("teacher_dim and student_dim must be positive.")
        if teacher_dim < student_dim:
            raise ValueError("Semi-orthogonal projector expects teacher_dim >= student_dim.")

        q_init = _random_semiorthogonal(teacher_dim, student_dim)
        self.q = nn.Parameter(q_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.to(self.q.dtype) @ self.q).to(torch.float32)

    @torch.no_grad()
    def retract(self, method: str = "qr") -> None:
        method = method.lower()
        q_data = self.q.data.to(torch.float32)
        if method == "qr":
            q_orth, _ = torch.linalg.qr(q_data, mode="reduced")
        elif method == "polar":
            u, _, v_t = torch.linalg.svd(q_data, full_matrices=False)
            q_orth = u @ v_t
        else:
            raise ValueError(f"Unknown retraction method: {method}")
        self.q.copy_(q_orth.to(self.q.dtype))

    def orthogonality_error(self) -> torch.Tensor:
        qtq = self.q.to(torch.float32).transpose(0, 1) @ self.q.to(torch.float32)
        identity = torch.eye(qtq.size(0), device=qtq.device, dtype=qtq.dtype)
        return torch.linalg.matrix_norm(qtq - identity)


def build_semiorth_projectors(teacher_dim: int, student_dim: int, count: int) -> nn.ModuleList:
    return nn.ModuleList(SemiOrthProjector(teacher_dim, student_dim) for _ in range(count))


@torch.no_grad()
def retract_all_q(projectors: nn.ModuleList, method: str = "qr") -> None:
    for projector in projectors:
        projector.retract(method=method)


def _random_semiorthogonal(teacher_dim: int, student_dim: int) -> torch.Tensor:
    seed = torch.randn(teacher_dim, student_dim, dtype=torch.float32)
    q, _ = torch.linalg.qr(seed, mode="reduced")
    return q
