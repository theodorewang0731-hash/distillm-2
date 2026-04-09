import torch
import torch.nn as nn


class LinearProjector(nn.Module):
    """Free linear map from teacher feature space to student feature space.

    The parameter is stored as `[d_t, d_s]` so the math matches `Y_hat = X W`.
    """

    def __init__(self, teacher_dim: int, student_dim: int, bias: bool = False) -> None:
        super().__init__()
        if teacher_dim <= 0 or student_dim <= 0:
            raise ValueError("teacher_dim and student_dim must be positive.")

        self.weight = nn.Parameter(torch.empty(teacher_dim, student_dim))
        nn.init.xavier_uniform_(self.weight)
        self.bias = nn.Parameter(torch.zeros(student_dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = x.to(self.weight.dtype) @ self.weight
        if self.bias is not None:
            projected = projected + self.bias
        return projected.to(torch.float32)


def build_linear_projectors(teacher_dim: int, student_dim: int, count: int) -> nn.ModuleList:
    return nn.ModuleList(LinearProjector(teacher_dim, student_dim, bias=False) for _ in range(count))
