import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline_reduced_procrustes import ReducedProcrustesProjector, compute_procrustes_rotation
from loss_baselines import masked_feature_mse


class ReducedProcrustesKDTest(unittest.TestCase):
    def test_rotation_is_orthogonal(self) -> None:
        z = torch.randn(2, 5, 4)
        y = z.clone()
        mask = torch.ones(2, 5, dtype=torch.bool)
        rotation = compute_procrustes_rotation(z, y, mask)
        identity = torch.eye(4)
        self.assertTrue(torch.allclose(rotation.transpose(0, 1) @ rotation, identity, atol=1e-5))

    def test_loss_is_zero_when_projected_teacher_matches_student(self) -> None:
        projector = ReducedProcrustesProjector(teacher_dim=4, student_dim=4)
        x = torch.randn(2, 5, 4)
        z = projector(x, torch.zeros_like(x), torch.ones(2, 5, dtype=torch.bool))["projected"]
        mask = torch.ones(2, 5, dtype=torch.bool)
        result = projector(x, z, mask)
        loss = masked_feature_mse(result["pred"], z, mask)
        self.assertTrue(torch.isclose(loss, torch.tensor(0.0), atol=1e-6))

    def test_insufficient_valid_tokens_skips_safely(self) -> None:
        projector = ReducedProcrustesProjector(teacher_dim=4, student_dim=3)
        x = torch.randn(1, 4, 4)
        y = torch.randn(1, 4, 3)
        mask = torch.tensor([[1, 0, 0, 0]], dtype=torch.bool)
        result = projector(x, y, mask)
        self.assertTrue(result["skipped"])


if __name__ == "__main__":
    unittest.main()
