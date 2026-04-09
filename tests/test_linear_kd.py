import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline_linear import LinearProjector
from loss_baselines import masked_feature_mse


class LinearKDTest(unittest.TestCase):
    def test_linear_projector_output_shape(self) -> None:
        projector = LinearProjector(teacher_dim=6, student_dim=4, bias=False)
        x = torch.randn(2, 5, 6)
        y = projector(x)
        self.assertEqual(y.shape, (2, 5, 4))

    def test_linear_loss_is_zero_when_projection_matches_student(self) -> None:
        projector = LinearProjector(teacher_dim=4, student_dim=4, bias=False)
        with torch.no_grad():
            projector.weight.copy_(torch.eye(4))
        x = torch.randn(2, 5, 4)
        y = x.clone()
        mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        loss = masked_feature_mse(projector(x), y, mask)
        self.assertTrue(torch.isclose(loss, torch.tensor(0.0), atol=1e-7))


if __name__ == "__main__":
    unittest.main()
