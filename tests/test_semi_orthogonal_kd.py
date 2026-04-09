import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline_semi_orthogonal import SemiOrthProjector
from loss_baselines import masked_feature_mse


class SemiOrthogonalKDTest(unittest.TestCase):
    def test_q_transpose_q_is_close_to_identity(self) -> None:
        projector = SemiOrthProjector(teacher_dim=6, student_dim=4)
        qtq = projector.q.transpose(0, 1) @ projector.q
        identity = torch.eye(4)
        self.assertTrue(torch.allclose(qtq, identity, atol=1e-5))

    def test_retraction_reduces_orthogonality_error(self) -> None:
        projector = SemiOrthProjector(teacher_dim=6, student_dim=4)
        with torch.no_grad():
            projector.q.mul_(1.3)
        before = projector.orthogonality_error()
        projector.retract(method="qr")
        after = projector.orthogonality_error()
        self.assertLess(float(after.detach()), float(before.detach()))

    def test_loss_is_zero_when_projected_teacher_matches_student(self) -> None:
        projector = SemiOrthProjector(teacher_dim=6, student_dim=4)
        x = torch.randn(2, 5, 6)
        y = projector(x).detach()
        mask = torch.ones(2, 5, dtype=torch.bool)
        loss = masked_feature_mse(projector(x), y, mask)
        self.assertTrue(torch.isclose(loss, torch.tensor(0.0), atol=1e-7))


if __name__ == "__main__":
    unittest.main()
