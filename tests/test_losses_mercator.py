import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loss_mercator import local_angle_loss, slope_loss, y_alignment_loss
from mercator_math import build_longitude


class MercatorLossesTest(unittest.TestCase):
    def test_losses_are_zero_for_identical_valid_charts(self) -> None:
        lam = build_longitude(5, device=torch.device("cpu"))
        y = torch.randn(2, 3, 5)
        mask = torch.tensor(
            [
                [[1, 1, 1, 1, 0]] * 3,
                [[1, 1, 1, 1, 1]] * 3,
            ],
            dtype=torch.bool,
        )
        weight = mask.to(torch.float32)

        loss_y = y_alignment_loss(y, y, weight=weight, mask=mask)
        loss_angle = local_angle_loss(lam, y, y, weight=weight, mask=mask, window=2)
        loss_slope = slope_loss(lam, y, y, weight=weight, mask=mask)

        self.assertTrue(torch.isclose(loss_y, torch.tensor(0.0), atol=1e-7))
        self.assertTrue(torch.isclose(loss_angle, torch.tensor(0.0), atol=1e-7))
        self.assertTrue(torch.isclose(loss_slope, torch.tensor(0.0), atol=1e-7))

    def test_pad_tokens_do_not_change_loss(self) -> None:
        teacher_y = torch.zeros(1, 1, 5)
        student_y = teacher_y.clone()
        student_y[..., 4] = 99.0
        mask = torch.tensor([[[1, 1, 1, 1, 0]]], dtype=torch.bool)
        weight = mask.to(torch.float32)

        loss = y_alignment_loss(teacher_y, student_y, weight=weight, mask=mask)
        self.assertTrue(torch.isclose(loss, torch.tensor(0.0), atol=1e-7))


if __name__ == "__main__":
    unittest.main()
