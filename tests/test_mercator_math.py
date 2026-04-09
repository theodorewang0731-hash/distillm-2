import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mercator_math import latitude_from_raw, mercator_secant_weight, mercator_y


class MercatorMathTest(unittest.TestCase):
    def test_latitude_from_raw_stays_inside_safe_poles(self) -> None:
        raw = torch.tensor([-100.0, 0.0, 100.0])
        phi = latitude_from_raw(raw, pole_eps=0.05, c_phi=1.0)
        max_lat = (math.pi / 2) - 0.05
        self.assertTrue(torch.all(phi.abs() <= max_lat + 1e-6))

    def test_mercator_y_is_finite_and_monotonic(self) -> None:
        phi = torch.tensor([-0.5, 0.0, 0.5], requires_grad=True)
        y = mercator_y(phi)
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.isclose(mercator_y(torch.tensor([0.0]))[0], torch.tensor(0.0), atol=1e-6))
        self.assertTrue(bool(y[0] < y[1] < y[2]))

    def test_secant_weight_is_finite_clipped_and_detached(self) -> None:
        phi = torch.tensor([[-0.5, 0.0, 0.5]], requires_grad=True)
        mask = torch.tensor([[1, 1, 1]], dtype=torch.bool)
        weight = mercator_secant_weight(phi, clip=5.0, mask=mask)
        self.assertTrue(torch.isfinite(weight).all())
        self.assertLessEqual(float(weight.max()), 5.0 + 1e-6)
        self.assertFalse(weight.requires_grad)


if __name__ == "__main__":
    unittest.main()
