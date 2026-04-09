import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mercator_math import build_longitude


class BuildLongitudeTest(unittest.TestCase):
    def test_build_longitude_has_expected_shape_and_range(self) -> None:
        lam = build_longitude(5, device=torch.device("cpu"))
        self.assertEqual(lam.shape, (5,))
        self.assertTrue(torch.isclose(lam[0], torch.tensor(-math.pi), atol=1e-6))
        self.assertTrue(torch.isclose(lam[-1], torch.tensor(math.pi), atol=1e-6))
        self.assertTrue(torch.all(lam[1:] > lam[:-1]))

    def test_build_longitude_handles_singleton_sequence(self) -> None:
        lam = build_longitude(1, device=torch.device("cpu"))
        self.assertEqual(lam.shape, (1,))
        self.assertTrue(torch.equal(lam, torch.zeros(1)))


if __name__ == "__main__":
    unittest.main()
