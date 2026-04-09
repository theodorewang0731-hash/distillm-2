import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multi_projection_math import band_masses, equal_area_y, midpoint_center_index, soft_band_assignment, spherical_central_distance
from projection_plugin_plan import get_projection_plugin_plan


class ProjectionPluginPlanTest(unittest.TestCase):
    def test_v1_plan_keeps_only_mercator_main(self) -> None:
        plan = get_projection_plugin_plan("v1")
        self.assertEqual(plan.stage, "v1")
        self.assertEqual([plugin.name for plugin in plan.enabled_plugins], ["mercator_main"])

    def test_v2_plan_enables_all_projection_plugins(self) -> None:
        plan = get_projection_plugin_plan("v2")
        self.assertEqual(plan.stage, "v2")
        self.assertEqual(
            [plugin.name for plugin in plan.enabled_plugins],
            [
                "mercator_main",
                "equal_area_compensation",
                "band_mass_conservation",
                "equidistant_radial",
            ],
        )

    def test_multi_projection_math_helpers_are_finite(self) -> None:
        phi = torch.tensor([[[-0.5, 0.0, 0.5]]], dtype=torch.float32)
        lam = torch.tensor([-3.14159, 0.0, 3.14159], dtype=torch.float32).view(1, 1, 3)
        mask = torch.ones(1, 1, 3, dtype=torch.bool)

        y_area = equal_area_y(phi)
        assignments = soft_band_assignment(y_area, num_bands=5)
        masses = band_masses(assignments, mask)
        rho = spherical_central_distance(lam, phi, center_index=midpoint_center_index(3))

        self.assertTrue(torch.isfinite(y_area).all())
        self.assertTrue(torch.isfinite(assignments).all())
        self.assertTrue(torch.isfinite(masses).all())
        self.assertTrue(torch.isfinite(rho).all())


if __name__ == "__main__":
    unittest.main()
