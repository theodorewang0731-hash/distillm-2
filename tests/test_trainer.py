import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trainer import compute_losses


class TrainerLossAssemblyTest(unittest.TestCase):
    def test_compute_losses_respects_disable_flags(self) -> None:
        cfg = SimpleNamespace(
            lambda_task=1.0,
            lambda_y=1.0,
            lambda_angle=0.5,
            lambda_slope=0.25,
            local_window=2,
            enable_y_loss=False,
            enable_angle_loss=False,
            enable_slope_loss=False,
        )
        chart = {
            "phi": torch.randn(2, 2, 5),
            "y": torch.randn(2, 2, 5),
            "lambda": torch.linspace(-3.14, 3.14, 5),
            "weight": torch.ones(2, 2, 5),
            "mask": torch.ones(2, 2, 5, dtype=torch.bool),
        }

        out = compute_losses(
            batch={},
            teacher_out={"chart": chart},
            student_out={"chart": chart, "loss": torch.tensor(2.0)},
            cfg=cfg,
        )

        self.assertTrue(torch.isclose(out["loss_task"], torch.tensor(2.0)))
        self.assertTrue(torch.isclose(out["loss_y"], torch.tensor(0.0)))
        self.assertTrue(torch.isclose(out["loss_angle"], torch.tensor(0.0)))
        self.assertTrue(torch.isclose(out["loss_slope"], torch.tensor(0.0)))
        self.assertTrue(torch.isclose(out["loss_total"], torch.tensor(2.0)))


if __name__ == "__main__":
    unittest.main()
