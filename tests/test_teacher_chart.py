import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from teacher_mercator_chart import build_teacher_chart


class TeacherChartTest(unittest.TestCase):
    def test_teacher_chart_outputs_are_finite_and_shaped(self) -> None:
        hidden_list = [torch.randn(2, 4, 8) for _ in range(5)]
        cfg = SimpleNamespace(pole_eps=0.05, c_phi=1.0, secant_clip=5.0)
        attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])

        chart = build_teacher_chart(hidden_list, attention_mask=attention_mask, anchor_map={0: 0, 2: 2}, cfg=cfg)

        self.assertEqual(chart["phi"].shape, (2, 2, 4))
        self.assertEqual(chart["y"].shape, (2, 2, 4))
        self.assertEqual(chart["weight"].shape, (2, 2, 4))
        self.assertEqual(chart["lambda"].shape, (2, 4))
        self.assertTrue(torch.isfinite(chart["phi"]).all())
        self.assertTrue(torch.isfinite(chart["y"]).all())
        self.assertTrue(torch.isfinite(chart["weight"]).all())
        self.assertTrue(torch.equal(chart["mask"], attention_mask.unsqueeze(1).expand(-1, 2, -1).bool()))

    def test_teacher_chart_zeroes_padding_positions(self) -> None:
        hidden_list = [torch.randn(1, 4, 6) for _ in range(4)]
        cfg = SimpleNamespace(pole_eps=0.05, c_phi=1.0, secant_clip=5.0)
        attention_mask = torch.tensor([[1, 1, 0, 0]])

        chart = build_teacher_chart(hidden_list, attention_mask=attention_mask, anchor_map={1: 1}, cfg=cfg)
        self.assertTrue(torch.equal(chart["weight"][0, 0, 2:], torch.zeros(2)))
        self.assertTrue(torch.equal(chart["phi"][0, 0, 2:], torch.zeros(2)))
        self.assertTrue(torch.equal(chart["y"][0, 0, 2:], torch.zeros(2)))

    def test_teacher_chart_sign_fix_makes_repeated_runs_consistent(self) -> None:
        base = torch.tensor(
            [
                [[0.0, 0.0], [1.0, 0.5], [2.0, 1.0], [3.0, 1.5]],
            ],
            dtype=torch.float32,
        )
        hidden_list = [torch.zeros_like(base), base, base * 1.5]
        cfg = SimpleNamespace(pole_eps=0.05, c_phi=1.0, secant_clip=5.0)
        attention_mask = torch.tensor([[1, 1, 1, 1]])

        chart_a = build_teacher_chart(hidden_list, attention_mask=attention_mask, anchor_map={0: 0}, cfg=cfg)
        chart_b = build_teacher_chart(hidden_list, attention_mask=attention_mask, anchor_map={0: 0}, cfg=cfg)

        self.assertTrue(torch.allclose(chart_a["phi"], chart_b["phi"], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
