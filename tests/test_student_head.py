import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from student_latitude_head import build_latitude_heads, predict_student_chart


class StudentLatitudeHeadTest(unittest.TestCase):
    def test_latitude_heads_are_independent_and_shapes_match(self) -> None:
        cfg = SimpleNamespace(student_anchor_blocks=[0, 2], pole_eps=0.05, c_phi=1.0)
        hidden_list = [torch.randn(2, 5, 8, requires_grad=True) for _ in range(4)]
        attention_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
        heads = build_latitude_heads(hidden_size=8, num_anchor_layers=2)

        chart = predict_student_chart(hidden_list, attention_mask, heads, cfg)
        self.assertEqual(chart["phi"].shape, (2, 2, 5))
        self.assertEqual(chart["y"].shape, (2, 2, 5))
        self.assertEqual(chart["raw_u"].shape, (2, 2, 5))
        self.assertTrue(torch.isfinite(chart["y"]).all())

        self.assertFalse(heads[0] is heads[1])
        loss = chart["y"].sum()
        loss.backward()
        for head in heads:
            for parameter in head.parameters():
                self.assertIsNotNone(parameter.grad)


if __name__ == "__main__":
    unittest.main()
