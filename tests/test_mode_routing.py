import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline_linear import build_linear_projectors
from baseline_reduced_procrustes import build_reduced_procrustes_projectors
from baseline_semi_orthogonal import build_semiorth_projectors
from student_latitude_head import build_latitude_heads
from trainer import compute_total_loss


class ModeRoutingTest(unittest.TestCase):
    def test_all_modes_route_and_emit_expected_loss_fields(self) -> None:
        teacher_hidden = [torch.randn(2, 5, 6), torch.randn(2, 5, 6)]
        student_hidden = [torch.randn(2, 5, 4), torch.randn(2, 5, 4)]
        batch = {"attention_mask": torch.ones(2, 5, dtype=torch.long)}
        base_cfg = dict(
            student_anchor_blocks=[0],
            pole_eps=0.05,
            c_phi=1.0,
            secant_clip=5.0,
            local_window=2,
            lambda_task=1.0,
            lambda_linear=1.0,
            lambda_semiorth=1.0,
            lambda_proc=1.0,
            lambda_y=1.0,
            lambda_angle=0.5,
            lambda_slope=0.25,
            feature_norm="none",
            procrustes_detach_rotation=True,
            procrustes_compute_dtype="fp32",
        )

        shared_teacher = {"hidden_states": teacher_hidden}
        shared_student = {"hidden_states": student_hidden, "loss": torch.tensor(1.0)}
        anchor_map = {0: 0}

        sft = compute_total_loss("sft", batch, shared_teacher, shared_student, {"anchor_map": anchor_map}, SimpleNamespace(**base_cfg))
        self.assertIn("loss_total", sft)
        self.assertNotIn("loss_linear", sft)

        linear = compute_total_loss(
            "linear_kd",
            batch,
            shared_teacher,
            shared_student,
            {"anchor_map": anchor_map, "linear_projectors": build_linear_projectors(6, 4, 1)},
            SimpleNamespace(**base_cfg),
        )
        self.assertIn("loss_linear", linear)
        self.assertNotIn("loss_y", linear)

        semiorth = compute_total_loss(
            "semi_orthogonal_kd",
            batch,
            shared_teacher,
            shared_student,
            {"anchor_map": anchor_map, "semiorth_projectors": build_semiorth_projectors(6, 4, 1)},
            SimpleNamespace(**base_cfg),
        )
        self.assertIn("loss_semiorth", semiorth)
        self.assertIn("orthogonality_error", semiorth)

        procrustes = compute_total_loss(
            "reduced_procrustes_kd",
            batch,
            shared_teacher,
            shared_student,
            {"anchor_map": anchor_map, "procrustes_projectors": build_reduced_procrustes_projectors(6, 4, 1)},
            SimpleNamespace(**base_cfg),
        )
        self.assertIn("loss_proc", procrustes)
        self.assertIn("rotation_orth_error", procrustes)

        mercator = compute_total_loss(
            "mercator",
            batch,
            {"hidden_states": [torch.randn(2, 5, 4), torch.randn(2, 5, 4)]},
            {"hidden_states": [torch.randn(2, 5, 4), torch.randn(2, 5, 4)], "loss": torch.tensor(1.0)},
            {"anchor_map": anchor_map, "latitude_heads": build_latitude_heads(4, 1)},
            SimpleNamespace(**base_cfg),
        )
        self.assertIn("loss_y", mercator)
        self.assertIn("loss_angle", mercator)
        self.assertIn("loss_slope", mercator)


if __name__ == "__main__":
    unittest.main()
