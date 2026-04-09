import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from layer_mapping import block_to_hidden_idx, map_layers


class LayerMappingTest(unittest.TestCase):
    def test_monotonic_depth_mapping_matches_formula(self) -> None:
        mapped = map_layers(num_teacher_blocks=8, num_student_blocks=4, student_anchor_blocks=[0, 1, 2, 3])
        self.assertEqual(mapped, {0: 0, 1: 2, 2: 5, 3: 7})

    def test_single_student_block_maps_to_teacher_last_block(self) -> None:
        mapped = map_layers(num_teacher_blocks=12, num_student_blocks=1, student_anchor_blocks=[0])
        self.assertEqual(mapped, {0: 11})

    def test_block_to_hidden_idx_accounts_for_embedding_slot(self) -> None:
        self.assertEqual(block_to_hidden_idx(0), 1)
        self.assertEqual(block_to_hidden_idx(5), 6)


if __name__ == "__main__":
    unittest.main()
