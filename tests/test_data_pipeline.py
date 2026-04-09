import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_pipeline import (
    load_prepared_training_dataset,
    normalize_gpqa_row,
    normalize_openthoughts_row,
    normalize_openmath_row,
)


class DataPipelineTest(unittest.TestCase):
    def test_normalize_openthoughts_row_extracts_prompt_and_response(self) -> None:
        row = {
            "system": "Think carefully.",
            "conversations": [
                {"from": "user", "value": "What is 2 + 2?"},
                {"from": "assistant", "value": "It is 4."},
            ],
        }
        record = normalize_openthoughts_row(row)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertIn("System: Think carefully.", record["prompt"])
        self.assertIn("User: What is 2 + 2?", record["prompt"])
        self.assertEqual(record["response"], "It is 4.")

    def test_normalize_openmath_row_uses_problem_and_solution(self) -> None:
        row = {
            "problem": "Solve x + 1 = 2.",
            "generated_solution": "Subtract 1 from both sides, so x = 1.",
            "problem_type": "algebra",
        }
        record = normalize_openmath_row(row, "cot")
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(record["prompt"], "Solve x + 1 = 2.")
        self.assertEqual(record["response"], "Subtract 1 from both sides, so x = 1.")
        self.assertEqual(record["task_type"], "algebra")

    def test_normalize_gpqa_row_is_deterministic(self) -> None:
        row = {
            "Question": "Which option is correct?",
            "Correct Answer": "Correct",
            "Incorrect Answer 1": "Wrong 1",
            "Incorrect Answer 2": "Wrong 2",
            "Incorrect Answer 3": "Wrong 3",
            "Record ID": "abc123",
            "High-level domain": "science",
        }
        record_a = normalize_gpqa_row(row, 42, 0)
        record_b = normalize_gpqa_row(row, 42, 0)
        self.assertEqual(record_a, record_b)
        assert record_a is not None
        self.assertIn("Choices:", record_a["prompt"])
        self.assertEqual(record_a["response"], "Correct")

    def test_load_prepared_training_dataset_applies_mix_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            main_dir = root / "main"
            math_dir = root / "math"
            main_dir.mkdir()
            math_dir.mkdir()

            with (main_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
                for idx in range(10):
                    handle.write(
                        json.dumps(
                            {
                                "prompt": f"main prompt {idx}",
                                "response": f"main response {idx}",
                                "source": "main",
                                "task_type": "reasoning",
                            }
                        )
                        + "\n"
                    )

            with (math_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
                for idx in range(10):
                    handle.write(
                        json.dumps(
                            {
                                "prompt": f"math prompt {idx}",
                                "response": f"math response {idx}",
                                "source": "math",
                                "task_type": "math",
                            }
                        )
                        + "\n"
                    )

            dataset = load_prepared_training_dataset(
                main_dir,
                math_dir,
                seed=7,
                main_ratio=1.0,
                math_aug_ratio=0.5,
                split="train",
            )
            self.assertEqual(len(dataset), 15)


if __name__ == "__main__":
    unittest.main()
