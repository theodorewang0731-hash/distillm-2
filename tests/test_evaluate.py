import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate import extract_gpqa_choice, extract_math_answer, normalize_math_answer, score_gpqa, score_math500


class EvaluateUtilsTest(unittest.TestCase):
    def test_extract_math_answer_prefers_boxed_answer(self) -> None:
        prediction = "We compute the result and obtain \\boxed{42}."
        self.assertEqual(extract_math_answer(prediction), "42")

    def test_normalize_math_answer_ignores_spacing_and_tex_wrappers(self) -> None:
        self.assertEqual(normalize_math_answer(r" \left( \frac{1}{2} \right) "), r"\frac{1}{2}")

    def test_score_math500_uses_normalized_exact_match(self) -> None:
        records = [{"prompt": "Q", "response": "42"}]
        predictions = ["Final answer: 42"]
        metrics = score_math500(records, predictions)
        self.assertEqual(metrics["correct"], 1)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)

    def test_extract_gpqa_choice_accepts_letter_or_choice_text(self) -> None:
        choices = {"A": "Mercator", "B": "Lambert", "C": "Azimuthal", "D": "Gnomonic"}
        self.assertEqual(extract_gpqa_choice("Answer: B", choices), "B")
        self.assertEqual(extract_gpqa_choice("The correct choice is Lambert.", choices), "B")

    def test_score_gpqa_uses_answer_key(self) -> None:
        records = [
            {
                "prompt": "Q",
                "response": "Lambert",
                "answer_key": "B",
                "choices": {"A": "Mercator", "B": "Lambert", "C": "Azimuthal", "D": "Gnomonic"},
            }
        ]
        predictions = ["B"]
        metrics = score_gpqa(records, predictions)
        self.assertEqual(metrics["correct"], 1)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
