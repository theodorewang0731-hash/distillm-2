import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from transformers import AutoModelForCausalLM

from train import (
    AutoConditionalGenerationModel,
    load_config,
    resolve_hidden_size,
    resolve_model_loader,
    resolve_num_hidden_layers,
)


class ConfigLoadingTest(unittest.TestCase):
    def test_qwen35_baseline_configs_load_with_expected_modes(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        expected = {
            "configs/sft_qwen35_9b_to_4b.yaml": "sft",
            "configs/linear_qwen35_9b_to_4b.yaml": "linear_kd",
            "configs/semiorth_qwen35_9b_to_4b.yaml": "semi_orthogonal_kd",
            "configs/procrustes_qwen35_9b_to_4b.yaml": "reduced_procrustes_kd",
            "configs/mercator_qwen35_9b_to_4b.yaml": "mercator",
        }
        for relative_path, expected_mode in expected.items():
            cfg = load_config(repo_root / relative_path)
            self.assertEqual(cfg.mode, expected_mode, msg=relative_path)

    def test_ministral_baseline_configs_load_with_expected_modes(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        expected = {
            "configs/sft_ministral3_14b_to_3b.yaml": "sft",
            "configs/linear_ministral3_14b_to_3b.yaml": "linear_kd",
            "configs/semiorth_ministral3_14b_to_3b.yaml": "semi_orthogonal_kd",
            "configs/procrustes_ministral3_14b_to_3b.yaml": "reduced_procrustes_kd",
            "configs/mercator_ministral3_14b_to_3b.yaml": "mercator",
        }
        for relative_path, expected_mode in expected.items():
            cfg = load_config(repo_root / relative_path)
            self.assertEqual(cfg.mode, expected_mode, msg=relative_path)

    def test_resolve_helpers_support_text_tower_config_fields(self) -> None:
        class DummyConfig:
            text_num_hidden_layers = 32
            text_hidden_size = 4096

        self.assertEqual(resolve_num_hidden_layers(DummyConfig()), 32)
        self.assertEqual(resolve_hidden_size(DummyConfig()), 4096)

    def test_model_loader_uses_image_text_loader_for_qwen35_conditional_generation(self) -> None:
        class DummyConfig:
            model_type = "qwen3_5"
            architectures = ["Qwen3_5ForConditionalGeneration"]

        with patch("train.AutoConfig.from_pretrained", return_value=DummyConfig()):
            loader = resolve_model_loader("/fake/model", trust_remote_code=True)
        self.assertIs(loader, AutoConditionalGenerationModel)

    def test_model_loader_uses_image_text_loader_for_ministral_conditional_generation(self) -> None:
        class DummyConfig:
            model_type = "mistral3"
            architectures = ["Mistral3ForConditionalGeneration"]

        with patch("train.AutoConfig.from_pretrained", return_value=DummyConfig()):
            loader = resolve_model_loader("/fake/model", trust_remote_code=True)
        self.assertIs(loader, AutoConditionalGenerationModel)

    def test_model_loader_uses_causal_lm_for_standard_causal_architectures(self) -> None:
        class DummyConfig:
            model_type = "qwen2"
            architectures = ["GPT2LMHeadModel"]

        with patch("train.AutoConfig.from_pretrained", return_value=DummyConfig()):
            loader = resolve_model_loader("/fake/model", trust_remote_code=False)
        self.assertIs(loader, AutoModelForCausalLM)


if __name__ == "__main__":
    unittest.main()
