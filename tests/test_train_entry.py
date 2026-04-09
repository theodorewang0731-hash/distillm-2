import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast


class TrainEntryTest(unittest.TestCase):
    def test_train_entry_runs_one_step_with_local_tiny_models(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            teacher_dir = tmpdir_path / "teacher"
            student_dir = tmpdir_path / "student"
            output_dir = tmpdir_path / "outputs"
            debug_dir = output_dir / "debug"

            self._create_local_model_bundle(teacher_dir)
            self._create_local_model_bundle(student_dir)

            cfg = {
                "mode": "mercator",
                "teacher_model_name": str(teacher_dir),
                "student_model_name": str(student_dir),
                "student_anchor_blocks": [0],
                "pole_eps": 0.05,
                "c_phi": 1.0,
                "local_window": 1,
                "secant_clip": 5.0,
                "feature_norm": "none",
                "semiorth_retraction": "qr",
                "procrustes_detach_rotation": True,
                "procrustes_compute_dtype": "fp32",
                "lambda_task": 1.0,
                "lambda_linear": 1.0,
                "lambda_semiorth": 1.0,
                "lambda_proc": 1.0,
                "lambda_y": 1.0,
                "lambda_angle": 0.5,
                "lambda_slope": 0.25,
                "enable_y_loss": True,
                "enable_angle_loss": True,
                "enable_slope_loss": True,
                "dtype_forward": "float32",
                "dtype_chart": "fp32",
                "device": "cpu",
                "seed": 7,
                "train_data_path": None,
                "dataset_name": None,
                "dataset_config_name": None,
                "train_split": "train",
                "text_field": "text",
                "prompt_field": "prompt",
                "target_field": "chosen",
                "max_length": 16,
                "batch_size": 1,
                "num_workers": 0,
                "shuffle": False,
                "learning_rate": 1e-3,
                "weight_decay": 0.0,
                "num_epochs": 1,
                "max_steps": 1,
                "gradient_accumulation_steps": 1,
                "max_grad_norm": 1.0,
                "log_every": 1,
                "debug_every": 1,
                "save_every": 0,
                "demo_texts": ["Mercator charts are local and geometric."],
                "output_dir": str(output_dir),
                "debug_dir": str(debug_dir),
                "save_debug_tensors": True,
            }

            cfg_path = tmpdir_path / "mercator_test.yaml"
            with cfg_path.open("w", encoding="utf-8") as handle:
                yaml.safe_dump(cfg, handle, sort_keys=False)

            result = subprocess.run(
                [sys.executable, "src/train.py", "--config", str(cfg_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue((output_dir / "train_log.jsonl").exists())
            self.assertTrue(any(debug_dir.glob("step_*.pt")))
            self.assertTrue(any(output_dir.glob("checkpoint-*")))

    def _create_local_model_bundle(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        vocab = {
            "<pad>": 0,
            "<unk>": 1,
            "<bos>": 2,
            "<eos>": 3,
            "Mercator": 4,
            "charts": 5,
            "are": 6,
            "local": 7,
            "and": 8,
            "geometric": 9,
            ".": 10,
        }

        tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        tokenizer.pre_tokenizer = Whitespace()
        fast_tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            unk_token="<unk>",
            pad_token="<pad>",
            bos_token="<bos>",
            eos_token="<eos>",
        )
        fast_tokenizer.save_pretrained(model_dir)

        config = GPT2Config(
            vocab_size=len(vocab),
            n_positions=32,
            n_ctx=32,
            n_embd=16,
            n_layer=1,
            n_head=2,
            bos_token_id=vocab["<bos>"],
            eos_token_id=vocab["<eos>"],
            pad_token_id=vocab["<pad>"],
        )
        GPT2LMHeadModel(config).save_pretrained(model_dir)


if __name__ == "__main__":
    unittest.main()
