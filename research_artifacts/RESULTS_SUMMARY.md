# HPC Results Summary

These configs are archival experiment records, not the active development pipeline.

This repository snapshot was synced from `/home/rpwang/distillm-2` on the HPC cluster, and then augmented with lightweight experiment metadata from `/home/rpwang/DistiLLM-2` and related GSM8K result directories.

## What Is Included Here

- The modified `distillm-2` codebase from HPC.
- Local helper scripts used during debugging and reproduction.
- Lightweight experiment configs under [research_artifacts/configs](./configs).
- Raw evaluation JSONL files for the final `v35` and `v36` comparisons under:
  - [research_artifacts/eval_reports_v35_final](./eval_reports_v35_final)
  - [research_artifacts/eval_reports_v36_final](./eval_reports_v36_final)
- A small GSM8K spot-check result under [research_artifacts/checks/gsm8k_check_result_v25.txt](./checks/gsm8k_check_result_v25.txt)

## What Is Not Included

- Large model checkpoints and optimizer states stored on HPC.
- Full generated model directories such as `/home/rpwang/gsm8k-DistiLLM-2-3B-student` and `/home/rpwang/Qwen2-1.5B-Distill-gsm8k-Final`.

Those full checkpoints were intentionally left off GitHub because they are too large for a normal source repository.

## Codebase Status On HPC

The synced code repository itself, `/home/rpwang/distillm-2`, contains custom patches and helper launch scripts, but its last recorded direct training launch failed in [run.log](../run.log) with a `SyntaxError` in `src/distillm_trainer.py`.

That means:

- The `distillm-2` code repo was actively modified and debugged.
- The successful experiment outputs were mostly written outside the repo, in dedicated result directories under `/home/rpwang`.

## Located Training Outputs

### Completed or fully saved

- `/home/rpwang/Qwen2-1.5B-SFT-Baseline`
  - `global_step=1404`
  - `max_steps=1404`
  - `num_train_epochs=3`
- `/home/rpwang/Qwen2-1.5B-Distill-gsm8k-Final`
  - `global_step=1404`
  - `max_steps=1404`
  - `num_train_epochs=3`
- `/home/rpwang/gsm8k-SFT-3B-student`
  - `global_step=702`
  - `max_steps=702`
  - `num_train_epochs=3`
- `/home/rpwang/gsm8k-DistiLLM-2-3B-student`
  - `global_step=1404`
  - `max_steps=1404`
  - `num_train_epochs=3`
- `/home/rpwang/DistiLLM-2/32B-3B-DistiLLM2-Paper-Repro/checkpoint-702`
  - `global_step=702`
  - `max_steps=702`
  - `num_train_epochs=3`
- `/home/rpwang/DistiLLM-2/gsm8k-DistiLLM-2-32B-3B-v2/checkpoint-702`
  - `global_step=702`
  - `max_steps=702`
  - `num_train_epochs=3`

### Partial or intermediate

- `/home/rpwang/DistiLLM-2/sft-32B-3B-baseline`
  - `global_step=600`
  - `max_steps=1404`
  - likely an intermediate baseline run rather than the final saved result

## Configs Found

These configs were copied into [research_artifacts/configs](./configs):

- `DistiLLM2-GSM8K-32B-to-3B.distillkit_config.yaml`
- `gsm8k-DistiLLM-2-32B-3B-v2.distillkit_config.yaml`
- `gsm8k-SFT-3B-student.distillkit_config.yaml`
- `gsm8k-DistiLLM-2-3B-student.distillkit_config.yaml`

Notable differences between the two 3B contrastive runs:

- `GSM8K-DistiLLM2-3B-Contrastive`
  - contrastive weight `0.5`
  - KL temperature `2.0`
  - gradient accumulation `8`
- `GSM8K-DistiLLM2-3B-v2`
  - contrastive weight `0.2`
  - KL temperature `1.0`
  - cross-entropy weight `1.0`
  - gradient accumulation `16`
  - learning rate `5e-6`

## Early GSM8K Spot Check

From [gsm8k_check_result_v25.txt](./checks/gsm8k_check_result_v25.txt):

- SFT baseline accuracy: `48.00%`
- DistiLLM-2 accuracy: `46.00%`
- delta: `-2.00%`

This looks like an earlier cache-based sanity check rather than the final evaluation pass.

## Final Evaluation Coverage

The final raw evaluation files show testing on more than GSM8K-related math data. The recorded benchmarks include:

- ARC-Challenge
- HellaSwag
- HumanEval
- SVAMP
- TruthfulQA

### Final comparison snapshot: v35

| Dataset | Samples | Student wins | Distill wins | Ties | Student acc | Distill acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge | 500 | 0 | 130 | 250 | 0.7860 | 0.7900 |
| HellaSwag | 500 | 0 | 29 | 450 | 0.0020 | 0.0020 |
| HumanEval | 164 | 0 | 40 | 82 | 0.0610 | 0.0549 |
| SVAMP | 1000 | 0 | 255 | 500 | 0.6710 | 0.7160 |
| TruthfulQA | 500 | 0 | 125 | 250 | 0.0400 | 0.0400 |

### Final comparison snapshot: v36

| Dataset | Samples | Student wins | Distill wins | Ties | Student acc | Distill acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge | 500 | 0 | 128 | 250 | 0.7860 | 0.7900 |
| HellaSwag | 432 | 0 | 114 | 216 | 0.0023 | 0.0023 |
| HumanEval | 164 | 0 | 29 | 82 | 0.0610 | 0.0549 |
| SVAMP | 1000 | 0 | 263 | 500 | 0.6710 | 0.7160 |
| TruthfulQA | 500 | 0 | 117 | 250 | 0.0400 | 0.0400 |

## Practical Takeaways

- There were multiple successful GSM8K-related student and distillation runs outside the main code repo.
- Final testing extended beyond GSM8K into general benchmarks and code generation.
- The `v35` and `v36` reports suggest the distilled model was stronger on `SVAMP` and slightly stronger on `ARC-Challenge`, while `HumanEval` did not improve in these final snapshots.
- The code repo and the experiment output directories were separated in practice, so both had to be checked to reconstruct the real project status.
