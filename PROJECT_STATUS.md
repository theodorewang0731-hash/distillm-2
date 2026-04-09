# Project Status

Local Mercator experimental pipeline: `src/train.py`
Legacy DistiLLM pipeline retained in repo: `src/run_distillm.py`

## Current Branch

- Local working branch: `dev/map-projection-v1`
- HPC mirror used for validation: `/home/rpwang/distillm-2-map-projection-v1`
- distillm2 legacy env retained for rollback: `/home/rpwang/miniconda3/envs/distillm2`
- distillm2 upgraded mainline env for Qwen3.5 work: `/home/rpwang/miniconda3/envs/distillm2_mainline`

## Canonical Configs

- `training_configs/baseline_sft.yaml`: student-only SFT baseline
- `training_configs/baseline_distillm2.yaml`: original DistiLLM-2 baseline without map projection
- `training_configs/distillm2_map_v1.yaml`: DistiLLM-2 plus token-level map projection

## Current Module Boundaries

- `src/run_distillm.py`: active DistiLLM training entry
- `src/distillm_trainer.py`: DistiLLM-2 loss computation and trainer integration
- `src/map_projection.py`: projector and alignment module
- `src/map_projection_losses.py`: masked alignment losses only

## Pure Mercator v5 Framework

- `configs/mercator.yaml`: default config for `Qwen3.5-9B -> Qwen3.5-4B`
- `configs/mercator_qwen35_9b_to_4b.yaml`: explicit Qwen3.5 main-line config
- `configs/mercator_ministral3_14b_to_3b.yaml`: explicit Ministral-3 secondary validation-line config
- `configs/sft_qwen35_9b_to_4b.yaml`: formal Qwen3.5 SFT baseline config
- `configs/linear_qwen35_9b_to_4b.yaml`: formal Qwen3.5 linear KD baseline config
- `configs/semiorth_qwen35_9b_to_4b.yaml`: formal Qwen3.5 semi-orthogonal baseline config
- `configs/procrustes_qwen35_9b_to_4b.yaml`: formal Qwen3.5 reduced Procrustes baseline config
- `configs/sft_ministral3_14b_to_3b.yaml`: formal Ministral-3 SFT baseline config
- `configs/linear_ministral3_14b_to_3b.yaml`: formal Ministral-3 linear KD baseline config
- `configs/semiorth_ministral3_14b_to_3b.yaml`: formal Ministral-3 semi-orthogonal baseline config
- `configs/procrustes_ministral3_14b_to_3b.yaml`: formal Ministral-3 reduced Procrustes baseline config
- `src/mercator_math.py`: core Mercator math utilities
- `src/layer_mapping.py`: monotonic student-to-teacher layer mapping
- `src/teacher_mercator_chart.py`: teacher chart construction
- `src/student_latitude_head.py`: student latitude heads and chart prediction
- `src/baseline_linear.py`: free linear feature projector baseline
- `src/baseline_semi_orthogonal.py`: semi-orthogonal projector baseline with retraction
- `src/baseline_reduced_procrustes.py`: reduced Procrustes baseline
- `src/loss_baselines.py`: shared masked feature MSE for feature-space baselines
- `src/loss_mercator.py`: Mercator structural losses
- `src/data_pipeline.py`: normalized dataset schema, JSONL loading, and train-set mixing helpers
- `src/trainer.py`: five-mode loss routing, metrics, and debug saving helpers
- `src/train.py`: standalone five-mode training entry
- `scripts/prepare_openthoughts.py`: main-train dataset preparation
- `scripts/prepare_openmath_subset.py`: math augmentation subset preparation
- `scripts/prepare_eval_sets.py`: held-out MATH-500 and GPQA preparation
- `scripts/evaluate.py`: standalone held-out evaluation entry for prepared JSONL eval sets
- `train_env.yaml`: canonical distillm2 mainline environment spec for the Qwen3.5 upgrade line
- `scripts/activate_distillm2_mainline.sh`: canonical environment activation wrapper for the upgraded mainline
- `scripts/run_distillm2_mainline.sh`: canonical training entry wrapper for the upgraded mainline
- `scripts/slurm_distillm2_mainline_qwen35.sh`: canonical Slurm launch template for the upgraded Qwen3.5 line
- `tests/`: unittest coverage for the new path

## Canonical Mercator Docs

- `docs/mercator_structural_distillation.md`: mathematical method definition for MSD
- `docs/codex_execution_model_mercator.md`: canonical execution model for Codex implementation work
- `docs/multi_projection_compensation_chart_distillation.md`: local `Mercator V2 (MPCCD)` method design and plugin staging note
- `codex_operational_doc_mercator_distillation.docx`: original source artifact for the execution model
- `codex_operational_doc_mercator_distillation_v5.docx`: current upgrade reference for the five-mode framework

## Script Risk Notes

- Root directory currently contains 11 shell scripts.
- `final_success_run.sh`, `restore_full_trainer.sh`, `fix_env_and_run.sh`, and `restore_and_run.sh` can overwrite `src/distillm_trainer.py`.
- DistillKit configs under `research_artifacts/configs/` are archival records, not the active development line.

## Validation Status

- Local syntax checks passed for `run_distillm.py`, `distillm_trainer.py`, `map_projection.py`, and `map_projection_losses.py`.
- HPC synthetic smoke tests passed for map projection V1 in a pinned environment.
- Real-data HPC smoke was submitted once for queue validation and then cancelled because the current task focus shifted to project organization.
- Local syntax checks passed for the new Pure Mercator v5 modules.
- `python -m unittest discover -s tests` passed for the v5 path with 25 tests.
- Local end-to-end smoke passed for `src/train.py` with temporary tiny local teacher/student models.
- Local config and loader-dispatch tests passed for the active `Qwen3.5` and `Ministral-3` model-line assumptions.
- Local dataset-prep smoke passed for `prepare_eval_sets.py`, producing `MATH-500` and `GPQA` normalized JSONL outputs.
- Local syntax checks passed for `scripts/evaluate.py`.
- HPC upgraded mainline environment resolves `Qwen3.5-9B` and `Qwen3.5-4B` through the conditional-generation loader path.
- HPC `test_config_loading.py` passed under the upgraded Qwen3.5 mainline environment.

## Mercator V2 (MPCCD) Local Scaffold

- `src/multi_projection_math.py`: local math helpers for equal-area, band-mass, and equidistant branches
- `src/projection_plugin_plan.py`: plugin-style V1/V2 staging plan
- `configs/mpccd_v2_template.yaml`: local `Mercator V2 (MPCCD)` activation template
- `tests/test_projection_plugin_plan.py`: local scaffold sanity checks

Important boundary:

- This scaffold is local only.
- It does not change the current trainer route.
- `V1` remains `Mercator v5 + existing baselines`.
- `V2` is the future `Mercator V2 (MPCCD)` upgrade stage for the main method.

## Next Focus

- Organize repository content around one active training line.
- Freeze the mathematical definition of `Mercator Structural Distillation (MSD)` as the next method target.
- Adopt the Codex execution model for Pure Mercator work as the main implementation contract going forward.
- Keep the new five-mode framework (`sft`, `linear_kd`, `semi_orthogonal_kd`, `reduced_procrustes_kd`, `mercator`) as the canonical comparison harness for MSD experiments.
- Use the formal Qwen3.5 baseline configs as the default first-round baseline set.
- Use `Qwen3.5-9B -> Qwen3.5-4B` as the upgraded distillm2 mainline model line.
- Use `Ministral-3-14B-Reasoning-2512 -> Ministral-3-3B-Reasoning-2512` as the secondary validation line.
- Treat older `Qwen2.5` and `Llama-3.1` configs as archival references unless they are explicitly reactivated.
- Keep the legacy `distillm2` env only as a rollback path; use the Qwen3.5 mainline scripts as the canonical runtime entry going forward.
- Keep current V1 runnable as the reference main line until the second Mercator version is intentionally enabled.
- Preserve interface extensibility, but do not mix OT, manifold, hyperbolic, or routed multi-teacher ideas into the first MSD implementation.
- Keep `Mercator V2 (MPCCD)` as a staged second-version upgrade so V1 and V2 results remain cleanly separated.
