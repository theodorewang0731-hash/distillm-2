# Project Organization

## Active Development Line

- Local Mercator training entry: `src/train.py`
- Local Mercator trainer integration: `src/trainer.py`
- Legacy DistiLLM entry retained in repo: `src/run_distillm.py`
- Legacy DistiLLM trainer retained in repo: `src/distillm_trainer.py`

## distillm2 Mainline Upgrade

- `train_env.yaml`
  Purpose: canonical environment spec for the upgraded Qwen3.5 distillm2 main line.
- `scripts/activate_distillm2_mainline.sh`
  Purpose: canonical activation wrapper for the upgraded mainline environment.
- `scripts/run_distillm2_mainline.sh`
  Purpose: canonical training wrapper for the upgraded Qwen3.5 main line.
- `scripts/slurm_distillm2_mainline_qwen35.sh`
  Purpose: canonical Slurm template for the upgraded Qwen3.5 main line.
- Legacy rollback env: `/home/rpwang/miniconda3/envs/distillm2`
- Upgraded mainline env on HPC: `/home/rpwang/miniconda3/envs/distillm2_mainline`

## Pure Mercator v5 Framework

- `configs/mercator.yaml`
  Purpose: default config for the Qwen3.5 Pure Mercator main line.
- `configs/mercator_qwen35_9b_to_4b.yaml`
  Purpose: explicit Qwen3.5 main-line config.
- `configs/mercator_ministral3_14b_to_3b.yaml`
  Purpose: explicit Ministral-3 secondary validation-line config.
- `configs/sft_qwen35_9b_to_4b.yaml`
  Purpose: formal Qwen3.5 SFT baseline config.
- `configs/linear_qwen35_9b_to_4b.yaml`
  Purpose: formal Qwen3.5 linear KD baseline config.
- `configs/semiorth_qwen35_9b_to_4b.yaml`
  Purpose: formal Qwen3.5 semi-orthogonal KD baseline config.
- `configs/procrustes_qwen35_9b_to_4b.yaml`
  Purpose: formal Qwen3.5 reduced Procrustes KD baseline config.
- `src/mercator_math.py`
  Purpose: fixed Mercator math helpers.
- `src/layer_mapping.py`
  Purpose: monotonic anchor-layer mapping.
- `src/teacher_mercator_chart.py`
  Purpose: teacher chart construction from hidden states.
- `src/student_latitude_head.py`
  Purpose: student latitude heads and chart prediction.
- `src/baseline_linear.py`
  Purpose: free linear feature projector baseline.
- `src/baseline_semi_orthogonal.py`
  Purpose: semi-orthogonal feature projector baseline with retraction.
- `src/baseline_reduced_procrustes.py`
  Purpose: reduced Procrustes feature projector baseline.
- `src/loss_baselines.py`
  Purpose: shared masked MSE for all feature-space baselines.
- `src/loss_mercator.py`
  Purpose: Pure Mercator structural losses.
- `src/data_pipeline.py`
  Purpose: normalized dataset schema, JSONL loading, and deterministic train-set mixing.
- `src/trainer.py`
  Purpose: unified five-mode routing, metrics, and debug helpers.
- `src/train.py`
  Purpose: standalone five-mode training entry.
- `scripts/prepare_openthoughts.py`
  Purpose: prepare `OpenThoughts-114k` into the common JSONL schema.
- `scripts/prepare_openmath_subset.py`
  Purpose: prepare an `OpenMathReasoning` math-augmentation subset.
- `scripts/prepare_eval_sets.py`
  Purpose: prepare held-out `MATH-500` and `GPQA` eval JSONL files.
- `scripts/evaluate.py`
  Purpose: run held-out checkpoint evaluation on prepared JSONL eval sets.
- `tests/`
  Purpose: unittest coverage for Mercator math plus the three feature-space baselines.

## Canonical Mercator Specs

- `docs/mercator_structural_distillation.md`
  Purpose: mathematical definition of the Pure Mercator method.
- `docs/codex_execution_model_mercator.md`
  Purpose: implementation contract and execution order for Codex work.
- `docs/multi_projection_compensation_chart_distillation.md`
  Purpose: `Mercator V2 (MPCCD)` method definition and V1/V2 staging boundary.
- `codex_operational_doc_mercator_distillation.docx`
  Purpose: original authoring source for the execution model.
- `codex_operational_doc_mercator_distillation_v5.docx`
  Purpose: v5 upgrade source for the five-mode comparison framework.

## Mercator V2 (MPCCD) Local Scaffold

- `src/multi_projection_math.py`
  Purpose: pure math helpers for equal-area, band-mass, and equidistant compensation branches.
- `src/projection_plugin_plan.py`
  Purpose: plugin-style staging plan that keeps `Mercator v5` and `Mercator V2 (MPCCD)` cleanly separated.
- `configs/mpccd_v2_template.yaml`
  Purpose: local activation template for the future `Mercator V2 (MPCCD)` stage.
- `tests/test_projection_plugin_plan.py`
  Purpose: local sanity checks for the staging plan and multi-projection math helpers.

## Canonical Experiment Configs

- `training_configs/baseline_sft.yaml`
  Purpose: student-only SFT baseline.
- `training_configs/baseline_distillm2.yaml`
  Purpose: original DistiLLM-2 baseline without projection.
- `training_configs/distillm2_map_v1.yaml`
  Purpose: DistiLLM-2 plus token-level map projection V1.

## Archival Model-Line References

- `configs/mercator_qwen25_32b_to_7b.yaml`
  Purpose: archival Qwen2.5 Mercator config retained for reference only.
- `configs/sft_qwen25_32b_to_7b.yaml`
  Purpose: archival Qwen2.5 SFT baseline config.
- `configs/linear_qwen25_32b_to_7b.yaml`
  Purpose: archival Qwen2.5 linear KD baseline config.
- `configs/semiorth_qwen25_32b_to_7b.yaml`
  Purpose: archival Qwen2.5 semi-orthogonal baseline config.
- `configs/procrustes_qwen25_32b_to_7b.yaml`
  Purpose: archival Qwen2.5 reduced Procrustes baseline config.
- `configs/mercator_llama31_70b_to_8b.yaml`
  Purpose: archival Llama-3.1 Mercator config retained for reference only.

## Archive Boundary

- `research_artifacts/configs/*.distillkit_config.yaml` are historical experiment records.
- They should not be used as the active implementation path for new method development.

## Shell Script Boundary

- The repository root currently has 11 shell scripts.
- The following scripts are dangerous for active development because they can rewrite `src/distillm_trainer.py`:
- `final_success_run.sh`
- `restore_full_trainer.sh`
- `fix_env_and_run.sh`
- `restore_and_run.sh`
- The following scripts also patch trainer behavior in-place and should not be treated as canonical source:
- `fix_and_run.sh`
- `fix_signature_and_run.sh`

## Recommended Working Rules

- Make method changes in Python source files, not in shell patch scripts.
- Keep baselines projection-free by configuration.
- Treat HPC helper scripts as reproduction artifacts unless they are explicitly promoted into the active path.
- Validate trainer changes first, then module changes, then config wiring, then experiments.
- For Pure Mercator work, follow the execution order and module boundaries in `docs/codex_execution_model_mercator.md`.
- For `Mercator V2 (MPCCD)` work, treat the new projection-plugin scaffold as a second-version local design until it is intentionally wired into the trainer.

## Current HPC Mirror

- Active mirror used for validation: `/home/rpwang/distillm-2-map-projection-v1`
- Original synced HPC repo left untouched for safety: `/home/rpwang/distillm-2`
