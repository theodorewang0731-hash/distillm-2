# DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs (ICML 2025 Oral)

[![arXiv](https://img.shields.io/badge/Paper-arXiv:2503.07067-Green)](https://arxiv.org/abs/2503.07067)  [![BibTex](https://img.shields.io/badge/Paper-BibTex-yellow)](#bibtex)

Official PyTorch implementation of **DistiLLM-2**, as presented in our paper:  
[**DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs**](https://arxiv.org/abs/2503.07067)  
by [Jongwoo Ko](https://sites.google.com/view/jongwooko)<sup>1,2</sup>, Tianyi Chen<sup>2</sup>, [Sungnyun Kim](https://sungnyunkim.notion.site/Sungnyun-Kim-4770a0182c47469ebdcd357cde97bd32)<sup>1</sup>, Tianyu Ding<sup>2</sup>, Luming Liang<sup>2</sup>, Ilya Zharkov<sup>2</sup>, and Se-Young Yun<sup>1</sup>  
<sup>1</sup>KAIST AI &nbsp;&nbsp; <sup>2</sup>Microsoft

---

## Local HPC Snapshot

This repository snapshot includes custom HPC-side scripts plus lightweight experiment metadata and evaluation outputs collected from a separate results workspace. See [research_artifacts/RESULTS_SUMMARY.md](research_artifacts/RESULTS_SUMMARY.md).

## Project-Specific Mercator Track

This workspace also contains an in-progress project branch for `Mercator Structural Distillation (MSD)`.

- Mathematical method definition: [docs/mercator_structural_distillation.md](docs/mercator_structural_distillation.md)
- Codex execution model: [docs/codex_execution_model_mercator.md](docs/codex_execution_model_mercator.md)
- Source authoring document: [codex_operational_doc_mercator_distillation.docx](codex_operational_doc_mercator_distillation.docx)
- Current upgrade reference: [codex_operational_doc_mercator_distillation_v5.docx](codex_operational_doc_mercator_distillation_v5.docx)
- Mercator V2 multi-projection design note: [docs/multi_projection_compensation_chart_distillation.md](docs/multi_projection_compensation_chart_distillation.md)

For future MSD development in this repository, the execution model document is the primary implementation contract, and the current code path now supports the v5 five-mode comparison framework:
`sft`, `linear_kd`, `semi_orthogonal_kd`, `reduced_procrustes_kd`, and `mercator`.

### Projection Plugin Staging

The local repository now also contains a staged plugin-style scaffold for the second version of the Mercator method:

- `V1`: keep the current executable `Mercator v5` line plus the existing comparison baselines
- `V2`: open `Mercator V2 (MPCCD)` with
  `mercator_main`, `equal_area_compensation`, `band_mass_conservation`, and `equidistant_radial`

Important:
- `V1` remains the only result line that should be used for the first experimental round.
- `V2` is currently a local mathematical design and plugin scaffold for the next Mercator version, not a trainer-integrated result line.

### Mercator Dataset Prep

The Mercator track now uses normalized JSONL datasets with the common schema:
`prompt`, `response`, `source`, `task_type`.

Prepare the datasets with:

```bash
python scripts/prepare_openthoughts.py --output-dir data/processed/openthoughts_114k
python scripts/prepare_openmath_subset.py --output-dir data/processed/openmath_reasoning_subset
python scripts/prepare_eval_sets.py --output-dir data/processed/eval
```

Notes:
- `OpenThoughts-114k` is the main training set.
- `OpenMathReasoning` is prepared as an optional `cot`-split math augmentation subset.
- `MATH-500` and `GPQA` stay separate from training.
- The canonical `Idavidrein/gpqa` repo is gated on Hugging Face, so the current eval prep script uses the public `ankner/gpqa` mirror and records that choice in the manifest.

### Mercator Dataset Boundary

The Mercator project now keeps training and evaluation data physically separated.

Training-side datasets:
- `data/processed/openthoughts_114k/train.jsonl`
- `data/processed/openthoughts_114k/val.jsonl`
- `data/processed/openmath_reasoning_subset/train.jsonl`
- `data/processed/openmath_reasoning_subset/val.jsonl`

Evaluation-side datasets:
- `data/processed/eval/math_500_test.jsonl`
- `data/processed/eval/gpqa_eval.jsonl`

Current prepared sizes:
- `OpenThoughts-114k`: `111957` train, `2000` val
- `OpenMathReasoning` subset: `2000` train, `200` val
- `MATH-500`: `500` eval samples
- `GPQA`: `448` eval samples

Design rules:
- Training only uses `OpenThoughts-114k` plus the optional `OpenMathReasoning` augmentation subset.
- Evaluation only uses held-out `MATH-500` and `GPQA`.
- Benchmark answers are not mixed back into the training corpora.
- The trainer reads training datasets from `train_dataset_main` and `train_dataset_math_aug`, while eval paths stay under `eval_datasets`.

### Mercator Mathematical Idea

The `mercator` mode is not feature cloning. It is a chart-space structural method inspired by the Mercator projection itself.

Core mathematical ideas:
- Longitude is analytic and fixed. For each valid-length sequence, token position is mapped to a linear longitude axis `lambda_t` spanning `[-pi, pi]`.
- Teacher latitude is extracted geometrically, not by a learned teacher head. At each anchor layer, the hidden-state trajectory is centered, its main sequence tangent is estimated, the tangent component is removed, and a first principal axis is computed on the residual structure.
- The principal coordinate is standardized and compressed into a bounded latitude `phi_t`, then converted to true Mercator vertical coordinate `y_t = atanh(sin(phi_t))`.
- The student does not learn longitude. It only learns a small latitude head on each anchor layer, and its predicted `phi` is passed through the same Mercator transform.
- High-latitude regions are weighted with a clipped and normalized `sec(phi)` factor, matching the scale amplification behavior of the Mercator map.

Loss design:
- `loss_y`: align teacher and student Mercator vertical coordinates.
- `loss_angle`: preserve local angular structure in chart space, which is the discrete analogue of Mercator's local conformality.
- `loss_slope`: preserve how the chart evolves along the sequence longitude direction.

In short:
- feature-space baselines align hidden vectors directly
- Mercator aligns the geometry of a projected chart built from hidden-state structure
- `MPCCD` is the planned `Mercator V2` upgrade: it keeps the same latent spherical chart and adds equal-area and equidistant compensation branches on top of the Mercator main line

### Core Equations and Geometry

The current project line now has a stable mathematical summary that can be read directly from the README.

`V1` uses the Mercator main branch only.
`V2` keeps the same latent spherical chart and adds the equal-area, band-mass, and equidistant compensation branches.

#### 1. Teacher latitude extraction

For one aligned teacher anchor layer, let the valid-token hidden trajectory be:

```text
H_T = [h_0, h_1, ..., h_(T_i-1)] in R^(T_i x d_T)
```

The latent latitude `phi_T` is induced analytically:

```text
h_bar = (1 / T_i) * sum_t h_t
g = Normalize( sum_(t=0 to T_i-2) (h_(t+1) - h_t) )
r_t = h_t - h_bar
r_t^perp = r_t - <r_t, g> g
```

Take the first PCA axis `v` on `{r_t^perp}`, then:

```text
z_t = <r_t^perp, v>
u_t = (z_t - mean(z)) / (std(z) + eps)
phi_T,t = (pi / 2 - pole_eps) * tanh(u_t / c_phi)
```

Idea:
- `lambda` is the ordered sequence axis
- `phi` is the transverse structural deviation away from the main sequence direction
- this is an analytic latent spherical chart, not a claim that hidden states are literally geographic coordinates

#### 2. Sphere metric and area element

Once `(lambda, phi)` is fixed, the latent sphere uses the standard unit-sphere geometry:

```text
ds^2 = dphi^2 + cos^2(phi) * dlambda^2
dA_sphere = cos(phi) * dlambda dphi
```

Idea:
- `dphi` is the north-south infinitesimal direction
- `cos(phi) * dlambda` is the east-west infinitesimal direction
- near the poles, the same `Delta lambda` corresponds to a shorter spherical arc

#### 3. Equal-Area compensation coordinate

The Lambert cylindrical equal-area branch uses:

```text
x_A = lambda
y_A = sin(phi)
dy_A / dphi = cos(phi)
```

Because:

```text
dA_plane = dx_A dy_A = dlambda * (cos(phi) dphi) = dA_sphere
```

`y_A = sin(phi)` is therefore an area-preserving vertical coordinate, not an arbitrary extra nonlinearity.

#### 4. Band-Mass conservation

Bands are partitioned uniformly on the equal-area axis `y_A in [-1, 1]`, which corresponds to equal-area latitude bands on the unit sphere.

For band centers `mu_b` and width `sigma_b`, define the soft assignment:

```text
alpha_(t,b)
=
exp(-(y_A,t - mu_b)^2 / (2 sigma_b^2))
/
sum_(b') exp(-(y_A,t - mu_(b'))^2 / (2 sigma_b^2))
```

Then define the teacher/student band masses:

```text
M_b^T = sum_t m_t alpha_(t,b)^T / (sum_t m_t + eps)
M_b^S = sum_t m_t alpha_(t,b)^S / (sum_t m_t + eps)
```

and the band-mass loss:

```text
L_band = sum_(b=1 to B) (M_b^S - M_b^T)^2
```

Idea:
- each valid token is treated as a unit-mass particle on the latent sphere
- the equal-area map preserves area measure
- so this branch constrains equal-area latitude-band mass conservation, not a generic histogram statistic

#### 5. Equidistant radial coordinate

Let the valid-token midpoint be:

```text
c = floor((T_i - 1) / 2)
```

With center `(lambda_0, phi_0) = (lambda_c, phi_c)`, define the spherical great-circle radius:

```text
rho_t
=
arccos(
  sin(phi_t) sin(phi_0)
  + cos(phi_t) cos(phi_0) cos(lambda_t - lambda_0)
)
```

This gives:

```text
rho_t^T
rho_t^S
```

and the equidistant radial loss:

```text
L_dist = sum_t m_t (rho_t^S - rho_t^T)^2 / (sum_t m_t + eps)
```

Idea:
- this is the core invariant of the azimuthal-equidistant view
- it preserves center-relative spherical propagation radius, or a wavefront-like radial structure

#### 6. Total objective

`V1` keeps only the Mercator main branch:

```text
L_total^(V1)
=
L_task
+ lambda_y * L_y^M
+ lambda_a * L_angle^M
+ lambda_s * L_slope^M
```

`V2` upgrades the same method line into `Mercator V2 (MPCCD)`:

```text
L_total^(V2)
=
L_task
+ lambda_y * L_y^M
+ lambda_a * L_angle^M
+ lambda_s * L_slope^M
+ beta_1 * L_EA
+ beta_2 * L_band
+ beta_3 * L_dist
```

Recommended first-round coefficients:

```text
lambda_y = 1.0
lambda_a = 0.5
lambda_s = 0.25
beta_1 = 0.10
beta_2 = 0.05
beta_3 = 0.05
```

Interpretation:
- Mercator is the main conformal branch
- Equal-Area is the first compensation branch
- Band-Mass and Equidistant are lighter global/radial compensation branches

### Project Quick Start

If you are working on the local Mercator project line in this repository, the shortest safe path is:

1. Set up the distillm2 mainline environment for the Qwen3.5 model line.
2. Prepare the normalized JSONL datasets under `data/processed/`.
3. Run `V1` first with the current executable `Mercator v5` line and the comparison baselines.
4. Keep `V2` as the local plugin-style upgrade scaffold for `Mercator V2` until we intentionally wire it into the trainer.

Current entry points:
- Mainline environment spec: `train_env.yaml`
- Mainline activation script: `scripts/activate_distillm2_mainline.sh`
- Mainline run script: `scripts/run_distillm2_mainline.sh`
- Mainline Slurm template: `scripts/slurm_distillm2_mainline_qwen35.sh`
- Training entry: `python src/train.py --config <config-path>`
- Evaluation entry: `python scripts/evaluate.py --config <config-path> --checkpoint <checkpoint-dir>`
- Main V1 config: `configs/mercator.yaml`
- Qwen main-line config: `configs/mercator_qwen35_9b_to_4b.yaml`
- Ministral secondary validation-line config: `configs/mercator_ministral3_14b_to_3b.yaml`
- Qwen baselines:
  `configs/sft_qwen35_9b_to_4b.yaml`,
  `configs/linear_qwen35_9b_to_4b.yaml`,
  `configs/semiorth_qwen35_9b_to_4b.yaml`,
  `configs/procrustes_qwen35_9b_to_4b.yaml`
- Ministral baselines:
  `configs/sft_ministral3_14b_to_3b.yaml`,
  `configs/linear_ministral3_14b_to_3b.yaml`,
  `configs/semiorth_ministral3_14b_to_3b.yaml`,
  `configs/procrustes_ministral3_14b_to_3b.yaml`
- V2 scaffold template: `configs/mpccd_v2_template.yaml`

### V1 Operation Steps

`V1` is the only line that should be used for the first-round experimental results.

Step 1. Prepare the distillm2 mainline environment.

```bash
conda env create -f train_env.yaml
conda activate distillm2_mainline
```

Compatibility note:
- The upgraded distillm2 mainline now targets `Qwen3.5-9B -> Qwen3.5-4B`.
- The current secondary validation line remains `Ministral-3-14B-Reasoning-2512 -> Ministral-3-3B-Reasoning-2512`.
- These families expose text-tower config fields such as `text_num_hidden_layers` and `text_hidden_size`.
- The Mercator training entry resolves anchor mapping from the text tower, enables `trust_remote_code: true`, and dispatches these two model families through the text-tower conditional-generation loader path.
- Older `Qwen2.5` and `Llama-3.1` configs are retained only as archival references and are no longer the active first-round model lines.
- The current loader path explicitly supports models whose config architecture contains `ConditionalGeneration`; that is the compatibility route used for the active `Qwen3.5` and `Ministral-3` lines.
- On HPC, the deployed distillm2 mainline runtime now resolves to `/home/rpwang/miniconda3/envs/distillm2_mainline` (currently linked to the Qwen3.5-ready runtime), and `scripts/activate_distillm2_mainline.sh` is the canonical entry point.

Step 2. Prepare the datasets.

```bash
python scripts/prepare_openthoughts.py --output-dir data/processed/openthoughts_114k
python scripts/prepare_openmath_subset.py --output-dir data/processed/openmath_reasoning_subset
python scripts/prepare_eval_sets.py --output-dir data/processed/eval
```

Step 3. Run the main Mercator line.

```bash
scripts/run_distillm2_mainline.sh configs/mercator.yaml
```

Step 4. Run the Qwen main line explicitly if you want the named config file.

```bash
scripts/run_distillm2_mainline.sh configs/mercator_qwen35_9b_to_4b.yaml
```

Step 5. Run the Ministral secondary validation line.

```bash
scripts/run_distillm2_mainline.sh configs/mercator_ministral3_14b_to_3b.yaml
```

Step 6. Run the Qwen baseline set with the formal config files.

```bash
scripts/run_distillm2_mainline.sh configs/sft_qwen35_9b_to_4b.yaml
scripts/run_distillm2_mainline.sh configs/linear_qwen35_9b_to_4b.yaml
scripts/run_distillm2_mainline.sh configs/semiorth_qwen35_9b_to_4b.yaml
scripts/run_distillm2_mainline.sh configs/procrustes_qwen35_9b_to_4b.yaml
```

Step 7. Run the Ministral baseline set if you want the same five-mode harness on the secondary model line.

```bash
scripts/run_distillm2_mainline.sh configs/sft_ministral3_14b_to_3b.yaml
scripts/run_distillm2_mainline.sh configs/linear_ministral3_14b_to_3b.yaml
scripts/run_distillm2_mainline.sh configs/semiorth_ministral3_14b_to_3b.yaml
scripts/run_distillm2_mainline.sh configs/procrustes_ministral3_14b_to_3b.yaml
```

Recommended V1 execution order:
1. `sft`
2. `linear_kd`
3. `semi_orthogonal_kd`
4. `reduced_procrustes_kd`
5. `mercator`

This keeps the first-round results clean: all baselines stay in the same five-mode framework, and `mercator` remains the only chart-space structural method in V1.

Step 8. Evaluate a trained checkpoint on the prepared held-out sets.

```bash
source scripts/activate_distillm2_mainline.sh
python scripts/evaluate.py --config configs/mercator_qwen35_9b_to_4b.yaml --checkpoint outputs/mercator-qwen35-9b-to-4b/checkpoint-000010
```

The evaluation script:
- reads `eval_datasets` from the config
- runs deterministic generation on the student checkpoint
- writes dataset-level metrics to `output_dir/eval/metrics.json`
- writes per-example predictions to `output_dir/eval/*.jsonl`

Current local metrics:
- `math500`: normalized answer accuracy
- `gpqa`: multiple-choice accuracy against `answer_key`

### Mercator V2 Plugin-Stage Operation

`V2` is the local multi-projection compensation stage for the second version of the Mercator method. It is intentionally not a trainer-integrated result line yet.

Use `V2` for:
- method design
- math validation
- plugin planning
- local unit tests

Do not use `V2` yet as the official first-round training line.

The current local `Mercator V2 (MPCCD)` scaffold is:
- method note: `docs/multi_projection_compensation_chart_distillation.md`
- math helpers: `src/multi_projection_math.py`
- plugin staging plan: `src/projection_plugin_plan.py`
- template config: `configs/mpccd_v2_template.yaml`
- scaffold tests: `tests/test_projection_plugin_plan.py`

Useful local checks for the V2 scaffold:

```bash
python -m py_compile src/multi_projection_math.py src/projection_plugin_plan.py
python -m unittest tests/test_projection_plugin_plan.py
```

The intended staging rule is:
- `V1`: produce the first reportable results with `mercator` plus the comparison baselines
- `V2`: upgrade the main Mercator method into `Mercator V2 (MPCCD)` only after the V1 line is already stable and documented

## 🚀 Updates
- [x] (25.06.10) The official code implementation is finally out.
- [x] (25.06.09) DistiLLM-2 has been selected for an ***oral presentation at ICML (_top 1%_)***.
- [x] (25.03.11) DistiLLM-2 paper is out! The preliminary code will be available in this repo, and final code will be available in [here](https://github.com/jongwooko/distillm-2).

--- 

## 🔧 Legacy Environment Setup

This section documents the original DistiLLM-compatible environment kept for rollback and historical reproduction. It is no longer the recommended mainline for the current `Qwen3.5-9B -> Qwen3.5-4B` Mercator experiments.

For the upgraded distillm2 mainline, use:

```bash
conda env create -f train_env.yaml
conda activate distillm2_mainline
source scripts/activate_distillm2_mainline.sh
```

Only use the legacy environment below if you explicitly need to reproduce the older DistiLLM / Alignment-Handbook stack.

Our legacy stack builds upon the [alignment-handbook repository](https://github.com/huggingface/alignment-handbook). Follow the steps below to recreate it:

1. Create a Python virtual environment using e.g. Conda:
```bash
conda create -n distillm2 python=3.10 && conda activate distillm2
```

2. Install PyTorch `v2.4.0`. Installation is hardware-dependent, so please refer to the [PyTorch Installation Page](https://pytorch.org/get-started/locally/).

3. Install the remaining dependencies:
```bash
python -m pip install .
```

4. Install FlashAttention-2, which can be done by running:

```bash
python -m pip install flash-attn --no-build-isolation
```

5. (Optional) If you are running decoding with `gemma-2` models, you will also need to install `flashinfer`.

```shell
python -m pip install flashinfer -i https://flashinfer.ai/whl/cu121/torch2.4
```

## 🚀 Generation

0. (Optional) Perform supervised fine-tuning before running DistiLLM-2. This step can be skipped if you are using an instruction-tuned model as the student. We recommend performing this step. However, if you choose to skip it, we suggest reducing the number of training iterations for DistiLLM-2 as described in Appendix D.2.

```bash
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml --num_processes=4 src/run_sft.py training_configs/qwen2.5-1.5b-sft.yaml
```

1. Generate responses using the language model:

```bash
python generate/generate_vllm.py --model $MODEL_DIR --output_dir $OUTPUT_DIR --seed $SEED
```

This script generates one response per prompt. You can specify your prompt dataset (by default, we use `HuggingFaceH4/ultrachat_200k`). You can also set decoding hyperparameters by passing in the corresponding arguments (by default, we use a temperature of `0.8` for sampling).

2. Reformat into teacher-student pairs:

```bash
python generate/reformat.py --teacher_file $TEACHER_DIR --student_file $STUDENT_DIR --output_dir $OUTPUT_DIR
```

## 🏋️ Training

**Note**: Some LLMs (e.g., Qwen2.5) use different classifier head sizes depending on the model scale. To align them before distillation:
```Shell
python utils/resize_embedding.py --teacher-model Qwen/Qwen2.5-7B-Instruct --student-model Qwen/Qwen2.5-0.5B-Instruct
```

We provide training configuration files for the four setups described in the paper. Each configuration is designed for either a 2×A100 or 4×A100 GPU setup. You may need to adjust `num_processes` and `per_device_train_batch_size` to match your environment.
You can modify the student and teacher models by changing the values of `model_name_or_path` and `ref_model_name_or_path` in the configuration file.

* Qwen2.5-1.5B-DistiLLM2 (4xA100):
```bash
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml --num_processes=4 src/run_distillm.py training_configs/qwen2.5-1.5b-distillm2.yaml
```

* Deepseek-Coder-1.3B-DistiLLM2 (4xA100):
```bash
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml --num_processes=4 src/run_distillm.py training_configs/deepseek-coder-1.3b-distillm2.yaml
```

* TinyLLaVA (4xA100):
```bash
accelerate launch --config_file accelerate_configs/deepspeed_zero3.yaml --num_processes=4 src/run_distivlm.py training_configs/vlm.yaml
```

## 📊 Evaluation

For our evaluation benchmark, we use AlpacaEval, Evol-Instruct, and UltraFeedback. We generate responses for pairwise comparison with the LLM-as-a-Judge framework. For AlpacaEval, we use the official response from `text-davinci-003`. For Evol-Instruct and UltraFeedback, we use responses from `gpt-3.5-turbo`. As judge models, we use `GPT-4o` for AlpacaEval and Evol-Instruct, and `GPT-4o-mini` for UltraFeedback.

**Note** The MATH dataset (Hendrycks et al., 2021) is currently blocked. Although we use the `hendrycks/competition_math` dataset on Hugging Face for prompts, it is not available for use at this time.

1. Generate outputs for evaluation (e.g., Evol-Instruct):

```shell
python utils/merging.py --base-model-name ${STUDENT_DIR} --lora-model-name ${LORA_DIR}

python generate/generate_vllm.py --model ${LORA_DIR}/merged --output_dir ${OUTPUT_DIR} --data_dir evol-instruct --seed 200
```

2. Run LLM-as-a-Judge evaluation (e.g., `gpt-4o`): 

```shell
python eval/build_evaluation.py --data-path1 eval/evol-instruct/evol_inst_eval.json --data-path2 $OUTPUT_DIR/output_200.json --pairwise --output-file evol_inst-${EXP_NAME} --judge gpt-4o

python eval/build_evaluation.py --data-path2 eval/evol-instruct/evol_inst_eval.json --data-path1 $OUTPUT_DIR/output_200.json --pairwise --output-file ${EXP_NAME}-evol_inst --judge gpt-4o

bash eval/run.sh ${3} ${EXP_NAME}
```

## 📚 BibTeX
If you find this repo useful for your research, please consider citing us:

```
@inproceedings{kodistillm,
  title={DistiLLM: Towards Streamlined Distillation for Large Language Models},
  author={Ko, Jongwoo and Kim, Sungnyun and Chen, Tianyi and Yun, Se-Young},
  booktitle={Forty-first International Conference on Machine Learning}
}

@inproceedings{
ko2025distillm,
title={Disti{LLM}-2: A Contrastive Approach Boosts the Distillation of {LLM}s},
author={Jongwoo Ko and Tianyi Chen and Sungnyun Kim and Tianyu Ding and Luming Liang and Ilya Zharkov and Se-Young Yun},
booktitle={Forty-second International Conference on Machine Learning},
year={2025},
url={https://openreview.net/forum?id=rc65N9xIrY}
}
```

## ✉️ Contact
If you have any questions or feedback, feel free to reach out:
- Jongwoo Ko: jongwoo.ko@kaist.ac.kr
