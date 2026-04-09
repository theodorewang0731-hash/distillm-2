# Codex Execution Model For Pure Mercator Distillation

## Status

This document is the canonical execution model for future project work on the Mercator direction.

It is derived from:

- [codex_operational_doc_mercator_distillation.docx](/Users/alexwang/Desktop/hit第二学期/github/distillm-2-sync/codex_operational_doc_mercator_distillation.docx)

Use this document as the implementation contract for Codex-driven development.
Use [mercator_structural_distillation.md](/Users/alexwang/Desktop/hit第二学期/github/distillm-2-sync/docs/mercator_structural_distillation.md) as the mathematical method definition.

## Scope Control

The first version is `Pure Mercator Hidden-State Distillation`.

Allowed core method components:

- linear longitude construction
- analytical teacher latitude extraction
- standard Mercator vertical coordinate
- secant high-latitude weighting
- local conformality
- slope consistency along longitude

Allowed non-Mercator component:

- task loss only

Forbidden in the first implementation:

- OT, Sinkhorn, Wasserstein
- CKA-based automatic layer selection
- multi-teacher method logic
- hyperbolic space
- manifold tangent methods
- cross-tokenizer mapping
- hidden-state MSE as the main structural objective
- learned longitude
- modified Mercator transform

## Project Goal

Train a student so that its anchor-layer hidden states produce a Mercator chart that matches the teacher chart structurally.

First-version deliverables:

- runnable training script
- modular Mercator loss functions
- minimal config file
- basic logging
- ablation switches for the three Mercator losses

Acceptance criteria:

- training runs end to end
- teacher chart is numerically stable
- student chart is learnable
- `L_y`, `L_angle`, and `L_slope` can each be enabled or disabled
- minimum ablation experiments can be completed

## Required Method Flow

For the same batch:

1. run teacher and student forward
2. convert teacher anchor-layer hidden states into a Mercator chart `c_T = (lambda, y_T)`
3. predict student chart `c_S = (lambda, y_S)` from student anchor-layer hidden states
4. optimize the student with task loss plus Mercator structural losses

## Mathematical Rules Codex Must Follow

### Layer Mapping

- choose student anchor layers `A_S = {l_1, ..., l_K}`
- map student layers to teacher layers with monotonic depth mapping only

```text
m(l) = round(l * (L_T - 1) / (L_S - 1))
```

### Longitude

- longitude comes only from token order
- longitude is fixed and not learnable
- required function:

```python
build_longitude(seq_len) -> Tensor[T]
```

Formula:

```text
lambda_t = pi * (2 * t / (T - 1) - 1)
```

### Teacher Latitude

Input is one teacher hidden sequence `H_T in R^(T x d_T)`.

Required steps:

1. mean centering
2. sequence tangent direction
3. remove tangent component
4. PCA first component on orthogonal residuals
5. project and standardize to raw latitude score
6. compress into legal latitude range

Formula:

```text
phi_T = (pi / 2 - pole_eps) * tanh(u / c_phi)
```

### Mercator Vertical Coordinate

Teacher and student must use the same standard Mercator transform.

Required function:

```python
mercator_y(phi)
```

Formula:

```text
y = log(tan(pi / 4 + phi / 2))
```

### Student Latitude Head

- one lightweight latitude head per student anchor layer
- first version should use `LayerNorm + Linear`
- do not use a deep MLP in the first version

Formula:

```text
u_S = w_l^T LN(h_S) + b_l
```

### Secant Weighting

- compute weights from teacher latitude
- clip high-latitude amplification

Formula:

```text
omega = min(sec(phi_T), omega_max)
```

## Required Losses

### `L_task`

- standard task loss
- required

### `L_y`

- vertical coordinate alignment
- required

```text
L_y = sum_l sum_t omega_l,t * (y_S^(l)[t] - y_T^(m(l))[t])^2
```

### `L_angle`

- local conformality loss
- required

```text
d_T = (lambda_j - lambda_t, y_T[j] - y_T[t])
d_S = (lambda_j - lambda_t, y_S[j] - y_S[t])
L_angle = sum (cos(d_S_j, d_S_k) - cos(d_T_j, d_T_k))^2
```

### `L_slope`

- local slope matching
- required

```text
s[t] = (y[t + 1] - y[t]) / (lambda[t + 1] - lambda[t])
L_slope = sum_l sum_t omega_l,t * (s_S^(l)[t] - s_T^(m(l))[t])^2
```

### Total Loss

```text
L_total = L_task + lambda_y * L_y + lambda_angle * L_angle + lambda_slope * L_slope
```

Recommended first coefficients:

- `lambda_y = 1.0`
- `lambda_angle = 0.5`
- `lambda_slope = 0.25`

## Required Project Skeleton

```text
project_root/
  configs/
    mercator.yaml
  src/
    layer_mapping.py
    mercator_math.py
    teacher_mercator_chart.py
    student_latitude_head.py
    loss_mercator.py
    trainer.py
    train.py
  tests/
    test_longitude.py
    test_mercator_math.py
    test_teacher_chart.py
    test_losses.py
  README.md
```

## Required Interfaces

### `src/layer_mapping.py`

```python
map_layers(num_teacher_layers, num_student_layers, student_anchor_layers) -> List[int]
```

### `src/mercator_math.py`

```python
build_longitude(seq_len)
latitude_from_raw(u, pole_eps, c_phi)
mercator_y(phi)
mercator_secant_weight(phi, clip)
```

### `src/teacher_mercator_chart.py`

```python
build_teacher_chart(hidden_list, anchor_map, cfg) -> dict
```

Expected keys:

- `phi`
- `y`
- `lambda`
- `weight`

### `src/student_latitude_head.py`

```python
predict_student_chart(hidden_list, latitude_heads, cfg) -> dict
```

Expected keys:

- `phi`
- `y`

### `src/loss_mercator.py`

```python
y_alignment_loss(...)
local_angle_loss(...)
slope_loss(...)
```

### `src/trainer.py`

```python
compute_losses(batch, teacher_out, student_out, cfg) -> Dict[str, Tensor]
```

### `src/train.py`

```python
main()
```

## Mandatory Development Order

Implement in this order:

1. `mercator_math.py`
2. `layer_mapping.py`
3. `teacher_mercator_chart.py`
4. `student_latitude_head.py`
5. `loss_mercator.py`
6. `trainer.py`
7. `train.py`

Rules during implementation:

- write tests before filling in the math-heavy modules
- each module must run a minimal standalone example
- every module must print or expose tensor shape, min, max, and mean during debugging
- docstrings must state tensor shapes explicitly

## Minimal Training Pseudocode

```python
for batch in dataloader:
    with torch.no_grad():
        teacher_outputs = teacher_model(..., output_hidden_states=True)
    student_outputs = student_model(..., output_hidden_states=True)

    anchor_map = map_layers(L_T, L_S, anchor_layers_student)
    teacher_chart = build_teacher_chart(teacher_outputs.hidden_states, anchor_map, cfg)
    student_chart = predict_student_chart(student_outputs.hidden_states, latitude_heads, cfg)

    loss_task = compute_task_loss(student_outputs, labels)
    loss_y = y_alignment_loss(teacher_chart["y"], student_chart["y"], teacher_chart["weight"])
    loss_angle = local_angle_loss(
        teacher_chart["lambda"],
        teacher_chart["y"],
        student_chart["y"],
        teacher_chart["weight"],
        cfg.local_window,
    )
    loss_slope = slope_loss(
        teacher_chart["lambda"],
        teacher_chart["y"],
        student_chart["y"],
        teacher_chart["weight"],
    )

    loss_total = (
        loss_task
        + cfg.lambda_y * loss_y
        + cfg.lambda_angle * loss_angle
        + cfg.lambda_slope * loss_slope
    )
```

## Acceptance Checks By Module

### `build_longitude`

- output shape is `[T]`
- start is close to `-pi`
- end is close to `+pi`
- values are monotonic increasing

First things to check if it fails:

- token indexing
- `T = 1` edge case

### `teacher chart`

- `phi`, `y`, and `weight` contain no `NaN` or `Inf`
- output shape is `[B, K, T]` or a clearly equivalent structure

First things to check if it fails:

- `pole_eps`
- zero standard deviation
- degenerate PCA

### `student latitude head`

- forward works
- backward works
- `y_S` is numerically stable

First things to check if it fails:

- `LayerNorm`
- initialization scale

### `L_angle`

- window has enough tokens
- loss is finite

First things to check if it fails:

- window size
- cosine denominator approaching zero

### `training loop`

- at least one epoch runs to completion
- logging is complete

First things to check if it fails:

- teacher `no_grad`
- gradient accumulation
- device mismatch

## Minimal Config Template

```yaml
teacher_model_name: "..."
student_model_name: "..."
anchor_layers_student: [2, 5, 8, 11]
pole_eps: 0.05
phi_temperature: 1.0
local_window: 4
secant_clip: 5.0
lambda_task: 1.0
lambda_y: 1.0
lambda_angle: 0.5
lambda_slope: 0.25
dtype: "bfloat16"
device: "cuda"
```

## Execution Priority

For future work in this repository, follow this document before introducing new ideas.

Only after the `Pure Mercator MVP` runs successfully and finishes minimum ablations should the project consider extensions to other projection ideas or broader distillation methods.
