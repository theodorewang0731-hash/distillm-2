# Mercator Structural Distillation

## Positioning

This document defines the next method direction for the project:

- name: `Mercator Structural Distillation (MSD)`
- first implementation target: pure Mercator hidden-state distillation
- allowed non-Mercator component: normal task loss only

The method should not rely on the core ideas of OT, feature dynamics, manifold matching, hyperbolic geometry, multi-teacher routing, or automatic layer selection in its first implementation.

The first version should stay mathematically centered on Mercator projection itself:

1. Mercator coordinate construction
2. local conformality

## Core Intuition

The teacher hidden states are converted into a Mercator chart.
The student is trained to produce a chart with the same local geometry.

The method is not hidden-state MSE in disguise.
It should use Mercator-inspired coordinates and Mercator-inspired losses.

## Mapping Between Mercator Geometry and Distillation

| Mercator object | Distillation counterpart |
| --- | --- |
| longitude `lambda` | token or sequence progress coordinate |
| latitude `phi` | structural deviation coordinate extracted from hidden states |
| vertical Mercator coordinate `y` | nonlinearly stretched structural intensity |
| conformality | local angle agreement between student chart and teacher chart |
| polar amplification `sec(phi)` | larger distillation weight on structurally sensitive tokens |
| pole divergence | clipping near extreme complexity states |

## Scope of the First Method

The first implementation should operate on hidden states only.

Do not add these as core method components in the first pass:

- Q/K matching
- OT
- multi-teacher loss design
- hyperbolic geometry
- manifold objectives

The immediate goal is a clean single-teacher Mercator method.
Interface extensibility can remain, but the mathematical method itself should stay pure.

## Mathematical Construction

### 1. Layer Anchors

Let the teacher have `L_T` layers and the student have `L_S` layers.

Choose student anchor layers:

```text
A_S = {l_1, l_2, ..., l_K}
```

Map each student anchor layer `l` to one teacher layer with a monotonic rule:

```text
m(l) = round(l * (L_T - 1) / (L_S - 1))
```

### 2. Longitude

Longitude is fixed by token order and is not learned.

For a sequence of length `T`, define:

```text
lambda_t = pi * (2 * t / (T - 1) - 1)
```

Properties:

- the first token is near `-pi`
- the last token is near `+pi`
- the main horizontal axis is linear and fixed

### 3. Teacher Latitude Extraction

For teacher layer `m(l)`, let hidden states be:

```text
H_T^(m(l)) = [h_T,1^(m(l)), ..., h_T,T^(m(l))] in R^(T x d_T)
```

#### 3.1 Layer Center

```text
hbar_T^(m(l)) = (1 / T) * sum_t h_T,t^(m(l))
```

#### 3.2 Sequence Tangent Direction

Define the global sequence tangent:

```text
g_T^(m(l)) = Normalize(sum_(t=1 to T-1) (h_T,t+1^(m(l)) - h_T,t^(m(l))))
```

This is the main forward direction of the sequence trajectory.

#### 3.3 Remove Main Progress Direction

Centered residual:

```text
r_T,t^(m(l)) = h_T,t^(m(l)) - hbar_T^(m(l))
```

Orthogonal residual:

```text
r_T,t^perp(m(l)) = r_T,t^(m(l)) - (r_T,t^(m(l)) dot g_T^(m(l))) g_T^(m(l))
```

#### 3.4 Extract Latitude Axis

Stack the orthogonal residuals and take the first PCA direction:

```text
v_T^(m(l)) = PCA_1({r_T,t^perp(m(l))}_t)
```

This defines the latitude direction.

#### 3.5 Raw Teacher Latitude Score

```text
u_T,t^(m(l)) = ((r_T,t^(m(l)) dot v_T^(m(l))) - mu_l) / (sigma_l + eps)
```

Here `mu_l` and `sigma_l` are the batch statistics for this layer.

#### 3.6 Valid Latitude Range

Latitude must stay within `(-pi/2, pi/2)`.
Compress with:

```text
phi_T,t^(m(l)) = (pi / 2 - pole_eps) * tanh(u_T,t^(m(l)) / c_phi)
```

Where:

- `pole_eps` prevents singularity at the poles
- `c_phi` is the latitude temperature

### 4. Teacher Mercator Vertical Coordinate

Apply the standard Mercator transform:

```text
y_T,t^(m(l)) = log(tan(pi / 4 + phi_T,t^(m(l)) / 2))
```

The teacher Mercator coordinate is:

```text
c_T,t^(m(l)) = (lambda_t, y_T,t^(m(l)))
```

### 5. Student Mercator Chart

For student layer `l`, let hidden states be:

```text
H_S^(l) = [h_S,1^(l), ..., h_S,T^(l)] in R^(T x d_S)
```

The first version should use a lightweight latitude head for each anchor layer:

```text
u_S,t^(l) = w_l^T LN(h_S,t^(l)) + b_l
```

Then compress into the legal latitude range:

```text
phi_S,t^(l) = (pi / 2 - pole_eps) * tanh(u_S,t^(l) / c_phi)
```

Apply the same Mercator transform:

```text
y_S,t^(l) = log(tan(pi / 4 + phi_S,t^(l) / 2))
```

And obtain the student chart:

```text
c_S,t^(l) = (lambda_t, y_S,t^(l))
```

Important rule:

- `lambda_t` is shared by teacher and student
- only latitude and vertical coordinate are learned on the student side

## Mercator Losses

The first method should not use generic hidden-state MSE as its main design.
It should use losses defined on the Mercator chart.

### 1. Vertical Coordinate Alignment

```text
L_y = sum_(l in A_S) sum_t omega_l,t * (y_S,t^(l) - y_T,t^(m(l)))^2
```

This makes the student learn the teacher's nonlinear Mercator vertical structure.

### 2. Local Conformality Loss

For a center token `t`, define a local window `N_w(t)`.

Teacher local displacement:

```text
d_T,t->j^(l) = (lambda_j - lambda_t, y_T,j^(m(l)) - y_T,t^(m(l)))
```

Student local displacement:

```text
d_S,t->j^(l) = (lambda_j - lambda_t, y_S,j^(l) - y_S,t^(l))
```

Then match local angles:

```text
L_angle =
sum_(l in A_S) sum_t sum_(j,k in N_w(t), j < k)
omega_l,t *
(cos(d_S,t->j^(l), d_S,t->k^(l)) - cos(d_T,t->j^(l), d_T,t->k^(l)))^2
```

This is the core conformality constraint.

### 3. Local Slope Loss

Teacher slope:

```text
s_T,t^(l) = (y_T,t+1^(m(l)) - y_T,t^(m(l))) / (lambda_(t+1) - lambda_t)
```

Student slope:

```text
s_S,t^(l) = (y_S,t+1^(l) - y_S,t^(l)) / (lambda_(t+1) - lambda_t)
```

Slope loss:

```text
L_slope = sum_(l in A_S) sum_(t=1 to T-1) omega_l,t * (s_S,t^(l) - s_T,t^(l))^2
```

This constrains how the chart evolves along token order.

### 4. High-Latitude Mercator Weighting

Mercator local scale factor:

```text
k(phi) = sec(phi)
```

Use the teacher latitude to define weights:

```text
omega_l,t = min(sec(phi_T,t^(m(l))), secant_clip)
```

This is the intended Mercator-native weighting rule.

## Total Objective

The first version should use:

```text
L = L_task + lambda_y * L_y + lambda_angle * L_angle + lambda_slope * L_slope
```

Recommended starting coefficients:

```text
lambda_y = 1.0
lambda_angle = 0.5
lambda_slope = 0.25
```

## Recommended Configuration Surface

```yaml
teacher_model_name:
student_model_name:

anchor_layers_student: [2, 5, 8, 11]
pole_eps: 0.05
phi_temperature: 1.0
local_window: 4
secant_clip: 5.0

lambda_task: 1.0
lambda_y: 1.0
lambda_angle: 0.5
lambda_slope: 0.25
```

Possible later extensions:

- `segment_longitude_mode`
- `teacher_chart_cache`
- `teacher_latitude_method`

## Recommended Module Split

### `layer_mapping.py`

Responsibility:

- student layer to teacher layer mapping

### `teacher_mercator_chart.py`

Responsibility:

- hidden extraction
- centering
- sequence tangent direction
- PCA latitude axis
- teacher `phi`
- teacher `y`

### `student_latitude_head.py`

Responsibility:

- input student hidden states
- output `u_S`
- convert to `phi_S`
- compute `y_S`

### `mercator_math.py`

Responsibility:

```python
def build_longitude(seq_len): ...
def latitude_from_raw(u, pole_eps, c_phi): ...
def mercator_y(phi): ...
def mercator_secant_weight(phi, clip): ...
```

### `loss_mercator.py`

Responsibility:

```python
def y_alignment_loss(y_t, y_s, weight): ...
def local_angle_loss(lam, y_t, y_s, window, weight): ...
def slope_loss(lam, y_t, y_s, weight): ...
```

### `trainer.py`

Responsibility:

- assemble the total objective

## Tensor Shapes

Teacher chart output:

```python
{
    "phi": Tensor[B, K, T],
    "y": Tensor[B, K, T],
    "lambda": Tensor[T],
    "weight": Tensor[B, K, T],
}
```

Student chart output:

```python
{
    "phi": Tensor[B, K, T],
    "y": Tensor[B, K, T],
}
```

Where:

- `B` is batch size
- `K` is number of anchor layers
- `T` is sequence length

## Training Sequence

The intended experiment order is:

1. `L_task + lambda_y * L_y`
2. add `L_angle`
3. add `L_slope`

This yields a clean internal progression:

1. learn the chart
2. learn local angle preservation
3. learn local slope evolution

## Status Note

This document defines the next method target.

Current runnable code in the repository still corresponds to the earlier `DistiLLM-2 + Map Projection V1` integration.
The next implementation phase should replace the V1 alignment objective with the pure Mercator objective defined here.
