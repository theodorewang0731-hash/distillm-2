# Map Projection Redesign

## Why Redesign

V1 is intentionally narrow:

- single teacher
- token-level hidden alignment
- sparse layer mapping
- projector bank keyed only by layer pairs
- total loss added on top of DistiLLM-2

That is enough to validate the integration path, but it is not the right long-term abstraction for multi-teacher distillation.

The next interface should treat single-teacher mode as a degenerate case of multi-teacher mode, rather than as a separate implementation branch.

## Design Goals

- One interface must cover both single-teacher and multi-teacher setups.
- Teacher hidden extraction must remain fully `torch.no_grad()`.
- Alignment must always respect valid-token masking.
- Student and teacher hidden sizes must remain decoupled.
- The method must support heterogeneous teachers with different layer counts and hidden sizes.
- The trainer should not need teacher-specific branching scattered across its core loss path.
- The alignment module should expose diagnostics rich enough for later routing and ablation work.

## Interface Scaffold

The current interface scaffold should revolve around these four objects.

### 1. `TeacherSpec`

Each teacher is described explicitly:

- `teacher_id: str`
- `hidden_size: int`
- `num_hidden_layers: int = 0`
- `weight: float = 1.0`
- `layer_pairs: list[LayerPair]`
- `projection_type: str = "bottleneck"`

Meaning:

- `teacher_id` gives the trainer and logger a stable handle.
- `hidden_size` allows per-teacher projector output dimensions.
- `weight` controls teacher-level aggregation.
- `layer_pairs` stays teacher-local, so different teachers can map different student layers.

### 2. `MapProjectionConfig`

The top-level config owns shared policy:

- `enabled: bool`
- `teacher_specs: list[TeacherSpec]`
- `weight: float`
- `use_cosine: bool`
- `aggregation: str`
- `hidden_size_student: int`

Compatibility rule:

- single-teacher mode may still populate legacy fields such as `layer_pairs`, `projection_type`, and `hidden_size_teacher`
- those fields should be normalized into one default `TeacherSpec`
- downstream modules should only consume resolved teacher specs

### 3. `TeacherProjectorBank`

Projectors should be organized by teacher and layer pair:

- key: `(teacher_id, student_layer, teacher_layer)`
- value: one projector from student hidden space into that teacher hidden space

This keeps heterogeneous teacher dimensions manageable and avoids hiding teacher-specific structure inside the trainer.

### 4. `MapProjectionOutput`

The aligner should return structure, not just one scalar:

- `total_map_loss`
- `per_teacher_losses`
- `per_pair_losses`

This is the minimum output needed for:

- clean trainer logging
- teacher-level ablations
- later routing or adaptive weighting work

## Aligner Contract

The main alignment module should follow this logical signature:

```python
output = multi_teacher_aligner(
    student_hidden_states=student_hidden_states,
    teacher_hidden_states_by_id=teacher_hidden_states_by_id,
    attention_mask=attention_mask,
)
```

Input expectations:

- `student_hidden_states` is one hidden-state tuple from the student
- `teacher_hidden_states_by_id` is a dictionary keyed by `teacher_id`
- `attention_mask` defines valid tokens and must at least mask padding

Output expectations:

- compute pair loss for each `(teacher_id, student_layer, teacher_layer)`
- average across layer pairs within each teacher
- aggregate teacher losses by explicit policy
- return structured diagnostics together with the final scalar map loss

## Aggregation Policy

Loss aggregation should be explicit, not implicit.

Recommended first-class options:

- `weighted_sum`
- `mean`

Not first pass:

- routed subset of teachers
- confidence-adaptive weighting
- token-wise or span-wise teacher selection

## Loss Structure

For each teacher `t`:

1. compute masked token-level alignment loss across that teacher's layer pairs
2. average within that teacher
3. aggregate across teachers with explicit weights

Top-level form:

`total_loss = base_distill_loss + lambda_map * aggregated_map_loss`

This keeps the base distillation objective independent from the map projection aggregation policy.

## Execution Boundary

The module boundary should stay clean:

- `src/map_projection.py`
  Responsibility: config objects, teacher specs, projector bank, aligner classes, structured outputs
- `src/map_projection_losses.py`
  Responsibility: masked alignment losses and small aggregation helpers if needed
- `src/run_distillm.py`
  Responsibility: parse teacher specs and instantiate the alignment config
- `src/distillm_trainer.py`
  Responsibility: request hidden states, call the aligner, and log diagnostics

Important separation:

- the aligner is responsible for alignment math
- the trainer is responsible for obtaining hidden states
- multi-teacher execution should allow serial teacher forward passes under `torch.no_grad()` to control memory

## Single-Teacher Compatibility Rule

The multi-teacher redesign should degrade naturally to single-teacher mode:

- one teacher spec
- one projector bank slice
- one teacher map loss
- same trainer call path

If single-teacher mode requires a different code path, the design is too fragmented.

## Suggested Next Implementation Sequence

1. Freeze `TeacherSpec`, `MapProjectionConfig`, `TeacherProjectorBank`, and `MapProjectionOutput`.
2. Keep `MapProjectionAligner` as a thin compatibility wrapper over `MultiTeacherAligner`.
3. Delay trainer refactors until the interface layer is stable.
4. After single-teacher compatibility is preserved, add synthetic multi-teacher forward coverage.
5. Only then consider more advanced ideas such as teacher routing, confidence weighting, span-aware matching, or shared projector families.

## Current Status

At this stage the redesign goal is only to freeze the interface scaffold.

- no new routing policy is introduced yet
- no multi-teacher trainer path is wired yet
- no new experiment claim is made yet

The immediate value is architectural: future single-teacher and multi-teacher methods can be discussed and implemented against one stable alignment interface.
