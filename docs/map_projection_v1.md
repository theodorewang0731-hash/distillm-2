# Map Projection V1

1. single teacher
2. token-level hidden alignment
3. sparse layer mapping
4. bottleneck projector
5. total loss = distillm2 loss + lambda * map loss

## Scope

- Only one teacher model is used in V1.
- Hidden alignment is computed on all valid tokens, with padding filtered by `attention_mask`.
- Teacher hidden states are always collected under `torch.no_grad()`.
- Layer indices refer to transformer block outputs; `last` means the final hidden state.
- The projector must support `student_dim -> teacher_dim`.

## Sparse Layer Mapping

```text
0 -> 0
9 -> 16
18 -> 32
27 -> 48
last -> last
```

## V1 Forward Path

`run_distillm.py` enables `output_hidden_states=True` for both student and teacher, `distillm_trainer.py` computes the base DistiLLM-2 loss first, and `MapProjectionAligner` adds a masked token-level map loss on the configured layer pairs.
