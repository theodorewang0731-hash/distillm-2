from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence, Tuple, Union

import torch
import torch.nn as nn

from map_projection_losses import masked_cosine_loss, masked_mse_loss


LayerRef = Union[int, str]
LayerPair = Tuple[LayerRef, LayerRef]
DEFAULT_TEACHER_ID = "teacher_0"


def _parse_layer_ref(layer_ref: Union[str, int]) -> LayerRef:
    if isinstance(layer_ref, int):
        return layer_ref

    normalized = str(layer_ref).strip().lower()
    if normalized == "last":
        return "last"
    if normalized.lstrip("-").isdigit():
        return int(normalized)
    raise ValueError(f"Unsupported layer reference: {layer_ref}")


def parse_layer_pairs(raw_layer_pairs: Sequence[Union[str, Sequence[Union[str, int]]]]) -> List[LayerPair]:
    parsed_pairs: List[LayerPair] = []
    for pair in raw_layer_pairs:
        if isinstance(pair, str):
            if "->" not in pair:
                raise ValueError(f"Layer pair '{pair}' must use the format 'student->teacher'.")
            student_ref, teacher_ref = pair.split("->", maxsplit=1)
        elif isinstance(pair, Sequence) and len(pair) == 2:
            student_ref, teacher_ref = pair
        else:
            raise ValueError(f"Unsupported layer pair specification: {pair}")

        parsed_pairs.append((_parse_layer_ref(student_ref), _parse_layer_ref(teacher_ref)))

    return parsed_pairs


@dataclass
class MapProjectionConfig:
    enabled: bool = False
    layer_pairs: List[LayerPair] = field(default_factory=list)
    projection_type: str = "bottleneck"
    weight: float = 0.0
    hidden_size_student: int = 0
    hidden_size_teacher: int = 0
    use_cosine: bool = False
    teacher_specs: List["TeacherSpec"] = field(default_factory=list)
    aggregation: str = "weighted_sum"

    @classmethod
    def from_training_args(
        cls,
        training_args,
        hidden_size_student: int,
        hidden_size_teacher: int,
    ) -> "MapProjectionConfig":
        raw_layer_pairs = getattr(training_args, "map_layer_pairs", None) or []
        return cls(
            enabled=getattr(training_args, "use_map_projection", False),
            layer_pairs=parse_layer_pairs(raw_layer_pairs),
            projection_type=getattr(training_args, "map_projection_type", "bottleneck"),
            weight=getattr(training_args, "map_projection_weight", 0.0),
            hidden_size_student=hidden_size_student,
            hidden_size_teacher=hidden_size_teacher,
            use_cosine=getattr(training_args, "map_use_cosine", False),
        )

    def resolved_teacher_specs(self) -> List["TeacherSpec"]:
        if self.teacher_specs:
            return self.teacher_specs

        if not self.enabled:
            return []

        return [
            TeacherSpec(
                teacher_id=DEFAULT_TEACHER_ID,
                hidden_size=self.hidden_size_teacher,
                weight=1.0,
                layer_pairs=self.layer_pairs,
                projection_type=self.projection_type,
            )
        ]


@dataclass
class TeacherSpec:
    teacher_id: str
    hidden_size: int
    num_hidden_layers: int = 0
    weight: float = 1.0
    layer_pairs: List[LayerPair] = field(default_factory=list)
    projection_type: str = "bottleneck"


@dataclass
class MapProjectionOutput:
    total_map_loss: torch.Tensor
    per_teacher_losses: Dict[str, torch.Tensor] = field(default_factory=dict)
    per_pair_losses: Dict[str, torch.Tensor] = field(default_factory=dict)


class LayerProjector(nn.Module):
    def __init__(
        self,
        student_dim: int,
        teacher_dim: int,
        projection_type: str = "linear",
    ) -> None:
        super().__init__()
        if projection_type == "linear":
            self.projector = nn.Linear(student_dim, teacher_dim)
        elif projection_type == "bottleneck":
            bottleneck_dim = max(1, min(student_dim, teacher_dim) // 2)
            self.projector = nn.Sequential(
                nn.Linear(student_dim, bottleneck_dim),
                nn.GELU(),
                nn.Linear(bottleneck_dim, teacher_dim),
            )
        else:
            raise ValueError(f"Unsupported projection_type: {projection_type}")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.projector(hidden_states)


class TeacherProjectorBank(nn.Module):
    def __init__(self, hidden_size_student: int, teacher_specs: Sequence[TeacherSpec]) -> None:
        super().__init__()
        self.hidden_size_student = hidden_size_student
        self.teacher_specs = {spec.teacher_id: spec for spec in teacher_specs}
        self.projectors = nn.ModuleDict()

        for spec in teacher_specs:
            if not spec.layer_pairs:
                raise ValueError(f"Teacher '{spec.teacher_id}' has no layer_pairs configured.")

            for student_ref, teacher_ref in spec.layer_pairs:
                self.projectors[self._projector_key(spec.teacher_id, student_ref, teacher_ref)] = LayerProjector(
                    student_dim=self.hidden_size_student,
                    teacher_dim=spec.hidden_size,
                    projection_type=spec.projection_type,
                )

    def project(
        self,
        teacher_id: str,
        student_layer: LayerRef,
        teacher_layer: LayerRef,
        student_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        projector = self.projectors[self._projector_key(teacher_id, student_layer, teacher_layer)]
        return projector(student_hidden_states)

    @staticmethod
    def _projector_key(teacher_id: str, student_ref: LayerRef, teacher_ref: LayerRef) -> str:
        return f"{teacher_id}:{student_ref}_to_{teacher_ref}"


class MultiTeacherAligner(nn.Module):
    def __init__(self, config: MapProjectionConfig) -> None:
        super().__init__()
        self.config = config
        self.teacher_specs = self.config.resolved_teacher_specs()
        self.teacher_spec_by_id = {spec.teacher_id: spec for spec in self.teacher_specs}

        if not self.config.enabled:
            self.projector_bank = None
            return
        if not self.teacher_specs:
            raise ValueError("Map projection is enabled but no teacher specs were resolved.")

        self.projector_bank = TeacherProjectorBank(
            hidden_size_student=self.config.hidden_size_student,
            teacher_specs=self.teacher_specs,
        )

    def forward(
        self,
        student_hidden_states: Sequence[torch.Tensor],
        teacher_hidden_states_by_id: Mapping[str, Sequence[torch.Tensor]],
        attention_mask: torch.Tensor,
    ) -> MapProjectionOutput:
        if not self.config.enabled:
            return MapProjectionOutput(total_map_loss=attention_mask.new_zeros((), dtype=torch.float32))

        per_teacher_losses: Dict[str, torch.Tensor] = {}
        per_pair_losses: Dict[str, torch.Tensor] = {}

        for teacher_spec in self.teacher_specs:
            teacher_hidden_states = teacher_hidden_states_by_id.get(teacher_spec.teacher_id)
            if teacher_hidden_states is None:
                raise KeyError(f"Missing hidden states for teacher '{teacher_spec.teacher_id}'.")

            teacher_total_loss = None
            for student_ref, teacher_ref in teacher_spec.layer_pairs:
                student_hidden = self._resolve_hidden_state(student_hidden_states, student_ref)
                teacher_hidden = self._resolve_hidden_state(teacher_hidden_states, teacher_ref)
                projected_student_hidden = self.projector_bank.project(
                    teacher_id=teacher_spec.teacher_id,
                    student_layer=student_ref,
                    teacher_layer=teacher_ref,
                    student_hidden_states=student_hidden,
                )

                if self.config.use_cosine:
                    pair_loss = masked_cosine_loss(projected_student_hidden, teacher_hidden, attention_mask)
                else:
                    pair_loss = masked_mse_loss(projected_student_hidden, teacher_hidden, attention_mask)

                pair_key = self._pair_key(teacher_spec.teacher_id, student_ref, teacher_ref)
                per_pair_losses[pair_key] = pair_loss
                teacher_total_loss = pair_loss if teacher_total_loss is None else teacher_total_loss + pair_loss

            per_teacher_losses[teacher_spec.teacher_id] = teacher_total_loss / len(teacher_spec.layer_pairs)

        total_map_loss = self._aggregate_teacher_losses(per_teacher_losses)
        return MapProjectionOutput(
            total_map_loss=total_map_loss,
            per_teacher_losses=per_teacher_losses,
            per_pair_losses=per_pair_losses,
        )

    def _aggregate_teacher_losses(self, per_teacher_losses: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if not per_teacher_losses:
            return torch.tensor(0.0)

        if self.config.aggregation == "weighted_sum":
            total = None
            for teacher_spec in self.teacher_specs:
                teacher_loss = teacher_spec.weight * per_teacher_losses[teacher_spec.teacher_id]
                total = teacher_loss if total is None else total + teacher_loss
            return total

        if self.config.aggregation == "mean":
            return torch.stack(list(per_teacher_losses.values())).mean()

        raise ValueError(f"Unsupported map projection aggregation: {self.config.aggregation}")

    @staticmethod
    def _pair_key(teacher_id: str, student_ref: LayerRef, teacher_ref: LayerRef) -> str:
        return f"{teacher_id}:{student_ref}->{teacher_ref}"

    @staticmethod
    def _resolve_hidden_state(hidden_states: Sequence[torch.Tensor], layer_ref: LayerRef) -> torch.Tensor:
        if not hidden_states:
            raise ValueError("hidden_states must be a non-empty sequence.")

        if layer_ref == "last":
            return hidden_states[-1]

        hidden_state_index = layer_ref + 1
        if hidden_state_index >= len(hidden_states) or hidden_state_index < 0:
            raise IndexError(
                f"Layer index {layer_ref} is out of range for hidden_states with {len(hidden_states) - 1} layers."
            )
        return hidden_states[hidden_state_index]


class MapProjectionAligner(nn.Module):
    def __init__(self, config: MapProjectionConfig) -> None:
        super().__init__()
        self.config = config
        self.default_teacher_id = DEFAULT_TEACHER_ID
        self.multi_teacher_aligner = MultiTeacherAligner(config)

    def forward(
        self,
        student_hidden_states: Sequence[torch.Tensor],
        teacher_hidden_states: Sequence[torch.Tensor],
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        output = self.multi_teacher_aligner(
            student_hidden_states=student_hidden_states,
            teacher_hidden_states_by_id={self.default_teacher_id: teacher_hidden_states},
            attention_mask=attention_mask,
        )
        return output.total_map_loss

    @staticmethod
    def _projector_key(student_ref: LayerRef, teacher_ref: LayerRef) -> str:
        return f"{student_ref}_to_{teacher_ref}"

    @staticmethod
    def _resolve_hidden_state(hidden_states: Sequence[torch.Tensor], layer_ref: LayerRef) -> torch.Tensor:
        return MultiTeacherAligner._resolve_hidden_state(hidden_states, layer_ref)
