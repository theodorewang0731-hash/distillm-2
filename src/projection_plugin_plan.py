"""Plugin-style staging plan for Mercator V2 (MPCCD).

This module does not change the current trainer behavior.
It only formalizes the V1/V2 projection-plugin decomposition so the project
can keep Mercator v5 as the first executable line and open the full
multi-projection Mercator V2 family in a later stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ProjectionPluginSpec:
    name: str
    role: str
    enabled_by_default: bool
    stage: str
    notes: str


@dataclass(frozen=True)
class ProjectionPluginPlan:
    stage: str
    method_name: str
    enabled_plugins: Tuple[ProjectionPluginSpec, ...]
    default_hyperparameters: Dict[str, float]


MERCATOR_MAIN = ProjectionPluginSpec(
    name="mercator_main",
    role="Conformal main branch based on the Mercator chart.",
    enabled_by_default=True,
    stage="v1",
    notes="Matches the current Mercator v5 executable line.",
)

EQUAL_AREA = ProjectionPluginSpec(
    name="equal_area_compensation",
    role="Area-preserving compensation branch on y_A = sin(phi).",
    enabled_by_default=False,
    stage="v2",
    notes="Adds point-level equal-area alignment without changing the V1 main line.",
)

BAND_MASS = ProjectionPluginSpec(
    name="band_mass_conservation",
    role="Equal-area band mass conservation branch.",
    enabled_by_default=False,
    stage="v2",
    notes="Adds band-level mass preservation on uniformly spaced equal-area bands.",
)

EQUIDISTANT = ProjectionPluginSpec(
    name="equidistant_radial",
    role="Azimuthal-equidistant radial preservation branch.",
    enabled_by_default=False,
    stage="v2",
    notes="Adds center-relative great-circle radius preservation.",
)


def get_projection_plugin_plan(stage: str) -> ProjectionPluginPlan:
    """Return the staged plugin plan for Mercator V1 or Mercator V2 (MPCCD)."""

    normalized = stage.lower()
    if normalized == "v1":
        return ProjectionPluginPlan(
            stage="v1",
            method_name="Mercator Structural Distillation (MSD)",
            enabled_plugins=(MERCATOR_MAIN,),
            default_hyperparameters={
                "lambda_y": 1.0,
                "lambda_a": 0.5,
                "lambda_s": 0.25,
            },
        )

    if normalized == "v2":
        return ProjectionPluginPlan(
            stage="v2",
            method_name="Mercator Structural Distillation V2 (MPCCD)",
            enabled_plugins=(MERCATOR_MAIN, EQUAL_AREA, BAND_MASS, EQUIDISTANT),
            default_hyperparameters={
                "lambda_y": 1.0,
                "lambda_a": 0.5,
                "lambda_s": 0.25,
                "beta_1": 0.10,
                "beta_2": 0.05,
                "beta_3": 0.05,
            },
        )

    raise ValueError(f"Unknown projection plugin stage: {stage}")
