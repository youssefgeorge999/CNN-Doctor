"""Pydantic schemas for structured LLM diagnosis and hybrid repair planning."""
from typing import Literal
from pydantic import BaseModel, Field


class FaultDiagnosis(BaseModel):
    fault_type: Literal[
        "row_norm_outlier",
        "many_zero_weights",
        "non_finite_weights",
        "behavioral_symptom",
        "unknown",
    ]
    target_parameter: str = Field(description="Exact state_dict parameter name, e.g. 'classifier.3.weight' or 'features.7.weight'.")
    affected_indices: list[int] = Field(default_factory=list, description="Affected row/class indices if applicable, else empty.")
    severity: Literal["low", "medium", "high"]
    evidence: str = Field(description="Concise evidence citing exact metrics from the diagnostic report.")


class RepairStep(BaseModel):
    priority: int = Field(description="Execution order (1 = first). Fix earlier feature layers before the output head.")
    action: Literal[
        "rescale_rows",
        "reinit_zero_filters",
        "replace_non_finite",
        "custom_weight_edit",
        "fine_tune_layer",
        "no_action",
    ]
    target_parameter: str
    target_indices: list[int] = Field(default_factory=list)
    python_code: str | None = Field(
        default=None,
        description="Required only when action='custom_weight_edit'. Short PyTorch snippet modifying tensor `w` in-place (e.g. `w[7] *= -1.0`).",
    )
    rationale: str = Field(description="Why this action and priority order will address the root cause.")


class DiagnosisReport(BaseModel):
    model_name: str
    root_cause_summary: str = Field(description="Root cause explanation separating damaged weights from downstream behavioral symptoms.")
    diagnosed_faults: list[FaultDiagnosis]
    repair_plan: list[RepairStep]
    confidence: float = Field(ge=0.0, le=1.0)