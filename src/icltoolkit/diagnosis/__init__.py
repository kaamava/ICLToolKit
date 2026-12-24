"""Episode perturbations and paired comparisons."""

from .attention import attention_by_span
from .explain import DEFAULT_PROBES, PROBES, explain_plan
from .perturbations import (
    SUPPORTED_PERTURBATIONS,
    apply_perturbation,
    build_diagnostic_plan,
    compare_paired_reports,
)

__all__ = [
    "attention_by_span",
    "DEFAULT_PROBES",
    "PROBES",
    "explain_plan",
    "SUPPORTED_PERTURBATIONS",
    "apply_perturbation",
    "build_diagnostic_plan",
    "compare_paired_reports",
]
