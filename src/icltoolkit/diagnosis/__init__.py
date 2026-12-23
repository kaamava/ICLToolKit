"""Episode perturbations and paired comparisons."""

from .perturbations import (
    SUPPORTED_PERTURBATIONS,
    apply_perturbation,
    build_diagnostic_plan,
    compare_paired_reports,
)

__all__ = [
    "SUPPORTED_PERTURBATIONS",
    "apply_perturbation",
    "build_diagnostic_plan",
    "compare_paired_reports",
]
