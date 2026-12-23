"""VLMEvalKit integration for revision 3af744d."""

from .discovery import (
    VLMEVALKIT_BASELINE_COMMIT,
    DatasetInfo,
    VLMEvalKitDiscovery,
    check_combination_supported,
    discover_vlmevalkit,
    is_vlmevalkit_installed,
    resolve_dataset_alias,
)
from .runner import VLMEVAL_FAIL_MSG, VLMEvalKitAdapterRunner, audit_result_rows
from .wrappers import (
    EpisodeBinder,
    ICLDatasetWrapper,
    ICLInjectedPrompt,
    ICLModelWrapper,
    inject_demos_into_native_prompt,
)

__all__ = [
    "DatasetInfo",
    "EpisodeBinder",
    "ICLDatasetWrapper",
    "ICLInjectedPrompt",
    "ICLModelWrapper",
    "VLMEVALKIT_BASELINE_COMMIT",
    "VLMEVAL_FAIL_MSG",
    "VLMEvalKitAdapterRunner",
    "VLMEvalKitDiscovery",
    "audit_result_rows",
    "check_combination_supported",
    "discover_vlmevalkit",
    "inject_demos_into_native_prompt",
    "is_vlmevalkit_installed",
    "resolve_dataset_alias",
]
