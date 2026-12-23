from __future__ import annotations


class ICLToolKitError(Exception):
    """Base exception for all ICLToolKit errors."""


class ConfigError(ICLToolKitError):
    """Raised when configuration or recipe files are invalid."""


class BankBuildError(ICLToolKitError):
    """Raised when demonstration bank construction fails or violates constraints."""


class SelectionError(ICLToolKitError):
    """Raised when demonstration selection encounters an invalid configuration."""


class PromptBudgetError(ICLToolKitError):
    """Raised when a rendered prompt exceeds configured image/character/token budgets."""


class BackendCapabilityError(ICLToolKitError):
    """Raised when a requested format or modality is unsupported by a model backend."""


class BackendExecutionError(ICLToolKitError):
    """Raised when a model backend fails to execute a request."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        state_unknown: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.state_unknown = state_unknown
        self.status_code = status_code


class DataLeakageError(ICLToolKitError):
    """Raised when evaluation samples or groups leak into bank or SFT training pools."""


class SupervisionFormatError(ICLToolKitError):
    """Raised when the requested SFT supervision mode cannot be represented accurately."""


class StalePredictionError(ICLToolKitError):
    """Raised when attempting to bind predictions from an older episode version."""


class VLMEvalKitIntegrationError(ICLToolKitError):
    """Raised on unsupported or invalid VLMEvalKit integration states."""
