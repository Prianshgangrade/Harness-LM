"""Structured error types shared by every HARNESS-LM layer (context/02 section 1; stdlib only).

Every library error is a `HarnessError` carrying a machine-readable `ErrorCode`, the component that raised it, a
`recoverable` flag and JSON-safe `details`. The subclasses also inherit the builtin exception that legacy call sites
catch (`ValueError`, `FileNotFoundError`, `RuntimeError`), so `except FileNotFoundError` keeps working for a missing
asset. The API maps these to `contracts.EdgeError` bodies with `to_dict()`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import Enum
from typing import Any

__all__ = [
    "AssetError",
    "ConfigError",
    "ContextOverflowError",
    "CorpusUnavailableError",
    "EngineNotReadyError",
    "ErrorCode",
    "GenerationError",
    "GenerationTimeoutError",
    "GeneratorUnavailableError",
    "HarnessError",
    "OfflineViolationError",
    "json_safe",
]


class ErrorCode(str, Enum):
    """Stable error codes (value == name)."""

    VALIDATION_ERROR = "VALIDATION_ERROR"
    CONFIG_INVALID = "CONFIG_INVALID"
    ASSET_MISSING = "ASSET_MISSING"
    ASSET_CHECKSUM_MISMATCH = "ASSET_CHECKSUM_MISMATCH"
    ASSET_NOT_IN_MANIFEST = "ASSET_NOT_IN_MANIFEST"
    MANIFEST_MISSING = "MANIFEST_MISSING"
    MANIFEST_INVALID = "MANIFEST_INVALID"
    CORPUS_UNAVAILABLE = "CORPUS_UNAVAILABLE"
    INDEX_BUILD_FAILED = "INDEX_BUILD_FAILED"
    ENGINE_NOT_READY = "ENGINE_NOT_READY"
    CONTEXT_OVERFLOW = "CONTEXT_OVERFLOW"
    GENERATION_FAILED = "GENERATION_FAILED"
    GENERATION_TIMEOUT = "GENERATION_TIMEOUT"
    OFFLINE_POLICY_VIOLATION = "OFFLINE_POLICY_VIOLATION"
    INTERNAL_ERROR = "INTERNAL_ERROR"


def json_safe(value: Any, _depth: int = 0) -> Any:
    """Convert `value` into plain JSON types (dict/list/str/int/float/bool/None); unknown objects become `str()`.

    Non-finite floats become strings (JSON has no NaN/Infinity); recursion is capped to stay safe on cycles.
    """
    if _depth > 20:
        return str(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, Enum):
        return json_safe(value.value, _depth + 1)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {str(k): json_safe(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=str) if isinstance(value, (set, frozenset)) else value
        return [json_safe(v, _depth + 1) for v in items]
    return str(value)


class HarnessError(Exception):
    """Base class of every structured HARNESS-LM error."""

    code: ErrorCode = ErrorCode.INTERNAL_ERROR

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode | None = None,
        component: str = "",
        details: Mapping[str, Any] | None = None,
        recoverable: bool = True,
    ) -> None:
        super().__init__(message)
        self.message = str(message)
        if code is not None:
            # instance attribute shadows the class default (e.g. AssetError used with ASSET_CHECKSUM_MISMATCH)
            self.code = ErrorCode(code)
        self.component = component
        self.details: dict[str, Any] = dict(details or {})
        self.recoverable = recoverable

    def __str__(self) -> str:
        return self.message

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe `{"code", "message", "component", "recoverable", "details"}`."""
        return {
            "code": self.code.value,
            "message": self.message,
            "component": self.component,
            "recoverable": self.recoverable,
            "details": json_safe(self.details),
        }


class ConfigError(HarnessError, ValueError):
    code = ErrorCode.CONFIG_INVALID


class AssetError(HarnessError, FileNotFoundError):
    """Missing / unverifiable asset; also used with ASSET_CHECKSUM_MISMATCH, ASSET_NOT_IN_MANIFEST,
    MANIFEST_MISSING and MANIFEST_INVALID."""

    code = ErrorCode.ASSET_MISSING


class CorpusUnavailableError(HarnessError, FileNotFoundError):
    code = ErrorCode.CORPUS_UNAVAILABLE


class GeneratorUnavailableError(HarnessError, RuntimeError):
    """No usable generator (llama_cpp missing, model not loaded). `GeneratorUnavailableError("msg")` must work."""

    code = ErrorCode.ENGINE_NOT_READY


EngineNotReadyError = GeneratorUnavailableError


class ContextOverflowError(HarnessError, ValueError):
    code = ErrorCode.CONTEXT_OVERFLOW


class GenerationError(HarnessError, RuntimeError):
    code = ErrorCode.GENERATION_FAILED


class GenerationTimeoutError(GenerationError):
    code = ErrorCode.GENERATION_TIMEOUT


class OfflineViolationError(HarnessError, RuntimeError):
    code = ErrorCode.OFFLINE_POLICY_VIOLATION
