"""Public embedding and provider-contract API for ``fari``.

API status: stable (version 1). See ``doc/contracts.md`` for the v1 scope and
compatibility policy.

External callers such as Emacs integrations and scripts import from
``fari.api`` rather than reaching into internal synthesis or preparation
modules directly.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from . import config as configlib, contract, errors, manifest, prep, synth, usage
from .adapters.contract import CancelToken
from .errors import (
    AUTHENTICATION,
    CANCELLED,
    COST_LIMIT,
    DEPENDENCY,
    ERROR_CODES,
    EXIT_CODES,
    IDEMPOTENCY_CONFLICT,
    INTERNAL,
    INVALID_CONFIGURATION,
    INVALID_REQUEST,
    PARTIAL,
    PROVIDER_FAILED,
    STORAGE,
    THROTTLED,
    UNSUPPORTED_SCHEMA,
    FariError,
)
from .pipeline import Result, speak
from .script import Segment

API_STATUS = "stable"
API_VERSION = 1


def validate_speak_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a ``fari.speak-request/1`` mapping and return the normalized request."""
    return contract.validate_speak_request(request)


def speak_request(
    request: Mapping[str, Any],
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and execute a ``fari.speak-request/1``, returning the speak result dict.

    Raises ``FariError`` for request, configuration, authentication, provider,
    idempotency, dependency, storage, cost-limit, cancellation, or internal
    failures.
    """
    return contract.execute_speak_request(request, configuration=config)


def default_config() -> dict[str, dict[str, Any]]:
    """Return a mutable copy of the built-in default configuration."""
    return deepcopy(configlib.DEFAULTS)


def load_config(
    path: Path | None = None,
    environ: dict[str, str] | None = None,
) -> tuple[dict[str, dict[str, Any]], Path]:
    """Load resolved configuration from defaults, file, and environment."""
    return configlib.load(path, environ)


def prep_backends() -> tuple[str, ...]:
    """Return supported preparation backend identifiers."""
    return prep.BACKENDS


def prep_available(backend: str) -> bool:
    """Report whether ``backend`` has its required credential or command."""
    return prep.available(backend)


def synth_interpreter(configured: str = "") -> Path | None:
    """Return the resolved local synthesis interpreter, if available."""
    return synth.interpreter(configured)


def synth_socket_path() -> Path:
    """Return the local synthesis daemon socket path."""
    return synth.socket_path()


def usage_summary(path: Path | None = None) -> dict[str, Any]:
    """Return aggregated counts and USD totals from the usage receipt ledger."""
    return usage.summarize(usage.read_all(path))


def handoff(
    take_or_path: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """Export a self-contained ``fari.manifest/1`` handoff bundle for a take."""
    return manifest.handoff_take(take_or_path, **kwargs)


__all__ = [
    "API_STATUS",
    "API_VERSION",
    "AUTHENTICATION",
    "CANCELLED",
    "COST_LIMIT",
    "CancelToken",
    "DEPENDENCY",
    "ERROR_CODES",
    "EXIT_CODES",
    "FariError",
    "IDEMPOTENCY_CONFLICT",
    "INTERNAL",
    "INVALID_CONFIGURATION",
    "INVALID_REQUEST",
    "PARTIAL",
    "PROVIDER_FAILED",
    "Result",
    "STORAGE",
    "Segment",
    "THROTTLED",
    "UNSUPPORTED_SCHEMA",
    "default_config",
    "handoff",
    "load_config",
    "prep_available",
    "prep_backends",
    "speak",
    "speak_request",
    "synth_interpreter",
    "synth_socket_path",
    "usage_summary",
    "validate_speak_request",
]
