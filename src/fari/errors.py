"""Structured error codes, exit status mapping, and central exception translation."""

from __future__ import annotations

import errno
import http.client
import socket
import ssl
import subprocess
import tomllib
from typing import Any

# Machine-facing error codes for the fari.result/1 envelope and fari.api.
INVALID_REQUEST = "invalid_request"
INVALID_CONFIGURATION = "invalid_configuration"
UNSUPPORTED_SCHEMA = "unsupported_schema"
AUTHENTICATION = "authentication"
THROTTLED = "throttled"
PROVIDER_FAILED = "provider_failed"
PARTIAL = "partial"
IDEMPOTENCY_CONFLICT = "idempotency_conflict"
DEPENDENCY = "dependency"
STORAGE = "storage"
COST_LIMIT = "cost_limit"
CANCELLED = "cancelled"
INTERNAL = "internal"

EXIT_CODES: dict[str, int] = {
    INVALID_REQUEST: 2,
    INVALID_CONFIGURATION: 2,
    UNSUPPORTED_SCHEMA: 2,
    AUTHENTICATION: 3,
    THROTTLED: 3,
    PROVIDER_FAILED: 4,
    PARTIAL: 4,
    IDEMPOTENCY_CONFLICT: 5,
    DEPENDENCY: 6,
    STORAGE: 6,
    COST_LIMIT: 6,
    CANCELLED: 130,
    INTERNAL: 1,
}

ERROR_CODES: tuple[str, ...] = tuple(EXIT_CODES.keys())
SCOPES: tuple[str, ...] = ("run", "item")

# Extra optional keys permitted in the serialized error object.
ERROR_EXTRA_KEYS: frozenset[str] = frozenset({"resume", "operation", "take_id", "detail"})

_RETRYABLE_STORAGE_ERRNOS: frozenset[int] = frozenset(
    code
    for code in (
        getattr(errno, "ENOSPC", None),
        getattr(errno, "EDQUOT", None),
    )
    if isinstance(code, int)
)

_DEPENDENCY_HINTS: tuple[str, ...] = (
    "ffmpeg is required",
    "mpv is required",
    "synthesis interpreter",
    "fari-ui",
    "overlay binary",
    "not found in path",
    "missing binary",
)


class FariError(Exception):
    """Structured error carrying a typed code, exit status, scope, and retryability."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        scope: str = "run",
        **extra: Any,
    ) -> None:
        if code not in EXIT_CODES:
            raise ValueError(f"unknown error code: {code!r}")
        if scope not in SCOPES:
            raise ValueError(f"invalid error scope: {scope!r}")
        unknown_extra = set(extra) - ERROR_EXTRA_KEYS
        if unknown_extra:
            names = ", ".join(sorted(unknown_extra))
            raise ValueError(f"unsupported error extra field(s): {names}")
        clean_message = _one_line(message)
        super().__init__(clean_message)
        self.code = code
        self.message = clean_message
        self.retryable = bool(retryable)
        self.scope = scope
        self.extra: dict[str, Any] = {k: v for k, v in extra.items() if v is not None}

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.code]

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "scope": self.scope,
        }
        for key, value in self.extra.items():
            if value is not None:
                doc[key] = value
        return doc


class PartialAudioError(RuntimeError):
    """Raised when a run fails after producing part of the requested audio."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        take_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = bool(retryable)
        self.take_id = take_id


class DependencyError(FileNotFoundError):
    """Raised when an external binary, interpreter, or runtime asset is missing."""


def _one_line(value: object) -> str:
    return " ".join(str(value).split())


def _is_dependency_missing(error: FileNotFoundError) -> bool:
    if isinstance(error, DependencyError):
        return True
    lowered = str(error).lower()
    return any(hint in lowered for hint in _DEPENDENCY_HINTS)


def _is_enospc_like(error: OSError) -> bool:
    err_no = getattr(error, "errno", None)
    if isinstance(err_no, int) and err_no in _RETRYABLE_STORAGE_ERRNOS:
        return True
    lowered = str(error).lower()
    return "no space left on device" in lowered or "disk quota exceeded" in lowered


def from_exception(
    error: BaseException,
    *,
    route: str | None = None,
    config_context: bool = False,
) -> FariError:
    """Translate any exception into a ``FariError`` with a defined exit code."""
    if isinstance(error, FariError):
        return error

    if isinstance(error, KeyboardInterrupt):
        return FariError(CANCELLED, "interrupted")

    if isinstance(error, InterruptedError):
        msg = _one_line(error) or "cancelled"
        return FariError(CANCELLED, msg)

    from . import credentials, library, policy, protocol, region
    from .adapters import http_transport

    if isinstance(error, region.CaptureCancelled):
        return FariError(CANCELLED, _one_line(error) or "capture cancelled")

    if isinstance(error, PartialAudioError):
        return FariError(
            PARTIAL,
            _one_line(error) or "synthesis failed after producing partial audio",
            retryable=error.retryable,
            take_id=error.take_id,
        )

    if isinstance(error, (policy.CostLimitError, policy.PrepayExhaustedError)):
        return FariError(COST_LIMIT, _one_line(error))

    if isinstance(error, credentials.MissingCredentialError):
        return FariError(AUTHENTICATION, _one_line(error))

    if isinstance(error, http_transport.MissingPermissionError):
        if route and not getattr(error, "route", None):
            error.route = route
        notice = getattr(error, "notice", None)
        if notice:
            msg = _one_line(notice)
        elif error.already_recorded:
            msg = _one_line(error.reason)
        else:
            msg = http_transport.format_http_error(error, route)
        return FariError(AUTHENTICATION, msg)

    if isinstance(error, (http_transport.RateLimitError, http_transport.QuotaExhaustedError)):
        if route and not getattr(error, "route", None):
            error.route = route
        return FariError(
            THROTTLED,
            http_transport.format_http_error(error, route),
            retryable=True,
        )

    partial = bool(getattr(error, "_fari_partial_audio", False))
    take_id = getattr(error, "_fari_take_id", None)
    take_extra = {"take_id": str(take_id)} if take_id else {}

    if isinstance(error, http_transport.HttpRequestError):
        if route and not getattr(error, "route", None):
            error.route = route
        formatted = http_transport.format_http_error(error, route)
        if error.status in {401, 403}:
            return FariError(AUTHENTICATION, formatted, **take_extra)
        if error.status == 402:
            return FariError(COST_LIMIT, formatted, **take_extra)
        if error.status == 429:
            return FariError(THROTTLED, formatted, retryable=True, **take_extra)
        transient = bool(error.retriable) or error.status == 0 or error.status >= 500
        code = PARTIAL if partial else PROVIDER_FAILED
        return FariError(code, formatted, retryable=transient, **take_extra)

    if isinstance(
        error,
        (
            TimeoutError,
            socket.timeout,
            socket.gaierror,
            ssl.SSLError,
            http.client.HTTPException,
            ConnectionRefusedError,
            ConnectionResetError,
            ConnectionAbortedError,
        ),
    ):
        code = PARTIAL if partial else PROVIDER_FAILED
        return FariError(code, _one_line(error) or type(error).__name__, retryable=True, **take_extra)

    if isinstance(error, (protocol.SynthesisError, policy.PlausibilityError)):
        code = PARTIAL if partial else PROVIDER_FAILED
        return FariError(code, _one_line(error), retryable=False, **take_extra)

    if isinstance(error, subprocess.CalledProcessError):
        return FariError(DEPENDENCY, _one_line(error))

    if isinstance(error, policy.PolicyError):
        return FariError(INVALID_CONFIGURATION, _one_line(error))

    if isinstance(error, library.LibraryError):
        msg = _one_line(error)
        if "unsupported" in msg.lower() and "schema" in msg.lower():
            return FariError(UNSUPPORTED_SCHEMA, msg)
        return FariError(INVALID_CONFIGURATION, msg)

    if isinstance(error, tomllib.TOMLDecodeError):
        return FariError(INVALID_CONFIGURATION, _one_line(error))

    if isinstance(error, FileNotFoundError):
        if _is_dependency_missing(error):
            return FariError(DEPENDENCY, _one_line(error))
        return FariError(STORAGE, _one_line(error), retryable=False)

    if isinstance(error, PermissionError):
        msg = _one_line(error)
        if "capability" in msg.lower():
            return FariError(AUTHENTICATION, msg)
        return FariError(STORAGE, msg, retryable=False)

    if isinstance(error, OSError):
        return FariError(STORAGE, _one_line(error), retryable=_is_enospc_like(error))

    if isinstance(error, ValueError):
        code = INVALID_CONFIGURATION if config_context else INVALID_REQUEST
        return FariError(code, _one_line(error))

    if partial:
        return FariError(PARTIAL, _one_line(error) or type(error).__name__, **take_extra)

    detail = _one_line(error)
    msg = f"{type(error).__name__}: {detail}" if detail else type(error).__name__
    return FariError(INTERNAL, msg)


__all__ = [
    "AUTHENTICATION",
    "CANCELLED",
    "COST_LIMIT",
    "DEPENDENCY",
    "DependencyError",
    "ERROR_CODES",
    "ERROR_EXTRA_KEYS",
    "EXIT_CODES",
    "FariError",
    "IDEMPOTENCY_CONFLICT",
    "INTERNAL",
    "INVALID_CONFIGURATION",
    "INVALID_REQUEST",
    "PARTIAL",
    "PROVIDER_FAILED",
    "PartialAudioError",
    "SCOPES",
    "STORAGE",
    "THROTTLED",
    "UNSUPPORTED_SCHEMA",
    "from_exception",
]
