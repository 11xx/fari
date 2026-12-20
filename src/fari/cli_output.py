"""Single-line JSON result envelope output for ``--json`` CLI commands."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from .errors import FariError

RESULT_SCHEMA = "fari.result/1"


def success_envelope(result: Any) -> dict[str, Any]:
    """Build a ``fari.result/1`` success envelope around ``result``."""
    return {
        "schema": RESULT_SCHEMA,
        "ok": True,
        "result": result,
    }


def error_envelope(error: FariError) -> dict[str, Any]:
    """Build a ``fari.result/1`` error envelope around ``error``."""
    return {
        "schema": RESULT_SCHEMA,
        "ok": False,
        "error": error.to_dict(),
    }


def format_line(envelope: dict[str, Any]) -> str:
    """Serialize an envelope as one compact UTF-8 JSON line."""
    return json.dumps(envelope, separators=(",", ":"), ensure_ascii=False)


def emit_success(result: Any, *, stream: TextIO | None = None) -> None:
    """Write one ``fari.result/1`` success envelope line to stdout (or ``stream``)."""
    out = sys.stdout if stream is None else stream
    out.write(format_line(success_envelope(result)) + "\n")
    out.flush()


def emit_error(error: FariError, *, stream: TextIO | None = None) -> None:
    """Write one ``fari.result/1`` error envelope line to stdout (or ``stream``)."""
    out = sys.stdout if stream is None else stream
    out.write(format_line(error_envelope(error)) + "\n")
    out.flush()


__all__ = [
    "RESULT_SCHEMA",
    "emit_error",
    "emit_success",
    "error_envelope",
    "format_line",
    "success_envelope",
]
