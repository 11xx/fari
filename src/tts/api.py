"""Public embedding API for ``tts``.

External callers such as ``tts-region``, Emacs integrations, and scripts import
from ``tts.api`` rather than reaching into internal synthesis or preparation
modules directly.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from . import config, pipeline, prep, synth, usage
from .adapters.contract import CancelToken
from .pipeline import Result, speak
from .script import Segment


def default_config() -> dict[str, dict[str, Any]]:
    """Return a mutable copy of the built-in default configuration."""
    return deepcopy(config.DEFAULTS)


def load_config(
    path: Path | None = None,
    environ: dict[str, str] | None = None,
) -> tuple[dict[str, dict[str, Any]], Path]:
    """Load resolved configuration from defaults, file, and environment."""
    return config.load(path, environ)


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


__all__ = [
    "CancelToken",
    "Result",
    "Segment",
    "default_config",
    "load_config",
    "prep_available",
    "prep_backends",
    "speak",
    "synth_interpreter",
    "synth_socket_path",
    "usage_summary",
]
