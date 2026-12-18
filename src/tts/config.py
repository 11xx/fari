"""Configuration defaults, file loading, and validation.

Settings resolve in one order, each layer overriding the one before it:
built-in defaults, the configuration file, the environment, then command-line
options. Every setting is reachable from every layer, so anything the file
establishes can be overridden for a single run without editing it.
"""

from __future__ import annotations

import os
import tomllib
from copy import deepcopy
from pathlib import Path
from typing import Any

DEFAULT_IDLE_TIMEOUT = 600.0

DEFAULTS: dict[str, dict[str, Any]] = {
    "prep": {
        # Preparation is opt-in: the deterministic pass alone is exact and free.
        "backend": "none",
        # Empty lets the backend resolve its model; a value overrides it.
        "model": "",
        # Groq's on-demand tier caps tokens per minute, so a long document can
        # exhaust it mid-run. Flash-Lite is slower and dearer but did not fail a
        # single trial, which makes it the right thing to finish a run on.
        "fallback_backend": "gemini",
        "fallback_model": "",
        "unwrap": True,
        "max_edit_ratio": 0.02,
        "chunk_chars": 2400,
        "first_chunk_chars": 600,
        "concurrency": 3,
        "max_in_flight": 2,
        "timeout": 60.0,
    },
    "speech": {
        # Synthesis route. Built-in default stays local so callers that build
        # from DEFAULTS never send text off the machine unexpectedly.
        "route": "local:kokoro",
        "clip": "",
        # Generation: what Kokoro is asked for. `gen_speed` is its own rate,
        # which exists for a voice that needs correcting rather than for how
        # fast one wants to listen — generating faster speech changes how words
        # are pronounced, and the retained recording inherits it.
        "gen_voice": "af_heart",
        "gen_speed": 1.0,
        "gen_lang": "a",
        "gen_device": "cpu",
        # Playback: the listening pace, which the player time-stretches with
        # pitch correction, and the surface it plays on.
        "speed": 1.0,
        "player": "",
        "play": True,
        "wait": True,
        # A window gives the speech somewhere to be: artwork, mpv's controls,
        # and an elapsed-time readout. Callers that speak in the background
        # turn it off rather than the other way round.
        "window": True,
        # The image the window displays; empty uses the artwork shipped with
        # the package, so a window is never a black rectangle.
        "cover": "",
    },
    "daemon": {
        # Keep the model warm across short reading breaks. Zero selects
        # one-shot synthesis, as does disabling the daemon.
        "enabled": True,
        "python": "",
        "idle_timeout": DEFAULT_IDLE_TIMEOUT,
        "startup_timeout": 60.0,
    },
    "artifacts": {
        "retain": True,
        # Kokoro speaks 24 kHz mono, which Opus carries at 24 kbps without
        # audible loss: about 10 MB an hour, where WAV takes 165 MB.
        "audio_format": "opus",
        "opus_bitrate": 24,
    },
}

ENVIRONMENT_PREFIX = "TTS_"

TRUE = {"1", "true", "yes", "on"}
FALSE = {"0", "false", "no", "off"}


def default_path() -> Path:
    root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return root / "tts" / "config.toml"


def variable(section: str, key: str) -> str:
    """The environment variable that overrides one setting."""
    return f"{ENVIRONMENT_PREFIX}{section}_{key}".upper()


def coerce(section: str, key: str, value: Any, default: Any) -> Any:
    """Return ``value`` as the type ``default`` establishes for the setting."""
    name = f"{section}.{key}"
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in TRUE:
            return True
        if text in FALSE:
            return False
        raise ValueError(f"{name} must be true or false, not {value!r}")
    if isinstance(default, float):
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number, not {value!r}") from None
    if isinstance(default, int):
        try:
            return int(str(value), 10) if not isinstance(value, int) else value
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a whole number, not {value!r}") from None
    if isinstance(value, (dict, list)):
        raise ValueError(f"{name} must be text, not {value!r}")
    return str(value)


def merge(config: dict[str, dict[str, Any]], section: str, values: dict[str, Any]) -> None:
    """Fold one layer's values for a section into the resolved configuration."""
    if section not in config:
        raise ValueError(f"unknown configuration section: {section}")
    unknown = set(values) - set(config[section])
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unknown {section} configuration: {names}")
    for key, value in values.items():
        config[section][key] = coerce(section, key, value, DEFAULTS[section][key])


def from_file(config: dict[str, dict[str, Any]], path: Path) -> None:
    incoming = tomllib.loads(path.read_text(encoding="utf-8"))
    for section, values in incoming.items():
        if not isinstance(values, dict):
            raise ValueError(f"unknown configuration section: {section}")
        merge(config, section, values)


def from_environment(config: dict[str, dict[str, Any]], environ: dict[str, str]) -> None:
    """Apply ``TTS_<SECTION>_<KEY>`` variables, one setting each."""
    for section, defaults in DEFAULTS.items():
        for key in defaults:
            value = environ.get(variable(section, key))
            if value is not None:
                merge(config, section, {key: value})


def load(
    path: Path | None = None,
    environ: dict[str, str] | None = None,
) -> tuple[dict[str, dict[str, Any]], Path]:
    """Resolve defaults, then the configuration file, then the environment."""
    environ = os.environ if environ is None else environ
    selected = path or Path(environ.get("TTS_CONFIG", default_path()))
    config = deepcopy(DEFAULTS)
    if selected.exists():
        from_file(config, selected)
    from_environment(config, environ)
    return config, selected
