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

DEFAULT_IDLE_TIMEOUT = 120.0

DEFAULTS: dict[str, dict[str, Any]] = {
    "prep": {
        # Preparation is opt-in: deterministic speech cleanup always runs.
        "enabled": False,
        # Backend used when preparation is enabled: DeepSeek V4.1 Flash on OpenRouter, routed to
        # the lowest-latency zero-retention endpoint.
        "backend": "openrouter",
        # Empty lets the backend resolve its default model; a value overrides it.
        "model": "",
        "unwrap": True,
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
        "style": "",
        # Generation: what Kokoro is asked for. `gen_speed` is its own rate,
        # which exists for a voice that needs correcting rather than for how
        # fast one wants to listen — generating faster speech changes how words
        # are pronounced, and the retained recording inherits it.
        "gen_voice": "af_heart",
        # Per-route voice overrides: [speech.voices] "<route>" = "<voice>".
        "voices": {},
        "gen_speed": 1.0,
        "gen_lang": "a",
        "gen_device": "cpu",
        # Playback: the listening pace, which the player time-stretches with
        # pitch correction, and the surface it plays on.
        "speed": 1.0,
        "player": "auto",
        "play": True,
        "wait": True,
        "linger": "600",
        "horizon_seconds": 90.0,
        # A window gives the speech somewhere to be: artwork, controls, and an
        # elapsed-time readout. Callers that speak in the background turn it off.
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
    "routing": {
        # Cloud routes default to zero data retention and forbid training.
        "setup": "",
        "zdr": True,
        "training": "forbid",
        "batch_retention": "forbid",
        "allow_subscription_cli": False,
        "public_preview": False,
        "max_cost_usd": 0.25,
    },
    "region": {
        # Screen-region OCR defaults stay strictly local and never inherit a
        # top-level cloud [speech].route unless configured explicitly here.
        "setup": "",
        "route": "local:kokoro",
        "prep": "",
        "ocr": "tesseract",
        "language": "eng",
        "psm": 6,
        "image_format": "png",
        "fps": 15.0,
        "overlay": True,
        "overlay_color": "#f6c177",
        "overlay_width": 4,
        "mask_cursor": True,
        "refuse_gaps": False,
        # Model for the region prep backend; empty uses that backend's curated default.
        "prep_model": "",
        # Spoken captures open the overlay player like any other reading.
        "window": True,
    },
}

NESTED_SECTIONS: dict[str, dict[str, Any]] = {
    "setups": {
        "route": "",
        "voice": "",
        "lang": "",
        "style": "",
        "gen_speed": 1.0,
        "speed": 1.0,
        "prep_enabled": False,
        "prep_backend": "",
        "prep_model": "",
        "zdr": True,
        "max_cost_usd": 0.25,
    },
    "cast": {
        "route": "",
        "voice": "",
        "lang": "",
        "style": "",
    },
    "keys": {
        "tier": "unknown",
        "key_fingerprint": "",
        "known_balance_usd": -1.0,
    },
}

ENVIRONMENT_PREFIX = "FARI_"

TRUE = {"1", "true", "yes", "on"}
FALSE = {"0", "false", "no", "off"}


def default_path() -> Path:
    root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return root / "fari" / "config.toml"


def variable(section: str, key: str) -> str:
    """The environment variable that overrides one setting."""
    return f"{ENVIRONMENT_PREFIX}{section}_{key}".upper()


def coerce(section: str, key: str, value: Any, default: Any) -> Any:
    """Return ``value`` as the type ``default`` establishes for the setting."""
    name = f"{section}.{key}"
    if isinstance(default, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be a table, not {value!r}")
        coerced: dict[str, str] = {}
        for subkey, subval in value.items():
            if isinstance(subval, (dict, list)):
                raise ValueError(f"{name}.{subkey} must be text, not {subval!r}")
            coerced[str(subkey)] = str(subval)
        return coerced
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
        default = DEFAULTS[section][key]
        coerced = coerce(section, key, value, default)
        if isinstance(default, dict):
            merged = dict(config[section].get(key) or {})
            merged.update(coerced)
            config[section][key] = merged
        else:
            config[section][key] = coerced


def merge_nested(
    config: dict[str, Any],
    section: str,
    entries: dict[str, Any],
) -> None:
    """Validate and merge nested TOML sub-tables such as ``[setups.<name>]``."""
    schema = NESTED_SECTIONS[section]
    target = config.setdefault(section, {})
    for name, table in entries.items():
        if not isinstance(table, dict):
            raise ValueError(f"{section}.{name} must be a table")
        unknown = set(table) - set(schema)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown {section}.{name} configuration: {names}")
        resolved: dict[str, Any] = dict(target.get(name, {}))
        for key, value in table.items():
            resolved[key] = coerce(f"{section}.{name}", key, value, schema[key])
        target[name] = resolved


def from_file(config: dict[str, Any], path: Path) -> None:
    incoming = tomllib.loads(path.read_text(encoding="utf-8"))
    for section, values in incoming.items():
        if not isinstance(values, dict):
            raise ValueError(f"unknown configuration section: {section}")
        if section in NESTED_SECTIONS:
            merge_nested(config, section, values)
        else:
            merge(config, section, values)


def from_environment(config: dict[str, Any], environ: dict[str, str]) -> None:
    """Apply ``FARI_<SECTION>_<KEY>`` variables, one setting each."""
    for section, defaults in DEFAULTS.items():
        for key, default in defaults.items():
            if isinstance(default, dict):
                continue
            value = environ.get(variable(section, key))
            if value is not None:
                merge(config, section, {key: value})


def apply_setup(config: dict[str, Any], setup_name: str) -> None:
    """Resolve a named ``[setups.<name>]`` entry into active speech/routing/prep."""
    if not setup_name:
        return
    setups = config.get("setups", {})
    if not isinstance(setups, dict) or setup_name not in setups:
        raise ValueError(f"unknown setup: {setup_name}")
    entry = setups[setup_name]
    speech = config["speech"]
    routing = config.setdefault("routing", deepcopy(DEFAULTS["routing"]))
    prep_cfg = config["prep"]
    if entry.get("route"):
        speech["route"] = str(entry["route"])
    target_route = str(speech.get("route") or "local:kokoro") or "local:kokoro"
    if entry.get("voice"):
        voice = str(entry["voice"])
        speech["gen_voice"] = voice
        voices_map = dict(speech.get("voices") or {})
        voices_map[target_route] = voice
        speech["voices"] = voices_map
    if entry.get("lang"):
        speech["gen_lang"] = str(entry["lang"])
    if entry.get("style"):
        speech["style"] = str(entry["style"])
    if "gen_speed" in entry:
        speech["gen_speed"] = float(entry["gen_speed"])
    if "speed" in entry:
        speech["speed"] = float(entry["speed"])
    if entry.get("prep_backend"):
        new_backend = str(entry["prep_backend"]).strip()
        if new_backend == "none":
            prep_cfg["enabled"] = False
            prep_cfg["backend"] = "none"
        else:
            prev_backend = str(prep_cfg.get("backend", "")).strip()
            if prev_backend and prev_backend != new_backend and not entry.get("prep_model"):
                prep_cfg["model"] = ""
            prep_cfg["backend"] = new_backend
            if "prep_enabled" not in entry:
                prep_cfg["enabled"] = True
    if "prep_enabled" in entry:
        prep_cfg["enabled"] = bool(entry["prep_enabled"])
    if entry.get("prep_model"):
        prep_cfg["model"] = str(entry["prep_model"])
    if "zdr" in entry:
        routing["zdr"] = bool(entry["zdr"])
    if "max_cost_usd" in entry:
        routing["max_cost_usd"] = float(entry["max_cost_usd"])


def load(
    path: Path | None = None,
    environ: dict[str, str] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Resolve defaults, then the configuration file, then the environment."""
    environ = os.environ if environ is None else environ
    selected = path or Path(environ.get("FARI_CONFIG", default_path()))
    config: dict[str, Any] = deepcopy(DEFAULTS)
    for nested in NESTED_SECTIONS:
        config[nested] = {}
    if selected.exists():
        from_file(config, selected)
    from_environment(config, environ)
    return config, selected
