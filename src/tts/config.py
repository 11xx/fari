"""Configuration defaults, file loading, and validation."""

from __future__ import annotations

import os
import tomllib
from copy import deepcopy
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, dict[str, Any]] = {
    "prep": {
        # Preparation is opt-in: the deterministic pass alone is exact and free.
        "backend": "none",
        # gpt-oss-20b on Groq prepares text at roughly 750 output tokens per
        # second for $0.075 in / $0.30 out per million, the cheapest and fastest
        # of the measured candidates that never dropped or paraphrased content.
        "model": "openai/gpt-oss-20b",
        # Groq's on-demand tier caps tokens per minute, so a long document can
        # exhaust it mid-run. Flash-Lite is slower and dearer but did not fail a
        # single trial, which makes it the right thing to finish a run on.
        "fallback_backend": "gemini",
        "fallback_model": "gemini-3.5-flash-lite",
        "unwrap": True,
        "max_edit_ratio": 0.02,
        "chunk_chars": 2400,
        "first_chunk_chars": 600,
        "concurrency": 3,
        "timeout": 60.0,
    },
    "speech": {
        "voice": "af_heart",
        "speed": 1.0,
        "lang": "a",
        "device": "cpu",
        "command": "kokoro-speak",
        "player": "",
        "play": True,
        "wait": True,
    },
    "daemon": {
        # A cold synthesis process spends over four seconds importing torch and
        # building the pipeline before it can utter a syllable. Keeping one
        # resident removes that from every utterance.
        "enabled": True,
        "python": "",
        "idle_timeout": 900.0,
        "startup_timeout": 60.0,
    },
    "artifacts": {
        "retain": True,
        "audio_format": "wav",
        "opus_bitrate": 32,
    },
}


def default_path() -> Path:
    root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return root / "tts" / "config.toml"


def load(path: Path | None = None) -> tuple[dict[str, dict[str, Any]], Path]:
    selected = path or Path(os.environ.get("TTS_CONFIG", default_path()))
    config = deepcopy(DEFAULTS)
    if not selected.exists():
        return config, selected
    incoming = tomllib.loads(selected.read_text(encoding="utf-8"))
    for section, values in incoming.items():
        if section not in config or not isinstance(values, dict):
            raise ValueError(f"unknown configuration section: {section}")
        unknown = set(values) - set(config[section])
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown {section} configuration: {names}")
        config[section].update(values)
    return config, selected
