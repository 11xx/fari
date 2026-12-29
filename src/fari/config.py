"""Configuration defaults, file loading, settings persistence, and validation.

Settings resolve in one order, each layer overriding the one before it:
built-in defaults, the configuration file (config.toml), the GUI-edited
settings file (settings.toml), the environment, then command-line options.
Every setting is reachable from every layer, so anything a file establishes
can be overridden for a single run without editing it.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import tempfile
import tomllib
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

from . import language, prep, recognize

DEFAULT_IDLE_TIMEOUT = 120.0
EXPRESSION_LEVELS: tuple[str, ...] = ("clean", "speakers", "directed")
VOICE_VARIETY_MODES: tuple[str, ...] = ("off", "rotate", "random", "any")
VOICE_GENDERS: tuple[str, ...] = ("female", "male")
CAPTURE_THEN: tuple[str, ...] = ("text", "read")
CAPTURE_NEXT: tuple[str, ...] = ("add", "replace")
KEEP_LEVELS: tuple[str, ...] = ("everything", "text", "nothing")

DEFAULTS: dict[str, dict[str, Any]] = {
    "prep": {
        # Preparation is opt-in: deterministic speech cleanup always runs.
        "enabled": False,
        # Backend used when preparation is enabled: DeepSeek V4.1 Flash on OpenRouter, routed to
        # the lowest-latency zero-retention endpoint.
        "backend": "openrouter",
        # Empty lets the backend resolve its default model; a value overrides it.
        "model": "",
        # Selected preparation entry id ("<backend>:<model>[#<effort>]"); empty uses backend/model.
        "entry": "",
        # Fallback preparation entry id tried once when the selected entry fails.
        "fallback_entry": "",
        "unwrap": True,
        "chunk_chars": 2400,
        "first_chunk_chars": 300,
        "concurrency": 3,
        "max_in_flight": 2,
        "timeout": 60.0,
    },
    "speech": {
        # Synthesis route. Built-in default stays local so callers that build
        # from DEFAULTS never send text off the machine unexpectedly.
        "route": "local:kokoro",
        # Optional cloud fallback route tried on availability failures before local Kokoro.
        "fallback_route": "",
        # Fall back to local Kokoro on availability failures or mid-reading cost ceilings.
        "local_fallback": True,
        # Allow sound effects when supported by the active key and script.
        "sound_effects": False,
        # Expressive preparation level when prep is enabled: clean, speakers, or directed.
        "expression": "directed",
        "clip": "",
        "style": "",
        # Generation: what Kokoro is asked for. `gen_speed` is its own rate,
        # which exists for a voice that needs correcting rather than for how
        # fast one wants to listen — generating faster speech changes how words
        # are pronounced, and the retained recording inherits it.
        # Kokoro voice and language:
        "gen_voice": "af_heart",
        # Voice defaults by family or exact route, with exact routes taking priority.
        "voices": {},
        # How a voice nobody chose is found: off keeps one, rotate and random take one
        # with the preferred accent and gender, any takes any voice of the model.
        # Empty is random for interactive readings and off for every other one.
        "voice_variety": "",
        # Preferred gender of the narrator: female, male, or empty for either.
        "voice_gender": "",
        # Voices never drawn, as lists by voice family.
        "voices_avoided": {},
        # A family preference overrides the scene default for that backend.
        "accents": {},
        "accent": "",
        # Language of the text: auto tells it from the text, a tag such as "pt" states it.
        "language": "auto",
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
        # Maximum concurrent synthesis requests for non-local, non-streaming cloud routes (1 to 4).
        "max_in_flight": 3,
        # Most speaker turns in one multi-speaker request: -1 uses the route's
        # own limit and 0 removes it.
        "max_turns_per_request": -1,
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
    "library": {
        # Retention level for spoken readings: everything, text, or nothing.
        "keep": "everything",
        # Kokoro speaks 24 kHz mono, which Opus carries at 24 kbps without
        # audible loss: about 10 MB an hour, where WAV takes 165 MB.
        "opus_bitrate": 24,
        # Drop audio from default-library takes older than N days (0 disables; 1 to 365).
        "prune_audio_days": 0,
    },
    "logs": {
        # Append content-free usage and telemetry records when true.
        "keep": True,
    },
    "cache": {
        # Content-addressed audio and preparation caches under $XDG_CACHE_HOME/fari.
        "enabled": True,
        "audio_max_mb": 2048,
        "prep_max_mb": 256,
    },
    "routing": {
        # Cloud routes forbid training by default; zero data retention is opt-in.
        "setup": "",
        "zdr": False,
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
        # "auto" reads with rotulus if one of its readers on this machine is ready, else with Tesseract itself.
        "ocr": "auto",
        # A rotulus reader (id/variant) and BCP 47 language tags; empty leaves both to rotulus.
        "reader": "",
        "languages": [],
        # Tesseract's own name for the language, for when it is called directly.
        "language": "eng",
        "psm": 6,
        "image_format": "jxl",
        # Frame rate of a scroll capture; 0 leaves it to the capture tool.
        "fps": 0.0,
        "overlay": True,
        "overlay_color": "#f6c177",
        "overlay_width": 4,
        "mask_cursor": True,
        "refuse_gaps": False,
        # Model for the region prep backend; empty uses that backend's curated default.
        "prep_model": "",
        # Spoken captures open the overlay player like any other reading.
        "window": True,
        # What the overlay does with captured text: put it in the text box, or read it at once.
        "then": "text",
        # Where the text of a further capture goes: below the text in the box, or in its place.
        "next": "add",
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
        "voices": {},
        "accent": "",
        "style": "",
        "route": "",
    },
    "keys": {
        "tier": "unknown",
        "key_fingerprint": "",
        "known_balance_usd": -1.0,
        "secret": "",
        "capabilities": [],
    },
    "prep_entries": {
        "backend": "",
        "model": "",
        "effort": "lowest",
        "label": "",
        "short": "",
        "enabled": True,
        "hidden": False,
        "pin_tag": "",
        "pin_prompt_usd_per_mtok": 0.0,
        "pin_completion_usd_per_mtok": 0.0,
        "pin_discount": 0.0,
        "pin_set_at": "",
        "pin_state": "",
    },
}

ENVIRONMENT_PREFIX = "FARI_"
SETTINGS_META_SECTION = "meta"
MIGRATED_UI_STATE_KEY = "migrated_ui_state"

TRUE = {"1", "true", "yes", "on"}
FALSE = {"0", "false", "no", "off"}

_BARE_TOML_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def default_path() -> Path:
    root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return root / "fari" / "config.toml"


def state_dir(environ: dict[str, str] | None = None) -> Path:
    """Return the XDG state directory for fari."""
    env = os.environ if environ is None else environ
    raw = (env.get("XDG_STATE_HOME") or os.environ.get("XDG_STATE_HOME") or "").strip()
    base = Path(raw) if raw else (Path.home() / ".local" / "state")
    return base / "fari"


def default_settings_path(environ: dict[str, str] | None = None) -> Path:
    """Return the default settings.toml path under XDG_STATE_HOME."""
    return state_dir(environ) / "settings.toml"


def settings_path(
    path: Path | None = None,
    environ: dict[str, str] | None = None,
) -> Path:
    """Resolve the active settings.toml path from explicit path, FARI_SETTINGS, or XDG_STATE_HOME."""
    if path is not None:
        return Path(path)
    env = os.environ if environ is None else environ
    override = env.get("FARI_SETTINGS", "").strip()
    if override:
        return Path(override)
    return default_settings_path(env)


def ui_state_path(environ: dict[str, str] | None = None) -> Path:
    """Return the path of the legacy overlay ui-state.json file."""
    return state_dir(environ) / "ui-state.json"


def variable(section: str, key: str) -> str:
    """The environment variable that overrides one setting."""
    return f"{ENVIRONMENT_PREFIX}{section}_{key}".upper()


def coerce(section: str, key: str, value: Any, default: Any) -> Any:
    """Return ``value`` as the type ``default`` establishes for the setting."""
    name = f"{section}.{key}"
    if isinstance(default, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be a table, not {value!r}")
        if key == "voices_avoided":
            return {str(k): coerce(section, f"{key}.{k}", v, []) for k, v in value.items()}
        coerced: dict[str, str] = {}
        for subkey, subval in value.items():
            if isinstance(subval, (dict, list)):
                raise ValueError(f"{name}.{subkey} must be text, not {subval!r}")
            coerced[str(subkey)] = str(subval)
        return coerced
    if isinstance(default, list):
        if isinstance(value, str):
            raw_items: list[Any] = [part.strip() for part in value.split(",") if part.strip()]
        elif isinstance(value, (list, tuple)):
            raw_items = list(value)
        else:
            raise ValueError(f"{name} must be a list of strings, not {value!r}")
        items: list[str] = []
        for entry in raw_items:
            if isinstance(entry, (dict, list, bool)):
                raise ValueError(f"{name} entries must be strings, not {entry!r}")
            text = str(entry).strip()
            if section == "region" and key == "languages" and text:
                try:
                    text = recognize.language_tag(text)
                except ValueError as err:
                    raise ValueError(f"{name} {err}") from None
            if text and text not in items:
                items.append(text)
        return items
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
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a number, not {value!r}")
        try:
            num = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number, not {value!r}") from None
        if not math.isfinite(num):
            raise ValueError(f"{name} must be a finite number, not {value!r}")
        if section == "speech" and key == "horizon_seconds" and num < 0.0:
            raise ValueError(f"{name} must be non-negative, not {value!r}")
        return num
    if isinstance(default, int):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a whole number, not {value!r}")
        try:
            num_int = int(str(value), 10) if not isinstance(value, int) else value
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a whole number, not {value!r}") from None
        if section == "speech" and key == "max_in_flight" and not (1 <= num_int <= 4):
            raise ValueError(f"{name} must be between 1 and 4, not {value!r}")
        if section == "speech" and key == "max_turns_per_request" and num_int < -1:
            raise ValueError(f"{name} must be -1 (route default), 0 (no limit) or positive, not {value!r}")
        if section == "library" and key == "opus_bitrate" and num_int <= 0:
            raise ValueError(f"{name} must be positive, not {value!r}")
        if section == "library" and key == "prune_audio_days" and not (0 <= num_int <= 365):
            raise ValueError(f"{name} must be between 0 and 365, not {value!r}")
        if section == "cache" and key in {"audio_max_mb", "prep_max_mb"} and num_int < 0:
            raise ValueError(f"{name} must be non-negative, not {value!r}")
        return num_int
    if isinstance(value, (dict, list)):
        raise ValueError(f"{name} must be text, not {value!r}")
    text_val = str(value)
    if section == "speech" and key == "expression":
        norm = text_val.strip().lower()
        if norm not in EXPRESSION_LEVELS:
            allowed = ", ".join(EXPRESSION_LEVELS)
            raise ValueError(f"{name} must be one of {allowed}, not {value!r}")
        return norm
    if section == "speech" and key == "voice_variety":
        norm = text_val.strip().lower()
        if norm and norm not in VOICE_VARIETY_MODES:
            allowed = ", ".join(VOICE_VARIETY_MODES)
            raise ValueError(f"{name} must be one of {allowed}, not {value!r}")
        return norm
    if section == "speech" and key == "voice_gender":
        norm = text_val.strip().lower()
        if norm and norm not in VOICE_GENDERS:
            raise ValueError(f"{name} must be one of {', '.join(VOICE_GENDERS)}, or empty, not {value!r}")
        return norm
    if section == "speech" and key == "language":
        try:
            return language.normalize(text_val)
        except ValueError as err:
            raise ValueError(f"{name}: {err}") from err
    if section == "speech" and key == "accent":
        return text_val.strip().lower()
    if section == "region" and key == "ocr":
        norm = text_val.strip().lower()
        if norm not in recognize.BACKENDS:
            raise ValueError(f"{name} must be one of {', '.join(recognize.BACKENDS)}, not {value!r}")
        return norm
    if section == "region" and key == "reader":
        try:
            return recognize.check_reader(text_val)
        except ValueError as err:
            raise ValueError(f"{name} {err}") from None
    if section == "region" and key in {"then", "next"}:
        choices = CAPTURE_THEN if key == "then" else CAPTURE_NEXT
        norm = text_val.strip().lower()
        if norm not in choices:
            raise ValueError(f"{name} must be one of {', '.join(choices)}, not {value!r}")
        return norm
    if section == "library" and key == "keep":
        norm = text_val.strip().lower()
        if norm not in KEEP_LEVELS:
            allowed = ", ".join(KEEP_LEVELS)
            raise ValueError(f"{name} must be one of {allowed}, not {value!r}")
        return norm
    return text_val


def _parse_quoted_prefix(text: str) -> tuple[str, str]:
    """Parse a leading double-quoted segment, returning ``(unquoted, remainder)``."""
    out: list[str] = []
    i = 1
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            if i + 1 >= n:
                raise ValueError(f"unterminated escape in quoted key segment: {text!r}")
            nxt = text[i + 1]
            if nxt in {'"', "\\"}:
                out.append(nxt)
            else:
                out.append("\\" + nxt)
            i += 2
            continue
        if ch == '"':
            return "".join(out), text[i + 1 :]
        out.append(ch)
        i += 1
    raise ValueError(f"unterminated quoted segment in setting key: {text!r}")


def _parse_cast_setting_key(
    rest: str,
    dotted_key: str,
    *,
    allow_nested_whole: bool,
) -> tuple[str, str, str | None]:
    """Parse ``cast."<Speaker>".voices.<family>`` (quoted or shell-unquoted speaker)."""
    if not rest:
        raise ValueError(f"missing cast speaker in {dotted_key!r}")
    if rest.startswith('"'):
        speaker, tail = _parse_quoted_prefix(rest)
        speaker = speaker.strip()
        if not speaker:
            raise ValueError(f"cast speaker name cannot be empty in {dotted_key!r}")
        if tail == "" or tail == ".voices":
            if allow_nested_whole:
                return "cast", speaker, None
            raise ValueError(
                f"cast setting must be cast.\"<Speaker>\".voices.<family>, not {dotted_key!r}"
            )
        if tail.startswith(".voices."):
            family = tail[len(".voices.") :].strip()
            if not family or "." in family:
                raise ValueError(f"invalid cast voice family {family!r} in {dotted_key!r}")
            return "cast", speaker, family
        raise ValueError(
            f"cast setting must be cast.\"<Speaker>\".voices.<family>, not {dotted_key!r}"
        )

    if ".voices." in rest:
        raw_speaker, raw_family = rest.rsplit(".voices.", 1)
        speaker = raw_speaker.strip()
        family = raw_family.strip()
        if not speaker:
            raise ValueError(f"cast speaker name cannot be empty in {dotted_key!r}")
        if not family or "." in family:
            raise ValueError(f"invalid cast voice family {family!r} in {dotted_key!r}")
        return "cast", speaker, family
    if allow_nested_whole:
        if rest.endswith(".voices"):
            speaker = rest[: -len(".voices")].strip()
        else:
            speaker = rest.strip()
        if not speaker:
            raise ValueError(f"cast speaker name cannot be empty in {dotted_key!r}")
        return "cast", speaker, None
    raise ValueError(
        f"cast setting must be cast.\"<Speaker>\".voices.<family>, not {dotted_key!r}"
    )


def parse_setting_key(
    dotted_key: str,
    *,
    allow_nested_whole: bool = False,
) -> tuple[str, str, str | None]:
    """Validate and split ``section.key``, ``section.table.subkey``, ``cast.<Speaker>.voices.<family>``, or ``prep_entries.<id>[.<field>]``."""
    raw = dotted_key.strip()
    if "." not in raw:
        raise ValueError(f"setting key must be <section>.<key>, not {dotted_key!r}")
    section, rest = raw.split(".", 1)
    if section == "cast":
        return _parse_cast_setting_key(rest, dotted_key, allow_nested_whole=allow_nested_whole)
    if section == "prep_entries":
        schema = NESTED_SECTIONS["prep_entries"]
        if not rest:
            raise ValueError(f"missing prep_entries entry id in {dotted_key!r}")
        if "." in rest:
            candidate_id, candidate_field = rest.rsplit(".", 1)
            if candidate_field in schema:
                prep.parse_entry_id(candidate_id)
                return section, candidate_id, candidate_field
            if not allow_nested_whole:
                raise ValueError(
                    f"unknown prep_entries field {candidate_field!r} in {dotted_key!r}"
                )
        if not allow_nested_whole:
            raise ValueError(
                f"prep_entries setting must be prep_entries.<id>.<field>, not {dotted_key!r}"
            )
        prep.parse_entry_id(rest)
        return section, rest, None
    if section not in DEFAULTS:
        raise ValueError(f"unknown configuration section: {section}")
    if rest in DEFAULTS[section]:
        return section, rest, None
    if "." in rest:
        key, subkey = rest.split(".", 1)
        if key in DEFAULTS[section] and isinstance(DEFAULTS[section][key], dict) and subkey:
            return section, key, subkey
    raise ValueError(f"unknown {section} configuration: {rest}")


def _format_toml_key(key: str) -> str:
    if _BARE_TOML_KEY.match(key):
        return key
    return json.dumps(key, ensure_ascii=False)


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(_format_toml_value(item) for item in value) + "]"
    raise ValueError(f"unsupported TOML value: {value!r}")


def _format_toml(data: dict[str, Any]) -> str:
    """Serialize a two-level settings dict (plus optional ``[meta]``) to canonical TOML."""
    ordered_sections: list[str] = [s for s in DEFAULTS if s in data]
    for section in data:
        if section not in ordered_sections and section != SETTINGS_META_SECTION:
            ordered_sections.append(section)
    if SETTINGS_META_SECTION in data:
        ordered_sections.append(SETTINGS_META_SECTION)

    blocks: list[str] = []
    for section in ordered_sections:
        table = data.get(section)
        if not isinstance(table, dict) or not table:
            continue
        defaults = DEFAULTS.get(section, {})
        ordered_keys = [k for k in defaults if k in table]
        for k in table:
            if k not in ordered_keys:
                ordered_keys.append(k)

        scalars: list[str] = []
        subtables: list[tuple[str, dict[str, Any]]] = []
        for key in ordered_keys:
            val = table[key]
            if isinstance(val, dict):
                if val:
                    subtables.append((key, val))
            else:
                scalars.append(f"{_format_toml_key(key)} = {_format_toml_value(val)}")

        if scalars:
            lines = [f"[{_format_toml_key(section)}]", *scalars]
            blocks.append("\n".join(lines))
        if section in NESTED_SECTIONS:
            schema = NESTED_SECTIONS[section]
            subtables.sort(key=lambda pair: pair[0])
            for subkey, subdict in subtables:
                ordered_subkeys = [k for k in schema if k in subdict]
                for k in sorted(subdict):
                    if k not in ordered_subkeys:
                        ordered_subkeys.append(k)
                nested_scalars: list[str] = []
                nested_tables: list[tuple[str, dict[str, Any]]] = []
                for k in ordered_subkeys:
                    val = subdict[k]
                    if isinstance(val, dict):
                        if val:
                            nested_tables.append((k, val))
                    else:
                        nested_scalars.append(f"{_format_toml_key(k)} = {_format_toml_value(val)}")
                if nested_scalars:
                    sublines = [
                        f"[{_format_toml_key(section)}.{_format_toml_key(subkey)}]",
                        *nested_scalars,
                    ]
                    blocks.append("\n".join(sublines))
                for nested_k, nested_map in nested_tables:
                    nested_lines = [
                        f"[{_format_toml_key(section)}.{_format_toml_key(subkey)}.{_format_toml_key(nested_k)}]"
                    ]
                    for nk in sorted(nested_map):
                        nested_lines.append(
                            f"{_format_toml_key(nk)} = {_format_toml_value(nested_map[nk])}"
                        )
                    blocks.append("\n".join(nested_lines))
        else:
            for subkey, subdict in subtables:
                sublines = [f"[{_format_toml_key(section)}.{_format_toml_key(subkey)}]"]
                for k in sorted(subdict):
                    sublines.append(f"{_format_toml_key(k)} = {_format_toml_value(subdict[k])}")
                blocks.append("\n".join(sublines))

    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


@contextmanager
def _settings_lock(path: Path) -> Iterator[None]:
    """Serialize read-modify-write access to ``path`` using an exclusive flock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _write_toml_atomic(path: Path, text: str) -> None:
    """Write ``text`` to a sibling temp file, fsync it, and atomically rename over ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def read_settings_raw(path: Path) -> dict[str, Any]:
    """Parse ``settings.toml`` as a raw dict, or return ``{}`` when absent."""
    if not path.exists():
        return {}
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _extract_ui_state_prep_choices(ui_file: Path) -> dict[str, Any]:
    """Read legacy prep choice fields from ``ui-state.json`` without modifying it."""
    if not ui_file.exists():
        return {}
    try:
        payload = json.loads(ui_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    choices: dict[str, Any] = {}
    if isinstance(payload.get("choice_prep_enabled"), bool):
        choices["enabled"] = payload["choice_prep_enabled"]
    raw_backend = payload.get("choice_prep_backend")
    if isinstance(raw_backend, str) and raw_backend.strip():
        choices["backend"] = raw_backend.strip()
    raw_model = payload.get("choice_prep_model")
    if isinstance(raw_model, str) and raw_model.strip():
        choices["model"] = raw_model.strip()
    return choices


def _has_migrated_marker(raw: dict[str, Any]) -> bool:
    meta = raw.get(SETTINGS_META_SECTION)
    return isinstance(meta, dict) and meta.get(MIGRATED_UI_STATE_KEY) is True


def maybe_migrate_ui_state(
    target_settings: Path,
    environ: dict[str, str] | None = None,
) -> bool:
    """Copy prep choices once from ``ui-state.json`` into ``settings.toml``.

    Leaves ``ui-state.json`` untouched and records ``[meta] migrated_ui_state = true``
    so subsequent runs perform no writes.
    """
    if target_settings.exists():
        try:
            if _has_migrated_marker(read_settings_raw(target_settings)):
                return False
        except (OSError, tomllib.TOMLDecodeError):
            pass

    ui_file = ui_state_path(environ)
    choices = _extract_ui_state_prep_choices(ui_file)
    if not choices:
        return False

    with _settings_lock(target_settings):
        raw = read_settings_raw(target_settings) if target_settings.exists() else {}
        if _has_migrated_marker(raw):
            return False
        prep_table = raw.get("prep")
        if not isinstance(prep_table, dict):
            prep_table = {}
            raw["prep"] = prep_table
        for key, value in choices.items():
            if key not in prep_table:
                prep_table[key] = coerce("prep", key, value, DEFAULTS["prep"][key])
        meta = raw.get(SETTINGS_META_SECTION)
        if not isinstance(meta, dict):
            meta = {}
            raw[SETTINGS_META_SECTION] = meta
        meta[MIGRATED_UI_STATE_KEY] = True
        _write_toml_atomic(target_settings, _format_toml(raw))
        return True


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


def _validate_prep_entry_field(entry_name: str, key: str, value: Any) -> Any:
    """Apply semantic validation for a single ``[prep_entries.<id>]`` field."""
    if key == "effort":
        return prep.validate_effort(value)
    if key == "backend" and value:
        canonical = prep.resolve_backend(value)
        if not canonical or canonical not in prep.BACKEND_SPECS:
            raise ValueError(f"prep_entries.{entry_name}.backend: unknown preparation backend: {value}")
        return canonical
    if key == "pin_tag":
        return str(value).strip()
    if key == "pin_state":
        return prep.validate_pin_state(value)
    if key == "pin_set_at":
        return prep.validate_pin_date(value)
    if key in {"pin_prompt_usd_per_mtok", "pin_completion_usd_per_mtok", "pin_discount"}:
        if float(value) < 0.0:
            raise ValueError(f"prep_entries.{entry_name}.{key} must be non-negative, not {value!r}")
        return float(value)
    return value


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
            coerced = coerce(f"{section}.{name}", key, value, schema[key])
            if section == "prep_entries":
                coerced = _validate_prep_entry_field(name, key, coerced)
            if isinstance(schema[key], dict):
                merged_map = dict(resolved.get(key) or {})
                merged_map.update(coerced)
                resolved[key] = merged_map
            else:
                resolved[key] = coerced
        target[name] = resolved


def from_file(config: dict[str, Any], path: Path) -> set[tuple[str, str]]:
    """Fold ``config.toml`` into ``config`` and return the applied ``(section, key)`` pairs."""
    incoming = tomllib.loads(path.read_text(encoding="utf-8"))
    applied: set[tuple[str, str]] = set()
    for section, values in incoming.items():
        if not isinstance(values, dict):
            raise ValueError(f"unknown configuration section: {section}")
        if section in NESTED_SECTIONS:
            merge_nested(config, section, values)
        else:
            merge(config, section, values)
            for key in values:
                applied.add((section, key))
    return applied


def from_settings_file(config: dict[str, Any], path: Path) -> set[tuple[str, str]]:
    """Fold ``settings.toml`` into ``config``, ignoring unknown keys with a warning."""
    incoming = tomllib.loads(path.read_text(encoding="utf-8"))
    applied: set[tuple[str, str]] = set()
    for section, values in incoming.items():
        if section == SETTINGS_META_SECTION:
            continue
        if section in NESTED_SECTIONS:
            if not isinstance(values, dict):
                warnings.warn(
                    f"ignoring unknown settings section {section!r} in {path}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            schema = NESTED_SECTIONS[section]
            valid_entries: dict[str, dict[str, Any]] = {}
            for entry_name, entry_table in values.items():
                if not isinstance(entry_table, dict):
                    warnings.warn(
                        f"ignoring invalid setting {section}.{entry_name} in {path}",
                        UserWarning,
                        stacklevel=2,
                    )
                    continue
                valid_fields: dict[str, Any] = {}
                for field_name, field_val in entry_table.items():
                    if field_name not in schema:
                        warnings.warn(
                            f"ignoring unknown setting {section}.{entry_name}.{field_name} in {path}",
                            UserWarning,
                            stacklevel=2,
                        )
                        continue
                    valid_fields[field_name] = field_val
                if valid_fields:
                    valid_entries[entry_name] = valid_fields
            if valid_entries:
                merge_nested(config, section, valid_entries)
            continue
        if section not in DEFAULTS or not isinstance(values, dict):
            warnings.warn(
                f"ignoring unknown settings section {section!r} in {path}",
                UserWarning,
                stacklevel=2,
            )
            continue
        valid_values: dict[str, Any] = {}
        for key, value in values.items():
            if key not in DEFAULTS[section]:
                warnings.warn(
                    f"ignoring unknown setting {section}.{key} in {path}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            valid_values[key] = value
        if valid_values:
            merge(config, section, valid_values)
            for key, value in valid_values.items():
                default = DEFAULTS[section][key]
                if not isinstance(default, dict) or value:
                    applied.add((section, key))
    return applied


def from_environment(config: dict[str, Any], environ: dict[str, str]) -> set[tuple[str, str]]:
    """Apply ``FARI_<SECTION>_<KEY>`` variables, one setting each."""
    applied: set[tuple[str, str]] = set()
    for section, defaults in DEFAULTS.items():
        for key, default in defaults.items():
            if isinstance(default, dict):
                continue
            value = environ.get(variable(section, key))
            if value is not None:
                merge(config, section, {key: value})
                applied.add((section, key))
    return applied


def _read_config_prep_entry(config_path: Path | None, entry_id: str) -> dict[str, Any]:
    """Read any ``[prep_entries."<id>"]`` table from an explicit ``config.toml``."""
    if config_path is None or not config_path.exists():
        return {}
    try:
        parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    entries = parsed.get("prep_entries")
    if isinstance(entries, dict) and isinstance(entries.get(entry_id), dict):
        return dict(entries[entry_id])
    return {}


def set_setting(
    dotted_key: str,
    value: Any,
    *,
    path: Path | None = None,
    environ: dict[str, str] | None = None,
    config_path: Path | None = None,
) -> tuple[str, Any, Path]:
    """Validate, coerce, and atomically persist one setting in ``settings.toml``."""
    section, key, subkey = parse_setting_key(dotted_key)
    if section == "cast":
        assert subkey is not None
        coerced = str(value).strip()
        if not coerced:
            raise ValueError(f"cast voice for {key!r} ({subkey}) cannot be empty; use unset to clear")
        canonical_key = f"cast.{_format_toml_key(key)}.voices.{subkey}"
        is_curated = False
    elif section == "prep_entries":
        assert subkey is not None
        schema = NESTED_SECTIONS["prep_entries"]
        coerced = coerce(f"{section}.{key}", subkey, value, schema[subkey])
        coerced = _validate_prep_entry_field(key, subkey, coerced)
        is_curated = prep.is_curated_entry_id(key)
        allowed_curated = {"enabled", "hidden", *prep.PIN_FIELDS}
        if is_curated and subkey not in allowed_curated:
            raise ValueError(
                f"curated prep entry {key!r} cannot change {subkey!r}; "
                "only enabled, hidden, and provider pin fields may be changed"
            )
        canonical_key = f"{section}.{key}.{subkey}"
    else:
        default = DEFAULTS[section][key]
        if subkey is None:
            coerced = coerce(section, key, value, default)
            if section == "prep" and key in {"entry", "fallback_entry"}:
                coerced = coerced.strip()
                if coerced:
                    prep.parse_entry_id(coerced)
            canonical_key = f"{section}.{key}"
        else:
            coerced_map = coerce(section, key, {subkey: value}, default)
            coerced = coerced_map[subkey]
            canonical_key = f"{section}.{key}.{subkey}"
        is_curated = False

    target = settings_path(path, environ)
    ui_choices = _extract_ui_state_prep_choices(ui_state_path(environ))

    with _settings_lock(target):
        raw = read_settings_raw(target) if target.exists() else {}
        if ui_choices and not _has_migrated_marker(raw):
            prep_table = raw.get("prep")
            if not isinstance(prep_table, dict):
                prep_table = {}
                raw["prep"] = prep_table
            for mk, mv in ui_choices.items():
                if mk not in prep_table:
                    prep_table[mk] = coerce("prep", mk, mv, DEFAULTS["prep"][mk])
            meta = raw.get(SETTINGS_META_SECTION)
            if not isinstance(meta, dict):
                meta = {}
                raw[SETTINGS_META_SECTION] = meta
            meta[MIGRATED_UI_STATE_KEY] = True

        sec_table = raw.get(section)
        if not isinstance(sec_table, dict):
            sec_table = {}
            raw[section] = sec_table

        if section == "cast":
            assert subkey is not None
            speaker_table = sec_table.get(key)
            if not isinstance(speaker_table, dict):
                speaker_table = {}
                sec_table[key] = speaker_table
            voices_table = speaker_table.get("voices")
            if not isinstance(voices_table, dict):
                voices_table = {}
                speaker_table["voices"] = voices_table
            voices_table[subkey] = coerced
        elif section == "prep_entries":
            assert subkey is not None
            entry_table = sec_table.get(key)
            if not isinstance(entry_table, dict):
                entry_table = {}
            if is_curated:
                if subkey == "enabled":
                    curated_default = prep.curated_default_enabled(key)
                else:
                    curated_default = NESTED_SECTIONS["prep_entries"][subkey]
                cfg_entry = _read_config_prep_entry(config_path, key)
                if subkey in {"enabled", "hidden"}:
                    cfg_differs = subkey in cfg_entry and bool(cfg_entry[subkey]) != curated_default
                    if coerced == curated_default and not cfg_differs:
                        entry_table.pop(subkey, None)
                    else:
                        entry_table[subkey] = coerced
                elif subkey in {"pin_tag", "pin_set_at", "pin_state"}:
                    cfg_differs = subkey in cfg_entry and str(cfg_entry[subkey]).strip() != ""
                    if coerced == "" and not cfg_differs:
                        entry_table.pop(subkey, None)
                    else:
                        entry_table[subkey] = coerced
                else:
                    entry_table[subkey] = coerced
                if entry_table:
                    sec_table[key] = entry_table
                else:
                    sec_table.pop(key, None)
                    if not sec_table:
                        raw.pop(section, None)
            else:
                seeded = prep.default_custom_entry_fields(key)
                cfg_entry = _read_config_prep_entry(config_path, key)
                for fk, fv in cfg_entry.items():
                    if fk in NESTED_SECTIONS["prep_entries"]:
                        seeded[fk] = coerce(
                            f"prep_entries.{key}",
                            fk,
                            fv,
                            NESTED_SECTIONS["prep_entries"][fk],
                        )
                for fk, fv in entry_table.items():
                    if fk in NESTED_SECTIONS["prep_entries"]:
                        seeded[fk] = fv
                seeded[subkey] = coerced
                sec_table[key] = seeded
        elif subkey is None:
            sec_table[key] = coerced
        else:
            sub_table = sec_table.get(key)
            if not isinstance(sub_table, dict):
                sub_table = {}
                sec_table[key] = sub_table
            sub_table[subkey] = coerced

        _write_toml_atomic(target, _format_toml(raw))
    return canonical_key, coerced, target


def unset_setting(
    dotted_key: str,
    *,
    path: Path | None = None,
    environ: dict[str, str] | None = None,
) -> tuple[str, bool, Path]:
    """Remove one setting from ``settings.toml`` so the lower layer shows through."""
    section, key, subkey = parse_setting_key(dotted_key, allow_nested_whole=True)
    if section == "cast":
        canonical_key = (
            f"cast.{_format_toml_key(key)}"
            if subkey is None
            else f"cast.{_format_toml_key(key)}.voices.{subkey}"
        )
    else:
        canonical_key = f"{section}.{key}" if subkey is None else f"{section}.{key}.{subkey}"
    target = settings_path(path, environ)
    ui_choices = _extract_ui_state_prep_choices(ui_state_path(environ))

    if not target.exists() and not ui_choices:
        return canonical_key, False, target

    with _settings_lock(target):
        raw = read_settings_raw(target) if target.exists() else {}
        migrated_now = False
        if ui_choices and not _has_migrated_marker(raw):
            prep_table = raw.get("prep")
            if not isinstance(prep_table, dict):
                prep_table = {}
                raw["prep"] = prep_table
            for mk, mv in ui_choices.items():
                if mk not in prep_table:
                    prep_table[mk] = coerce("prep", mk, mv, DEFAULTS["prep"][mk])
            meta = raw.get(SETTINGS_META_SECTION)
            if not isinstance(meta, dict):
                meta = {}
                raw[SETTINGS_META_SECTION] = meta
            meta[MIGRATED_UI_STATE_KEY] = True
            migrated_now = True

        removed = False
        sec_table = raw.get(section)
        if isinstance(sec_table, dict):
            if section == "cast":
                if subkey is None:
                    if key in sec_table:
                        del sec_table[key]
                        removed = True
                else:
                    speaker_table = sec_table.get(key)
                    if isinstance(speaker_table, dict):
                        voices_table = speaker_table.get("voices")
                        if isinstance(voices_table, dict) and subkey in voices_table:
                            del voices_table[subkey]
                            removed = True
                            if not voices_table:
                                del speaker_table["voices"]
                            if not speaker_table:
                                del sec_table[key]
            elif subkey is None:
                if key in sec_table:
                    del sec_table[key]
                    removed = True
            else:
                sub_table = sec_table.get(key)
                if isinstance(sub_table, dict) and subkey in sub_table:
                    del sub_table[subkey]
                    removed = True
                    if not sub_table:
                        del sec_table[key]
            if not sec_table:
                del raw[section]

        if removed or migrated_now:
            _write_toml_atomic(target, _format_toml(raw))
    return canonical_key, removed, target


def _apply_ui_state_migration_in_place(
    raw: dict[str, Any],
    ui_choices: dict[str, Any],
) -> bool:
    if not ui_choices or _has_migrated_marker(raw):
        return False
    prep_table = raw.get("prep")
    if not isinstance(prep_table, dict):
        prep_table = {}
        raw["prep"] = prep_table
    for mk, mv in ui_choices.items():
        if mk not in prep_table:
            prep_table[mk] = coerce("prep", mk, mv, DEFAULTS["prep"][mk])
    meta = raw.get(SETTINGS_META_SECTION)
    if not isinstance(meta, dict):
        meta = {}
        raw[SETTINGS_META_SECTION] = meta
    meta[MIGRATED_UI_STATE_KEY] = True
    return True


def _seed_custom_prep_entry(
    entry_id: str,
    existing: dict[str, Any],
    config_path: Path | None,
) -> dict[str, Any]:
    seeded = prep.default_custom_entry_fields(entry_id)
    cfg_entry = _read_config_prep_entry(config_path, entry_id)
    schema = NESTED_SECTIONS["prep_entries"]
    for fk, fv in cfg_entry.items():
        if fk in schema:
            seeded[fk] = _validate_prep_entry_field(
                entry_id, fk, coerce(f"prep_entries.{entry_id}", fk, fv, schema[fk])
            )
    for fk, fv in existing.items():
        if fk in schema:
            seeded[fk] = fv
    return seeded


def set_prep_pin(
    entry_id: str,
    pin: prep.PrepPin,
    *,
    path: Path | None = None,
    environ: dict[str, str] | None = None,
    config_path: Path | None = None,
) -> Path:
    """Atomically store an OpenRouter provider pin on ``[prep_entries."<id>"]`` in ``settings.toml``."""
    backend, _, _ = prep.parse_entry_id(entry_id)
    if backend != "openrouter":
        raise ValueError(f"provider pins are only supported for openrouter entries, not {backend}")
    tag = _validate_prep_entry_field(entry_id, "pin_tag", pin.tag)
    if not tag:
        raise ValueError("provider pin tag cannot be empty")
    prompt_mtok = _validate_prep_entry_field(
        entry_id, "pin_prompt_usd_per_mtok", float(pin.prompt_usd_per_mtok)
    )
    completion_mtok = _validate_prep_entry_field(
        entry_id, "pin_completion_usd_per_mtok", float(pin.completion_usd_per_mtok)
    )
    discount = _validate_prep_entry_field(entry_id, "pin_discount", float(pin.discount))
    set_at = _validate_prep_entry_field(entry_id, "pin_set_at", pin.set_at)
    state = _validate_prep_entry_field(entry_id, "pin_state", pin.state or "active") or "active"

    is_curated = prep.is_curated_entry_id(entry_id)
    target = settings_path(path, environ)
    ui_choices = _extract_ui_state_prep_choices(ui_state_path(environ))

    with _settings_lock(target):
        raw = read_settings_raw(target) if target.exists() else {}
        _apply_ui_state_migration_in_place(raw, ui_choices)
        sec_table = raw.get("prep_entries")
        if not isinstance(sec_table, dict):
            sec_table = {}
            raw["prep_entries"] = sec_table
        existing = sec_table.get(entry_id)
        entry_table = dict(existing) if isinstance(existing, dict) else {}
        if not is_curated:
            entry_table = _seed_custom_prep_entry(entry_id, entry_table, config_path)
        entry_table["pin_tag"] = tag
        entry_table["pin_prompt_usd_per_mtok"] = prompt_mtok
        entry_table["pin_completion_usd_per_mtok"] = completion_mtok
        entry_table["pin_discount"] = discount
        entry_table["pin_set_at"] = set_at
        entry_table["pin_state"] = state
        sec_table[entry_id] = entry_table
        _write_toml_atomic(target, _format_toml(raw))
    return target


def clear_prep_pin(
    entry_id: str,
    *,
    path: Path | None = None,
    environ: dict[str, str] | None = None,
    config_path: Path | None = None,
) -> tuple[bool, Path]:
    """Remove provider pin fields for ``entry_id`` from ``settings.toml``."""
    prep.parse_entry_id(entry_id)
    is_curated = prep.is_curated_entry_id(entry_id)
    target = settings_path(path, environ)
    ui_choices = _extract_ui_state_prep_choices(ui_state_path(environ))
    cfg_entry = _read_config_prep_entry(config_path, entry_id)
    cfg_has_pin = bool(str(cfg_entry.get("pin_tag", "") or "").strip())

    if not target.exists() and not ui_choices and not cfg_has_pin:
        return False, target

    with _settings_lock(target):
        raw = read_settings_raw(target) if target.exists() else {}
        migrated_now = _apply_ui_state_migration_in_place(raw, ui_choices)
        sec_table = raw.get("prep_entries")
        removed = False
        if isinstance(sec_table, dict) and isinstance(sec_table.get(entry_id), dict):
            entry_table = sec_table[entry_id]
            for field_name in prep.PIN_FIELDS:
                if field_name in entry_table:
                    del entry_table[field_name]
                    removed = True
            if cfg_has_pin:
                entry_table["pin_tag"] = ""
                entry_table["pin_state"] = ""
                removed = True
            elif is_curated and not entry_table:
                del sec_table[entry_id]
            if not sec_table:
                del raw["prep_entries"]
        elif cfg_has_pin:
            if not isinstance(sec_table, dict):
                sec_table = {}
                raw["prep_entries"] = sec_table
            entry_table = {} if is_curated else _seed_custom_prep_entry(entry_id, {}, config_path)
            entry_table["pin_tag"] = ""
            entry_table["pin_state"] = ""
            sec_table[entry_id] = entry_table
            removed = True

        if removed or migrated_now:
            _write_toml_atomic(target, _format_toml(raw))
    return removed, target


def mark_prep_pin_ended(
    entry_id: str,
    *,
    pin: prep.PrepPin | None = None,
    path: Path | None = None,
    environ: dict[str, str] | None = None,
    config_path: Path | None = None,
) -> bool:
    """Mark ``entry_id``'s pin ``ended`` in ``settings.toml`` while keeping all pin metadata.

    Returns ``True`` when the pin transitioned to ``ended``, or ``False`` if it was
    already recorded as ``ended``.
    """
    prep.parse_entry_id(entry_id)
    is_curated = prep.is_curated_entry_id(entry_id)
    target = settings_path(path, environ)
    ui_choices = _extract_ui_state_prep_choices(ui_state_path(environ))

    with _settings_lock(target):
        raw = read_settings_raw(target) if target.exists() else {}
        _apply_ui_state_migration_in_place(raw, ui_choices)
        sec_table = raw.get("prep_entries")
        if not isinstance(sec_table, dict):
            sec_table = {}
            raw["prep_entries"] = sec_table
        existing = sec_table.get(entry_id)
        entry_table = dict(existing) if isinstance(existing, dict) else {}
        if str(entry_table.get("pin_state", "")).strip().lower() == "ended":
            return False
        if not is_curated:
            entry_table = _seed_custom_prep_entry(entry_id, entry_table, config_path)
        if not str(entry_table.get("pin_tag", "")).strip() and pin is not None:
            entry_table["pin_tag"] = pin.tag
            entry_table["pin_prompt_usd_per_mtok"] = float(pin.prompt_usd_per_mtok)
            entry_table["pin_completion_usd_per_mtok"] = float(pin.completion_usd_per_mtok)
            entry_table["pin_discount"] = float(pin.discount)
            entry_table["pin_set_at"] = pin.set_at
        entry_table["pin_state"] = "ended"
        sec_table[entry_id] = entry_table
        _write_toml_atomic(target, _format_toml(raw))
    return True


def show_settings(
    *,
    path: Path | None = None,
    environ: dict[str, str] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run one-time migration if needed and return the raw ``settings.toml`` mapping."""
    target = settings_path(path, environ)
    maybe_migrate_ui_state(target, environ)
    return read_settings_raw(target), target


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
        prep_cfg["entry"] = ""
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
        prep_cfg["entry"] = ""
        prep_cfg["model"] = str(entry["prep_model"])
    if "zdr" in entry:
        routing["zdr"] = bool(entry["zdr"])
    if "max_cost_usd" in entry:
        routing["max_cost_usd"] = float(entry["max_cost_usd"])


def load(
    path: Path | None = None,
    environ: dict[str, str] | None = None,
    *,
    settings: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Resolve defaults, config.toml, settings.toml, then the environment."""
    env = os.environ if environ is None else environ
    selected = path or Path(env.get("FARI_CONFIG", default_path()))
    selected_settings = settings_path(settings, env)
    maybe_migrate_ui_state(selected_settings, env)

    config: dict[str, Any] = deepcopy(DEFAULTS)
    for nested in NESTED_SECTIONS:
        config[nested] = {}
    if selected.exists():
        from_file(config, selected)
    if selected_settings.exists():
        from_settings_file(config, selected_settings)
    from_environment(config, env)
    return config, selected


def explain(
    path: Path | None = None,
    environ: dict[str, str] | None = None,
    *,
    settings: Path | None = None,
    cli_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Report every setting's effective value, origin layer, and config-layer value."""
    env = os.environ if environ is None else environ
    selected = path or Path(env.get("FARI_CONFIG", default_path()))
    selected_settings = settings_path(settings, env)
    maybe_migrate_ui_state(selected_settings, env)

    effective: dict[str, Any] = deepcopy(DEFAULTS)
    for nested in NESTED_SECTIONS:
        effective[nested] = {}
    origins: dict[tuple[str, str], str] = {
        (section, key): "default"
        for section, defaults in DEFAULTS.items()
        for key in defaults
    }

    if selected.exists():
        for pair in from_file(effective, selected):
            origins[pair] = "config"

    config_only = deepcopy(effective)

    if selected_settings.exists():
        for pair in from_settings_file(effective, selected_settings):
            origins[pair] = "settings"

    for pair in from_environment(effective, env):
        origins[pair] = "env"

    if cli_overrides:
        for section, values in cli_overrides.items():
            if not values:
                continue
            merge(effective, section, values)
            for key in values:
                origins[(section, key)] = "cli"

    values_out: dict[str, dict[str, Any]] = {}
    for section, defaults in DEFAULTS.items():
        for key in defaults:
            values_out[f"{section}.{key}"] = {
                "value": deepcopy(effective[section][key]),
                "origin": origins[(section, key)],
                "config_value": deepcopy(config_only[section][key]),
            }

    return {
        "paths": {
            "config": str(selected),
            "settings": str(selected_settings),
        },
        "values": values_out,
    }
