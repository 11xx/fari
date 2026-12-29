"""Speak request validation, canonical request digests, operation replay, and result shaping."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections.abc import Mapping
from copy import deepcopy
from datetime import date
from pathlib import Path
from typing import Any

from . import (
    catalog,
    config as configlib,
    errors,
    ids,
    language as language_mod,
    library,
    script as script_mod,
    script_text,
    status as status_mod,
    steer as steer_mod,
    text as textlib,
)

SPEAK_REQUEST_SCHEMA = "fari.speak-request/1"

CALLER_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"
TAG_KEY_PATTERN = r"^[a-z0-9_.-]{1,64}$"
_CALLER_RE = re.compile(CALLER_PATTERN)
_TAG_KEY_RE = re.compile(TAG_KEY_PATTERN)

MAX_TAGS = 32
MAX_TAG_VALUE_LEN = 256
MAX_OPERATION_KEY_LEN = 128

KEEP_VALUES: tuple[str, ...] = ("everything", "text", "nothing")
EXPRESSION_VALUES: tuple[str, ...] = ("clean", "speakers", "directed")
OUTCOME_VALUES: tuple[str, ...] = ("complete", "stopped")

SPEAK_REQUEST_FIELDS: frozenset[str] = frozenset(
    {
        "schema",
        "text",
        "text_file",
        "capture",
        "capture_file",
        "script",
        "script_file",
        "caller",
        "operation_key",
        "tags",
        "root",
        "keep",
        "route",
        "voice",
        "setup",
        "expression",
        "speed",
        "prep",
        "steer",
        "language",
        "clip",
        "play",
    }
)
PREP_FIELDS: frozenset[str] = frozenset({"enabled", "entry"})
SCRIPT_FIELDS: frozenset[str] = frozenset({"schema", "segments"})
SCRIPT_SEGMENT_FIELDS: frozenset[str] = frozenset(
    {
        "id",
        "render_key",
        "text",
        "speaker",
        "lang",
        "style",
        "cues",
        "kind",
        "source_span",
        "route",
        "group",
        "line_id",
        "alias",
        "group_title",
    }
)
SCRIPT_CUE_FIELDS: frozenset[str] = frozenset({"at", "cue"})

SPEAK_RESULT_FIELDS: frozenset[str] = frozenset(
    {
        "reading_id",
        "take_id",
        "script_id",
        "root",
        "take_path",
        "audio_path",
        "audio_seconds",
        "outcome",
        "route",
        "fallbacks",
        "notices",
        "usage",
        "cached_segments",
        "keep",
        "caller",
        "operation_key",
        "tags",
        "request_digest",
        "replayed",
    }
)
# Present only when the spoken text differs from its source, and when its language is known.
SPEAK_RESULT_OPTIONAL_FIELDS: frozenset[str] = frozenset({"altered", "change_summary", "language"})
USAGE_FIELDS: frozenset[str] = frozenset({"synth_usd", "prep_usd", "total_usd", "chars"})


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise errors.FariError(errors.INVALID_REQUEST, f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def parse_speak_request_json(raw: str) -> dict[str, Any]:
    """Parse one JSON speak request string, refusing duplicate keys and invalid values."""
    try:
        parsed = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    except errors.FariError:
        raise
    except (ValueError, TypeError) as err:
        raise errors.FariError(errors.INVALID_REQUEST, f"invalid JSON in speak request: {err}") from err
    if not isinstance(parsed, dict):
        raise errors.FariError(errors.INVALID_REQUEST, "speak request must be a JSON object")
    return validate_speak_request(parsed)


def load_speak_request_file(path: str) -> dict[str, Any]:
    """Read and validate a speak request from ``FILE`` or stdin (``-``)."""
    try:
        if path == "-":
            raw = sys.stdin.read()
        else:
            raw = Path(path).expanduser().read_text(encoding="utf-8")
    except UnicodeDecodeError as err:
        raise errors.FariError(errors.INVALID_REQUEST, f"request file is not valid UTF-8: {err}") from err
    except OSError as err:
        raise errors.from_exception(err) from err
    return parse_speak_request_json(raw)


def _require_nonempty_str(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise errors.FariError(errors.INVALID_REQUEST, f"field {name!r} must be a string")
    if not value.strip():
        raise errors.FariError(errors.INVALID_REQUEST, f"field {name!r} must not be empty")
    return value


def _canonical_segment_dict(seg: script_mod.Segment) -> dict[str, Any]:
    return seg.to_dict()


def _normalize_script_payload(raw_script: Any) -> dict[str, Any]:
    """Validate and normalize a ``fari/script-2`` mapping or ``fari-script/1`` string.

    The returned dict is deterministic and never mints random ``line_`` TypeIDs,
    so canonical request digests stay stable across idempotent retries.
    """
    if isinstance(raw_script, str):
        if not raw_script.strip():
            raise errors.FariError(errors.INVALID_REQUEST, "field 'script' must not be empty")
        try:
            parsed = script_text.from_text(raw_script)
        except (script_text.ScriptParseError, ValueError) as err:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"invalid fari-script/1 text: {err}",
            ) from err
        seen_line_ids: set[str] = set()
        normalized_segments: list[dict[str, Any]] = []
        for idx, item in enumerate(parsed, start=1):
            if item.line_id:
                if item.line_id in seen_line_ids:
                    raise errors.FariError(
                        errors.INVALID_REQUEST,
                        f"duplicate line_id {item.line_id!r} in script",
                    )
                seen_line_ids.add(item.line_id)
            seg = script_mod.Segment(
                id=f"seg-{idx:04d}",
                render_key="",
                text=item.text,
                speaker=item.speaker,
                lang="a",
                style=item.delivery,
                cues=item.cues,
                kind=item.kind,
                source_span=None,
                route="",
                group=item.group,
                line_id=item.line_id,
                alias=item.alias,
                group_title=item.group_title,
            )
            normalized_segments.append(_canonical_segment_dict(seg))
        return {
            "schema": script_mod.SCRIPT_SCHEMA,
            "segments": normalized_segments,
        }

    if not isinstance(raw_script, Mapping):
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "field 'script' must be a fari/script-2 JSON object or a fari-script/1 string",
        )
    unknown_top = sorted(str(k) for k in raw_script.keys() if k not in SCRIPT_FIELDS)
    if unknown_top:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unknown field(s) in script: {', '.join(unknown_top)}",
        )
    if "schema" not in raw_script:
        raise errors.FariError(errors.INVALID_REQUEST, "missing required field 'script.schema'")
    raw_schema = raw_script["schema"]
    if not isinstance(raw_schema, str):
        raise errors.FariError(errors.INVALID_REQUEST, "field 'script.schema' must be a string")
    if raw_schema != script_mod.SCRIPT_SCHEMA:
        raise errors.FariError(
            errors.UNSUPPORTED_SCHEMA,
            f"unsupported script schema {raw_schema!r}; expected {script_mod.SCRIPT_SCHEMA!r}",
        )
    raw_segments = raw_script.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "field 'script.segments' must be a non-empty array",
        )

    seen_line_ids = set()
    normalized_segments = []
    for idx, raw_seg in enumerate(raw_segments, start=1):
        if not isinstance(raw_seg, Mapping):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}] must be a JSON object",
            )
        unknown_seg = sorted(str(k) for k in raw_seg.keys() if k not in SCRIPT_SEGMENT_FIELDS)
        if unknown_seg:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"unknown field(s) in script.segments[{idx - 1}]: {', '.join(unknown_seg)}",
            )
        raw_text = raw_seg.get("text")
        seg_text = _require_nonempty_str(f"script.segments[{idx - 1}].text", raw_text)

        raw_id = raw_seg.get("id")
        if raw_id is not None and not isinstance(raw_id, str):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}].id must be a string",
            )
        seg_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else f"seg-{idx:04d}"

        raw_rk = raw_seg.get("render_key", "")
        if not isinstance(raw_rk, str):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}].render_key must be a string",
            )

        raw_speaker = raw_seg.get("speaker", "narrator")
        if not isinstance(raw_speaker, str):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}].speaker must be a string",
            )
        seg_speaker = raw_speaker.strip() or "narrator"

        raw_lang = raw_seg.get("lang", "a")
        if not isinstance(raw_lang, str):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}].lang must be a string",
            )
        seg_lang = raw_lang.strip() or "a"

        raw_style = raw_seg.get("style", "")
        if not isinstance(raw_style, str):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}].style must be a string",
            )

        raw_kind = raw_seg.get("kind", script_mod.DEFAULT_KIND)
        if not isinstance(raw_kind, str) or not raw_kind.strip():
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}].kind must be a non-empty string",
            )
        seg_kind = raw_kind.strip().lower()

        raw_route = raw_seg.get("route", "")
        if not isinstance(raw_route, str):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}].route must be a string",
            )

        raw_group = raw_seg.get("group", 1)
        if isinstance(raw_group, bool) or not isinstance(raw_group, int) or raw_group < 0:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}].group must be a non-negative integer",
            )

        raw_line_id = raw_seg.get("line_id", "")
        if raw_line_id is None:
            raw_line_id = ""
        if not isinstance(raw_line_id, str):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}].line_id must be a string",
            )

        raw_alias = raw_seg.get("alias", "")
        if raw_alias is None:
            raw_alias = ""
        if not isinstance(raw_alias, str):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}].alias must be a string",
            )

        raw_group_title = raw_seg.get("group_title", "")
        if raw_group_title is None:
            raw_group_title = ""
        if not isinstance(raw_group_title, str):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}].group_title must be a string",
            )

        raw_cues = raw_seg.get("cues", [])
        if raw_cues is None:
            raw_cues = []
        if not isinstance(raw_cues, list):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script.segments[{idx - 1}].cues must be an array",
            )
        checked_cues: list[dict[str, Any]] = []
        for cue_idx, cue_item in enumerate(raw_cues):
            if not isinstance(cue_item, Mapping):
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"script.segments[{idx - 1}].cues[{cue_idx}] must be an object",
                )
            unknown_cue = sorted(str(k) for k in cue_item.keys() if k not in SCRIPT_CUE_FIELDS)
            if unknown_cue:
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"unknown field(s) in script.segments[{idx - 1}].cues[{cue_idx}]: {', '.join(unknown_cue)}",
                )
            c_at = cue_item.get("at")
            if isinstance(c_at, bool) or not isinstance(c_at, int) or c_at < 0:
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"script.segments[{idx - 1}].cues[{cue_idx}].at must be a non-negative integer",
                )
            if c_at > len(seg_text):
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"script.segments[{idx - 1}].cues[{cue_idx}].at ({c_at}) exceeds text length ({len(seg_text)})",
                )
            c_name = _require_nonempty_str(f"script.segments[{idx - 1}].cues[{cue_idx}].cue", cue_item.get("cue"))
            checked_cues.append({"at": c_at, "cue": c_name.strip().lower()})

        raw_span = raw_seg.get("source_span")
        span_list: list[int] | None = None
        if raw_span is not None:
            if (
                not isinstance(raw_span, list)
                or len(raw_span) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in raw_span)
            ):
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"script.segments[{idx - 1}].source_span must be a 2-element array of non-negative integers",
                )
            span_list = [raw_span[0], raw_span[1]]

        seg_data: dict[str, Any] = {
            "id": seg_id,
            "render_key": raw_rk,
            "text": seg_text,
            "speaker": seg_speaker,
            "lang": seg_lang,
            "style": raw_style,
            "cues": checked_cues,
            "kind": seg_kind,
            "group": raw_group,
            "route": raw_route,
            "line_id": raw_line_id,
            "alias": raw_alias,
            "group_title": raw_group_title,
        }
        if span_list is not None:
            seg_data["source_span"] = span_list
        try:
            seg = script_mod.Segment.from_dict(seg_data)
        except ValueError as err:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"invalid script.segments[{idx - 1}]: {err}",
            ) from err
        if seg.line_id:
            if seg.line_id in seen_line_ids:
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"duplicate line_id {seg.line_id!r} in script",
                )
            seen_line_ids.add(seg.line_id)
        normalized_segments.append(_canonical_segment_dict(seg))

    return {
        "schema": script_mod.SCRIPT_SCHEMA,
        "segments": normalized_segments,
    }


def _load_script_file(path_str: str) -> tuple[dict[str, Any], str]:
    """Load and normalize a ``fari/script-2`` JSON or ``fari-script/1`` plain-text file."""
    script_path = Path(path_str).expanduser()
    try:
        raw = script_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as err:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"script_file {script_path} is not valid UTF-8: {err}",
        ) from err
    except OSError as err:
        raise errors.from_exception(err) from err
    if not raw.strip():
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"script_file {script_path} contains no script",
        )
    if raw.lstrip().startswith("{"):
        try:
            parsed = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
        except errors.FariError:
            raise
        except (ValueError, TypeError) as err:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"invalid JSON in script_file {script_path}: {err}",
            ) from err
        if not isinstance(parsed, dict):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"script_file {script_path} JSON must be an object",
            )
        normalized = _normalize_script_payload(parsed)
        return normalized, _script_source_text(normalized)
    normalized = _normalize_script_payload(raw)
    return normalized, raw


def _script_source_text(normalized_script: Mapping[str, Any]) -> str:
    raw_segments = normalized_script.get("segments") or ()
    segs = [script_mod.Segment.from_dict(dict(item)) for item in raw_segments if isinstance(item, Mapping)]
    try:
        return script_text.to_text(segs)
    except ValueError:
        return "\n\n".join(seg.text for seg in segs if seg.text)


def _materialize_script_segments(normalized_script: Mapping[str, Any]) -> list[script_mod.Segment]:
    """Convert normalized canonical script payload into ``Segment`` objects with IDs and aliases."""
    out: list[script_mod.Segment] = []
    seen_line_ids: set[str] = set()
    used_aliases: set[str] = set()
    for idx, raw_item in enumerate(normalized_script.get("segments") or (), start=1):
        seg = script_mod.Segment.from_dict(dict(raw_item))
        lid = seg.line_id
        if not lid or lid in seen_line_ids:
            lid = ids.new_id("line")
        seen_line_ids.add(lid)

        alias = seg.alias
        if not alias:
            alias = script_mod.derive_line_alias(seg.speaker, idx, existing=used_aliases)
        elif alias in used_aliases:
            counter = 2
            base = alias[:58].rstrip("-")
            while f"{base}-{counter}" in used_aliases:
                counter += 1
            alias = f"{base}-{counter}"
            used_aliases.add(alias)
        else:
            used_aliases.add(alias)

        out.append(
            script_mod.Segment(
                id=seg.id or f"seg-{idx:04d}",
                render_key=seg.render_key,
                text=seg.text,
                speaker=seg.speaker,
                lang=seg.lang,
                style=seg.style,
                cues=seg.cues,
                kind=seg.kind,
                source_span=seg.source_span,
                route=seg.route,
                group=seg.group,
                line_id=lid,
                alias=alias,
                group_title=seg.group_title,
            )
        )
    return out


def validate_speak_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a speak request mapping and return a normalized dict with defaults."""
    if not isinstance(request, Mapping):
        raise errors.FariError(errors.INVALID_REQUEST, "speak request must be a JSON object")

    unknown = sorted(str(k) for k in request.keys() if k not in SPEAK_REQUEST_FIELDS)
    if unknown:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unknown field(s) in speak request: {', '.join(unknown)}",
        )

    if "schema" not in request:
        raise errors.FariError(errors.INVALID_REQUEST, "missing required field 'schema'")
    raw_schema = request["schema"]
    if not isinstance(raw_schema, str):
        raise errors.FariError(errors.INVALID_REQUEST, "field 'schema' must be a string")
    if raw_schema != SPEAK_REQUEST_SCHEMA:
        raise errors.FariError(
            errors.UNSUPPORTED_SCHEMA,
            f"unsupported speak request schema {raw_schema!r}; expected {SPEAK_REQUEST_SCHEMA!r}",
        )

    input_keys = [
        k
        for k in ("text", "text_file", "capture", "capture_file", "script", "script_file")
        if k in request
    ]
    if len(input_keys) > 1:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "specify exactly one of 'text', 'text_file', 'capture', 'capture_file', 'script', or 'script_file'",
        )
    if not input_keys:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "specify one of 'text', 'text_file', 'capture', 'capture_file', 'script', or 'script_file'",
        )

    text_val: str | None = None
    text_file_val: str | None = None
    capture_val: dict[str, Any] | None = None
    capture_file_val: str | None = None
    script_val: dict[str, Any] | None = None
    script_file_val: str | None = None
    if input_keys[0] == "text":
        text_val = _require_nonempty_str("text", request["text"])
    elif input_keys[0] == "text_file":
        text_file_val = _require_nonempty_str("text_file", request["text_file"])
    elif input_keys[0] == "capture":
        raw_capture = request["capture"]
        if not isinstance(raw_capture, Mapping):
            raise errors.FariError(errors.INVALID_REQUEST, "field 'capture' must be a JSON object")
        from . import region

        capture_val = region.validate_capture_record(raw_capture, check_files=False)
    elif input_keys[0] == "capture_file":
        capture_file_val = _require_nonempty_str("capture_file", request["capture_file"])
    elif input_keys[0] == "script":
        script_val = _normalize_script_payload(request["script"])
    else:
        script_file_val = _require_nonempty_str("script_file", request["script_file"])

    caller: str | None = None
    if "caller" in request:
        raw_caller = request["caller"]
        if not isinstance(raw_caller, str):
            raise errors.FariError(errors.INVALID_REQUEST, "field 'caller' must be a string")
        if not _CALLER_RE.fullmatch(raw_caller):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"invalid caller {raw_caller!r}; expected pattern {CALLER_PATTERN}",
            )
        caller = raw_caller

    operation_key: str | None = None
    if "operation_key" in request:
        raw_key = request["operation_key"]
        if not isinstance(raw_key, str):
            raise errors.FariError(errors.INVALID_REQUEST, "field 'operation_key' must be a string")
        if not (1 <= len(raw_key) <= MAX_OPERATION_KEY_LEN):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"field 'operation_key' must be 1 to {MAX_OPERATION_KEY_LEN} characters",
            )
        if not all(ch.isprintable() and ch not in "\r\n\t" for ch in raw_key):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                "field 'operation_key' must contain only printable single-line characters",
            )
        if caller is None:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                "field 'operation_key' requires 'caller'",
            )
        operation_key = raw_key

    tags: dict[str, str] = {}
    if "tags" in request:
        raw_tags = request["tags"]
        if not isinstance(raw_tags, Mapping):
            raise errors.FariError(errors.INVALID_REQUEST, "field 'tags' must be an object")
        if len(raw_tags) > MAX_TAGS:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"field 'tags' may have at most {MAX_TAGS} entries",
            )
        for tag_key, tag_val in sorted(raw_tags.items(), key=lambda kv: str(kv[0])):
            if not isinstance(tag_key, str) or not _TAG_KEY_RE.fullmatch(tag_key):
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"invalid tag key {tag_key!r}; expected pattern {TAG_KEY_PATTERN}",
                )
            if not isinstance(tag_val, str):
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"tag value for {tag_key!r} must be a string",
                )
            if len(tag_val) > MAX_TAG_VALUE_LEN:
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"tag value for {tag_key!r} exceeds {MAX_TAG_VALUE_LEN} characters",
                )
            tags[tag_key] = tag_val

    root_val = _require_nonempty_str("root", request["root"]) if "root" in request else None

    keep_val: str | None = None
    if "keep" in request:
        raw_keep = request["keep"]
        if not isinstance(raw_keep, str) or raw_keep not in KEEP_VALUES:
            allowed = ", ".join(KEEP_VALUES)
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"field 'keep' must be one of {allowed}, not {raw_keep!r}",
            )
        keep_val = raw_keep
    if operation_key is not None and keep_val == "nothing":
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "field 'keep' cannot be 'nothing' when 'operation_key' is set",
        )

    route_val = _require_nonempty_str("route", request["route"]) if "route" in request else None
    voice_val = _require_nonempty_str("voice", request["voice"]) if "voice" in request else None
    setup_val = _require_nonempty_str("setup", request["setup"]) if "setup" in request else None

    expression_val: str | None = None
    if "expression" in request:
        raw_expr = request["expression"]
        if not isinstance(raw_expr, str) or raw_expr not in EXPRESSION_VALUES:
            allowed = ", ".join(EXPRESSION_VALUES)
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"field 'expression' must be one of {allowed}, not {raw_expr!r}",
            )
        expression_val = raw_expr

    speed_val: float | None = None
    if "speed" in request:
        raw_speed = request["speed"]
        if isinstance(raw_speed, bool) or not isinstance(raw_speed, (int, float)):
            raise errors.FariError(errors.INVALID_REQUEST, "field 'speed' must be a number")
        speed_f = float(raw_speed)
        if not math.isfinite(speed_f) or speed_f <= 0.0:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"field 'speed' must be a positive finite number, not {raw_speed!r}",
            )
        speed_val = speed_f

    prep_val: dict[str, Any] | None = None
    if "prep" in request:
        raw_prep = request["prep"]
        if not isinstance(raw_prep, Mapping):
            raise errors.FariError(errors.INVALID_REQUEST, "field 'prep' must be an object")
        bad_prep = sorted(str(k) for k in raw_prep.keys() if k not in PREP_FIELDS)
        if bad_prep:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"unknown field(s) in 'prep': {', '.join(bad_prep)}",
            )
        prep_val = {}
        if "enabled" in raw_prep:
            if not isinstance(raw_prep["enabled"], bool):
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    "field 'prep.enabled' must be a boolean",
                )
            prep_val["enabled"] = raw_prep["enabled"]
        if "entry" in raw_prep:
            if not isinstance(raw_prep["entry"], str):
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    "field 'prep.entry' must be a string",
                )
            prep_val["entry"] = raw_prep["entry"]

    steer_val: str | None = None
    if "steer" in request:
        raw_steer = request["steer"]
        if not isinstance(raw_steer, str):
            raise errors.FariError(errors.INVALID_REQUEST, "field 'steer' must be a string")
        if len(raw_steer) > steer_mod.MAX_INSTRUCTION_CHARS:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"field 'steer' must be at most {steer_mod.MAX_INSTRUCTION_CHARS} characters",
            )
        steer_val = raw_steer.strip() or None

    language_val: str | None = None
    if "language" in request:
        raw_language = _require_nonempty_str("language", request["language"])
        try:
            language_val = language_mod.normalize(raw_language)
        except ValueError as err:
            raise errors.FariError(errors.INVALID_REQUEST, f"field 'language': {err}") from err

    clip_val: str | None = None
    if "clip" in request:
        raw_clip = request["clip"]
        if not isinstance(raw_clip, str):
            raise errors.FariError(errors.INVALID_REQUEST, "field 'clip' must be a string")
        if raw_clip.strip():
            try:
                textlib.parse_clip(raw_clip)
            except ValueError as err:
                raise errors.FariError(errors.INVALID_REQUEST, str(err)) from err
        clip_val = raw_clip

    play_val = False
    if "play" in request:
        if not isinstance(request["play"], bool):
            raise errors.FariError(errors.INVALID_REQUEST, "field 'play' must be a boolean")
        play_val = request["play"]

    normalized: dict[str, Any] = {
        "schema": SPEAK_REQUEST_SCHEMA,
        "tags": tags,
        "play": play_val,
    }
    if text_val is not None:
        normalized["text"] = text_val
    elif text_file_val is not None:
        normalized["text_file"] = text_file_val
    elif capture_val is not None:
        normalized["capture"] = capture_val
    elif capture_file_val is not None:
        normalized["capture_file"] = capture_file_val
    elif script_val is not None:
        normalized["script"] = script_val
    else:
        assert script_file_val is not None
        normalized["script_file"] = script_file_val
    if caller is not None:
        normalized["caller"] = caller
    if operation_key is not None:
        normalized["operation_key"] = operation_key
    if root_val is not None:
        normalized["root"] = root_val
    if keep_val is not None:
        normalized["keep"] = keep_val
    if route_val is not None:
        normalized["route"] = route_val
    if voice_val is not None:
        normalized["voice"] = voice_val
    if setup_val is not None:
        normalized["setup"] = setup_val
    if expression_val is not None:
        normalized["expression"] = expression_val
    if speed_val is not None:
        normalized["speed"] = speed_val
    if prep_val is not None:
        normalized["prep"] = prep_val
    if steer_val is not None:
        normalized["steer"] = steer_val
    if language_val is not None:
        normalized["language"] = language_val
    if clip_val is not None:
        normalized["clip"] = clip_val
    return normalized


def compute_request_digest(
    normalized: Mapping[str, Any],
    *,
    resolved_text: str | None = None,
    resolved_capture: Mapping[str, Any] | None = None,
    resolved_script: Mapping[str, Any] | None = None,
) -> str:
    """Return ``sha256:`` of canonical JSON for ``normalized`` with input resolved and play/tags excluded."""
    present = sum(
        1 for item in (resolved_text, resolved_capture, resolved_script) if item is not None
    )
    if present != 1:
        raise ValueError(
            "specify exactly one of resolved_text, resolved_capture, or resolved_script"
        )
    prep_raw = normalized.get("prep")
    prep_norm = {
        "enabled": prep_raw.get("enabled") if isinstance(prep_raw, Mapping) else None,
        "entry": prep_raw.get("entry") if isinstance(prep_raw, Mapping) else None,
    }
    payload: dict[str, Any] = {
        "schema": SPEAK_REQUEST_SCHEMA,
        "caller": normalized.get("caller"),
        "operation_key": normalized.get("operation_key"),
        "root": normalized.get("root"),
        "keep": normalized.get("keep"),
        "route": normalized.get("route"),
        "voice": normalized.get("voice"),
        "setup": normalized.get("setup"),
        "expression": normalized.get("expression"),
        "speed": normalized.get("speed"),
        "prep": prep_norm,
        "clip": normalized.get("clip"),
    }
    if normalized.get("steer") is not None:
        # Present only when given, so requests without it keep their digest.
        payload["steer"] = normalized["steer"]
    if normalized.get("language") is not None:
        payload["language"] = normalized["language"]
    if resolved_capture is not None:
        payload["capture"] = resolved_capture
    elif resolved_script is not None:
        payload["script"] = resolved_script
    else:
        payload["text"] = resolved_text
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_speak_result(
    *,
    reading_id: str | None,
    take_id: str | None,
    script_id: str | None,
    root: Path | str | None,
    take_path: Path | str | None,
    audio_path: Path | str | None,
    audio_seconds: float,
    outcome: str,
    route: str,
    speech_fallbacks: list[dict[str, Any]] | None = None,
    prep_fallbacks: list[str] | None = None,
    notices: list[str] | None = None,
    usage_totals: Mapping[str, Any] | None = None,
    cached_segments: int = 0,
    keep: str = "everything",
    caller: str | None = None,
    operation_key: str | None = None,
    tags: Mapping[str, str] | None = None,
    request_digest: str | None = None,
    replayed: bool = False,
    change_summary: str | None = None,
    language: str = "",
) -> dict[str, Any]:
    """Assemble the canonical ``fari.speak-result/1`` payload."""
    fallbacks_list: list[dict[str, Any]] = []
    for item in speech_fallbacks or ():
        entry = dict(item)
        entry.setdefault("stage", "speech")
        fallbacks_list.append(entry)
    for msg in prep_fallbacks or ():
        fallbacks_list.append({"stage": "prep", "reason": str(msg)})

    totals = usage_totals or {}
    return {
        "reading_id": reading_id,
        "take_id": take_id,
        "script_id": script_id,
        "root": str(root) if root is not None else None,
        "take_path": str(take_path) if take_path is not None else None,
        "audio_path": str(audio_path) if audio_path is not None else None,
        "audio_seconds": round(float(audio_seconds), 3),
        "outcome": outcome,
        "route": str(route),
        "fallbacks": fallbacks_list,
        "notices": [str(n) for n in (notices or ())],
        "usage": {
            "synth_usd": round(float(totals.get("synth_usd", 0.0)), 6),
            "prep_usd": round(float(totals.get("prep_usd", 0.0)), 6),
            "total_usd": round(float(totals.get("total_usd", 0.0)), 6),
            "chars": int(totals.get("chars", 0)),
        },
        "cached_segments": int(cached_segments),
        "keep": str(keep),
        "caller": caller,
        "operation_key": operation_key,
        "tags": {str(k): str(v) for k, v in sorted((tags or {}).items())},
        "request_digest": request_digest,
        "replayed": bool(replayed),
        **script_mod.altered_fields(change_summary),
        **({"language": language} if language else {}),
    }


def _reconstruct_receipt_from_take(take: library.Take, *, replayed: bool) -> dict[str, Any]:
    """Fallback receipt builder for completed takes written without a stored ``receipt``."""
    op = take.operation or {}
    audio_file = take.audio
    manifest = take.manifest
    phase = str(manifest.get("phase", "complete"))
    outcome = "stopped" if phase == "stopped" else "complete"
    segments_raw = manifest.get("segments") or []
    cached_count = sum(
        1 for seg in segments_raw if isinstance(seg, Mapping) and bool(seg.get("cached"))
    )
    prep_raw = manifest.get("preparation") or []
    prep_fbs = [
        str(p["error"]) for p in prep_raw if isinstance(p, Mapping) and p.get("error")
    ]
    return build_speak_result(
        reading_id=take.reading_id,
        take_id=take.id,
        script_id=take.script_id,
        root=take.root,
        take_path=take.path,
        audio_path=audio_file,
        audio_seconds=float(manifest.get("audio_seconds") or 0.0),
        outcome=outcome,
        route=take.route,
        speech_fallbacks=list(manifest.get("speech_fallbacks") or ()),
        prep_fallbacks=prep_fbs,
        notices=list(manifest.get("notices") or ()),
        usage_totals=manifest.get("usage") if isinstance(manifest.get("usage"), Mapping) else {},
        cached_segments=cached_count,
        keep=take.keep,
        caller=take.caller,
        operation_key=op.get("key"),
        tags=take.tags,
        request_digest=op.get("request_digest"),
        replayed=replayed,
        change_summary=script_mod.read_change_summary(take.script_path),
        language=str(manifest.get("language") or ""),
    )


def _apply_request_to_config(
    configuration: dict[str, Any],
    normalized: Mapping[str, Any],
) -> dict[str, Any]:
    cfg = deepcopy(configuration)
    setup_name = str(normalized.get("setup") or cfg.get("routing", {}).get("setup", "")).strip()
    if setup_name:
        configlib.apply_setup(cfg, setup_name)
        cfg.setdefault("routing", dict(configlib.DEFAULTS["routing"]))["setup"] = ""

    speech_cfg = cfg.setdefault("speech", dict(configlib.DEFAULTS["speech"]))
    prep_cfg = cfg.setdefault("prep", dict(configlib.DEFAULTS["prep"]))
    lib_cfg = cfg.setdefault("library", dict(configlib.DEFAULTS["library"]))

    if normalized.get("route") is not None:
        speech_cfg["route"] = normalized["route"]
    if normalized.get("voice") is not None:
        active_route = str(speech_cfg.get("route") or "local:kokoro") or "local:kokoro"
        catalog.set_reading_voice(speech_cfg, active_route, normalized["voice"])
    if normalized.get("expression") is not None:
        speech_cfg["expression"] = normalized["expression"]
    if normalized.get("speed") is not None:
        speech_cfg["speed"] = normalized["speed"]
    if normalized.get("language") is not None:
        speech_cfg["language"] = normalized["language"]
    if normalized.get("clip") is not None:
        speech_cfg["clip"] = normalized["clip"]
    speech_cfg["play"] = bool(normalized.get("play", False))

    prep_req = normalized.get("prep")
    if isinstance(prep_req, Mapping):
        if "entry" in prep_req and prep_req["entry"] is not None:
            prep_cfg["entry"] = prep_req["entry"]
            if "enabled" not in prep_req and prep_req["entry"].strip():
                prep_cfg["enabled"] = True
        if "enabled" in prep_req and prep_req["enabled"] is not None:
            prep_cfg["enabled"] = prep_req["enabled"]

    if normalized.get("keep") is not None:
        lib_cfg["keep"] = normalized["keep"]

    return cfg


def execute_speak_request(
    request: Mapping[str, Any],
    *,
    configuration: dict[str, Any] | None = None,
    cli_root: Path | str | None = None,
    status: status_mod.StatusEmitter | None = None,
    surface: str | None = None,
    pcm_fd: int | None = None,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
) -> dict[str, Any]:
    """Validate and execute one ``fari.speak-request/1`` with operation-key replay."""
    from . import pipeline, region

    normalized = validate_speak_request(request)

    resolved_text: str | None = None
    resolved_capture: dict[str, Any] | None = None
    resolved_script: dict[str, Any] | None = None
    script_source_text: str | None = None
    if "text" in normalized:
        resolved_text = str(normalized["text"])
    elif "text_file" in normalized:
        text_path = Path(str(normalized["text_file"])).expanduser()
        try:
            resolved_text = text_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as err:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"text_file {text_path} is not valid UTF-8: {err}",
            ) from err
        except OSError as err:
            raise errors.from_exception(err) from err
        if not resolved_text.strip():
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"text_file {text_path} contains no text to speak",
            )
    elif "capture" in normalized:
        resolved_capture = region.validate_capture_record(
            normalized["capture"],
            base_dir=Path.cwd(),
            check_files=True,
        )
    elif "capture_file" in normalized:
        resolved_capture = region.load_capture_record(str(normalized["capture_file"]))
    elif "script" in normalized:
        resolved_script = normalized["script"]
        raw_input_script = request.get("script")
        if isinstance(raw_input_script, str):
            script_source_text = raw_input_script
        else:
            script_source_text = _script_source_text(resolved_script)
    else:
        resolved_script, script_source_text = _load_script_file(str(normalized["script_file"]))

    if resolved_capture is not None:
        digest = compute_request_digest(normalized, resolved_capture=resolved_capture)
    elif resolved_script is not None:
        digest = compute_request_digest(normalized, resolved_script=resolved_script)
    else:
        assert resolved_text is not None
        digest = compute_request_digest(normalized, resolved_text=resolved_text)

    try:
        base_cfg = deepcopy(configuration) if configuration is not None else configlib.load()[0]
    except BaseException as err:
        raise errors.from_exception(err, config_context=True) from err

    try:
        cfg = _apply_request_to_config(base_cfg, normalized)
    except BaseException as err:
        raise errors.from_exception(err, config_context=True) from err

    req_root = normalized.get("root")
    if req_root is not None and cli_root is not None:
        req_resolved = library._resolved_spelling(library._absolute(req_root))
        cli_resolved = library._resolved_spelling(library._absolute(cli_root))
        if req_resolved != cli_resolved:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                "request 'root' conflicts with --root",
            )
    effective_root_arg = req_root if req_root is not None else cli_root

    try:
        resolved_root = library.resolve_root(effective_root_arg)
    except BaseException as err:
        raise errors.from_exception(err) from err
    lib_root = resolved_root.path

    caller: str | None = normalized.get("caller")
    op_key: str | None = normalized.get("operation_key")
    tags: dict[str, str] = dict(normalized.get("tags") or {})

    reserved_reading: library.Reading | None = None
    reserved_take: library.Take | None = None

    if op_key is not None:
        assert caller is not None
        try:
            eff_keep = library.effective_keep(
                lib_root,
                str(cfg.get("library", {}).get("keep", "everything")),
                explicit_keep=normalized.get("keep"),
            )
        except BaseException as err:
            raise errors.from_exception(err) from err
        if eff_keep == "nothing":
            raise errors.FariError(
                errors.INVALID_REQUEST,
                "keep='nothing' cannot be used with operation_key",
            )
        try:
            library.ensure_initialized(lib_root)
        except BaseException as err:
            raise errors.from_exception(err) from err

        with library.root_lock(lib_root):
            bound = library.find_operation_take(lib_root, caller, op_key)
            if bound is not None:
                bound_op = bound.operation or {}
                if bound_op.get("request_digest") != digest:
                    raise errors.FariError(
                        errors.IDEMPOTENCY_CONFLICT,
                        f"operation {op_key!r} for caller {caller!r} is already bound to take "
                        f"{bound.id} with a different request",
                        retryable=False,
                        take_id=bound.id,
                        operation=op_key,
                    )
                state = bound.state
                if state in {"complete", "stopped"}:
                    stored = bound.manifest.get("receipt")
                    if isinstance(stored, Mapping):
                        receipt = deepcopy(dict(stored))
                        receipt["replayed"] = True
                    else:
                        receipt = _reconstruct_receipt_from_take(bound, replayed=True)
                    return receipt
                if state in library.LIVE_PHASES:
                    raise errors.FariError(
                        errors.IDEMPOTENCY_CONFLICT,
                        f"operation {op_key!r} for caller {caller!r} is already in progress in take "
                        f"{bound.id}",
                        retryable=True,
                        take_id=bound.id,
                        operation=op_key,
                        detail="in_progress",
                    )
                # Bound take failed, was interrupted, or was abandoned: retry in the same reading.
                reserved_reading = bound.reading
            else:
                if resolved_capture is not None:
                    if (
                        resolved_capture.get("gaps")
                        and bool(cfg.get("region", configlib.DEFAULTS["region"]).get("refuse_gaps", False))
                    ):
                        gap_count = len(resolved_capture["gaps"])
                        raise errors.FariError(
                            errors.INVALID_REQUEST,
                            f"refusing capture with {gap_count} unrecovered tracking gap(s)",
                        )
                    reserved_reading = library.create_reading(
                        lib_root,
                        kind="region",
                        source="region-ingest",
                        title_text="Region capture",
                        caller=caller,
                        tags=tags,
                    )
                elif resolved_script is not None:
                    script_opening = "\n\n".join(
                        str(seg.get("text") or "")
                        for seg in (resolved_script.get("segments") or ())
                        if isinstance(seg, Mapping) and seg.get("text")
                    )
                    reserved_reading = library.create_reading(
                        lib_root,
                        kind="speak",
                        source="request",
                        title_text=library.title(script_opening),
                        source_text=script_source_text,
                        caller=caller,
                        tags=tags,
                    )
                else:
                    assert resolved_text is not None
                    reserved_reading = library.create_reading(
                        lib_root,
                        kind="speak",
                        source="request",
                        title_text=library.title(resolved_text),
                        source_text=resolved_text,
                        caller=caller,
                        tags=tags,
                    )

            take_source = "region-ingest" if resolved_capture is not None else "request"
            if resolved_capture is not None:
                take_title = "Region capture"
            elif resolved_script is not None:
                script_opening = "\n\n".join(
                    str(seg.get("text") or "")
                    for seg in (resolved_script.get("segments") or ())
                    if isinstance(seg, Mapping) and seg.get("text")
                )
                take_title = library.title(script_opening)
            else:
                take_title = library.title(resolved_text or "")
            reserved_take = library.create_take(
                reserved_reading,
                script_id=None,
                keep=eff_keep,
                settings={},
                synthesizer={},
                audio_meta=None,
                source=take_source,
                title_text=take_title,
                caller=caller,
                tags=tags,
                operation={
                    "caller": caller,
                    "key": op_key,
                    "request_digest": digest,
                },
            )

    active_route = str(cfg.get("speech", {}).get("route") or "local:kokoro")
    try:
        steer_plan = steer_mod.as_plan(normalized.get("steer"))
        if steer_plan is not None:
            steer_plan = steer_plan.yielding(pace=normalized.get("speed") is not None)
        if resolved_capture is not None:
            _, _, result = region.ingest_capture(
                resolved_capture,
                cfg,
                root=lib_root,
                keep=normalized.get("keep"),
                speech_cfg=cfg,
                play=bool(normalized["play"]),
                reading=reserved_reading,
                existing_take=reserved_take,
                caller=caller,
                operation_key=op_key,
                tags=tags,
                request_digest=digest,
                steer=steer_plan,
                today=today,
                route_catalog=route_catalog,
                status=status,
                surface=surface or "region",
                pcm_fd=pcm_fd,
            )
        elif resolved_script is not None:
            script_segments = _materialize_script_segments(resolved_script)
            result = pipeline.speak_script(
                script_segments,
                cfg,
                source="request",
                source_text=script_source_text,
                play=bool(normalized["play"]),
                today=today,
                route_catalog=route_catalog,
                status=status,
                surface=surface,
                pcm_fd=pcm_fd,
                root=lib_root,
                keep=normalized.get("keep"),
                reading=reserved_reading,
                existing_take=reserved_take,
                caller=caller,
                operation_key=op_key,
                tags=tags,
                request_digest=digest,
                steer=steer_plan,
            )
        else:
            assert resolved_text is not None
            result = pipeline.speak(
                resolved_text,
                cfg,
                source="request",
                play=bool(normalized["play"]),
                today=today,
                route_catalog=route_catalog,
                status=status,
                surface=surface,
                pcm_fd=pcm_fd,
                root=lib_root,
                keep=normalized.get("keep"),
                reading=reserved_reading,
                existing_take=reserved_take,
                caller=caller,
                operation_key=op_key,
                tags=tags,
                request_digest=digest,
                steer=steer_plan,
            )
    except BaseException as err:
        if reserved_take is not None and reserved_take.manifest.get("phase") in library.LIVE_PHASES:
            if isinstance(err, KeyboardInterrupt):
                reserved_take.phase("interrupted")
            else:
                reserved_take.fail(err)
        raise errors.from_exception(err, route=active_route) from err

    return result.speak_result()


__all__ = [
    "CALLER_PATTERN",
    "EXPRESSION_VALUES",
    "KEEP_VALUES",
    "MAX_OPERATION_KEY_LEN",
    "MAX_TAGS",
    "MAX_TAG_VALUE_LEN",
    "OUTCOME_VALUES",
    "PREP_FIELDS",
    "SPEAK_REQUEST_FIELDS",
    "SPEAK_REQUEST_SCHEMA",
    "SPEAK_RESULT_FIELDS",
    "SPEAK_RESULT_OPTIONAL_FIELDS",
    "TAG_KEY_PATTERN",
    "USAGE_FIELDS",
    "build_speak_result",
    "compute_request_digest",
    "execute_speak_request",
    "load_speak_request_file",
    "parse_speak_request_json",
    "validate_speak_request",
]
