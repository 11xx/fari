"""Content-free run telemetry ledger at `$XDG_STATE_HOME/fari/telemetry.jsonl`.

Every speak/region invocation appends one compact JSONL line — including preflight
policy refusals that stop before any usage receipt or run directory exists. User
input text and credentials are never stored.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .status import redact_message

SCHEMA = "fari/telemetry-1"
DEFAULT_MAX_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_BACKUPS = 3

VALID_SURFACES = frozenset({"cli", "overlay", "region"})

_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)([smhdwSMHDW])")
_DURATION_UNIT_SECONDS = {
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
    "d": 86400.0,
    "w": 604800.0,
}


def state_root() -> Path:
    configured = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(configured) if configured else (Path.home() / ".local" / "state")
    return base / "fari"


def telemetry_path() -> Path:
    return state_root() / "telemetry.jsonl"


def infer_surface(source: str = "text", explicit: str | None = None) -> str:
    if explicit:
        norm = explicit.strip().lower()
        if norm in VALID_SURFACES:
            return norm
    lower = source.strip().lower()
    if lower in {"overlay", "compose"}:
        return "overlay"
    if lower.startswith("region"):
        return "region"
    return "cli"


def parse_duration(spec: str) -> float:
    """Parse a human duration like ``30s``, ``15m``, ``2h``, ``7d``, ``1h30m``, or bare seconds."""
    raw = spec.strip()
    if not raw:
        raise ValueError("duration cannot be empty")
    try:
        secs = float(raw)
        if secs < 0:
            raise ValueError(f"duration must be non-negative: {spec!r}")
        return secs
    except ValueError:
        pass
    pos = 0
    total = 0.0
    for match in _DURATION_PART_RE.finditer(raw):
        if match.start() != pos:
            raise ValueError(f"invalid duration: {spec!r}")
        amount = float(match.group(1))
        unit = match.group(2).lower()
        total += amount * _DURATION_UNIT_SECONDS[unit]
        pos = match.end()
    if pos != len(raw) or pos == 0:
        raise ValueError(f"invalid duration: {spec!r}")
    return total


@dataclass(frozen=True)
class TelemetryEvent:
    """One content-free execution record."""

    surface: str
    route: str
    prep_backend: str
    outcome: str
    exit_code: int
    run_id: str | None = None
    stage_timings: dict[str, float | None] = field(default_factory=dict)
    error_class: str | None = None
    error_message: str | None = None
    prep_entry: str = ""
    prep_fallback_used: bool = False
    prep_cached: bool = False
    speech_max_in_flight: int | None = None
    speech_peak_in_flight: int | None = None
    speech_rate_limit_shrinks: int | None = None
    event: str | None = None
    details: dict[str, Any] | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self, *, extra_secrets: Iterable[str] = ()) -> dict[str, Any]:
        timings: dict[str, float | None] = {}
        for key in ("first_prepared_seconds", "first_audio_seconds", "total_seconds"):
            if key in self.stage_timings:
                val = self.stage_timings[key]
                timings[key] = None if val is None else round(float(val), 3)
        record: dict[str, Any] = {
            "schema": SCHEMA,
            "timestamp": self.timestamp,
            "run_id": self.run_id,
            "surface": self.surface if self.surface in VALID_SURFACES else "cli",
            "route": self.route or "unknown",
            "prep_backend": self.prep_backend or "none",
            "prep_entry": self.prep_entry or "",
            "prep_fallback_used": bool(self.prep_fallback_used),
            "stage_timings": timings,
            "outcome": self.outcome,
            "error_class": self.error_class,
            "exit_code": int(self.exit_code),
        }
        if self.prep_cached:
            record["prep_cached"] = True
        if self.speech_max_in_flight is not None:
            record["speech_max_in_flight"] = int(self.speech_max_in_flight)
        if self.speech_peak_in_flight is not None:
            record["speech_peak_in_flight"] = int(self.speech_peak_in_flight)
        if self.speech_rate_limit_shrinks is not None:
            record["speech_rate_limit_shrinks"] = int(self.speech_rate_limit_shrinks)
        if self.event:
            record["event"] = str(self.event)
        if self.details:
            sanitized: dict[str, Any] = {}
            for dk, dv in self.details.items():
                if isinstance(dv, str):
                    sanitized[str(dk)] = redact_message(dv, extra_secrets=extra_secrets)
                else:
                    sanitized[str(dk)] = dv
            record["details"] = sanitized
        if self.error_message:
            redacted = redact_message(self.error_message, extra_secrets=extra_secrets)
            if redacted:
                record["error_message"] = redacted
        return record


@dataclass(frozen=True)
class SpeechFallbackEvent:
    """One content-free speech route fallback switch record."""

    surface: str
    from_route: str
    to_route: str
    reason: str
    chunk_index: int
    prep_backend: str = "none"
    run_id: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self, *, extra_secrets: Iterable[str] = ()) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "event": "speech_fallback",
            "timestamp": self.timestamp,
            "run_id": self.run_id,
            "surface": self.surface if self.surface in VALID_SURFACES else "cli",
            "route": self.to_route or "unknown",
            "from": self.from_route,
            "to": self.to_route,
            "reason": redact_message(self.reason, extra_secrets=extra_secrets),
            "chunk_index": int(self.chunk_index),
            "prep_backend": self.prep_backend or "none",
            "outcome": "speech_fallback",
            "exit_code": 0,
        }


def _rotate_locked(target: Path, max_backups: int) -> None:
    if max_backups <= 0:
        target.unlink(missing_ok=True)
        return
    oldest = target.with_name(f"{target.name}.{max_backups}")
    oldest.unlink(missing_ok=True)
    for idx in range(max_backups - 1, 0, -1):
        src = target.with_name(f"{target.name}.{idx}")
        dst = target.with_name(f"{target.name}.{idx + 1}")
        if src.exists():
            os.replace(src, dst)
    if target.exists():
        os.replace(target, target.with_name(f"{target.name}.1"))


def record(
    event: TelemetryEvent | SpeechFallbackEvent,
    *,
    path: Path | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_backups: int = DEFAULT_MAX_BACKUPS,
    extra_secrets: Iterable[str] = (),
) -> Path:
    """Append one content-free telemetry record with locked size-bounded rotation."""
    target = telemetry_path() if path is None else path
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = (
        json.dumps(
            event.to_dict(extra_secrets=extra_secrets),
            separators=(",", ":"),
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")

    lock_path = target.with_name(f".{target.name}.lock")
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            if max_bytes > 0 and target.exists():
                try:
                    size = target.stat().st_size
                except OSError:
                    size = 0
                if size > 0 and size + len(line) > max_bytes:
                    _rotate_locked(target, max_backups)
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                view = memoryview(line)
                written = 0
                while written < len(line):
                    written += os.write(fd, view[written:])
            finally:
                os.close(fd)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
    finally:
        os.close(lock_fd)
    return target


def record_prep_pin_ended(
    *,
    prep_entry: str,
    pin_tag: str,
    reason: str,
    surface: str = "cli",
    route: str = "unknown",
    run_id: str | None = None,
    path: Path | None = None,
    extra_secrets: Iterable[str] = (),
) -> Path:
    """Record a content-free ``prep_pin_ended`` telemetry event."""
    return record(
        TelemetryEvent(
            surface=surface,
            route=route,
            prep_backend="openrouter",
            outcome="prep_pin_ended",
            exit_code=0,
            run_id=run_id,
            prep_entry=prep_entry,
            event="prep_pin_ended",
            details={"pin_tag": pin_tag, "reason": reason},
            error_message=reason,
        ),
        path=path,
        extra_secrets=extra_secrets,
    )


def record_library_prune(
    *,
    days: int,
    pruned_takes: int,
    reclaimed_bytes: int,
    surface: str = "cli",
    route: str = "unknown",
    run_id: str | None = None,
    path: Path | None = None,
    extra_secrets: Iterable[str] = (),
) -> Path:
    """Record a content-free ``library_prune`` telemetry event."""
    return record(
        TelemetryEvent(
            surface=surface,
            route=route,
            prep_backend="none",
            outcome="library_prune",
            exit_code=0,
            run_id=run_id,
            event="library_prune",
            details={
                "days": int(days),
                "pruned_takes": int(pruned_takes),
                "reclaimed_bytes": int(reclaimed_bytes),
            },
        ),
        path=path,
        extra_secrets=extra_secrets,
    )


def _parse_timestamp(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    text = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


def is_failure_event(entry: dict[str, Any]) -> bool:
    outcome = str(entry.get("outcome", "")).lower()
    if outcome in {"refused", "failed", "interrupted"}:
        return True
    try:
        return int(entry.get("exit_code", 0)) != 0
    except (TypeError, ValueError):
        return False


def read_events(
    *,
    path: Path | None = None,
    since: str | float | None = None,
    failures_only: bool = False,
    max_backups: int = DEFAULT_MAX_BACKUPS,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Read telemetry events in chronological order across rotated backups and active log."""
    target = telemetry_path() if path is None else path
    files = [
        target.with_name(f"{target.name}.{idx}") for idx in range(max_backups, 0, -1)
    ] + [target]

    cutoff: datetime | None = None
    if since is not None:
        seconds = parse_duration(since) if isinstance(since, str) else float(since)
        if seconds < 0:
            raise ValueError(f"duration must be non-negative: {since!r}")
        ref = datetime.now(UTC) if now is None else now
        cutoff = ref - timedelta(seconds=seconds)

    entries: list[dict[str, Any]] = []
    for file_path in files:
        if not file_path.is_file():
            continue
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for raw in content.splitlines():
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue
            if cutoff is not None:
                ts = _parse_timestamp(parsed.get("timestamp"))
                if ts is None or ts < cutoff:
                    continue
            if failures_only and not is_failure_event(parsed):
                continue
            entries.append(parsed)
    return entries


def format_event(entry: dict[str, Any]) -> str:
    """Format one telemetry entry as a concise, readable line for `fari logs`."""
    ts = _parse_timestamp(entry.get("timestamp"))
    stamp = ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if ts is not None else str(entry.get("timestamp", "-"))
    surface = str(entry.get("surface", "-"))
    if entry.get("event") == "speech_fallback":
        parts = [
            stamp,
            f"{surface:<7}",
            "fallback ",
            f"{entry.get('from', '-')} -> {entry.get('to', '-')}",
            f"chunk={entry.get('chunk_index', 0)}",
        ]
        run_id = entry.get("run_id")
        if run_id:
            parts.append(f"run={run_id}")
        reason = entry.get("reason")
        if reason:
            parts.append(str(reason))
        return "  ".join(parts)
    outcome = str(entry.get("outcome", "-"))
    exit_code = entry.get("exit_code", "-")
    route = str(entry.get("route", "-"))
    prep_backend = str(entry.get("prep_backend", "none"))
    timings = entry.get("stage_timings") if isinstance(entry.get("stage_timings"), dict) else {}
    total_s = timings.get("total_seconds")
    first_s = timings.get("first_audio_seconds")

    parts = [
        stamp,
        f"{surface:<7}",
        f"{outcome:<9}",
        f"exit={exit_code}",
        route,
        f"prep={prep_backend}",
    ]
    if isinstance(total_s, (int, float)):
        parts.append(f"{float(total_s):.2f}s")
    if isinstance(first_s, (int, float)):
        parts.append(f"first={float(first_s):.2f}s")
    run_id = entry.get("run_id")
    if run_id:
        parts.append(f"run={run_id}")
    err_cls = entry.get("error_class")
    err_msg = entry.get("error_message")
    if err_cls and err_msg:
        parts.append(f"{err_cls}: {err_msg}")
    elif err_cls:
        parts.append(str(err_cls))
    elif err_msg:
        parts.append(str(err_msg))
    return "  ".join(parts)
