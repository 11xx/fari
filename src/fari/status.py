"""Newline-delimited JSON status channel for supervised `fari speak` runs."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

STATUS_SCHEMA = "fari/status-1"

STATUS_EVENTS = frozenset(
    {
        "accepted",
        "refused",
        "selecting",
        "capture_region",
        "capturing",
        "ocr",
        "recognized",
        "prepping",
        "synthesizing",
        "first_audio",
        "playing",
        "text",
        "notice",
        "complete",
        "failed",
        "cancelled",
    }
)

TERMINAL_EVENTS = frozenset({"refused", "complete", "recognized", "failed", "cancelled"})

_CREDENTIAL_ENV_VARS = (
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "ELEVENLABS_API_KEY",
    "ANTHROPIC_API_KEY",
)

_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[^\s,;\"']+")
_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(x-goog-api-key|xi-api-key|authorization|api[-_]?key|access[-_]?token|token|password|secret)"
    r"(\s*[:=]\s*)([^\s,;\"'&]+)"
)
_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk-or-v1-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{12,}|sk_[A-Za-z0-9_-]{12,}|"
    r"AIza[0-9A-Za-z_-]{16,}|gsk_[A-Za-z0-9_-]{12,}|xai-[A-Za-z0-9_-]{12,})"
)


def redact_message(
    message: str,
    *,
    extra_secrets: Iterable[str] = (),
    max_chars: int = 240,
) -> str:
    """Return a single-line message with credentials and key-like tokens scrubbed."""
    cleaned = " ".join(str(message).split())
    if not cleaned:
        return ""
    for var in _CREDENTIAL_ENV_VARS:
        val = os.environ.get(var, "").strip()
        if len(val) >= 8 and val in cleaned:
            cleaned = cleaned.replace(val, "[REDACTED]")
    for secret in extra_secrets:
        token = str(secret).strip()
        if len(token) >= 6 and token in cleaned:
            cleaned = cleaned.replace(token, "[REDACTED]")
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _AUTH_HEADER_RE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _KEY_PREFIX_RE.sub("[REDACTED]", cleaned)
    if max_chars > 3 and len(cleaned) > max_chars:
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


class StatusEmitter:
    """Thread-safe newline-delimited JSON emitter over an inherited file descriptor."""

    def __init__(
        self,
        fd: int | None = None,
        *,
        sink: Any = None,
        close_fd: bool = False,
    ) -> None:
        self._fd = fd
        self._sink = sink
        self._close_fd = close_fd
        self._closed = False
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self.terminal_emitted = False
        self._identity: dict[str, Any] = {}
        self._cast: list[dict[str, Any]] = []

    def identify(
        self,
        *,
        reading_id: str | None = None,
        keep: str | None = None,
        altered: bool | None = None,
        change_summary: str | None = None,
        language: str | None = None,
    ) -> None:
        """Name the reading, how much is kept, any change to its text and its language on every later event."""
        named = {
            "reading_id": reading_id,
            "keep": keep,
            "altered": altered,
            "change_summary": change_summary,
            "language": language,
        }
        self._identity = {key: value for key, value in named.items() if value is not None}

    def name_cast(self, cast: Mapping[str, Mapping[str, Any]]) -> None:
        """Name who speaks with which voice on every later event."""
        self._cast = [
            {
                "speaker": speaker,
                "voice": entry.get("voice", ""),
                **{key: entry[key] for key in ("accent", "label", "about", "drawn") if entry.get(key)},
            }
            for speaker, entry in cast.items()
        ]

    @classmethod
    def from_fd(cls, fd: int, *, close_fd: bool = False) -> StatusEmitter:
        if fd < 0:
            raise ValueError(f"invalid status file descriptor: {fd}")
        return cls(fd=fd, close_fd=close_fd)

    def emit(self, event: str, **fields: Any) -> None:
        if event not in STATUS_EVENTS:
            raise ValueError(f"unknown status event: {event!r}")
        payload: dict[str, Any] = {
            "schema": STATUS_SCHEMA,
            "event": event,
            "timestamp": datetime.now(UTC).isoformat(),
            "elapsed_ms": int(round((time.monotonic() - self._started) * 1000.0)),
            **self._identity,
        }
        if self._cast:
            payload["cast"] = self._cast
        for key, value in fields.items():
            if value is None:
                continue
            if key in {"reason", "message"}:
                payload[key] = redact_message(str(value))
            else:
                payload[key] = value
        line = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        with self._lock:
            if self._closed:
                return
            if event in TERMINAL_EVENTS:
                if self.terminal_emitted:
                    return
                self.terminal_emitted = True
            if self._sink is not None:
                try:
                    self._sink(payload)
                except Exception:
                    pass
                return
            if self._fd is None:
                return
            view = memoryview(line)
            written = 0
            try:
                while written < len(line):
                    n = os.write(self._fd, view[written:])
                    if n <= 0:
                        break
                    written += n
            except OSError:
                self._closed = True

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            fd = self._fd
            self._fd = None
        if fd is not None and self._close_fd:
            try:
                os.close(fd)
            except OSError:
                pass


class MultiStatusEmitter:
    """Fan out status events to multiple emitters without taking ownership of them."""

    def __init__(self, *emitters: StatusEmitter | None) -> None:
        self._emitters = tuple(e for e in emitters if e is not None)

    @property
    def terminal_emitted(self) -> bool:
        return any(e.terminal_emitted for e in self._emitters)

    def identify(
        self,
        *,
        reading_id: str | None = None,
        keep: str | None = None,
        altered: bool | None = None,
        change_summary: str | None = None,
        language: str | None = None,
    ) -> None:
        for emitter in self._emitters:
            emitter.identify(
                reading_id=reading_id,
                keep=keep,
                altered=altered,
                change_summary=change_summary,
                language=language,
            )

    def name_cast(self, cast: Mapping[str, Mapping[str, Any]]) -> None:
        for emitter in self._emitters:
            emitter.name_cast(cast)

    def emit(self, event: str, **fields: Any) -> None:
        for emitter in self._emitters:
            emitter.emit(event, **fields)

    def close(self) -> None:
        pass
