"""Performance script, render keys, and append-only segment timeline.

Every spoken run models its work as ordered segments tied back to source spans
and keyed by content hashes. Retained runs write ``script.json`` and append
segment timings to ``timeline.jsonl`` as synthesis progresses; ephemeral runs
keep the timeline in memory only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_SCHEMA = "fari/script-1"
TIMELINE_SCHEMA = "fari/timeline-1"
KEY_VERSION = "fari/render-key-1"

DEFAULT_KIND = "prose"
KNOWN_KINDS = frozenset({"prose", "dialogue", "heading", "verse", "footnote", "code"})


def normalize_text(text: str) -> str:
    """Canonicalize whitespace for render-key hashing without altering wording."""
    return " ".join(text.split())


def effective_kind(kind: str) -> str:
    """Resolve an open-ended segment kind, falling back to ``prose``."""
    return kind if kind in KNOWN_KINDS else DEFAULT_KIND


def render_key(
    *,
    route: str,
    model: str,
    model_revision: str,
    sample_rate: int,
    lang: str,
    voice_spec: str,
    render_params: dict[str, Any] | None,
    style: str,
    cues: tuple[str, ...] | list[str],
    text: str,
) -> str:
    """Compute a repeatable versioned content hash for one rendered segment."""
    payload = {
        "key_version": KEY_VERSION,
        "route": route,
        "model": model,
        "model_revision": model_revision,
        "sample_rate": sample_rate,
        "lang": lang,
        "voice_spec": voice_spec,
        "render_params": render_params or {},
        "style": style,
        "cues": list(cues),
        "text": normalize_text(text),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Segment:
    """One synthesizable unit inside a performance script.

    ``id`` is stable and unique within its script so identical repeated lines
    never collide. ``render_key`` is a repeatable content hash shared whenever
    two segments carry identical synthesis inputs.
    """

    id: str
    render_key: str
    text: str
    speaker: str = "narrator"
    lang: str = "a"
    style: str = ""
    cues: tuple[str, ...] = ()
    kind: str = DEFAULT_KIND
    source_span: tuple[int, int] | None = None
    route: str = ""

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "id": self.id,
            "render_key": self.render_key,
            "text": self.text,
            "speaker": self.speaker,
            "lang": self.lang,
            "style": self.style,
            "cues": list(self.cues),
            "kind": self.kind,
        }
        if self.route:
            record["route"] = self.route
        if self.source_span is not None:
            record["source_span"] = [self.source_span[0], self.source_span[1]]
        return record

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Segment:
        span_raw = data.get("source_span")
        span = (
            (int(span_raw[0]), int(span_raw[1]))
            if isinstance(span_raw, list) and len(span_raw) == 2
            else None
        )
        return cls(
            id=str(data["id"]),
            render_key=str(data["render_key"]),
            text=str(data["text"]),
            speaker=str(data.get("speaker", "narrator")),
            lang=str(data.get("lang", "a")),
            style=str(data.get("style", "")),
            cues=tuple(str(c) for c in data.get("cues", ())),
            kind=str(data.get("kind", DEFAULT_KIND)),
            source_span=span,
            route=str(data.get("route", "")),
        )


def write_script(path: Path, segments: list[Segment]) -> None:
    """Write ``script.json`` atomically."""
    payload = {
        "schema": SCRIPT_SCHEMA,
        "segments": [segment.to_dict() for segment in segments],
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


@dataclass(frozen=True)
class TimelineEntry:
    """Audio extent produced for one script segment."""

    segment_id: str
    render_key: str
    sample_rate: int
    start_sample: int
    end_sample: int
    speaker: str = "narrator"
    kind: str = DEFAULT_KIND
    source_span: tuple[int, int] | None = None
    route: str = ""

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "schema": TIMELINE_SCHEMA,
            "segment_id": self.segment_id,
            "render_key": self.render_key,
            "sample_rate": self.sample_rate,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "start_seconds": round(self.start_sample / self.sample_rate, 6),
            "end_seconds": round(self.end_sample / self.sample_rate, 6),
            "speaker": self.speaker,
            "kind": self.kind,
        }
        if self.route:
            record["route"] = self.route
        if self.source_span is not None:
            record["source_span"] = [self.source_span[0], self.source_span[1]]
        return record


class TimelineWriter:
    """Append-only segment timeline per run, backed by ``timeline.jsonl`` or memory."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.entries: list[TimelineEntry] = []
        # Truncate when a run opens so reusing a destination directory cannot
        # mix stale timeline entries with a freshly written script.json.
        self._handle = path.open("w", encoding="utf-8") if path is not None else None

    def append(self, entry: TimelineEntry) -> None:
        self.entries.append(entry)
        if self._handle is not None:
            self._handle.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
            self._handle.flush()

    def close(self) -> None:
        if self._handle is not None and not self._handle.closed:
            self._handle.close()
