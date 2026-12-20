"""Plain-text ``fari-script/1`` format for viewing and editing performance scripts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import script

SCRIPT_TEXT_SCHEMA = "fari-script/1"

_HEADER_ESCAPES = {
    "\\": "\\\\",
    "|": "\\|",
    "[": "\\[",
    "]": "\\]",
}
_HEADER_UNESCAPES = {
    "\\": "\\",
    "|": "|",
    "[": "[",
    "]": "]",
}
_KNOWN_CUES_SORTED = (
    "pause",
    "long_pause",
    "sigh",
    "gasp",
    "laugh",
    "chuckle",
    "cough",
    "breath",
)


class ScriptParseError(ValueError):
    """Parse error in a ``fari-script/1`` document, carrying a 1-based line number."""

    def __init__(self, line: int, reason: str) -> None:
        self.line = int(line)
        self.reason = str(reason)
        super().__init__(f"line {self.line}: {self.reason}")


@dataclass(frozen=True)
class ParsedSegment:
    """One parsed segment from a ``fari-script/1`` plain-text script."""

    speaker: str
    delivery: str = ""
    kind: str = script.DEFAULT_KIND
    text: str = ""
    cues: tuple[script.PointCue, ...] = ()
    group: int = 1

    def __post_init__(self) -> None:
        if self.cues:
            object.__setattr__(self, "cues", script.normalize_cues(self.cues))
        if isinstance(self.group, bool) or not isinstance(self.group, int) or self.group < 0:
            raise ValueError(f"segment group must be a non-negative int, got {self.group!r}")

    @property
    def style(self) -> str:
        """Alias for ``delivery`` matching ``script.Segment.style``."""
        return self.delivery

    @classmethod
    def from_segment(cls, seg: script.Segment) -> ParsedSegment:
        return cls(
            speaker=seg.speaker,
            delivery=seg.style,
            kind=seg.kind,
            text=seg.text,
            cues=seg.cues,
            group=seg.group,
        )


def to_segments(
    parsed: Sequence[ParsedSegment],
    *,
    lang: str = "a",
) -> list[script.Segment]:
    """Convert parsed segments into ``fari/script-2`` records with fresh ids and empty render keys."""
    out: list[script.Segment] = []
    for idx, item in enumerate(parsed, start=1):
        out.append(
            script.Segment(
                id=f"seg-{idx:04d}",
                render_key="",
                text=item.text,
                speaker=item.speaker,
                lang=lang,
                style=item.delivery,
                cues=item.cues,
                kind=item.kind,
                source_span=None,
                route="",
                group=item.group,
            )
        )
    return out


def _escape_header_field(value: str) -> str:
    if "\n" in value or "\r" in value:
        raise ValueError("header fields must be single-line strings")
    out: list[str] = []
    for ch in value:
        out.append(_HEADER_ESCAPES.get(ch, ch))
    return "".join(out)


def _unescape_header_field(raw: str, line_no: int) -> str:
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\":
            if i + 1 >= n:
                raise ScriptParseError(line_no, "dangling backslash in segment header")
            nxt = raw[i + 1]
            if nxt in _HEADER_UNESCAPES:
                out.append(_HEADER_UNESCAPES[nxt])
                i += 2
                continue
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _escape_braces(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


def _format_segment_body(text: str, cues: Sequence[script.PointCue]) -> str:
    norm_cues = script.normalize_cues(cues)
    for pc in norm_cues:
        if pc.cue not in script.KNOWN_CUES:
            raise ValueError(f"unknown point cue {pc.cue!r}")
        if pc.at < 0 or pc.at > len(text):
            raise ValueError(f"point cue offset {pc.at} out of bounds for text length {len(text)}")
    if not norm_cues:
        return _escape_braces(text)
    pieces: list[str] = []
    cursor = 0
    for pc in norm_cues:
        if pc.at > cursor:
            pieces.append(_escape_braces(text[cursor : pc.at]))
            cursor = pc.at
        pieces.append(f"{{{pc.cue}}}")
    if cursor < len(text):
        pieces.append(_escape_braces(text[cursor:]))
    return "".join(pieces)


def _segment_fields(seg: Any) -> tuple[str, str, str, str, tuple[script.PointCue, ...], int]:
    speaker = str(getattr(seg, "speaker", "narrator"))
    delivery = str(getattr(seg, "delivery", getattr(seg, "style", "")))
    kind = str(getattr(seg, "kind", script.DEFAULT_KIND))
    text = str(getattr(seg, "text", ""))
    cues = script.normalize_cues(getattr(seg, "cues", ()))
    group = int(getattr(seg, "group", 1))
    return speaker, delivery, kind, text, cues, group


def to_text(
    segments: Sequence[script.Segment | ParsedSegment],
    *,
    reading_id: str | None = None,
    script_id: str | None = None,
    brief: script.DocumentBrief | None = None,
) -> str:
    """Serialize ``segments`` into the human-editable ``fari-script/1`` plain-text format."""
    first_parts = [f"# {SCRIPT_TEXT_SCHEMA}"]
    if reading_id:
        first_parts.append(str(reading_id))
    if script_id:
        first_parts.append(str(script_id))

    known_list = ", ".join(_KNOWN_CUES_SORTED)
    header_lines = [
        "  ".join(first_parts),
        '# Comment lines start with "#". A line "[Speaker]" or "[Speaker | delivery]" starts a segment;',
        '# the text below it, up to the next header or "---", is that segment. "---" starts a new group.',
        f"# Cues sit inline as {{pause}}, {{laugh}}, ... (known: {known_list}).",
        '# A heading or other non-prose segment adds "kind=<kind>": "[Narrator | kind=heading]".',
        '# Write "{{" and "}}" for literal braces.',
    ]
    if brief is not None and brief.cast:
        cast_labels: list[str] = []
        for member in brief.cast:
            if not member.name.strip():
                continue
            if member.voice_hint.strip():
                cast_labels.append(f"{member.name} ({member.voice_hint})")
            else:
                cast_labels.append(member.name)
        if cast_labels:
            header_lines.append("# Cast: " + ", ".join(cast_labels))

    blocks: list[str] = ["\n".join(header_lines)]
    prev_group: int | None = None
    for seg in segments:
        speaker, delivery, kind, text, cues, group = _segment_fields(seg)
        speaker_clean = speaker.strip()
        delivery_clean = delivery.strip()
        kind_clean = kind.strip().lower()
        if not speaker_clean:
            raise ValueError("segment speaker cannot be empty")
        if kind_clean not in script.KNOWN_KINDS:
            raise ValueError(f"unknown segment kind {kind!r}")
        if not text.strip():
            raise ValueError("segment text cannot be empty")

        header_fields = [_escape_header_field(speaker_clean)]
        if delivery_clean:
            header_fields.append(_escape_header_field(delivery_clean))
        if kind_clean != script.DEFAULT_KIND or delivery_clean.startswith("kind="):
            header_fields.append(f"kind={kind_clean}")
        seg_header = "[" + " | ".join(header_fields) + "]"
        seg_body = _format_segment_body(text, cues)

        if prev_group is not None and group != prev_group:
            blocks.append("---")
        blocks.append(f"{seg_header}\n{seg_body}")
        prev_group = group

    return "\n\n".join(blocks) + "\n"


def _classify_header_line(stripped: str, line_no: int) -> str | None:
    """Return the header inner text if ``stripped`` is a segment header, else ``None``.

    Raises ``ScriptParseError`` if a line starts with ``[`` and has no closing
    ``]`` at all (likely a malformed segment header).
    """
    if not stripped.startswith("["):
        return None
    i = 1
    n = len(stripped)
    while i < n:
        ch = stripped[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "[":
            # An unescaped '[' inside indicates prose rather than a header.
            return None
        if ch == "]":
            if i == n - 1:
                return stripped[1:-1]
            # Closed before end of line (e.g. "[note] text" or "[a] and [b]").
            return None
        i += 1
    raise ScriptParseError(line_no, "unclosed segment header (missing ']')")


def _split_unescaped_pipes(inner: str, line_no: int) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "\\":
            if i + 1 >= n:
                raise ScriptParseError(line_no, "dangling backslash in segment header")
            buf.append(ch)
            buf.append(inner[i + 1])
            i += 2
            continue
        if ch == "|":
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _parse_kind_value(raw_kind: str, line_no: int) -> str:
    val = raw_kind.strip().lower()
    if not val:
        raise ScriptParseError(line_no, "empty segment kind after 'kind='")
    if val not in script.KNOWN_KINDS:
        known = ", ".join(sorted(script.KNOWN_KINDS))
        raise ScriptParseError(
            line_no,
            f"unknown segment kind {val!r} (known: {known})",
        )
    return val


def _parse_header(inner: str, line_no: int) -> tuple[str, str, str]:
    raw_parts = _split_unescaped_pipes(inner, line_no)
    parts = [p.strip() for p in raw_parts]
    if not parts or not parts[0]:
        raise ScriptParseError(line_no, "segment header requires a speaker name")
    if len(parts) > 3:
        raise ScriptParseError(line_no, "segment header has too many '|' fields")

    speaker = _unescape_header_field(parts[0], line_no).strip()
    if not speaker:
        raise ScriptParseError(line_no, "segment header requires a speaker name")

    delivery = ""
    kind = script.DEFAULT_KIND
    if len(parts) == 2:
        if not parts[1]:
            raise ScriptParseError(line_no, "empty field in segment header")
        if parts[1].startswith("kind="):
            kind = _parse_kind_value(parts[1][5:], line_no)
        else:
            delivery = _unescape_header_field(parts[1], line_no).strip()
            if not delivery:
                raise ScriptParseError(line_no, "empty delivery field in segment header")
    elif len(parts) == 3:
        if not parts[1]:
            raise ScriptParseError(line_no, "empty delivery field in segment header")
        if not parts[2].startswith("kind="):
            raise ScriptParseError(line_no, "third header field must be 'kind=<kind>'")
        delivery = _unescape_header_field(parts[1], line_no).strip()
        if not delivery:
            raise ScriptParseError(line_no, "empty delivery field in segment header")
        kind = _parse_kind_value(parts[2][5:], line_no)
    return speaker, delivery, kind


def _parse_body_lines(
    body_lines: list[tuple[int, str]],
    header_line_no: int,
) -> tuple[str, tuple[script.PointCue, ...]]:
    start = 0
    end = len(body_lines)
    while start < end and not body_lines[start][1].strip():
        start += 1
    while end > start and not body_lines[end - 1][1].strip():
        end -= 1
    trimmed = body_lines[start:end]
    if not trimmed:
        raise ScriptParseError(header_line_no, "segment has no text")

    out_chars: list[str] = []
    cues: list[script.PointCue] = []
    for idx, (line_no, line_text) in enumerate(trimmed):
        if idx > 0:
            out_chars.append("\n")
        i = 0
        n = len(line_text)
        while i < n:
            ch = line_text[i]
            if ch == "{":
                if i + 1 < n and line_text[i + 1] == "{":
                    out_chars.append("{")
                    i += 2
                    continue
                close = line_text.find("}", i + 1)
                next_open = line_text.find("{", i + 1)
                if close == -1 or (next_open != -1 and next_open < close):
                    raise ScriptParseError(
                        line_no,
                        "unclosed '{'; write '{{' for a literal '{'",
                    )
                raw_cue = line_text[i + 1 : close]
                cue_name = raw_cue.strip().lower()
                if not cue_name:
                    raise ScriptParseError(line_no, "empty cue '{}'")
                if cue_name not in script.KNOWN_CUES:
                    known = ", ".join(_KNOWN_CUES_SORTED)
                    raise ScriptParseError(
                        line_no,
                        f"unknown cue '{{{raw_cue}}}' (known: {known})",
                    )
                cues.append(script.PointCue(at=len(out_chars), cue=cue_name))
                i = close + 1
                continue
            if ch == "}":
                if i + 1 < n and line_text[i + 1] == "}":
                    out_chars.append("}")
                    i += 2
                    continue
                raise ScriptParseError(
                    line_no,
                    "stray '}'; write '}}' for a literal '}'",
                )
            out_chars.append(ch)
            i += 1

    cue_free_text = "".join(out_chars)
    if not cue_free_text.strip():
        raise ScriptParseError(header_line_no, "segment text cannot be empty")
    return cue_free_text, script.normalize_cues(cues)


def from_text(text: str) -> list[ParsedSegment]:
    """Parse a ``fari-script/1`` plain-text script into ordered ``ParsedSegment`` records."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    segments: list[ParsedSegment] = []
    current_header: tuple[int, str, str, str] | None = None
    body_lines: list[tuple[int, str]] = []
    group = 1
    group_has_segment = False
    pending_separator_line: int | None = None

    def _flush() -> None:
        nonlocal current_header, body_lines, group_has_segment
        assert current_header is not None
        header_line_no, speaker, delivery, kind = current_header
        body_text, body_cues = _parse_body_lines(body_lines, header_line_no)
        segments.append(
            ParsedSegment(
                speaker=speaker,
                delivery=delivery,
                kind=kind,
                text=body_text,
                cues=body_cues,
                group=group,
            )
        )
        group_has_segment = True
        current_header = None
        body_lines = []

    for line_no, raw_line in enumerate(lines, start=1):
        if raw_line.lstrip().startswith("#"):
            continue
        stripped = raw_line.strip()
        if stripped == "---":
            if current_header is not None:
                _flush()
            if not segments:
                raise ScriptParseError(
                    line_no,
                    "unexpected group separator '---' before any segment",
                )
            if not group_has_segment:
                raise ScriptParseError(
                    line_no,
                    "empty group between '---' separators",
                )
            group += 1
            group_has_segment = False
            pending_separator_line = line_no
            continue

        header_inner = _classify_header_line(stripped, line_no)
        if header_inner is not None:
            if current_header is not None:
                _flush()
            speaker, delivery, kind = _parse_header(header_inner, line_no)
            current_header = (line_no, speaker, delivery, kind)
            pending_separator_line = None
            continue

        if current_header is None:
            if not stripped:
                continue
            raise ScriptParseError(line_no, "expected a segment header like [Speaker]")

        body_lines.append((line_no, raw_line))

    if current_header is not None:
        _flush()
    if pending_separator_line is not None:
        raise ScriptParseError(
            pending_separator_line,
            "trailing group separator '---' with no following segment",
        )
    if not segments:
        raise ScriptParseError(1, "script contains no segments")
    return segments


__all__ = [
    "ParsedSegment",
    "SCRIPT_TEXT_SCHEMA",
    "ScriptParseError",
    "from_text",
    "to_segments",
    "to_text",
]
