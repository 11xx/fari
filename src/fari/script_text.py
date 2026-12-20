"""Plain-text ``fari-script/1`` format for viewing and editing performance scripts."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import ids, script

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
    line_id: str = ""
    alias: str = ""
    group_title: str = ""
    target_seconds: float | None = None
    variant: int = 0

    def __post_init__(self) -> None:
        if self.cues:
            object.__setattr__(self, "cues", script.normalize_cues(self.cues))
        if isinstance(self.group, bool) or not isinstance(self.group, int) or self.group < 0:
            raise ValueError(f"segment group must be a non-negative int, got {self.group!r}")
        if self.line_id:
            cleaned_lid = str(self.line_id).strip()
            ids.parse_id(cleaned_lid, prefix="line")
            object.__setattr__(self, "line_id", cleaned_lid)
        if self.alias:
            object.__setattr__(self, "alias", script.normalize_alias(self.alias))
        if self.group_title:
            object.__setattr__(self, "group_title", " ".join(str(self.group_title).split()).strip())
        if self.target_seconds is not None:
            if isinstance(self.target_seconds, bool) or not isinstance(self.target_seconds, (int, float)):
                raise ValueError(f"target_seconds must be a positive number, got {self.target_seconds!r}")
            tval = float(self.target_seconds)
            if not (math.isfinite(tval) and tval > 0.0):
                raise ValueError(f"target_seconds must be a positive finite number, got {self.target_seconds!r}")
            object.__setattr__(self, "target_seconds", tval)
        if isinstance(self.variant, bool) or not isinstance(self.variant, int) or self.variant < 0:
            raise ValueError(f"segment variant must be a non-negative int, got {self.variant!r}")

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
            line_id=seg.line_id,
            alias=seg.alias,
            group_title=seg.group_title,
            target_seconds=seg.target_seconds,
            variant=seg.variant,
        )


def to_segments(
    parsed: Sequence[ParsedSegment],
    *,
    lang: str = "a",
) -> list[script.Segment]:
    """Convert parsed segments into ``fari/script-2`` records with stable ``line_`` IDs.

    Surviving segments keep their ``line_id`` and ``alias``; newly inserted or
    duplicated lines receive fresh ``line_`` TypeIDs and unique aliases.
    """
    out: list[script.Segment] = []
    seen_line_ids: set[str] = set()
    used_aliases: set[str] = set()
    for idx, item in enumerate(parsed, start=1):
        lid = item.line_id
        if not lid or lid in seen_line_ids:
            lid = ids.new_id("line")
        seen_line_ids.add(lid)

        alias = item.alias
        if not alias:
            alias = script.derive_line_alias(item.speaker, idx, existing=used_aliases)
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
                line_id=lid,
                alias=alias,
                group_title=item.group_title,
                target_seconds=item.target_seconds,
                variant=item.variant,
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


def _format_target_seconds(value: float) -> str:
    candidate = f"{value:g}"
    if float(candidate) == float(value):
        return f"{candidate}s"
    return f"{value!r}s"


def _segment_fields(
    seg: Any,
) -> tuple[str, str, str, str, tuple[script.PointCue, ...], int, str, str, str, float | None, int]:
    speaker = str(getattr(seg, "speaker", "narrator"))
    delivery = str(getattr(seg, "delivery", getattr(seg, "style", "")))
    kind = str(getattr(seg, "kind", script.DEFAULT_KIND))
    text = str(getattr(seg, "text", ""))
    cues = script.normalize_cues(getattr(seg, "cues", ()))
    group = int(getattr(seg, "group", 1))
    line_id = str(getattr(seg, "line_id", "") or "").strip()
    alias = str(getattr(seg, "alias", "") or "").strip()
    group_title = " ".join(str(getattr(seg, "group_title", "") or "").split()).strip()
    raw_target = getattr(seg, "target_seconds", None)
    target_seconds = None if raw_target is None else float(raw_target)
    variant = int(getattr(seg, "variant", 0) or 0)
    return speaker, delivery, kind, text, cues, group, line_id, alias, group_title, target_seconds, variant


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
        '# the text below it, up to the next header or "---", is that segment. "---" or "--- Title" starts a new section.',
        '# Optional "@alias", "#line_...", "variant=N", and "target=Xs" tags after "]" preserve metadata across edits.',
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
    group_explicit_titles: dict[int, str] = {}
    for seg in segments:
        fields = _segment_fields(seg)
        grp, gtitle = fields[5], fields[8]
        if gtitle and grp not in group_explicit_titles:
            group_explicit_titles[grp] = gtitle

    for seg in segments:
        speaker, delivery, kind, text, cues, group, line_id, alias, _, target_seconds, variant = _segment_fields(seg)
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
        trailing_meta: list[str] = []
        if alias:
            trailing_meta.append(f"@{script.normalize_alias(alias)}")
        if line_id:
            ids.parse_id(line_id, prefix="line")
            trailing_meta.append(f"#{line_id}")
        if variant > 0:
            trailing_meta.append(f"variant={variant}")
        if target_seconds is not None:
            trailing_meta.append(f"target={_format_target_seconds(target_seconds)}")
        if trailing_meta:
            seg_header = seg_header + " " + " ".join(trailing_meta)
        seg_body = _format_segment_body(text, cues)

        if prev_group is None:
            first_title = group_explicit_titles.get(group, "")
            if first_title:
                blocks.append(f"--- {first_title}")
        elif group != prev_group:
            next_title = group_explicit_titles.get(group, "")
            blocks.append(f"--- {next_title}" if next_title else "---")
        blocks.append(f"{seg_header}\n{seg_body}")
        prev_group = group

    return "\n\n".join(blocks) + "\n"


def _parse_trailing_header_meta(
    tail: str, line_no: int
) -> tuple[str, str, int, float | None] | None:
    """Parse optional trailing ``@alias``, ``#line_...``, ``variant=N``, and ``target=Xs`` tokens.

    Returns ``(alias, line_id, variant, target_seconds)`` when ``tail`` consists
    strictly of valid metadata tags, or ``None`` if the line looks like ordinary
    prose (such as ``[note] text``).
    """
    stripped = tail.strip()
    if not stripped:
        return "", "", 0, None
    tokens = stripped.split()
    alias = ""
    line_id = ""
    variant: int | None = None
    target_seconds: float | None = None
    for tok in tokens:
        if tok.startswith("@"):
            raw_alias = tok[1:]
            if alias:
                raise ScriptParseError(line_no, "duplicate '@alias' in segment header")
            try:
                alias = script.normalize_alias(raw_alias)
            except ValueError as err:
                raise ScriptParseError(line_no, str(err)) from err
            if not alias:
                raise ScriptParseError(line_no, "empty '@alias' in segment header")
        elif tok.startswith("#"):
            raw_id = tok[1:]
            if line_id:
                raise ScriptParseError(line_no, "duplicate '#line_' id in segment header")
            if not raw_id.startswith("line_"):
                return None
            try:
                ids.parse_id(raw_id, prefix="line")
            except ValueError as err:
                raise ScriptParseError(line_no, f"invalid line id {raw_id!r}: {err}") from err
            line_id = raw_id
        elif tok.startswith("variant="):
            if variant is not None:
                raise ScriptParseError(line_no, "duplicate 'variant=' in segment header")
            raw_var = tok[8:]
            if not raw_var or not raw_var.isdigit():
                raise ScriptParseError(
                    line_no, f"invalid variant {raw_var!r}; expected a non-negative integer"
                )
            variant = int(raw_var)
        elif tok.startswith("target="):
            if target_seconds is not None:
                raise ScriptParseError(line_no, "duplicate 'target=' in segment header")
            raw_target = tok[7:]
            if raw_target.endswith("s") or raw_target.endswith("S"):
                raw_target = raw_target[:-1]
            if not raw_target:
                raise ScriptParseError(
                    line_no, "invalid target duration; expected a positive number of seconds"
                )
            try:
                parsed_target = float(raw_target)
            except ValueError as err:
                raise ScriptParseError(
                    line_no, f"invalid target duration {tok[7:]!r}; expected a positive number"
                ) from err
            if not (math.isfinite(parsed_target) and parsed_target > 0.0):
                raise ScriptParseError(
                    line_no, f"target duration must be positive and finite, got {tok[7:]!r}"
                )
            target_seconds = parsed_target
        else:
            return None
    return alias, line_id, 0 if variant is None else variant, target_seconds


def _classify_header_line(
    stripped: str, line_no: int
) -> tuple[str, str, str, int, float | None] | None:
    """Return ``(header_inner, alias, line_id, variant, target_seconds)`` for a segment header.

    Raises ``ScriptParseError`` if a line starts with ``[`` and has no closing
    ``]`` at all (likely a malformed segment header), or carries invalid
    metadata tags after ``]``.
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
            inner = stripped[1:i]
            tail = stripped[i + 1 :]
            if not tail.strip():
                return inner, "", "", 0, None
            parsed_meta = _parse_trailing_header_meta(tail, line_no)
            if parsed_meta is None:
                # Closed before ordinary prose (e.g. "[note] text" or "[a] and [b]").
                return None
            return inner, parsed_meta[0], parsed_meta[1], parsed_meta[2], parsed_meta[3]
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


def _parse_divider_line(stripped: str) -> tuple[bool, str]:
    """Return ``(is_divider, title)`` for ``---`` or ``--- Section Title``."""
    if stripped == "---":
        return True, ""
    if stripped.startswith("--- ") or stripped.startswith("---\t"):
        title = " ".join(stripped[3:].split()).strip()
        return True, title
    return False, ""


def from_text(text: str) -> list[ParsedSegment]:
    """Parse a ``fari-script/1`` plain-text script into ordered ``ParsedSegment`` records."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    segments: list[ParsedSegment] = []
    current_header: tuple[int, str, str, str, str, str, int, float | None] | None = None
    body_lines: list[tuple[int, str]] = []
    group = 1
    current_group_title = ""
    group_has_segment = False
    pending_separator_line: int | None = None

    def _flush() -> None:
        nonlocal current_header, body_lines, group_has_segment
        assert current_header is not None
        header_line_no, speaker, delivery, kind, alias, line_id, variant, target_seconds = current_header
        body_text, body_cues = _parse_body_lines(body_lines, header_line_no)
        segments.append(
            ParsedSegment(
                speaker=speaker,
                delivery=delivery,
                kind=kind,
                text=body_text,
                cues=body_cues,
                group=group,
                line_id=line_id,
                alias=alias,
                group_title=current_group_title,
                target_seconds=target_seconds,
                variant=variant,
            )
        )
        group_has_segment = True
        current_header = None
        body_lines = []

    for line_no, raw_line in enumerate(lines, start=1):
        if raw_line.lstrip().startswith("#"):
            continue
        stripped = raw_line.strip()
        is_divider, divider_title = _parse_divider_line(stripped)
        if is_divider:
            if current_header is not None:
                _flush()
            if not segments:
                if not divider_title:
                    raise ScriptParseError(
                        line_no,
                        "unexpected group separator '---' before any segment",
                    )
                if pending_separator_line is not None:
                    raise ScriptParseError(
                        line_no,
                        "empty group between '---' separators",
                    )
                current_group_title = divider_title
                pending_separator_line = line_no
                continue
            if not group_has_segment:
                raise ScriptParseError(
                    line_no,
                    "empty group between '---' separators",
                )
            group += 1
            current_group_title = divider_title
            group_has_segment = False
            pending_separator_line = line_no
            continue

        header_info = _classify_header_line(stripped, line_no)
        if header_info is not None:
            header_inner, alias, line_id, variant, target_seconds = header_info
            if current_header is not None:
                _flush()
            speaker, delivery, kind = _parse_header(header_inner, line_no)
            current_header = (line_no, speaker, delivery, kind, alias, line_id, variant, target_seconds)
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
