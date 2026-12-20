"""Deterministic validation for expressive preparation output.

Inline-tag escaping (for literal ``<...>``, ``[...]``, and ``|...|`` in source
text) is not applied here because Kokoro and plain dialects never emit inline
tags; S7b adds dialect-specific escaping when inline-tag adapters land.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from . import dialects, script

if TYPE_CHECKING:
    from .prep import PreparedSegment

VALIDATION_FALLBACK_NOTICE = "Prep changed the wording, reading this part plainly"

_QUOTE_CHARS = re.compile(r'["“”«»]')
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
_SPEAKER_LABEL_LINE = re.compile(
    r"^\s*([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9 .'-]{0,35}):(?:\s+|$)"
)
_FORBIDDEN_DELIVERY_CHARS = frozenset('[]<>{}()"\'“”‘’`\n\r')
_ORDINARY_NARRATION = frozenset(
    {
        "neutral",
        "normal",
        "plain",
        "ordinary",
        "standard",
        "default",
        "none",
        "n/a",
        "ordinary narration",
        "plain narration",
        "neutral narration",
        "normal narration",
        "standard narration",
        "regular narration",
        "straight narration",
        "flat",
        "unmarked",
    }
)


def word_multiset(text: str) -> Counter[str]:
    """Return a normalized lowercase word multiset with quotation marks removed."""
    cleaned = _QUOTE_CHARS.sub(" ", text).replace("\u2019", "'").replace("\u2018", "'")
    return Counter(_WORD_RE.findall(cleaned.lower()))


def extract_speaker_label_tokens(
    baseline: str,
    speaker_names: Iterable[str] = (),
) -> Counter[str]:
    """Count word tokens belonging to leading ``Speaker:`` labels in ``baseline``."""
    known = {" ".join(name.strip().lower().split()) for name in speaker_names if name and name.strip()}
    removable: Counter[str] = Counter()
    for line in baseline.splitlines():
        match = _SPEAKER_LABEL_LINE.match(line)
        if not match:
            continue
        label = " ".join(match.group(1).strip().split())
        if not label:
            continue
        label_words = word_multiset(label)
        if not label_words:
            continue
        norm_label = label.lower()
        is_known = norm_label in known
        is_short_label = 1 <= len(label.split()) <= 3 and (
            label.isupper() or all(part[0].isupper() for part in label.split() if part[0].isalpha())
        )
        if is_known or is_short_label:
            removable.update(label_words)
    return removable


def check_content_accounting(
    baseline: str,
    candidate: str,
    *,
    speaker_names: Iterable[str] = (),
) -> tuple[bool, int, int]:
    """Verify ``candidate`` preserves ``baseline``'s word multiset within tolerance.

    Allows removal of leading speaker labels and quotation marks, plus at most
    ``max(2, 1% of words)`` other word additions or omissions.
    Returns ``(passed, difference_count, allowed_budget)``.
    """
    base_counts = word_multiset(baseline)
    cand_counts = word_multiset(candidate)
    total_words = sum(base_counts.values())
    budget = max(2, int(total_words * 0.01))
    if not cand_counts and base_counts:
        return False, total_words, budget

    added = cand_counts - base_counts
    dropped = base_counts - cand_counts
    if dropped:
        removable = extract_speaker_label_tokens(baseline, speaker_names)
        if removable:
            dropped = dropped - removable

    diff = sum(added.values()) + sum(dropped.values())
    return diff <= budget, diff, budget


def lint_delivery(delivery: str, *, expression: str = "directed") -> str:
    """Enforce short plain delivery directions; blank anything invalid or ordinary."""
    if expression != "directed" or not delivery:
        return ""
    if any(ch in _FORBIDDEN_DELIVERY_CHARS for ch in delivery):
        return ""
    words = delivery.split()
    if not words or len(words) > 6:
        return ""
    joined = " ".join(words)
    norm = joined.lower().strip(".,;:!? ")
    if not norm or norm in _ORDINARY_NARRATION:
        return ""
    return joined


def filter_cues(
    cues: Sequence[script.PointCue],
    text_len: int,
    *,
    allowed_cues: frozenset[str],
) -> tuple[script.PointCue, ...]:
    """Drop cues outside the dialect whitelist and clamp offsets to the segment bounds."""
    if not cues or not allowed_cues:
        return ()
    kept: list[script.PointCue] = []
    for cue in cues:
        name = str(cue.cue).strip().lower()
        if name not in allowed_cues or name not in script.KNOWN_CUES:
            continue
        at = max(0, min(text_len, int(cue.at)))
        kept.append(script.PointCue(at=at, cue=name))
    return script.normalize_cues(kept)


def validate_segments(
    baseline: str,
    segments: Sequence[PreparedSegment],
    *,
    expression: str,
    dialect: dialects.DialectProfile,
    brief: script.DocumentBrief | None = None,
) -> tuple[tuple[PreparedSegment, ...], str | None]:
    """Validate content accounting, lint deliveries, and whitelist cues.

    On content-accounting failure, returns one plain narrator segment with the
    baseline text and ``VALIDATION_FALLBACK_NOTICE``.
    """
    from .prep import PreparedSegment

    speaker_names: list[str] = [seg.speaker for seg in segments if seg.speaker]
    if brief is not None:
        speaker_names.extend(member.name for member in brief.cast if member.name)

    joined = "\n\n".join(seg.text for seg in segments if seg.text.strip())
    ok, _, _ = check_content_accounting(baseline, joined, speaker_names=speaker_names)
    if not ok:
        cleaned_base = baseline.strip()
        fallback_seg = PreparedSegment(
            speaker="narrator",
            delivery="",
            kind=script.DEFAULT_KIND,
            text=cleaned_base,
            cues=(),
        )
        return (fallback_seg,), VALIDATION_FALLBACK_NOTICE

    allowed = dialect.allowed_cues(expression)
    validated: list[PreparedSegment] = []
    for seg in segments:
        cleaned_text = seg.text.strip()
        if not cleaned_text:
            continue
        validated.append(
            PreparedSegment(
                speaker=seg.speaker,
                delivery=lint_delivery(seg.delivery, expression=expression),
                kind=script.effective_kind(seg.kind),
                text=cleaned_text,
                cues=filter_cues(seg.cues, len(cleaned_text), allowed_cues=allowed),
            )
        )
    if not validated:
        fallback_seg = PreparedSegment(
            speaker="narrator",
            delivery="",
            kind=script.DEFAULT_KIND,
            text=baseline.strip(),
            cues=(),
        )
        return (fallback_seg,), VALIDATION_FALLBACK_NOTICE
    return tuple(validated), None
