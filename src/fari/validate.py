"""Deterministic validation for expressive preparation output."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from . import breaks, dialects, fidelity, script

if TYPE_CHECKING:
    from .prep import PreparedSegment

VALIDATION_FALLBACK_NOTICE = "Prep changed the wording, reading this part plainly"

_QUOTE_CHARS = re.compile(r'["“”«»]')
# Where words have no spaces between them, each character counts as one.
_WORD_RE = re.compile(rf"{breaks.WIDE_LETTER}|(?:(?!{breaks.WIDE_LETTER})[^\W_])+(?:'[^\W_]+)*")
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

# Meta-instructions about persona, voice identity/stability, or accent cause voice
# drift on Gemini 3.8 and confuse other expressive engines, so delivery lint blanks them.
_META_INSTRUCTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\baccent(?:ed|s)?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:american|british|scottish|irish|australian|french|german|spanish|italian|"
        r"russian|indian|cockney|posh|southern|midwestern|yorkshire|welsh|canadian)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:maintain|keep|consistent|same|preserve|steady|change|switch|alter|"
        r"different|use|adopt)\b.*\bvoice\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bvoice\s+(?:consistency|stability|identity|actor|acting|type|profile|clone|style|pitch)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:persona|narrator|character|actor|actress|baritone|tenor|bass|soprano|alto|"
        r"male|female|masculine|feminine|man|woman|boy|girl|child|kid|elderly)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:like|as)\s+an?\s+\w+", re.IGNORECASE),
)

_ELEVENLABS_SFX_PATTERN = re.compile(
    r"\b(?:sound\s+effect|sfx|thunder|explosion|gunshot|applause|music|door\s+slam|footsteps|siren)\b",
    re.IGNORECASE,
)

# Ordinary narration stays at an ordinary volume however quiet or loud the scene is.
_VOLUME_EXTREMES = re.compile(
    r"\b(?:quiet\w*|hush\w*|whisper\w*|murmur\w*|mutter\w*|muffled|breathy|sotto|inaudibl[ey]|"
    r"barely\s+audible|under\s+\w+\s+breath|shout\w*|scream\w*|yell\w*)\b",
    re.IGNORECASE,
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
    names = tuple(speaker_names)
    removable: Counter[str] = Counter()
    for label, _, _ in fidelity.labels(baseline):
        if fidelity.is_removable_label(label, names):
            removable.update(word_multiset(label))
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


def lint_delivery(
    delivery: str,
    *,
    expression: str = "directed",
    dialect: dialects.DialectProfile | str | None = None,
    narration: bool = False,
) -> str:
    """Enforce short plain delivery directions; blank anything invalid, meta, or ordinary.

    With ``narration``, the parts of a direction that whisper or shout are dropped too.
    """
    if expression != "directed" or not delivery:
        return ""
    if any(ch in _FORBIDDEN_DELIVERY_CHARS for ch in delivery):
        return ""
    if narration:
        delivery = ", ".join(
            part.strip() for part in delivery.split(",") if not _VOLUME_EXTREMES.search(part)
        )
    words = delivery.split()
    if not words or len(words) > 6:
        return ""
    joined = " ".join(words)
    norm = joined.lower().strip(".,;:!? ")
    if not norm or norm in _ORDINARY_NARRATION:
        return ""
    for pattern in _META_INSTRUCTION_PATTERNS:
        if pattern.search(joined):
            return ""
    dialect_id = (
        dialect.id
        if isinstance(dialect, dialects.DialectProfile)
        else (str(dialect).strip().lower() if dialect else "")
    )
    if dialect_id == "elevenlabs" and _ELEVENLABS_SFX_PATTERN.search(joined):
        return ""
    return joined


def register_delivery(register: str, *, expression: str, dialect: dialects.DialectProfile) -> str:
    """Use a short document direction only where ordinary delivery is unspecified."""
    direction = lint_delivery(register, expression=expression, dialect=dialect, narration=True)
    return direction if 2 <= len(direction.split()) <= 5 else ""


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


def _known_names(
    segments: Sequence[PreparedSegment],
    *briefs: script.DocumentBrief | None,
) -> list[str]:
    names = [seg.speaker for seg in segments if seg.speaker]
    for brief in briefs:
        if brief is not None:
            names.extend(member.name for member in brief.cast if member.name)
    return names


def unify_short_names(
    segments: Sequence[PreparedSegment],
    brief: script.DocumentBrief | None = None,
    *,
    context: script.DocumentBrief | None = None,
) -> list[PreparedSegment]:
    """Fold a first name into the one full name it abbreviates, in segments and ``brief``.

    A name already established by ``context`` keeps its own identity, and with it
    the voice earlier chunks gave it.
    """
    names = _known_names(segments, brief, context)
    established = {m.name.lower() for m in context.cast} if context is not None else set()

    def full(name: str) -> str:
        if " " in name.strip() or name.lower() in established:
            return name
        others = [other for other in names if other.lower() != name.lower()]
        return script.speaker_alias(name, others) or name

    if brief is not None:
        cast = brief.cast
        brief.cast = []
        for member in sorted(cast, key=lambda m: full(m.name) != m.name):
            target = brief.ensure_speaker(
                full(member.name), voice_hint=member.voice_hint, is_narrator=member.is_narrator
            )
            target.voices.update({k: v for k, v in member.voices.items() if k not in target.voices})
        if brief.narrator:
            brief.narrator = full(brief.narrator)
    return [replace(seg, speaker=full(seg.speaker)) for seg in segments]


def validate_segments(
    baseline: str,
    segments: Sequence[PreparedSegment],
    *,
    expression: str,
    dialect: dialects.DialectProfile,
    brief: script.DocumentBrief | None = None,
    context: script.DocumentBrief | None = None,
) -> tuple[tuple[PreparedSegment, ...], str | None]:
    """Restore lost narration, validate content accounting, lint deliveries, and whitelist cues.

    ``context`` is the document brief accumulated by earlier chunks. On content-accounting failure, returns one plain narrator segment with the
    baseline text and ``VALIDATION_FALLBACK_NOTICE``.
    """
    from .prep import PreparedSegment

    speaker_names = _known_names(segments, brief, context)
    narrator = next((b.narrator for b in (context, brief) if b is not None and b.narrator), "narrator")
    segments = fidelity.restore_narration(
        baseline, segments, names=speaker_names, narrator=narrator
    )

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
        narration = seg.kind != "dialogue" or seg.speaker.lower() == "narrator"
        validated.append(
            PreparedSegment(
                speaker=seg.speaker,
                delivery=lint_delivery(
                    seg.delivery, expression=expression, dialect=dialect, narration=narration
                ),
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
