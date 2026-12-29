"""Subtitle export from durable ``fari.timing/1`` word and point-cue timings.

Formats supported:
- ``srt``: SubRip (1-based cue numbers, ``HH:MM:SS,mmm`` timestamps).
- ``vtt``: WebVTT (``WEBVTT`` header, ``HH:MM:SS.mmm`` timestamps, optional
  ``<v Speaker>`` voice tags, and inline ``<HH:MM:SS.mmm>`` karaoke tags).
- ``ass``: SubStation Alpha v4+ (``H:MM:SS.cc`` timestamps, ``Name`` column
  set to speaker, escaped override braces, and ``\\kf`` / ``\\k`` karaoke tags).
- ``json``: versioned ``fari.subtitles/1`` document carrying authoritative
  integer sample bounds, derived float seconds, per-cue lines and word lists,
  timing provenance, and all timed non-speech cues.

Visible subtitle text is always rendered from ``TimingCue.display`` (clean
text from ``Segment.text``), never from lexicon-respelled or dialect-escaped
``TimingCue.spoken``.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import breaks, errors, export as export_mod, library, timing as timing_mod

SUBTITLES_SCHEMA = "fari.subtitles/1"

SUBTITLE_FORMATS: tuple[str, ...] = ("srt", "vtt", "ass", "json")
SUBTITLE_STYLES: tuple[str, ...] = ("phrase", "word", "karaoke")

DEFAULT_FORMAT = "srt"
DEFAULT_STYLE = "phrase"
DEFAULT_MAX_CHARS = 42
DEFAULT_MAX_LINES = 2
DEFAULT_MIN_DURATION = 0.4
DEFAULT_MAX_DURATION = 6.0
DEFAULT_MIN_GAP = 0.05
DEFAULT_WORDS_PER_CUE = 1

# Non-speech cues omitted from visible captions even with --include-cues.
_OMITTED_SDH_CUES = frozenset({"pause", "long_pause"})

# Standard NTSC decimal shorthands mapped to exact rational frame rates.
_NAMED_FPS: dict[str, Fraction] = {
    "23.976": Fraction(24000, 1001),
    "29.97": Fraction(30000, 1001),
    "59.94": Fraction(60000, 1001),
}

_TRAILING_CLOSERS = "\"'\u201d\u2019)]}" + breaks.CJK_CLOSERS
_STRONG_PUNCT = frozenset(".!?\u2026;:；：؛" + breaks.ENDS)
_SOFT_PUNCT = frozenset(",、，،")
_PAUSE_SPLIT_SECONDS = 0.5
_STANDALONE_CUE_MIN_ROOM_SECONDS = 0.15
_MIN_COMMA_SPLIT_CHARS = 12
_COMMA_SPLIT_GAP_SECONDS = 0.25

_SRT_KARAOKE_NOTICE = (
    "SRT does not support inline karaoke timing tags; rendered clean phrase cues "
    "(use --format ass or --format vtt for word-level highlighting)"
)

_FPS_FRACTION_RE = re.compile(r"^\s*([0-9]+)\s*/\s*([0-9]+)\s*$")


def _seconds(sample: int, sample_rate: int) -> float:
    return round(int(sample) / int(sample_rate), 6)


def _samples_to_unit(sample: int, sample_rate: int, unit_per_sec: int) -> int:
    return max(0, round(Fraction(int(sample) * int(unit_per_sec), int(sample_rate))))


def _format_srt_ts(sample: int, sample_rate: int) -> str:
    total_ms = _samples_to_unit(sample, sample_rate, 1000)
    total_s, ms = divmod(total_ms, 1000)
    total_m, s = divmod(total_s, 60)
    h, m = divmod(total_m, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_vtt_ts(sample: int, sample_rate: int) -> str:
    total_ms = _samples_to_unit(sample, sample_rate, 1000)
    total_s, ms = divmod(total_ms, 1000)
    total_m, s = divmod(total_s, 60)
    h, m = divmod(total_m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _format_ms_as_vtt_ts(total_ms: int) -> str:
    total_ms = max(0, int(total_ms))
    total_s, ms = divmod(total_ms, 1000)
    total_m, s = divmod(total_s, 60)
    h, m = divmod(total_m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _format_ass_ts(sample: int, sample_rate: int) -> str:
    total_cs = _samples_to_unit(sample, sample_rate, 100)
    total_s, cs = divmod(total_cs, 100)
    total_m, s = divmod(total_s, 60)
    h, m = divmod(total_m, 60)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _is_narrator(speaker: str) -> bool:
    return speaker.strip().lower() in {"", "narrator"}


class _Joined(str):
    """A word that follows the one before it without a space."""

    __slots__ = ()


def _clean_token(text: str) -> str:
    cleaned = " ".join(text.split())
    return _Joined(cleaned) if isinstance(text, _Joined) else cleaned


def _line(words: Sequence[str]) -> str:
    line = "".join(
        word if idx == 0 or isinstance(word, _Joined) else f" {word}" for idx, word in enumerate(words)
    )
    return _Joined(line) if words and isinstance(words[0], _Joined) else line


def _width(text: str) -> int:
    """Return the columns ``text`` takes, where a wide character takes two."""
    return len(text) + sum(map(breaks.is_wide, text))


def _cue_label_name(cue: timing_mod.TimingCue) -> str:
    disp = cue.display.strip()
    if disp.startswith("{") and disp.endswith("}") and len(disp) > 2:
        return _clean_token(disp[1:-1]).lower()
    return _clean_token(disp).lower()


def _format_sdh_text(name: str) -> str:
    return f"[{name}]"


def _escape_vtt(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _ass_escape(text: str) -> str:
    return text.replace("{", r"\{").replace("}", r"\}")


def _ass_field(text: str) -> str:
    return " ".join(text.replace(",", ";").split())


def parse_fps(value: str | int | float | Fraction | None) -> Fraction | None:
    """Parse a positive frame rate from an int, float, Fraction, or ``N/D`` string."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise errors.FariError(errors.INVALID_REQUEST, f"invalid fps value: {value!r}")
    if isinstance(value, Fraction):
        if value <= 0:
            raise errors.FariError(errors.INVALID_REQUEST, f"fps must be positive, got {value}")
        return value
    if isinstance(value, int):
        if value <= 0:
            raise errors.FariError(errors.INVALID_REQUEST, f"fps must be positive, got {value}")
        return Fraction(value, 1)
    if isinstance(value, float):
        if not math.isfinite(value) or value <= 0:
            raise errors.FariError(errors.INVALID_REQUEST, f"fps must be a positive finite number, got {value!r}")
        named = _NAMED_FPS.get(f"{value:g}")
        if named is not None:
            return named
        return Fraction(str(value))
    raw = str(value).strip()
    if not raw:
        raise errors.FariError(errors.INVALID_REQUEST, "fps must not be empty")
    if raw in _NAMED_FPS:
        return _NAMED_FPS[raw]
    frac_match = _FPS_FRACTION_RE.match(raw)
    if frac_match:
        num = int(frac_match.group(1))
        den = int(frac_match.group(2))
        if num <= 0 or den <= 0:
            raise errors.FariError(errors.INVALID_REQUEST, f"fps fraction must be positive, got {raw!r}")
        return Fraction(num, den)
    try:
        parsed_float = float(raw)
    except ValueError as exc:
        raise errors.FariError(errors.INVALID_REQUEST, f"invalid fps value: {raw!r}") from exc
    if not math.isfinite(parsed_float) or parsed_float <= 0:
        raise errors.FariError(errors.INVALID_REQUEST, f"fps must be positive and finite, got {raw!r}")
    canon = f"{parsed_float:g}"
    if canon in _NAMED_FPS:
        return _NAMED_FPS[canon]
    try:
        frac = Fraction(raw)
    except ValueError as exc:
        raise errors.FariError(errors.INVALID_REQUEST, f"invalid fps value: {raw!r}") from exc
    if frac <= 0:
        raise errors.FariError(errors.INVALID_REQUEST, f"fps must be positive, got {raw!r}")
    return frac


def infer_format(fmt: str | None, out: str | Path | None) -> str:
    """Resolve subtitle format from explicit flag, ``--out`` extension, or default."""
    if fmt is not None:
        normalized = str(fmt).strip().lower()
        if normalized not in SUBTITLE_FORMATS:
            allowed = ", ".join(SUBTITLE_FORMATS)
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"unsupported subtitle format {fmt!r}; expected one of: {allowed}",
            )
        return normalized
    if out is not None and str(out) != "-":
        suffix = Path(str(out)).suffix.lower().lstrip(".")
        if suffix in SUBTITLE_FORMATS:
            return suffix
    return DEFAULT_FORMAT


def _validate_options(
    *,
    style: str,
    fmt: str,
    max_chars: int,
    max_lines: int,
    min_duration: float,
    max_duration: float,
    min_gap: float,
    words_per_cue: int,
) -> None:
    if style not in SUBTITLE_STYLES:
        allowed = ", ".join(SUBTITLE_STYLES)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported subtitle style {style!r}; expected one of: {allowed}",
        )
    if fmt not in SUBTITLE_FORMATS:
        allowed = ", ".join(SUBTITLE_FORMATS)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported subtitle format {fmt!r}; expected one of: {allowed}",
        )
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise errors.FariError(errors.INVALID_REQUEST, f"max_chars must be >= 1, got {max_chars!r}")
    if isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1:
        raise errors.FariError(errors.INVALID_REQUEST, f"max_lines must be >= 1, got {max_lines!r}")
    if isinstance(words_per_cue, bool) or not isinstance(words_per_cue, int) or words_per_cue < 1:
        raise errors.FariError(errors.INVALID_REQUEST, f"words_per_cue must be >= 1, got {words_per_cue!r}")
    for name, val in (
        ("min_duration", min_duration),
        ("max_duration", max_duration),
        ("min_gap", min_gap),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise errors.FariError(errors.INVALID_REQUEST, f"{name} must be a finite number, got {val!r}")
    if min_duration < 0:
        raise errors.FariError(errors.INVALID_REQUEST, f"min_duration must be >= 0, got {min_duration!r}")
    if max_duration <= 0:
        raise errors.FariError(errors.INVALID_REQUEST, f"max_duration must be > 0, got {max_duration!r}")
    if max_duration < min_duration:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"max_duration ({max_duration}) must be >= min_duration ({min_duration})",
        )
    if min_gap < 0:
        raise errors.FariError(errors.INVALID_REQUEST, f"min_gap must be >= 0, got {min_gap!r}")


# ---------------------------------------------------------------------------
# Line wrapping and punctuation helpers
# ---------------------------------------------------------------------------


def _trailing_punct(token: str) -> str:
    stripped = token.rstrip(_TRAILING_CLOSERS)
    return stripped[-1] if stripped else ""


def _greedy_wrap(words: Sequence[str], max_chars: int) -> list[str]:
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for word in words[1:]:
        candidate = _line((cur, word))
        if _width(candidate) <= max_chars:
            cur = candidate
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


def _fits_budget(
    words: Sequence[str],
    *,
    max_chars: int,
    max_lines: int,
    prefix: str = "",
) -> bool:
    if not words:
        return True
    effective = list(words)
    if prefix:
        effective[0] = f"{prefix}{effective[0]}"
    wrapped = _greedy_wrap(effective, max_chars)
    if len(wrapped) > max_lines:
        return False
    # Allow a single overlong token to sit on its own cue rather than looping.
    if len(words) == 1:
        return True
    return all(_width(line) <= max_chars for line in wrapped)


def wrap_lines(
    words: Sequence[str],
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_lines: int = DEFAULT_MAX_LINES,
    prefix: str = "",
) -> list[str]:
    """Wrap ``words`` into at most ``max_lines`` balanced lines of ``max_chars``."""
    cleaned = [_clean_token(w) for w in words if _clean_token(w)]
    if not cleaned:
        return [prefix.strip()] if prefix.strip() else []
    if prefix:
        cleaned[0] = f"{prefix}{cleaned[0]}"

    joined = _line(cleaned)
    if _width(joined) <= max_chars or max_lines <= 1 or len(cleaned) == 1:
        return [joined]

    if max_lines == 2:
        best_score: tuple[int, int] | None = None
        best_pair: tuple[str, str] | None = None
        for idx in range(1, len(cleaned)):
            l1 = _line(cleaned[:idx])
            l2 = _line(cleaned[idx:])
            if _width(l1) <= max_chars and _width(l2) <= max_chars:
                diff = abs(_width(l1) - _width(l2))
                punct = _trailing_punct(cleaned[idx - 1])
                bonus = -6 if punct in _STRONG_PUNCT else (-4 if punct in _SOFT_PUNCT else 0)
                score = (diff + bonus, diff)
                if best_score is None or score < best_score:
                    best_score = score
                    best_pair = (l1, l2)
        if best_pair is not None:
            return [best_pair[0], best_pair[1]]

    wrapped = _greedy_wrap(cleaned, max_chars)
    if len(wrapped) <= max_lines:
        return wrapped
    head = wrapped[: max_lines - 1]
    # A wrapped line starts with its first word, joined or not.
    tail = _line(wrapped[max_lines - 1 :])
    head.append(tail)
    return head


# ---------------------------------------------------------------------------
# Internal cue model, grouping, timing clamp, and FPS quantization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CueToken:
    display: str
    start_sample: int
    end_sample: int
    segment_id: str
    speaker: str
    source: str
    estimated: bool
    is_sdh: bool = False
    is_point_sdh: bool = False


@dataclass
class _DraftCue:
    tokens: list[_CueToken]
    start_sample: int
    end_sample: int
    speaker: str
    segment_id: str
    standalone_sdh: bool = False


def _prepare_stream(
    cues: Sequence[timing_mod.TimingCue],
    *,
    sample_rate: int,
    include_cues: bool,
) -> tuple[list[_CueToken], list[dict[str, Any]]]:
    tokens: list[_CueToken] = []
    non_speech_records: list[dict[str, Any]] = []
    ordered = sorted(
        enumerate(cues),
        key=lambda pair: (
            pair[1].start_sample,
            0 if pair[1].kind == "cue" else 1,
            pair[1].end_sample,
            pair[0],
        ),
    )
    items = [cue for _, cue in ordered]
    # Map index of next word cue for point-cue room checks.
    next_word_start: list[int | None] = [None] * len(items)
    nxt: int | None = None
    for idx in range(len(items) - 1, -1, -1):
        if items[idx].kind == "word":
            nxt = items[idx].start_sample
        next_word_start[idx] = nxt

    min_room_samples = int(round(_STANDALONE_CUE_MIN_ROOM_SECONDS * sample_rate))

    for idx, cue in enumerate(items):
        if cue.kind == "cue":
            name = _cue_label_name(cue)
            included = bool(include_cues) and bool(name) and name not in _OMITTED_SDH_CUES
            non_speech_records.append(
                {
                    "name": name,
                    "display": cue.display,
                    "start_sample": cue.start_sample,
                    "end_sample": cue.end_sample,
                    "start_seconds": _seconds(cue.start_sample, sample_rate),
                    "end_seconds": _seconds(cue.end_sample, sample_rate),
                    "segment_id": cue.segment_id,
                    "speaker": cue.speaker,
                    "source": cue.source,
                    "estimated": cue.estimated,
                    "included": included,
                }
            )
            if not included:
                continue
            has_span = cue.end_sample > cue.start_sample
            room_ahead = (
                next_word_start[idx] - cue.start_sample
                if next_word_start[idx] is not None
                else min_room_samples
            )
            is_standalone = has_span or room_ahead >= min_room_samples
            tokens.append(
                _CueToken(
                    display=_format_sdh_text(name),
                    start_sample=cue.start_sample,
                    end_sample=cue.end_sample,
                    segment_id=cue.segment_id,
                    speaker=cue.speaker,
                    source=cue.source,
                    estimated=cue.estimated,
                    is_sdh=is_standalone,
                    is_point_sdh=not is_standalone,
                )
            )
        else:
            disp = _clean_token(cue.display)
            if not disp:
                continue
            if idx and timing_mod.adjoins(items[idx - 1], cue):
                disp = _Joined(disp)
            tokens.append(
                _CueToken(
                    display=disp,
                    start_sample=cue.start_sample,
                    end_sample=cue.end_sample,
                    segment_id=cue.segment_id,
                    speaker=cue.speaker,
                    source=cue.source,
                    estimated=cue.estimated,
                    is_sdh=False,
                )
            )
    return tokens, non_speech_records


def _speaker_prefix(speaker: str, *, speakers: bool, fmt: str) -> str:
    if not speakers or fmt == "vtt" or _is_narrator(speaker):
        return ""
    return f"{speaker}: "


def _group_phrases(
    tokens: Sequence[_CueToken],
    *,
    sample_rate: int,
    max_chars: int,
    max_lines: int,
    min_duration: float,
    max_duration: float,
    speakers: bool,
    fmt: str,
) -> list[_DraftCue]:
    if not tokens:
        return []
    min_dur_samples = int(round(min_duration * sample_rate))
    max_dur_samples = int(round(max_duration * sample_rate))
    pause_split_samples = int(round(_PAUSE_SPLIT_SECONDS * sample_rate))
    comma_gap_samples = int(round(_COMMA_SPLIT_GAP_SECONDS * sample_rate))

    drafts: list[_DraftCue] = []
    cur: list[_CueToken] = []

    def _flush() -> None:
        if not cur:
            return
        drafts.append(
            _DraftCue(
                tokens=list(cur),
                start_sample=cur[0].start_sample,
                end_sample=max(cur[0].start_sample, max(t.end_sample for t in cur)),
                speaker=cur[0].speaker,
                segment_id=cur[0].segment_id,
                standalone_sdh=len(cur) == 1 and cur[0].is_sdh,
            )
        )
        cur.clear()

    for tok in tokens:
        if not cur:
            cur.append(tok)
            if tok.is_sdh:
                _flush()
            continue

        if tok.is_sdh:
            _flush()
            cur.append(tok)
            _flush()
            continue

        if tok.speaker != cur[0].speaker or tok.segment_id != cur[0].segment_id:
            _flush()
            cur.append(tok)
            continue

        prev_tok = cur[-1]
        prev_punct = _trailing_punct(prev_tok.display)
        if prev_punct in _STRONG_PUNCT:
            _flush()
            cur.append(tok)
            continue

        gap = tok.start_sample - prev_tok.end_sample
        if gap >= pause_split_samples:
            _flush()
            cur.append(tok)
            continue

        cand_dur = max(tok.end_sample, cur[-1].end_sample) - cur[0].start_sample
        if cand_dur > max_dur_samples:
            _flush()
            cur.append(tok)
            continue

        prefix = _speaker_prefix(cur[0].speaker, speakers=speakers, fmt=fmt)
        cur_words = [t.display for t in cur]
        cand_words = [*cur_words, tok.display]

        if prev_punct in _SOFT_PUNCT:
            cur_dur = cur[-1].end_sample - cur[0].start_sample
            cur_len = _width(prefix) + _width(_line(cur_words))
            cand_len = _width(prefix) + _width(_line(cand_words))
            comma_thresh = max(_MIN_COMMA_SPLIT_CHARS, max_chars // 3)
            if cur_dur >= min_dur_samples and (
                cur_len >= comma_thresh
                or cand_len > max_chars
                or gap >= comma_gap_samples
            ):
                _flush()
                cur.append(tok)
                continue

        if not _fits_budget(
            cand_words,
            max_chars=max_chars,
            max_lines=max_lines,
            prefix=prefix,
        ):
            _flush()
            cur.append(tok)
            continue

        cur.append(tok)

    _flush()
    return drafts


def _group_words(
    tokens: Sequence[_CueToken],
    *,
    words_per_cue: int,
) -> list[_DraftCue]:
    if not tokens:
        return []
    drafts: list[_DraftCue] = []
    cur: list[_CueToken] = []
    pending_point: list[_CueToken] = []

    def _flush() -> None:
        if not cur:
            return
        drafts.append(
            _DraftCue(
                tokens=list(cur),
                start_sample=cur[0].start_sample,
                end_sample=max(cur[0].start_sample, max(t.end_sample for t in cur)),
                speaker=cur[0].speaker,
                segment_id=cur[0].segment_id,
                standalone_sdh=all(t.is_sdh or t.is_point_sdh for t in cur),
            )
        )
        cur.clear()

    def _flush_pending_standalone() -> None:
        nonlocal pending_point
        for pt in pending_point:
            drafts.append(
                _DraftCue(
                    tokens=[pt],
                    start_sample=pt.start_sample,
                    end_sample=max(pt.start_sample, pt.end_sample),
                    speaker=pt.speaker,
                    segment_id=pt.segment_id,
                    standalone_sdh=True,
                )
            )
        pending_point = []

    for tok in tokens:
        if tok.is_sdh:
            _flush()
            _flush_pending_standalone()
            drafts.append(
                _DraftCue(
                    tokens=[tok],
                    start_sample=tok.start_sample,
                    end_sample=max(tok.start_sample, tok.end_sample),
                    speaker=tok.speaker,
                    segment_id=tok.segment_id,
                    standalone_sdh=True,
                )
            )
            continue
        if tok.is_point_sdh:
            if cur and tok.speaker == cur[0].speaker and tok.segment_id == cur[0].segment_id:
                cur.append(tok)
            else:
                pending_point.append(tok)
            continue
        if cur and (
            tok.speaker != cur[0].speaker
            or tok.segment_id != cur[0].segment_id
            or sum(1 for t in cur if not t.is_point_sdh) >= words_per_cue
        ):
            _flush()
        if pending_point:
            if pending_point[0].speaker == tok.speaker and pending_point[0].segment_id == tok.segment_id:
                cur.extend(pending_point)
                pending_point = []
            else:
                _flush_pending_standalone()
        cur.append(tok)
    _flush()
    _flush_pending_standalone()
    return drafts


def _enforce_timing_constraints(
    drafts: list[_DraftCue],
    *,
    sample_rate: int,
    min_duration: float,
    min_gap: float,
) -> None:
    if not drafts:
        return
    min_dur_samples = int(round(min_duration * sample_rate))
    min_gap_samples = int(round(min_gap * sample_rate))

    # Pass 1: sanitize ordering and enforce non-overlap / min_gap.
    for cue in drafts:
        cue.start_sample = max(0, int(cue.start_sample))
        cue.end_sample = max(cue.start_sample, int(cue.end_sample))

    for idx in range(1, len(drafts)):
        prev = drafts[idx - 1]
        curr = drafts[idx]
        if curr.start_sample < prev.end_sample:
            # Resolve direct overlap by pulling previous end back when it keeps
            # positive duration; otherwise slide current start forward.
            midpoint = (prev.end_sample + curr.start_sample) // 2
            if prev.start_sample < midpoint < curr.end_sample:
                prev.end_sample = midpoint
                curr.start_sample = midpoint
            elif curr.start_sample > prev.start_sample:
                prev.end_sample = curr.start_sample
            else:
                curr.start_sample = prev.end_sample
                curr.end_sample = max(curr.start_sample, curr.end_sample)

        deficit = (prev.end_sample + min_gap_samples) - curr.start_sample
        if deficit > 0:
            prev_dur = prev.end_sample - prev.start_sample
            max_trim = max(0, prev_dur - 1) if prev_dur > 0 else 0
            trim = min(deficit, max_trim)
            if trim > 0:
                prev.end_sample -= trim
                deficit -= trim
            if deficit > 0:
                curr_dur = curr.end_sample - curr.start_sample
                max_shift = max(0, curr_dur - 1) if curr_dur > 0 else 0
                shift = min(deficit, max_shift)
                if shift > 0:
                    curr.start_sample += shift

    # Pass 2: extend short cues toward min_duration without violating min_gap.
    for idx, cue in enumerate(drafts):
        if cue.end_sample - cue.start_sample >= min_dur_samples:
            continue
        desired_end = cue.start_sample + min_dur_samples
        if idx + 1 < len(drafts):
            limit = max(cue.start_sample, drafts[idx + 1].start_sample - min_gap_samples)
            if desired_end <= limit:
                cue.end_sample = desired_end
            else:
                cue.end_sample = max(cue.end_sample, limit)
        else:
            cue.end_sample = desired_end


def _sample_to_frame(sample: int, sample_rate: int, fps: Fraction) -> int:
    return max(0, round(Fraction(int(sample), int(sample_rate)) * fps))


def _frame_to_sample(frame: int, sample_rate: int, fps: Fraction) -> int:
    return max(0, round(Fraction(int(frame) * int(sample_rate), 1) / fps))


def _quantize_drafts_to_fps(
    drafts: list[_DraftCue],
    *,
    sample_rate: int,
    fps: Fraction,
) -> None:
    if not drafts:
        return
    frame_pairs: list[list[int]] = []
    orig_positive: list[bool] = []
    for cue in drafts:
        pos = cue.end_sample > cue.start_sample
        orig_positive.append(pos)
        sf = _sample_to_frame(cue.start_sample, sample_rate, fps)
        ef = _sample_to_frame(cue.end_sample, sample_rate, fps)
        if pos and ef == sf:
            ef = sf + 1
        elif ef < sf:
            ef = sf
        frame_pairs.append([sf, ef])

    for idx in range(1, len(frame_pairs)):
        prev_sf, prev_ef = frame_pairs[idx - 1]
        sf, ef = frame_pairs[idx]
        if sf < prev_ef:
            if prev_ef - prev_sf >= 2:
                prev_ef -= 1
                frame_pairs[idx - 1][1] = prev_ef
            if sf < prev_ef:
                sf = prev_ef
            if ef < sf:
                ef = sf + 1 if orig_positive[idx] else sf
            frame_pairs[idx][0] = sf
            frame_pairs[idx][1] = ef

    for cue, (sf, ef) in zip(drafts, frame_pairs):
        cue.start_sample = _frame_to_sample(sf, sample_rate, fps)
        cue.end_sample = max(cue.start_sample, _frame_to_sample(ef, sample_rate, fps))


# ---------------------------------------------------------------------------
# Public builder and formatters
# ---------------------------------------------------------------------------


def build_subtitles(
    cues: Sequence[timing_mod.TimingCue],
    *,
    take_id: str = "",
    reading_id: str = "",
    sample_rate: int | None = None,
    style: str = DEFAULT_STYLE,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_lines: int = DEFAULT_MAX_LINES,
    min_duration: float = DEFAULT_MIN_DURATION,
    max_duration: float = DEFAULT_MAX_DURATION,
    min_gap: float = DEFAULT_MIN_GAP,
    words_per_cue: int = DEFAULT_WORDS_PER_CUE,
    speakers: bool = False,
    include_cues: bool = False,
    fps: str | int | float | Fraction | None = None,
    fmt: str = DEFAULT_FORMAT,
) -> dict[str, Any]:
    """Build a versioned ``fari.subtitles/1`` document from ``TimingCue`` rows."""
    _validate_options(
        style=style,
        fmt=fmt,
        max_chars=max_chars,
        max_lines=max_lines,
        min_duration=min_duration,
        max_duration=max_duration,
        min_gap=min_gap,
        words_per_cue=words_per_cue,
    )
    fps_frac = parse_fps(fps)
    eff_sr = (
        int(sample_rate)
        if sample_rate is not None
        else (cues[0].sample_rate if cues else 24000)
    )
    if eff_sr <= 0:
        raise errors.FariError(errors.INVALID_REQUEST, f"sample_rate must be positive, got {eff_sr!r}")

    notices: list[str] = []
    if style == "karaoke" and fmt == "srt":
        notices.append(_SRT_KARAOKE_NOTICE)

    tokens, non_speech_records = _prepare_stream(
        cues,
        sample_rate=eff_sr,
        include_cues=include_cues,
    )

    if style == "word":
        drafts = _group_words(tokens, words_per_cue=words_per_cue)
    else:
        # Both "phrase" and "karaoke" share the same natural phrase grouping.
        drafts = _group_phrases(
            tokens,
            sample_rate=eff_sr,
            max_chars=max_chars,
            max_lines=max_lines,
            min_duration=min_duration,
            max_duration=max_duration,
            speakers=speakers,
            fmt=fmt,
        )

    _enforce_timing_constraints(
        drafts,
        sample_rate=eff_sr,
        min_duration=min_duration,
        min_gap=min_gap,
    )
    if fps_frac is not None:
        _quantize_drafts_to_fps(drafts, sample_rate=eff_sr, fps=fps_frac)

    source_counts: dict[str, int] = {}
    any_estimated = False
    cue_dicts: list[dict[str, Any]] = []

    for idx, draft in enumerate(drafts, start=1):
        prefix = _speaker_prefix(draft.speaker, speakers=speakers, fmt=fmt)
        display_words = [t.display for t in draft.tokens]
        lines = wrap_lines(
            display_words,
            max_chars=max_chars,
            max_lines=max_lines,
            prefix=prefix,
        )
        cue_sources: set[str] = set()
        cue_estimated = False
        word_entries: list[dict[str, Any]] = []
        w_cursor = draft.start_sample
        for tok in draft.tokens:
            source_counts[tok.source] = source_counts.get(tok.source, 0) + 1
            cue_sources.add(tok.source)
            if tok.estimated:
                cue_estimated = True
                any_estimated = True
            ws = max(w_cursor, min(draft.end_sample, tok.start_sample))
            we = max(ws, min(draft.end_sample, tok.end_sample))
            w_cursor = we
            word_entries.append(
                {
                    "display": tok.display,
                    "start_sample": ws,
                    "end_sample": we,
                    "start_seconds": _seconds(ws, eff_sr),
                    "end_seconds": _seconds(we, eff_sr),
                    "source": tok.source,
                    "estimated": tok.estimated,
                    **({"joined": True} if isinstance(tok.display, _Joined) and word_entries else {}),
                }
            )
        cue_dicts.append(
            {
                "index": idx,
                "start_sample": draft.start_sample,
                "end_sample": draft.end_sample,
                "start_seconds": _seconds(draft.start_sample, eff_sr),
                "end_seconds": _seconds(draft.end_sample, eff_sr),
                "text": "\n".join(lines),
                "lines": lines,
                "speaker": draft.speaker,
                "segment_id": draft.segment_id,
                "estimated": cue_estimated,
                "sources": sorted(cue_sources),
                "words": word_entries,
            }
        )

    fps_value: float | None = None
    if fps_frac is not None:
        fps_value = round(float(fps_frac), 6)

    return {
        "schema": SUBTITLES_SCHEMA,
        "take_id": take_id,
        "reading_id": reading_id,
        "sample_rate": eff_sr,
        "style": style,
        "fps": fps_value,
        "estimated": any_estimated,
        "sources": dict(sorted(source_counts.items())),
        "notices": notices,
        "non_speech_cues": non_speech_records,
        "cues": cue_dicts,
    }


def _strip_speaker_prefix(lines: Sequence[str], speaker: str) -> list[str]:
    if not lines or _is_narrator(speaker):
        return list(lines)
    prefix = f"{speaker}: "
    out = list(lines)
    if out[0].startswith(prefix):
        out[0] = out[0][len(prefix) :]
    return out


def _detect_speaker_prefix(lines: Sequence[str], speaker: str) -> str:
    if not lines or _is_narrator(speaker):
        return ""
    prefix = f"{speaker}: "
    return prefix if lines[0].startswith(prefix) else ""


def _cue_word_lines(
    cue: Mapping[str, Any],
    *,
    prefix: str = "",
) -> list[list[Mapping[str, Any]]]:
    words = cue.get("words") or ()
    lines = cue.get("lines") or ()
    if not words:
        return []
    if not lines or len(lines) <= 1:
        return [list(words)]
    groups: list[list[Mapping[str, Any]]] = []
    cursor = 0
    for line_idx, raw_line in enumerate(lines):
        line_text = str(raw_line)
        if line_idx == 0 and prefix and line_text.startswith(prefix):
            line_text = line_text[len(prefix) :]
        if line_idx == len(lines) - 1:
            groups.append(list(words[cursor:]))
            break
        length = len("".join(line_text.split()))
        end = cursor
        while end < len(words) and length > 0:
            length -= len("".join(str(words[end]["display"]).split()))
            end += 1
        groups.append(list(words[cursor:end]))
        cursor = end
    return [g for g in groups if g]


def format_srt(doc: Mapping[str, Any]) -> str:
    """Render a ``fari.subtitles/1`` document as SubRip (SRT)."""
    sr = int(doc["sample_rate"])
    blocks: list[str] = []
    for idx, cue in enumerate(doc.get("cues") or (), start=1):
        start_ts = _format_srt_ts(int(cue["start_sample"]), sr)
        end_ts = _format_srt_ts(int(cue["end_sample"]), sr)
        lines = [str(line) for line in (cue.get("lines") or ())]
        body = "\n".join(lines) if lines else str(cue.get("text", ""))
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{body}\n")
    return "\n".join(blocks)


def format_vtt(doc: Mapping[str, Any], *, speakers: bool = False) -> str:
    """Render a ``fari.subtitles/1`` document as WebVTT."""
    sr = int(doc["sample_rate"])
    style = str(doc.get("style") or DEFAULT_STYLE)
    cues = doc.get("cues") or ()
    if not cues:
        return "WEBVTT\n"
    blocks: list[str] = ["WEBVTT\n"]
    for cue in cues:
        start_s = int(cue["start_sample"])
        end_s = int(cue["end_sample"])
        start_ts = _format_vtt_ts(start_s, sr)
        end_ts = _format_vtt_ts(end_s, sr)
        speaker = str(cue.get("speaker") or "narrator")
        raw_lines = [str(line) for line in (cue.get("lines") or ())]
        prefix = _detect_speaker_prefix(raw_lines, speaker)
        clean_lines = _strip_speaker_prefix(raw_lines, speaker) if speakers else raw_lines

        if style == "karaoke" and len(cue.get("words") or ()) > 1:
            word_lines = _cue_word_lines(cue, prefix=prefix)
            cue_start_ms = _samples_to_unit(start_s, sr, 1000)
            cue_end_ms = _samples_to_unit(end_s, sr, 1000)
            prev_ms = cue_start_ms
            first_word = True
            rendered_lines: list[str] = []
            for wline in word_lines:
                parts: list[str] = []
                for w in wline:
                    w_text = _escape_vtt(str(w["display"]))
                    if parts and not w.get("joined"):
                        parts.append(" ")
                    if first_word:
                        parts.append(w_text)
                        first_word = False
                    else:
                        w_ms = _samples_to_unit(int(w["start_sample"]), sr, 1000)
                        if w_ms > prev_ms and w_ms < cue_end_ms:
                            parts.append(f"<{_format_ms_as_vtt_ts(w_ms)}>{w_text}")
                            prev_ms = w_ms
                        elif prev_ms + 1 < cue_end_ms:
                            next_ms = prev_ms + 1
                            parts.append(f"<{_format_ms_as_vtt_ts(next_ms)}>{w_text}")
                            prev_ms = next_ms
                        else:
                            parts.append(w_text)
                rendered_lines.append("".join(parts))
            body = "\n".join(rendered_lines)
        else:
            body_lines = [_escape_vtt(line) for line in clean_lines]
            body = "\n".join(body_lines) if body_lines else _escape_vtt(str(cue.get("text", "")))

        if speakers and not _is_narrator(speaker):
            body = f"<v {_escape_vtt(speaker)}>{body}</v>"
        blocks.append(f"{start_ts} --> {end_ts}\n{body}\n")
    return "\n".join(blocks)


def format_ass(doc: Mapping[str, Any], *, speakers: bool = False) -> str:
    """Render a ``fari.subtitles/1`` document as SubStation Alpha v4+ (ASS)."""
    sr = int(doc["sample_rate"])
    style = str(doc.get("style") or DEFAULT_STYLE)
    lines_out: list[str] = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            "Style: Default,DejaVu Sans,54,&H00FFFFFF,&H0000D7FF,&H00000000,"
            "&H80000000,0,0,0,0,100,100,0,0,1,3,1,2,80,80,60,1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for cue in doc.get("cues") or ():
        start_s = int(cue["start_sample"])
        end_s = int(cue["end_sample"])
        start_ts = _format_ass_ts(start_s, sr)
        end_ts = _format_ass_ts(end_s, sr)
        speaker = str(cue.get("speaker") or "narrator")
        name_field = _ass_field(speaker)
        raw_lines = [str(line) for line in (cue.get("lines") or ())]
        prefix = _detect_speaker_prefix(raw_lines, speaker)

        if style == "karaoke" and (cue.get("words") or ()):
            word_lines = _cue_word_lines(cue, prefix=prefix)
            cursor_cs = _samples_to_unit(start_s, sr, 100)
            rendered_lines: list[str] = []
            for line_idx, wline in enumerate(word_lines):
                parts: list[str] = []
                if line_idx == 0 and speakers and not _is_narrator(speaker):
                    parts.append(_ass_escape(f"{speaker}: "))
                for w_idx, w in enumerate(wline):
                    ws_cs = max(cursor_cs, _samples_to_unit(int(w["start_sample"]), sr, 100))
                    we_cs = max(ws_cs, _samples_to_unit(int(w["end_sample"]), sr, 100))
                    if ws_cs > cursor_cs:
                        parts.append(f"{{\\k{ws_cs - cursor_cs}}}")
                        cursor_cs = ws_cs
                    dur_cs = we_cs - ws_cs
                    escaped_word = _ass_escape(str(w["display"]))
                    sep = " " if w_idx + 1 < len(wline) and not wline[w_idx + 1].get("joined") else ""
                    parts.append(f"{{\\kf{dur_cs}}}{escaped_word}{sep}")
                    cursor_cs = we_cs
                rendered_lines.append("".join(parts))
            text_field = r"\N".join(rendered_lines)
        else:
            escaped_lines = [_ass_escape(line) for line in raw_lines]
            text_field = r"\N".join(escaped_lines) if escaped_lines else _ass_escape(str(cue.get("text", "")))

        lines_out.append(
            f"Dialogue: 0,{start_ts},{end_ts},Default,{name_field},0,0,0,,{text_field}"
        )
    return "\n".join(lines_out) + "\n"


def format_json(doc: Mapping[str, Any]) -> str:
    """Render a ``fari.subtitles/1`` document as formatted UTF-8 JSON."""
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def format_subtitles(
    doc: Mapping[str, Any],
    fmt: str,
    *,
    speakers: bool = False,
) -> str:
    """Format a ``fari.subtitles/1`` document into ``srt``, ``vtt``, ``ass``, or ``json``."""
    normalized = str(fmt).strip().lower()
    if normalized == "srt":
        return format_srt(doc)
    if normalized == "vtt":
        return format_vtt(doc, speakers=speakers)
    if normalized == "ass":
        return format_ass(doc, speakers=speakers)
    if normalized == "json":
        return format_json(doc)
    allowed = ", ".join(SUBTITLE_FORMATS)
    raise errors.FariError(
        errors.INVALID_REQUEST,
        f"unsupported subtitle format {fmt!r}; expected one of: {allowed}",
    )


def _write_text_atomic(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def export_subtitles(
    take_or_path: library.Take | Path | str,
    *,
    fmt: str | None = None,
    style: str = DEFAULT_STYLE,
    out: str | Path | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_lines: int = DEFAULT_MAX_LINES,
    min_duration: float = DEFAULT_MIN_DURATION,
    max_duration: float = DEFAULT_MAX_DURATION,
    min_gap: float = DEFAULT_MIN_GAP,
    words_per_cue: int = DEFAULT_WORDS_PER_CUE,
    speakers: bool = False,
    include_cues: bool = False,
    fps: str | int | float | Fraction | None = None,
    recompute_timing: bool = False,
    timing_method: str = "auto",
    cache_enabled: bool = True,
    force: bool = False,
    cwd: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compute or reuse ``timing.jsonl`` for a take, format subtitles, and optionally write ``--out``."""
    resolved_fmt = infer_format(fmt, out)
    _validate_options(
        style=style,
        fmt=resolved_fmt,
        max_chars=max_chars,
        max_lines=max_lines,
        min_duration=min_duration,
        max_duration=max_duration,
        min_gap=min_gap,
        words_per_cue=words_per_cue,
    )
    if timing_method not in timing_mod.TIMING_METHODS:
        allowed = ", ".join(timing_mod.TIMING_METHODS)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported timing method {timing_method!r}; expected one of: {allowed}",
        )
    fps_frac = parse_fps(fps)

    take = timing_mod._load_take_object(take_or_path)
    target_path: Path | None = None
    if out is not None and str(out) != "-":
        target_path = export_mod.resolve_output_path(take, resolved_fmt, out, cwd=cwd)
        if os.path.lexists(target_path) and not force:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"output file already exists: {target_path}; pass --force to overwrite",
            )

    timing_payload = timing_mod.compute_take_timing(
        take,
        method=timing_method,
        recompute=recompute_timing,
        cache_enabled=cache_enabled,
        environ=environ,
    )
    cues = [timing_mod.TimingCue.from_dict(item) for item in timing_payload["cues"]]
    sample_rate = int(timing_payload["sample_rate"])

    doc = build_subtitles(
        cues,
        take_id=take.id,
        reading_id=take.reading_id,
        sample_rate=sample_rate,
        style=style,
        max_chars=max_chars,
        max_lines=max_lines,
        min_duration=min_duration,
        max_duration=max_duration,
        min_gap=min_gap,
        words_per_cue=words_per_cue,
        speakers=speakers,
        include_cues=include_cues,
        fps=fps_frac,
        fmt=resolved_fmt,
    )
    content = format_subtitles(doc, resolved_fmt, speakers=speakers)

    written_bytes = len(content.encode("utf-8"))
    if target_path is not None:
        _write_text_atomic(target_path, content)
        written_bytes = target_path.stat().st_size

    return {
        "document": doc,
        "content": content,
        "format": resolved_fmt,
        "path": str(target_path) if target_path is not None else None,
        "bytes": written_bytes,
    }


__all__ = [
    "DEFAULT_FORMAT",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_MAX_LINES",
    "DEFAULT_MIN_DURATION",
    "DEFAULT_MAX_DURATION",
    "DEFAULT_MIN_GAP",
    "DEFAULT_STYLE",
    "DEFAULT_WORDS_PER_CUE",
    "SUBTITLES_SCHEMA",
    "SUBTITLE_FORMATS",
    "SUBTITLE_STYLES",
    "build_subtitles",
    "export_subtitles",
    "format_ass",
    "format_json",
    "format_srt",
    "format_subtitles",
    "format_vtt",
    "infer_format",
    "parse_fps",
    "wrap_lines",
]
