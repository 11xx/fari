"""Per-take word and point-cue timing schema, alignment chain, and take runner.

Coordinates are stored in authoritative integer samples (``start_sample``,
``end_sample``, ``sample_rate``) with derived float seconds rounded to six
decimal places. Timing artifacts use JSON Lines (``timing.jsonl``) with
``schema == "fari.timing/1"`` on every record.

Alignment fallback chain (highest fidelity first):
1. ``provider``: direct ElevenLabs character-level alignment (including
   multi-speaker ``voice_segments``), mapping dialect-escaped tags back to
   clean ``Segment.text`` words and point cues.
2. ``espeak_dtw``: model-free alignment against an ``espeak-ng`` reference
   synthesis (exact word events from ``libespeak-ng``) using CMVN MFCC +
   energy features and coarse-to-fine banded DTW in pure Python.
3. ``phonotope_pause``: speech/silence regions from ``phonotope`` energy pass
   when the executable is available on ``PATH``.
4. ``envelope_pause``: 20 ms peak-envelope pause detector mirroring
   ``gui/ui_layout.c``'s ``fari_align_passage_sentences``.
5. ``proportional``: character-proportional fallback inside the segment span.

Deterministic ``fixture:silence`` and ``fixture:tone`` routes emit exact
``fixture`` cues without invoking external tools or acoustic alignment.
"""

from __future__ import annotations

import array
import ctypes
import ctypes.util
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import breaks, cache, dialects, errors, export as export_mod, library, playback, script
from .protocol import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH

TIMING_SCHEMA = "fari.timing/1"
TIMING_FILENAME = "timing.jsonl"
ALIGNER_VERSION = "fari/timing-aligner-1"

TIMING_KINDS: tuple[str, ...] = ("word", "cue")
TIMING_SOURCES: tuple[str, ...] = (
    "provider",
    "espeak_dtw",
    "phonotope_pause",
    "envelope_pause",
    "proportional",
    "fixture",
)
TIMING_METHODS: tuple[str, ...] = ("auto", "espeak_dtw", "pause", "proportional")

_WORD_RE = re.compile(r"\S+")
_HAS_WORD_CHAR_RE = re.compile(r"\w")
_LEADING_PUNCT_RE = re.compile(r"^[^\w]+")
_TRAILING_PUNCT_RE = re.compile(r"[^\w]+$")
_BRACKET_TAG_RE = re.compile(r"\[([^\[\]\n]+)\]")
_LANG_SANITIZE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")

# Mapping from fari/Kokoro single-letter language codes to espeak-ng voices.
_ESPEAK_LANG_MAP: dict[str, str] = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr-fr",
    "i": "it",
    "p": "pt-br",
    "j": "ja",
    "z": "cmn",
    "h": "hi",
}

# Feature extraction parameters (16 kHz mono, 16 ms window, 10 ms hop).
_FEAT_SR = 16000
_FFT_SIZE = 256
_HOP_SAMPLES = 160
_NUM_MEL_BANDS = 20
_NUM_MFCCS = 12
_SILENCE_PEAK_AMP = 120
_MIN_DTW_CONFIDENCE = 0.25
_DTW_COARSE_LIMIT = 320
_DTW_FAST_RADIUS = 36
_DTW_DIST_SCALE = 5.5
_DTW_SILENCE_PENALTY = 3.5
_CLAUSE_PUNCT_CHARS = frozenset(",.;:!?\u2026" + breaks.ENDS + breaks.CLAUSE_ENDS)

# Envelope pause parameters mirroring gui/ui_layout.c.
_ENV_BIN_SECONDS = 0.020
_ENV_MIN_GAP_BINS = 3
_ENV_FLOOR = 0.012
_ENV_PEAK_RATIO = 0.08


def _seconds(sample: int, sample_rate: int) -> float:
    return round(int(sample) / int(sample_rate), 6)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


@dataclass(frozen=True)
class TimingCue:
    """One timed spoken word or non-speech point cue in integer samples."""

    kind: str
    display: str
    spoken: str
    start_sample: int
    end_sample: int
    sample_rate: int
    segment_id: str
    speaker: str
    source_span: tuple[int, int] | None
    source: str
    estimated: bool
    confidence: float | None = None
    language: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in TIMING_KINDS:
            raise ValueError(f"invalid timing kind: {self.kind!r}")
        if self.source not in TIMING_SOURCES:
            raise ValueError(f"invalid timing source: {self.source!r}")
        sr = _positive_int(self.sample_rate, "sample_rate")
        ss = _nonneg_int(self.start_sample, "start_sample")
        es = _nonneg_int(self.end_sample, "end_sample")
        if es < ss:
            raise ValueError(f"end_sample ({es}) must be >= start_sample ({ss})")
        if self.source_span is not None:
            sc, ec = self.source_span
            sc = _nonneg_int(sc, "source_span[0]")
            ec = _nonneg_int(ec, "source_span[1]")
            if ec < sc:
                raise ValueError(f"source_span end ({ec}) must be >= start ({sc})")
            object.__setattr__(self, "source_span", (sc, ec))
        object.__setattr__(self, "sample_rate", sr)
        object.__setattr__(self, "start_sample", ss)
        object.__setattr__(self, "end_sample", es)
        object.__setattr__(self, "estimated", bool(self.estimated))
        if self.confidence is not None:
            conf = float(self.confidence)
            if not math.isfinite(conf):
                raise ValueError(f"confidence must be finite, got {self.confidence!r}")
            object.__setattr__(self, "confidence", round(max(0.0, min(1.0, conf)), 4))

    @property
    def start_seconds(self) -> float:
        return _seconds(self.start_sample, self.sample_rate)

    @property
    def end_seconds(self) -> float:
        return _seconds(self.end_sample, self.sample_rate)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TIMING_SCHEMA,
            "kind": self.kind,
            "display": self.display,
            "spoken": self.spoken,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "sample_rate": self.sample_rate,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "segment_id": self.segment_id,
            "speaker": self.speaker,
            "source_span": (
                [self.source_span[0], self.source_span[1]]
                if self.source_span is not None
                else None
            ),
            "source": self.source,
            "estimated": self.estimated,
            "confidence": self.confidence,
            "language": self.language,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TimingCue:
        schema = data.get("schema")
        if schema != TIMING_SCHEMA:
            raise ValueError(f"unsupported timing schema: {schema!r}")
        raw_span = data.get("source_span")
        if raw_span is None:
            span = None
        elif isinstance(raw_span, (list, tuple)) and len(raw_span) == 2:
            span = (
                _nonneg_int(raw_span[0], "source_span[0]"),
                _nonneg_int(raw_span[1], "source_span[1]"),
            )
        else:
            raise ValueError(f"invalid source_span: {raw_span!r}")
        estimated = data.get("estimated")
        if not isinstance(estimated, bool):
            raise ValueError(f"estimated must be a bool, got {estimated!r}")
        raw_conf = data.get("confidence")
        conf = None if raw_conf is None else float(raw_conf)
        if isinstance(raw_conf, bool):
            raise ValueError(f"confidence must be a number or null, got {raw_conf!r}")
        raw_lang = data.get("language")
        lang = None if raw_lang is None else str(raw_lang)
        return cls(
            kind=str(data.get("kind", "")),
            display=str(data.get("display", "")),
            spoken=str(data.get("spoken", "")),
            start_sample=_nonneg_int(data.get("start_sample"), "start_sample"),
            end_sample=_nonneg_int(data.get("end_sample"), "end_sample"),
            sample_rate=_positive_int(data.get("sample_rate"), "sample_rate"),
            segment_id=str(data.get("segment_id", "")),
            speaker=str(data.get("speaker", "narrator")),
            source_span=span,
            source=str(data.get("source", "")),
            estimated=estimated,
            confidence=conf,
            language=lang,
        )

    def shifted(
        self,
        offset_samples: int,
        *,
        min_sample: int | None = None,
        max_sample: int | None = None,
        segment_id: str | None = None,
        speaker: str | None = None,
    ) -> TimingCue:
        ss = self.start_sample + int(offset_samples)
        es = self.end_sample + int(offset_samples)
        if min_sample is not None:
            ss = max(min_sample, ss)
            es = max(ss, es)
        if max_sample is not None:
            es = min(max_sample, es)
            ss = min(ss, es)
        return TimingCue(
            kind=self.kind,
            display=self.display,
            spoken=self.spoken,
            start_sample=max(0, ss),
            end_sample=max(max(0, ss), es),
            sample_rate=self.sample_rate,
            segment_id=self.segment_id if segment_id is None else segment_id,
            speaker=self.speaker if speaker is None else speaker,
            source_span=self.source_span,
            source=self.source,
            estimated=self.estimated,
            confidence=self.confidence,
            language=self.language,
        )


def write_timing(path: Path, cues: Sequence[TimingCue]) -> None:
    """Write ``timing.jsonl`` atomically."""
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
            for cue in cues:
                handle.write(json.dumps(cue.to_dict(), ensure_ascii=False) + "\n")
            handle.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def read_timing(path: Path) -> list[TimingCue]:
    """Read ``timing.jsonl`` into ordered ``TimingCue`` records."""
    cues: list[TimingCue] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, Mapping):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            cues.append(TimingCue.from_dict(item))
    return cues


# ---------------------------------------------------------------------------
# Tokenization, lexicon handling, and point-cue projection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _WordToken:
    display: str
    spoken: str
    source_span: tuple[int, int]


def _normalize_lexicon(
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None,
) -> dict[str, str]:
    if not lexicon:
        return {}
    items = lexicon.items() if isinstance(lexicon, Mapping) else lexicon
    out: dict[str, str] = {}
    for raw_word, raw_respelling in items:
        word = " ".join(str(raw_word).split()).strip()
        respelling = " ".join(str(raw_respelling).split()).strip()
        if word and respelling:
            out[word.lower()] = respelling
    return out


def _strip_outer_punct(token: str) -> str:
    cleaned = _LEADING_PUNCT_RE.sub("", token)
    cleaned = _TRAILING_PUNCT_RE.sub("", cleaned)
    return cleaned or token


def tokenize_display_words(
    text: str,
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
) -> list[_WordToken]:
    """Extract ordered display words from ``text`` with optional lexicon respellings."""
    if not text or not text.strip():
        return []
    lex = _normalize_lexicon(lexicon)
    tokens: list[_WordToken] = []
    pieces = (
        (match.start() + start, match.group(0)[start:end])
        for match in _WORD_RE.finditer(text)
        for start, end in breaks.units(match.group(0))
    )
    for at, raw in pieces:
        if not _HAS_WORD_CHAR_RE.search(raw):
            continue
        bare = _strip_outer_punct(raw)
        spoken = lex.get(bare.lower(), bare)
        tokens.append(
            _WordToken(
                display=raw,
                spoken=spoken,
                source_span=(at, at + len(raw)),
            )
        )
    return tokens


def _cue_anchor_sample(
    cue: script.PointCue,
    word_cues: Sequence[TimingCue],
    seg_start: int,
    seg_end: int,
) -> int:
    if not word_cues:
        return seg_start
    offset = int(cue.at)
    # Place the cue at the end of the last word finishing at or before offset,
    # or at the start of the first word beginning after offset.
    prev_end: int | None = None
    for wc in word_cues:
        if wc.source_span is None:
            continue
        sc, ec = wc.source_span
        if offset <= sc:
            return wc.start_sample if prev_end is None else max(prev_end, min(wc.start_sample, seg_end))
        if sc < offset < ec:
            return wc.end_sample
        prev_end = wc.end_sample
    return seg_end if prev_end is None else max(seg_start, min(seg_end, prev_end))


def _insert_point_cues(
    segment: script.Segment,
    word_cues: Sequence[TimingCue],
    *,
    seg_start: int,
    seg_end: int,
    sample_rate: int,
    source: str,
    estimated: bool,
    confidence: float | None,
    language: str | None,
    existing_cue_names: set[str] | None = None,
) -> list[TimingCue]:
    if not segment.cues:
        return list(word_cues)
    emitted: list[TimingCue] = list(word_cues)
    skip = existing_cue_names or set()
    point_records: list[TimingCue] = []
    for pc in segment.cues:
        cue_name = pc.cue.strip().lower()
        if not cue_name or cue_name in skip:
            continue
        anchor = _cue_anchor_sample(pc, word_cues, seg_start, seg_end)
        point_records.append(
            TimingCue(
                kind="cue",
                display=f"{{{cue_name}}}",
                spoken=cue_name,
                start_sample=anchor,
                end_sample=anchor,
                sample_rate=sample_rate,
                segment_id=segment.id,
                speaker=segment.speaker,
                source_span=None,
                source=source,
                estimated=estimated,
                confidence=confidence,
                language=language,
            )
        )
    if not point_records:
        return emitted
    combined = emitted + point_records
    combined.sort(key=lambda c: (c.start_sample, 0 if c.kind == "cue" else 1, c.end_sample))
    return combined


def _clamp_monotonic_spans(
    spans: Sequence[tuple[int, int]],
    start_sample: int,
    end_sample: int,
) -> list[tuple[int, int]]:
    if not spans:
        return []
    lo = max(0, int(start_sample))
    hi = max(lo, int(end_sample))
    out: list[tuple[int, int]] = []
    cursor = lo
    for raw_s, raw_e in spans:
        ss = max(cursor, min(hi, int(raw_s)))
        es = max(ss, min(hi, int(raw_e)))
        out.append((ss, es))
        cursor = es
    return out


def join_words(cues: Sequence[TimingCue]) -> str:
    """Return the words of ``cues`` as a line, without a space where the source has none."""
    line = ""
    for before, cue in zip([None, *cues], cues):
        line += ("" if before is None or adjoins(before, cue) else " ") + cue.display
    return line


def adjoins(before: TimingCue, after: TimingCue) -> bool:
    """Whether ``after`` follows ``before`` directly in the text of one segment."""
    return (
        before.segment_id == after.segment_id
        and before.source_span is not None
        and after.source_span is not None
        and before.source_span[1] == after.source_span[0]
    )


# ---------------------------------------------------------------------------
# Language mapping
# ---------------------------------------------------------------------------


def resolve_espeak_voice(lang: str | None) -> str:
    """Map fari/Kokoro language codes or BCP-47 tags to an ``espeak-ng`` voice."""
    raw = (lang or "").strip().lower()
    if not raw:
        return "en-us"
    if raw in _ESPEAK_LANG_MAP:
        return _ESPEAK_LANG_MAP[raw]
    normalized = raw.replace("_", "-")
    if normalized in _ESPEAK_LANG_MAP:
        return _ESPEAK_LANG_MAP[normalized]
    if _LANG_SANITIZE_RE.match(normalized):
        return normalized
    return "en-us"


# ---------------------------------------------------------------------------
# Step 1: ElevenLabs character-level alignment (provider)
# ---------------------------------------------------------------------------


def _extract_track_words_and_tags(
    characters: Sequence[str],
    starts: Sequence[float],
    ends: Sequence[float],
    *,
    char_offset: int = 0,
    char_end: int | None = None,
) -> tuple[list[tuple[str, float, float]], list[tuple[str, float, float]]]:
    """Split aligned characters into ``(words, bracket_tags)`` with seconds bounds."""
    n = min(len(characters), len(starts), len(ends))
    lo = max(0, int(char_offset))
    hi = n if char_end is None else max(lo, min(n, int(char_end)))
    words: list[tuple[str, float, float]] = []
    tags: list[tuple[str, float, float]] = []

    idx = lo
    while idx < hi:
        ch = characters[idx]
        if ch == "[":
            tag_start = float(starts[idx])
            close = idx + 1
            while close < hi and characters[close] != "]":
                close += 1
            if close < hi and characters[close] == "]":
                tag_text = "".join(characters[idx + 1 : close]).strip().lower()
                tag_end = max(tag_start, float(ends[close]))
                tags.append((tag_text, tag_start, tag_end))
                idx = close + 1
                continue
        if ch.isspace():
            idx += 1
            continue
        tok_start_idx = idx
        tok_chars: list[str] = []
        while idx < hi and not characters[idx].isspace() and characters[idx] != "[":
            tok_chars.append(characters[idx])
            idx += 1
        token = "".join(tok_chars)
        for first, last in breaks.units(token) if len(token) == idx - tok_start_idx else [(0, len(token))]:
            if not _HAS_WORD_CHAR_RE.search(token[first:last]):
                continue
            t0 = float(starts[tok_start_idx + first])
            t1 = max(t0, float(ends[idx - 1 if last == len(token) else tok_start_idx + last - 1]))
            words.append((token[first:last], t0, t1))
    return words, tags


def _normalize_match_word(word: str) -> str:
    bare = _strip_outer_punct(word).lower()
    return "".join(ch for ch in bare if ch.isalnum())


def _map_aligned_words_to_display(
    display_tokens: Sequence[_WordToken],
    aligned_words: Sequence[tuple[str, float, float]],
    *,
    seg_start_s: float,
    seg_end_s: float,
) -> list[tuple[float, float]]:
    """Project aligned ``(text, t0, t1)`` words onto ``display_tokens``."""
    m = len(display_tokens)
    k = len(aligned_words)
    if m == 0:
        return []
    if k == 0:
        weights = [max(1, len(tok.spoken)) for tok in display_tokens]
        total_w = sum(weights)
        span_s = max(0.0, seg_end_s - seg_start_s)
        acc = 0
        cursor = seg_start_s
        out: list[tuple[float, float]] = []
        for idx, w in enumerate(weights):
            acc += w
            end = seg_end_s if idx == m - 1 else seg_start_s + span_s * (acc / total_w)
            out.append((cursor, max(cursor, end)))
            cursor = max(cursor, end)
        return out
    if m == k:
        return [(max(seg_start_s, t0), max(seg_start_s, t1)) for _, t0, t1 in aligned_words]

    # Sequence alignment handles dialect-escaped tokens ("<" -> "less than") and
    # normalized_alignment expansions ("42" -> "forty two").
    disp_keys = [_normalize_match_word(t.display) for t in display_tokens]
    aln_keys = [_normalize_match_word(w[0]) for w in aligned_words]
    matcher = difflib.SequenceMatcher(a=disp_keys, b=aln_keys, autojunk=False)
    assigned: list[tuple[float, float] | None] = [None] * m
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                _, t0, t1 = aligned_words[j1 + offset]
                assigned[i1 + offset] = (max(seg_start_s, t0), max(seg_start_s, t1))
        elif tag == "replace" and i2 > i1 and j2 > j1:
            span_t0 = max(seg_start_s, aligned_words[j1][1])
            span_t1 = max(span_t0, aligned_words[j2 - 1][2])
            count = i2 - i1
            weights = [max(1, len(display_tokens[i1 + offset].spoken)) for offset in range(count)]
            total_w = sum(weights)
            acc = 0
            cur = span_t0
            for offset, w in enumerate(weights):
                acc += w
                end = span_t1 if offset == count - 1 else span_t0 + (span_t1 - span_t0) * (acc / total_w)
                assigned[i1 + offset] = (cur, max(cur, end))
                cur = max(cur, end)

    # Interpolate any unmatched display tokens between anchored neighbors.
    idx = 0
    while idx < m:
        if assigned[idx] is not None:
            idx += 1
            continue
        run_start = idx
        while idx < m and assigned[idx] is None:
            idx += 1
        run_end = idx
        left_t = assigned[run_start - 1][1] if run_start > 0 and assigned[run_start - 1] is not None else seg_start_s
        right_t = assigned[run_end][0] if run_end < m and assigned[run_end] is not None else seg_end_s
        right_t = max(left_t, right_t)
        count = run_end - run_start
        weights = [max(1, len(display_tokens[run_start + off].spoken)) for off in range(count)]
        total_w = sum(weights)
        acc = 0
        cur = left_t
        for off, w in enumerate(weights):
            acc += w
            end = right_t if off == count - 1 else left_t + (right_t - left_t) * (acc / total_w)
            assigned[run_start + off] = (cur, max(cur, end))
            cur = max(cur, end)
    return [pair if pair is not None else (seg_start_s, seg_start_s) for pair in assigned]


def _tag_to_cue_name(tag_text: str, inverse_syntax: Mapping[str, str]) -> str | None:
    needle = tag_text.strip().lower()
    if not needle:
        return None
    if needle in inverse_syntax:
        return inverse_syntax[needle]
    wrapped = f"[{needle}]"
    if wrapped in inverse_syntax:
        return inverse_syntax[wrapped]
    if needle in script.KNOWN_CUES:
        return needle
    return None


def _align_one_elevenlabs_segment(
    segment: script.Segment,
    characters: Sequence[str],
    starts: Sequence[float],
    ends: Sequence[float],
    *,
    char_start: int,
    char_end: int,
    sample_rate: int,
    seg_start_sample: int,
    seg_end_sample: int,
    base_offset_samples: int,
    route: str,
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None,
    language: str | None,
) -> list[TimingCue]:
    dialect = dialects.dialect_for_route(route or "elevenlabs:eleven-v4")
    inverse_syntax = {v.strip().lower(): k for k, v in dialect.cue_syntax_map().items()}
    delivery_lower = " ".join(segment.style.split()).strip().lower()
    lang_tag = language or resolve_espeak_voice(segment.lang)

    aligned_words, aligned_tags = _extract_track_words_and_tags(
        characters,
        starts,
        ends,
        char_offset=char_start,
        char_end=char_end,
    )
    seg_start_s = max(0.0, (seg_start_sample - base_offset_samples) / sample_rate)
    seg_end_s = max(seg_start_s, (seg_end_sample - base_offset_samples) / sample_rate)
    display_tokens = tokenize_display_words(segment.text, lexicon=lexicon)
    word_times = _map_aligned_words_to_display(
        display_tokens,
        aligned_words,
        seg_start_s=seg_start_s,
        seg_end_s=seg_end_s,
    )
    raw_spans = [
        (
            base_offset_samples + int(round(t0 * sample_rate)),
            base_offset_samples + int(round(t1 * sample_rate)),
        )
        for t0, t1 in word_times
    ]
    clamped_spans = _clamp_monotonic_spans(raw_spans, seg_start_sample, seg_end_sample)

    word_cues = [
        TimingCue(
            kind="word",
            display=tok.display,
            spoken=tok.spoken,
            start_sample=ss,
            end_sample=es,
            sample_rate=sample_rate,
            segment_id=segment.id,
            speaker=segment.speaker,
            source_span=tok.source_span,
            source="provider",
            estimated=False,
            confidence=1.0,
            language=lang_tag,
        )
        for tok, (ss, es) in zip(display_tokens, clamped_spans)
    ]

    cue_names_present = {pc.cue.strip().lower() for pc in segment.cues}
    emitted_cue_names: set[str] = set()
    tag_cues: list[TimingCue] = []
    for idx, (tag_text, t0, t1) in enumerate(aligned_tags):
        if idx == 0 and delivery_lower and tag_text == delivery_lower:
            continue
        cue_name = _tag_to_cue_name(tag_text, inverse_syntax)
        if cue_name is None:
            if tag_text in cue_names_present:
                cue_name = tag_text
            else:
                continue
        ss = max(
            seg_start_sample,
            min(seg_end_sample, base_offset_samples + int(round(t0 * sample_rate))),
        )
        es = max(
            ss,
            min(seg_end_sample, base_offset_samples + int(round(t1 * sample_rate))),
        )
        emitted_cue_names.add(cue_name)
        tag_cues.append(
            TimingCue(
                kind="cue",
                display=f"{{{cue_name}}}",
                spoken=cue_name,
                start_sample=ss,
                end_sample=es,
                sample_rate=sample_rate,
                segment_id=segment.id,
                speaker=segment.speaker,
                source_span=None,
                source="provider",
                estimated=False,
                confidence=1.0,
                language=lang_tag,
            )
        )

    combined = _insert_point_cues(
        segment,
        word_cues,
        seg_start=seg_start_sample,
        seg_end=seg_end_sample,
        sample_rate=sample_rate,
        source="provider",
        estimated=False,
        confidence=1.0,
        language=lang_tag,
        existing_cue_names=emitted_cue_names,
    )
    if tag_cues:
        combined.extend(tag_cues)
        combined.sort(key=lambda c: (c.start_sample, 0 if c.kind == "cue" else 1, c.end_sample))
    return combined


def align_elevenlabs_alignment(
    segments: Sequence[script.Segment],
    alignment_payload: Mapping[str, Any],
    sample_rate: int,
    *,
    start_sample: int = 0,
    end_sample: int | None = None,
    route: str = "elevenlabs:eleven-v4",
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    language: str | None = None,
) -> list[TimingCue]:
    """Convert an ElevenLabs ``with-timestamps`` payload into ``TimingCue`` rows.

    Handles both single-speaker ``alignment`` (falling back to
    ``normalized_alignment``) and multi-speaker dialogue payloads carrying
    ``voice_segments`` indexed by ``dialogue_input_index``.
    """
    non_empty = [seg for seg in segments if seg.text and seg.text.strip()]
    if not non_empty:
        return []
    track = alignment_payload.get("alignment")
    if not isinstance(track, Mapping) or not track.get("characters"):
        track = alignment_payload.get("normalized_alignment")
    if not isinstance(track, Mapping):
        return []
    chars = track.get("characters")
    starts = track.get("character_start_times_seconds")
    ends = track.get("character_end_times_seconds")
    if not (isinstance(chars, list) and isinstance(starts, list) and isinstance(ends, list)):
        return []
    n = min(len(chars), len(starts), len(ends))
    if n <= 0:
        return []
    chars_s = [str(chars[i]) for i in range(n)]
    starts_f = [float(starts[i]) for i in range(n)]
    ends_f = [float(ends[i]) for i in range(n)]

    total_end = (
        end_sample
        if end_sample is not None
        else start_sample + int(round(max(ends_f) * sample_rate))
    )
    total_end = max(start_sample, int(total_end))

    voice_segments = alignment_payload.get("voice_segments")
    if len(non_empty) >= 2 and isinstance(voice_segments, list) and voice_segments:
        by_input: dict[int, list[Mapping[str, Any]]] = {}
        for vs in voice_segments:
            if not isinstance(vs, Mapping):
                continue
            raw_idx = vs.get("dialogue_input_index")
            if isinstance(raw_idx, bool) or raw_idx is None:
                continue
            idx = int(raw_idx)
            if 0 <= idx < len(non_empty):
                by_input.setdefault(idx, []).append(vs)
        if by_input:
            out: list[TimingCue] = []
            for idx, seg in enumerate(non_empty):
                entries = by_input.get(idx)
                if not entries:
                    continue
                c0 = max(0, min(n, min(int(e.get("character_start_index", 0)) for e in entries)))
                c1 = max(c0, min(n, max(int(e.get("character_end_index", n)) for e in entries)))
                t0 = min(float(e.get("start_time_seconds", 0.0)) for e in entries)
                t1 = max(t0, max(float(e.get("end_time_seconds", 0.0)) for e in entries))
                seg_s = max(start_sample, min(total_end, start_sample + int(round(t0 * sample_rate))))
                seg_e = max(seg_s, min(total_end, start_sample + int(round(t1 * sample_rate))))
                out.extend(
                    _align_one_elevenlabs_segment(
                        seg,
                        chars_s,
                        starts_f,
                        ends_f,
                        char_start=c0,
                        char_end=c1,
                        sample_rate=sample_rate,
                        seg_start_sample=seg_s,
                        seg_end_sample=seg_e,
                        base_offset_samples=start_sample,
                        route=seg.route or route,
                        lexicon=lexicon,
                        language=language,
                    )
                )
            return out

    if len(non_empty) == 1:
        seg = non_empty[0]
        return _align_one_elevenlabs_segment(
            seg,
            chars_s,
            starts_f,
            ends_f,
            char_start=0,
            char_end=n,
            sample_rate=sample_rate,
            seg_start_sample=start_sample,
            seg_end_sample=total_end,
            base_offset_samples=start_sample,
            route=seg.route or route,
            lexicon=lexicon,
            language=language,
        )

    # Multi-segment fallback without voice_segments: align combined word stream
    # and split back to constituent segments.
    aligned_words, _ = _extract_track_words_and_tags(chars_s, starts_f, ends_f)
    seg_tokens = [tokenize_display_words(seg.text, lexicon=lexicon) for seg in non_empty]
    flat_tokens = [tok for toks in seg_tokens for tok in toks]
    seg_start_s = 0.0
    seg_end_s = max(0.0, (total_end - start_sample) / sample_rate)
    times = _map_aligned_words_to_display(
        flat_tokens,
        aligned_words,
        seg_start_s=seg_start_s,
        seg_end_s=seg_end_s,
    )
    clamped = _clamp_monotonic_spans(
        [
            (
                start_sample + int(round(t0 * sample_rate)),
                start_sample + int(round(t1 * sample_rate)),
            )
            for t0, t1 in times
        ],
        start_sample,
        total_end,
    )
    out = []
    pos = 0
    for seg, toks in zip(non_empty, seg_tokens):
        lang_tag = language or resolve_espeak_voice(seg.lang)
        seg_word_cues: list[TimingCue] = []
        for tok in toks:
            ss, es = clamped[pos]
            pos += 1
            seg_word_cues.append(
                TimingCue(
                    kind="word",
                    display=tok.display,
                    spoken=tok.spoken,
                    start_sample=ss,
                    end_sample=es,
                    sample_rate=sample_rate,
                    segment_id=seg.id,
                    speaker=seg.speaker,
                    source_span=tok.source_span,
                    source="provider",
                    estimated=False,
                    confidence=1.0,
                    language=lang_tag,
                )
            )
        seg_s = seg_word_cues[0].start_sample if seg_word_cues else start_sample
        seg_e = seg_word_cues[-1].end_sample if seg_word_cues else total_end
        out.extend(
            _insert_point_cues(
                seg,
                seg_word_cues,
                seg_start=seg_s,
                seg_end=seg_e,
                sample_rate=sample_rate,
                source="provider",
                estimated=False,
                confidence=1.0,
                language=lang_tag,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Pure-Python PCM helpers, FFT, MFCC features, and FastDTW
# ---------------------------------------------------------------------------


def _pcm_to_samples(pcm: bytes) -> array.array:
    usable = len(pcm) - (len(pcm) % SAMPLE_WIDTH)
    arr = array.array("h")
    arr.frombytes(pcm[:usable])
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def _pcm_peak_amp(samples: array.array) -> int:
    if not samples:
        return 0
    hi = max(samples)
    lo = min(samples)
    return max(abs(hi), abs(lo))


def _resample_to_rate(samples: array.array, src_rate: int, dst_rate: int) -> list[float]:
    n = len(samples)
    if n == 0:
        return []
    scale = 1.0 / 32768.0
    if src_rate == dst_rate:
        return [s * scale for s in samples]
    ratio = src_rate / dst_rate
    out_len = max(1, int(round(n * dst_rate / src_rate)))
    out = [0.0] * out_len
    last = n - 1
    for i in range(out_len):
        pos = i * ratio
        idx = int(pos)
        if idx >= last:
            out[i] = samples[last] * scale
        else:
            frac = pos - idx
            out[i] = (samples[idx] * (1.0 - frac) + samples[idx + 1] * frac) * scale
    return out


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _init_fft_tables(size: int) -> tuple[list[int], list[float], list[float]]:
    bits = int(math.log2(size))
    bitrev = [0] * size
    for i in range(size):
        rev = 0
        x = i
        for _ in range(bits):
            rev = (rev << 1) | (x & 1)
            x >>= 1
        bitrev[i] = rev
    half = size // 2
    cos_tab = [math.cos(-2.0 * math.pi * k / size) for k in range(half)]
    sin_tab = [math.sin(-2.0 * math.pi * k / size) for k in range(half)]
    return bitrev, cos_tab, sin_tab


_FFT_BITREV, _FFT_COS, _FFT_SIN = _init_fft_tables(_FFT_SIZE)
_HAMMING = [
    0.54 - 0.46 * math.cos(2.0 * math.pi * i / (_FFT_SIZE - 1))
    for i in range(_FFT_SIZE)
]


def _init_mel_and_dct() -> tuple[list[list[tuple[int, float]]], list[list[float]]]:
    low_mel = _hz_to_mel(80.0)
    high_mel = _hz_to_mel(7600.0)
    mel_pts = [
        low_mel + (high_mel - low_mel) * i / (_NUM_MEL_BANDS + 1)
        for i in range(_NUM_MEL_BANDS + 2)
    ]
    hz_pts = [_mel_to_hz(m) for m in mel_pts]
    bins = [min(_FFT_SIZE // 2, int(math.floor((_FFT_SIZE + 1) * hz / _FEAT_SR))) for hz in hz_pts]
    filters: list[list[tuple[int, float]]] = []
    for m in range(1, _NUM_MEL_BANDS + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center <= left:
            center = min(_FFT_SIZE // 2, left + 1)
        if right <= center:
            right = min(_FFT_SIZE // 2, center + 1)
        weights: list[tuple[int, float]] = []
        for k in range(left, center):
            w = (k - left) / (center - left)
            if w > 0.0:
                weights.append((k, w))
        for k in range(center, right):
            w = (right - k) / (right - center)
            if w > 0.0:
                weights.append((k, w))
        filters.append(weights)
    # Type-II DCT matrix for C1..C12 (skipping C0 which tracks raw loudness).
    dct = [
        [
            math.cos(math.pi * c * (m + 0.5) / _NUM_MEL_BANDS)
            for m in range(_NUM_MEL_BANDS)
        ]
        for c in range(1, _NUM_MFCCS + 1)
    ]
    return filters, dct


_MEL_FILTERS, _DCT_MATRIX = _init_mel_and_dct()


def _extract_features(samples_16k: Sequence[float]) -> tuple[list[list[float]], list[bool]]:
    """Extract utterance-CMVN MFCC + energy + delta-energy frames at 10 ms hop."""
    n = len(samples_16k)
    if n == 0:
        return [], []
    # Pre-emphasis sharpens formants and consonants relative to low-frequency tilt.
    pre = [samples_16k[0]]
    pre.extend(samples_16k[i] - 0.97 * samples_16k[i - 1] for i in range(1, n))

    if n <= _FFT_SIZE:
        num_frames = 1
    else:
        num_frames = 1 + (n - _FFT_SIZE) // _HOP_SAMPLES
        if (num_frames - 1) * _HOP_SAMPLES + _FFT_SIZE < n:
            num_frames += 1

    half_bins = _FFT_SIZE // 2 + 1
    raw_vecs: list[list[float]] = []
    raw_log_e: list[float] = []
    re_buf = [0.0] * _FFT_SIZE
    im_buf = [0.0] * _FFT_SIZE
    bitrev = _FFT_BITREV
    cos_tab = _FFT_COS
    sin_tab = _FFT_SIN
    hamming = _HAMMING
    size = _FFT_SIZE
    eps = 1e-10

    for f_idx in range(num_frames):
        offset = f_idx * _HOP_SAMPLES
        energy = 0.0
        for i in range(size):
            pos = offset + i
            val = pre[pos] if pos < n else 0.0
            energy += val * val
            re_buf[bitrev[i]] = val * hamming[i]
            im_buf[bitrev[i]] = 0.0

        # Iterative radix-2 Cooley-Tukey FFT.
        step = 2
        while step <= size:
            half = step // 2
            stride = size // step
            for group in range(0, size, step):
                for j in range(half):
                    tw_idx = j * stride
                    wr = cos_tab[tw_idx]
                    wi = sin_tab[tw_idx]
                    u = group + j
                    v = u + half
                    tr = wr * re_buf[v] - wi * im_buf[v]
                    ti = wr * im_buf[v] + wi * re_buf[v]
                    re_buf[v] = re_buf[u] - tr
                    im_buf[v] = im_buf[u] - ti
                    re_buf[u] += tr
                    im_buf[u] += ti
            step <<= 1

        power = [re_buf[k] * re_buf[k] + im_buf[k] * im_buf[k] for k in range(half_bins)]
        mel_logs = [
            math.log(max(eps, sum(power[k] * w for k, w in filt)))
            for filt in _MEL_FILTERS
        ]
        log_e = math.log(max(eps, energy / size))
        raw_log_e.append(log_e)
        vec = [
            sum(mel_logs[m] * row[m] for m in range(_NUM_MEL_BANDS))
            for row in _DCT_MATRIX
        ]
        vec.append(log_e)
        raw_vecs.append(vec)

    # Append simple delta log-energy (dimension 14) to anchor stop releases and onsets.
    for f_idx in range(num_frames):
        prev_e = raw_log_e[f_idx - 1] if f_idx > 0 else raw_log_e[f_idx]
        next_e = raw_log_e[f_idx + 1] if f_idx + 1 < num_frames else raw_log_e[f_idx]
        raw_vecs[f_idx].append(0.5 * (next_e - prev_e))

    # Silence/speech mask based on pre-emphasized log-RMS (~32 dB below peak).
    max_e = max(raw_log_e)
    voiced = [e > max_e - 7.5 for e in raw_log_e]
    voiced_indices = [i for i, v in enumerate(voiced) if v]
    if not voiced_indices:
        voiced_indices = list(range(num_frames))

    # Compute CMVN over voiced frames only so long pauses cannot skew spectral
    # statistics, and collapse silent frames to a neutral silence vector so
    # dead pauses of any length match each other cleanly.
    dim = _NUM_MFCCS + 2
    means = [0.0] * dim
    for idx in voiced_indices:
        vec = raw_vecs[idx]
        for d in range(dim):
            means[d] += vec[d]
    inv_n = 1.0 / len(voiced_indices)
    means = [m * inv_n for m in means]

    stds = [0.0] * dim
    for idx in voiced_indices:
        vec = raw_vecs[idx]
        for d in range(dim):
            diff = vec[d] - means[d]
            stds[d] += diff * diff
    stds = [max(0.25, math.sqrt(s * inv_n)) for s in stds]

    norm_vecs: list[list[float]] = []
    for f_idx, vec in enumerate(raw_vecs):
        if not voiced[f_idx]:
            # Constant silence prototype (MFCCs zeroed, low energy, zero delta).
            sv = [0.0] * dim
            sv[_NUM_MFCCS] = -2.8
            norm_vecs.append(sv)
            continue
        nv = [(vec[d] - means[d]) / stds[d] for d in range(dim)]
        nv[_NUM_MFCCS] *= 1.35
        nv[_NUM_MFCCS + 1] *= 1.15
        norm_vecs.append(nv)
    return norm_vecs, voiced


def _coarsen_features(
    feats: Sequence[Sequence[float]],
    voiced: Sequence[bool],
) -> tuple[list[list[float]], list[bool]]:
    n = len(feats)
    if n <= 1:
        return [list(v) for v in feats], list(voiced)
    dim = len(feats[0])
    out_f: list[list[float]] = []
    out_v: list[bool] = []
    for i in range(0, n, 2):
        if i + 1 < n:
            a, b = feats[i], feats[i + 1]
            out_f.append([(a[d] + b[d]) * 0.5 for d in range(dim)])
            out_v.append(voiced[i] or voiced[i + 1])
        else:
            out_f.append(list(feats[i]))
            out_v.append(voiced[i])
    return out_f, out_v


def _dtw_windowed(
    ref_f: Sequence[Sequence[float]],
    tgt_f: Sequence[Sequence[float]],
    ref_v: Sequence[bool],
    tgt_v: Sequence[bool],
    windows: Sequence[tuple[int, int]],
) -> tuple[list[tuple[int, int]], float]:
    n = len(ref_f)
    m = len(tgt_f)
    if n == 0 or m == 0:
        return [], 0.0
    inf = 1e30
    prev_lo, prev_hi = 0, 0
    prev_cost: list[float] = []
    back_rows: list[tuple[int, bytearray]] = []
    dim = len(ref_f[0])

    for i in range(n):
        lo, hi = windows[i]
        lo = max(0, min(m - 1, lo))
        hi = max(lo + 1, min(m, hi))
        width = hi - lo
        cur_cost = [inf] * width
        steps = bytearray(width)
        rf = ref_f[i]
        rv = ref_v[i]
        for jj in range(width):
            j = lo + jj
            tf = tgt_f[j]
            s = 0.0
            for d in range(dim):
                diff = rf[d] - tf[d]
                s += diff * diff
            dist = math.sqrt(s)
            if rv != tgt_v[j]:
                dist += _DTW_SILENCE_PENALTY
            if i == 0 and j == 0:
                cur_cost[jj] = dist
                steps[jj] = 0
                continue
            best = inf
            move = 0
            if i > 0 and prev_lo <= j - 1 < prev_hi:
                c = prev_cost[j - 1 - prev_lo]
                if c < best:
                    best = c
                    move = 1  # diagonal (i-1, j-1)
            if i > 0 and prev_lo <= j < prev_hi:
                c = prev_cost[j - prev_lo]
                if c < best:
                    best = c
                    move = 2  # up (i-1, j)
            if jj > 0:
                c = cur_cost[jj - 1]
                if c < best:
                    best = c
                    move = 3  # left (i, j-1)
            cur_cost[jj] = best + dist
            steps[jj] = move
        back_rows.append((lo, steps))
        prev_lo, prev_hi = lo, hi
        prev_cost = cur_cost

    end_j = m - 1
    if not (prev_lo <= end_j < prev_hi):
        end_j = prev_hi - 1 if end_j >= prev_hi else prev_lo
    total_cost = prev_cost[end_j - prev_lo]

    path: list[tuple[int, int]] = []
    i = n - 1
    j = end_j
    while i >= 0 and j >= 0:
        path.append((i, j))
        if i == 0 and j == 0:
            break
        lo, steps = back_rows[i]
        idx = j - lo
        if idx < 0 or idx >= len(steps):
            break
        move = steps[idx]
        if move == 1:
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        elif move == 3:
            j -= 1
        else:
            break
    path.reverse()
    mean_dist = total_cost / max(1, len(path))
    return path, mean_dist


def _expand_path_to_windows(
    coarse_path: Sequence[tuple[int, int]],
    n: int,
    m: int,
    radius: int,
) -> list[tuple[int, int]]:
    los = [m] * n
    his = [0] * n
    for ci, cj in coarse_path:
        for fi in (ci * 2, ci * 2 + 1):
            if 0 <= fi < n:
                j_lo = max(0, cj * 2 - radius)
                j_hi = min(m, cj * 2 + 2 + radius)
                if j_lo < los[fi]:
                    los[fi] = j_lo
                if j_hi > his[fi]:
                    his[fi] = j_hi
    windows: list[tuple[int, int]] = []
    for fi in range(n):
        lo, hi = los[fi], his[fi]
        if hi <= lo:
            center = int(round(fi * (m - 1) / max(1, n - 1)))
            lo = max(0, center - radius)
            hi = min(m, center + radius + 1)
        windows.append((lo, hi))
    # Guarantee (0, 0) and (n-1, m-1) are reachable.
    windows[0] = (0, max(1, windows[0][1]))
    windows[n - 1] = (min(windows[n - 1][0], m - 1), m)
    return windows


def _fast_dtw(
    ref_f: Sequence[Sequence[float]],
    tgt_f: Sequence[Sequence[float]],
    ref_v: Sequence[bool],
    tgt_v: Sequence[bool],
    radius: int = _DTW_FAST_RADIUS,
) -> tuple[list[tuple[int, int]], float]:
    n = len(ref_f)
    m = len(tgt_f)
    if n == 0 or m == 0:
        return [], 0.0
    if max(n, m) <= _DTW_COARSE_LIMIT:
        band = max(40, int(0.35 * max(n, m)), abs(n - m) + 20)
        windows = []
        for i in range(n):
            center = int(round(i * (m - 1) / max(1, n - 1)))
            windows.append((max(0, center - band), min(m, center + band + 1)))
        return _dtw_windowed(ref_f, tgt_f, ref_v, tgt_v, windows)
    c_ref_f, c_ref_v = _coarsen_features(ref_f, ref_v)
    c_tgt_f, c_tgt_v = _coarsen_features(tgt_f, tgt_v)
    coarse_path, _ = _fast_dtw(c_ref_f, c_tgt_f, c_ref_v, c_tgt_v, radius=radius)
    windows = _expand_path_to_windows(coarse_path, n, m, radius=radius)
    return _dtw_windowed(ref_f, tgt_f, ref_v, tgt_v, windows)


def _dtw_confidence(
    mean_dist: float,
    path: Sequence[tuple[int, int]],
    n: int,
    m: int,
    ref_v: Sequence[bool] | None = None,
    tgt_v: Sequence[bool] | None = None,
) -> float:
    if not path or n == 0 or m == 0:
        return 0.0
    # Measure mean distance on frames where both reference and target are voiced
    # so long pauses do not distort alignment quality scores.
    score = math.exp(-mean_dist / _DTW_DIST_SCALE)
    if ref_v is not None and tgt_v is not None:
        agree = sum(1 for ri, ti in path if ref_v[ri] == tgt_v[ti])
        agreement = agree / max(1, len(path))
        score *= 0.5 + 0.5 * agreement
    ref_step_counts: dict[int, int] = {}
    for ri, _ in path:
        ref_step_counts[ri] = ref_step_counts.get(ri, 0) + 1
    max_collapse = max(ref_step_counts.values()) if ref_step_counts else 0
    collapse_ratio = max_collapse / max(1, m)
    if collapse_ratio > 0.55 and n > 20 and m > 20:
        score *= 0.35
    return max(0.0, min(1.0, score))


# ---------------------------------------------------------------------------
# Step 2: espeak-ng reference synthesis (libespeak-ng via ctypes)
# ---------------------------------------------------------------------------


class _EspeakEventId(ctypes.Union):
    _fields_ = [
        ("number", ctypes.c_int),
        ("name", ctypes.c_char_p),
        ("string", ctypes.c_char * 8),
    ]


class _EspeakEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("unique_identifier", ctypes.c_uint),
        ("text_position", ctypes.c_int),
        ("length", ctypes.c_int),
        ("audio_position", ctypes.c_int),
        ("sample", ctypes.c_int),
        ("user_data", ctypes.c_void_p),
        ("id", _EspeakEventId),
    ]


class _EspeakVoice(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("languages", ctypes.c_char_p),
        ("identifier", ctypes.c_char_p),
        ("gender", ctypes.c_ubyte),
        ("age", ctypes.c_ubyte),
        ("variant", ctypes.c_ubyte),
        ("xx1", ctypes.c_ubyte),
        ("score", ctypes.c_int),
        ("spare", ctypes.c_void_p),
    ]


_ESPEAK_CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_short),
    ctypes.c_int,
    ctypes.POINTER(_EspeakEvent),
)

_ESPEAK_AUDIO_OUTPUT_SYNCHRONOUS = 0x02
_ESPEAK_CHARS_UTF8 = 0x01
_ESPEAK_RATE = 1
_ESPEAK_EVENT_WORD = 1
_ESPEAK_EVENT_END = 5


class _EspeakEngine:
    """Thread-safe singleton wrapper around ``libespeak-ng``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lib: ctypes.CDLL | None = None
        self._sample_rate: int = 0
        self._callback_ref: Any = None
        self._chunks: list[bytes] = []
        self._events: list[tuple[int, int, int, int]] = []
        self._load_failed = False

    def _ensure_loaded(self) -> ctypes.CDLL | None:
        if self._lib is not None:
            return self._lib
        if self._load_failed:
            return None
        candidates = [
            ctypes.util.find_library("espeak-ng"),
            "/usr/lib/libespeak-ng.so.1",
            "/usr/lib64/libespeak-ng.so.1",
        ]
        lib: ctypes.CDLL | None = None
        for cand in candidates:
            if not cand:
                continue
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        if lib is None:
            self._load_failed = True
            return None

        sr = int(lib.espeak_Initialize(_ESPEAK_AUDIO_OUTPUT_SYNCHRONOUS, 0, None, 0))
        if sr <= 0:
            self._load_failed = True
            return None

        def _cb(wav: Any, numsamples: int, evs: Any) -> int:
            if wav and numsamples > 0:
                self._chunks.append(ctypes.string_at(wav, numsamples * SAMPLE_WIDTH))
            i = 0
            while evs:
                ev = evs[i]
                if ev.type == 0:
                    break
                if ev.type in (_ESPEAK_EVENT_WORD, _ESPEAK_EVENT_END):
                    self._events.append(
                        (int(ev.type), int(ev.text_position), int(ev.length), int(ev.sample))
                    )
                i += 1
            return 0

        self._callback_ref = _ESPEAK_CALLBACK(_cb)
        lib.espeak_SetSynthCallback(self._callback_ref)
        lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        lib.espeak_SetVoiceByName.restype = ctypes.c_int
        lib.espeak_SetVoiceByProperties.argtypes = [ctypes.POINTER(_EspeakVoice)]
        lib.espeak_SetVoiceByProperties.restype = ctypes.c_int
        lib.espeak_SetParameter.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.espeak_SetParameter.restype = ctypes.c_int
        lib.espeak_Synth.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.c_void_p,
        ]
        lib.espeak_Synth.restype = ctypes.c_int
        t2p = getattr(lib, "espeak_TextToPhonemes", None)
        if t2p is not None:
            t2p.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.c_int,
            ]
            t2p.restype = ctypes.c_char_p
        self._sample_rate = sr
        self._lib = lib
        return lib

    def available(self) -> bool:
        with self._lock:
            return self._ensure_loaded() is not None

    def _select_voice(self, lib: ctypes.CDLL, voice: str) -> None:
        encoded = voice.encode("utf-8")
        if lib.espeak_SetVoiceByName(encoded) == 0:
            return
        spec = _EspeakVoice(languages=encoded)
        if lib.espeak_SetVoiceByProperties(ctypes.byref(spec)) == 0:
            return
        fallback = voice.split("-", 1)[0].encode("utf-8")
        if fallback != encoded:
            spec_fb = _EspeakVoice(languages=fallback)
            if lib.espeak_SetVoiceByProperties(ctypes.byref(spec_fb)) == 0:
                return
        lib.espeak_SetVoiceByName(b"en-us")

    def synthesize(
        self,
        text: str,
        *,
        voice: str = "en-us",
        wpm: int = 175,
    ) -> tuple[bytes, int, list[tuple[int, int, int, int]]] | None:
        """Synthesize ``text`` and return ``(pcm_bytes, sample_rate, events)``.

        Each event is ``(type, text_position_1based, length, sample_index)``.
        """
        if not text.strip():
            return None
        with self._lock:
            lib = self._ensure_loaded()
            if lib is None:
                return None
            self._select_voice(lib, voice)
            lib.espeak_SetParameter(_ESPEAK_RATE, max(80, min(400, int(wpm))), 0)
            self._chunks = []
            self._events = []
            encoded = text.encode("utf-8")
            rc = lib.espeak_Synth(
                encoded,
                len(encoded) + 1,
                0,
                0,
                0,
                _ESPEAK_CHARS_UTF8,
                None,
                None,
            )
            if rc != 0 or not self._chunks:
                return None
            return b"".join(self._chunks), self._sample_rate, list(self._events)

    def text_to_phonemes(
        self,
        text: str,
        *,
        voice: str = "en-us",
    ) -> str | None:
        """Convert ``text`` to an IPA phoneme string using ``libespeak-ng``.

        Phonemes are separated by ``_`` (``phonememode = 0x02 | (ord("_") << 8)``)
        so multi-character symbols remain unambiguous for downstream tokenizers.
        Returns ``None`` if ``libespeak-ng`` or ``espeak_TextToPhonemes`` is
        unavailable or produces no output.
        """
        if not text.strip():
            return None
        with self._lock:
            lib = self._ensure_loaded()
            if lib is None:
                return None
            t2p = getattr(lib, "espeak_TextToPhonemes", None)
            if t2p is None:
                return None
            self._select_voice(lib, voice)
            encoded = text.encode("utf-8")
            buf = ctypes.create_string_buffer(encoded)
            ptr = ctypes.c_void_p(ctypes.addressof(buf))
            mode = 0x02 | (ord("_") << 8)
            parts: list[str] = []
            while ptr.value:
                prev_addr = ptr.value
                raw = t2p(ctypes.byref(ptr), _ESPEAK_CHARS_UTF8, mode)
                if raw:
                    piece = raw.decode("utf-8", errors="replace").strip()
                    if piece:
                        parts.append(piece)
                if ptr.value == prev_addr:
                    break
            joined = " ".join(parts).strip()
            return joined or None


_ESPEAK = _EspeakEngine()


def espeak_available() -> bool:
    """Return ``True`` when ``libespeak-ng`` is loadable for reference synthesis."""
    return _ESPEAK.available()


def text_to_phonemes(text: str, *, voice: str = "en-us") -> str | None:
    """Convert ``text`` to an ``_``-separated IPA string via ``libespeak-ng``."""
    return _ESPEAK.text_to_phonemes(text, voice=voice)


def _trim_ref_word_end(
    samples: array.array,
    start_s: int,
    end_s: int,
    sample_rate: int,
) -> int:
    lo = max(0, min(len(samples), start_s))
    hi = max(lo, min(len(samples), end_s))
    if hi - lo <= sample_rate // 50:  # <= 20 ms
        return hi
    thresh = 140
    pad = max(1, sample_rate // 100)  # 10 ms tail cushion
    idx = hi - 1
    while idx > lo and abs(samples[idx]) < thresh:
        idx -= 1
    return min(hi, max(lo + 1, idx + 1 + pad))


def _map_espeak_word_spans(
    token_spans: Sequence[tuple[int, int]],
    events: Sequence[tuple[int, int, int, int]],
    samples: array.array,
    sample_rate: int,
) -> list[tuple[int, int]]:
    n_tok = len(token_spans)
    total_samp = len(samples)
    if n_tok == 0 or total_samp == 0:
        return []
    word_starts: list[int | None] = [None] * n_tok
    end_events = sorted(ev[3] for ev in events if ev[0] == _ESPEAK_EVENT_END and ev[3] >= 0)

    tok_idx = 0
    for ev_type, pos_1based, _length, ev_sample in events:
        if ev_type != _ESPEAK_EVENT_WORD or pos_1based <= 0:
            continue
        pos0 = pos_1based - 1
        while tok_idx + 1 < n_tok and pos0 >= token_spans[tok_idx][1]:
            tok_idx += 1
        # Handle events that jump backwards slightly (rare compound re-emission).
        chosen = tok_idx
        if pos0 < token_spans[chosen][0]:
            for j, (s0, s1) in enumerate(token_spans):
                if s0 <= pos0 < s1:
                    chosen = j
                    break
        if word_starts[chosen] is None:
            word_starts[chosen] = max(0, min(total_samp, ev_sample))

    # Interpolate any token that received no explicit espeak word event.
    last_known = -1
    for i in range(n_tok):
        if word_starts[i] is not None:
            if last_known < i - 1:
                left_s = 0 if last_known < 0 else (word_starts[last_known] or 0)
                right_s = word_starts[i] or left_s
                gap_count = i - last_known
                for k in range(1, gap_count):
                    word_starts[last_known + k] = left_s + int(
                        round((right_s - left_s) * (k / gap_count))
                    )
            last_known = i
    if last_known < n_tok - 1:
        left_s = 0 if last_known < 0 else (word_starts[last_known] or 0)
        gap_count = n_tok - last_known
        for k in range(1, gap_count):
            word_starts[last_known + k] = left_s + int(
                round((total_samp - left_s) * (k / gap_count))
            )

    spans: list[tuple[int, int]] = []
    for i in range(n_tok):
        ws = word_starts[i] or 0
        next_ws = word_starts[i + 1] if i + 1 < n_tok and word_starts[i + 1] is not None else total_samp
        # Do not extend a word past a clause-ending event between it and the next word.
        raw_end = max(ws, next_ws)
        for ev_end in end_events:
            if ws < ev_end <= raw_end:
                raw_end = ev_end
                break
        trimmed_end = _trim_ref_word_end(samples, ws, raw_end, sample_rate)
        spans.append((ws, max(ws, trimmed_end)))
    return spans


def _project_ref_spans_via_dtw(
    ref_word_spans: Sequence[tuple[int, int]],
    ref_sr: int,
    path: Sequence[tuple[int, int]],
    start_sample: int,
    end_sample: int,
    sample_rate: int,
    *,
    tgt_frame_offset: int = 0,
    tgt_voiced: Sequence[bool] | None = None,
) -> list[tuple[int, int]]:
    if not ref_word_spans:
        return []
    ref_to_tgt_min: dict[int, int] = {}
    ref_to_tgt_max: dict[int, int] = {}
    for ri, ti in path:
        if ri not in ref_to_tgt_min or ti < ref_to_tgt_min[ri]:
            ref_to_tgt_min[ri] = ti
        if ri not in ref_to_tgt_max or ti > ref_to_tgt_max[ri]:
            ref_to_tgt_max[ri] = ti
    max_ri = max(ref_to_tgt_max.keys()) if ref_to_tgt_max else 0
    hop_s = _HOP_SAMPLES / _FEAT_SR
    n_tv = len(tgt_voiced) if tgt_voiced is not None else 0

    def _ref_sample_to_frame(rs: int) -> int:
        t_s = rs / ref_sr
        fi = int(round(t_s / hop_s))
        return max(0, min(max_ri, fi))

    raw_spans: list[tuple[int, int]] = []
    for rs, re_s in ref_word_spans:
        f0 = _ref_sample_to_frame(rs)
        f1 = _ref_sample_to_frame(max(rs, re_s - 1))
        t0 = ref_to_tgt_min.get(f0)
        if t0 is None:
            t0 = next((ref_to_tgt_min[k] for k in range(f0, max_ri + 1) if k in ref_to_tgt_min), 0)
        t1 = ref_to_tgt_max.get(f1)
        if t1 is None:
            t1 = next((ref_to_tgt_max[k] for k in range(f1, -1, -1) if k in ref_to_tgt_max), t0)
        # Trim leading/trailing silent target frames absorbed by DTW across pauses.
        if tgt_voiced is not None and n_tv > 0:
            lo_i = max(0, min(n_tv - 1, t0))
            hi_i = max(lo_i, min(n_tv - 1, t1))
            while lo_i < hi_i and not tgt_voiced[lo_i]:
                lo_i += 1
            while hi_i > lo_i and not tgt_voiced[hi_i]:
                hi_i -= 1
            t0, t1 = lo_i, hi_i
        t1 = max(t0 + 1, t1 + 1)
        ss = start_sample + int(round((t0 + tgt_frame_offset) * hop_s * sample_rate))
        es = start_sample + int(round((t1 + tgt_frame_offset) * hop_s * sample_rate))
        raw_spans.append((ss, es))
    return _clamp_monotonic_spans(raw_spans, start_sample, end_sample)


def _trailing_clause_punct(display: str) -> str:
    idx = len(display) - 1
    while idx >= 0 and display[idx] in "\"')]}" + breaks.CJK_CLOSERS:
        idx -= 1
    if idx >= 0 and display[idx] in _CLAUSE_PUNCT_CHARS:
        return display[idx]
    return ""


def _trim_frame_bounds(voiced: Sequence[bool]) -> tuple[int, int]:
    n = len(voiced)
    if n == 0:
        return 0, 0
    first = next((i for i, v in enumerate(voiced) if v), -1)
    if first < 0:
        return 0, n
    last = n - 1 - next((i for i, v in enumerate(reversed(voiced)) if v), 0)
    return first, last + 1


def _collapse_interior_silence(
    feats: Sequence[Sequence[float]],
    voiced: Sequence[bool],
    *,
    max_silence_frames: int = 22,
) -> tuple[list[list[float]], list[bool], list[int]]:
    """Collapse long interior silence runs so DTW stays compact on paused audio.

    Returns ``(compact_feats, compact_voiced, compact_to_orig_index)``.
    """
    out_f: list[list[float]] = []
    out_v: list[bool] = []
    out_map: list[int] = []
    sil_run = 0
    n = len(feats)
    for i in range(n):
        if voiced[i]:
            sil_run = 0
            out_f.append(list(feats[i]))
            out_v.append(True)
            out_map.append(i)
        else:
            sil_run += 1
            if sil_run <= max_silence_frames:
                out_f.append(list(feats[i]))
                out_v.append(False)
                out_map.append(i)
    return out_f, out_v, out_map


def align_espeak_dtw(
    segments: Sequence[script.Segment],
    pcm: bytes,
    sample_rate: int,
    *,
    start_sample: int = 0,
    end_sample: int | None = None,
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    language: str | None = None,
    min_confidence: float = _MIN_DTW_CONFIDENCE,
) -> tuple[list[TimingCue], float] | None:
    """Align ``segments`` onto ``pcm`` using ``espeak-ng`` + FastDTW MFCC alignment.

    Returns ``(cues, confidence)`` on success, or ``None`` if ``libespeak-ng`` is
    unavailable, audio is silent, or alignment confidence falls below
    ``min_confidence``.
    """
    non_empty = [seg for seg in segments if seg.text and seg.text.strip()]
    if not non_empty or not pcm:
        return None
    tgt_samples = _pcm_to_samples(pcm)
    if not tgt_samples or _pcm_peak_amp(tgt_samples) < _SILENCE_PEAK_AMP:
        return None

    seg_end = start_sample + len(tgt_samples) if end_sample is None else max(start_sample, int(end_sample))
    seg_tokens = [tokenize_display_words(seg.text, lexicon=lexicon) for seg in non_empty]
    flat_items: list[tuple[int, _WordToken]] = [
        (s_idx, tok) for s_idx, toks in enumerate(seg_tokens) for tok in toks
    ]
    if not flat_items:
        return None

    # Build spoken text preserving trailing clause punctuation (and adding a
    # period at packed segment transitions) so espeak-ng produces realistic
    # clause prosody and pauses.
    spoken_parts: list[str] = []
    token_spans: list[tuple[int, int]] = []
    cursor = 0
    total_items = len(flat_items)
    for idx, (s_idx, tok) in enumerate(flat_items):
        word = tok.spoken
        punct = _trailing_clause_punct(tok.display)
        next_is_new_seg = idx + 1 < total_items and flat_items[idx + 1][0] != s_idx
        if not punct and next_is_new_seg:
            punct = "."
        piece = f"{word}{punct}"
        if spoken_parts:
            cursor += 1  # space separator
        spoken_parts.append(piece)
        token_spans.append((cursor, cursor + len(word)))
        cursor += len(piece)
    ref_text = " ".join(spoken_parts)

    tgt_16k = _resample_to_rate(tgt_samples, sample_rate, _FEAT_SR)
    tgt_f_all, tgt_v_all = _extract_features(tgt_16k)
    if not tgt_f_all:
        return None
    tgt_trim_lo, tgt_trim_hi = _trim_frame_bounds(tgt_v_all)
    tgt_f_trim = tgt_f_all[tgt_trim_lo:tgt_trim_hi]
    tgt_v_trim = tgt_v_all[tgt_trim_lo:tgt_trim_hi]
    tgt_voiced_s = sum(1 for v in tgt_v_trim if v) * (_HOP_SAMPLES / _FEAT_SR)

    lang_tag = resolve_espeak_voice(language or non_empty[0].lang)
    synth = _ESPEAK.synthesize(ref_text, voice=lang_tag, wpm=175)
    if synth is None:
        return None
    ref_pcm, ref_sr, ref_events = synth
    ref_samples = _pcm_to_samples(ref_pcm)
    if not ref_samples:
        return None
    ref_16k = _resample_to_rate(ref_samples, ref_sr, _FEAT_SR)
    ref_f_all, ref_v_all = _extract_features(ref_16k)
    if not ref_f_all:
        return None
    ref_voiced_s = sum(1 for v in ref_v_all if v) * (_HOP_SAMPLES / _FEAT_SR)

    # Adapt speaking rate using voiced speech duration so long pauses in the
    # target cannot pull espeak-ng down to an unnaturally slow rate.
    if tgt_voiced_s > 0.25 and ref_voiced_s > 0.25:
        ratio = ref_voiced_s / tgt_voiced_s
        if ratio < 0.82 or ratio > 1.22:
            tuned_wpm = max(100, min(290, int(round(175 * ratio))))
            synth2 = _ESPEAK.synthesize(ref_text, voice=lang_tag, wpm=tuned_wpm)
            if synth2 is not None:
                ref_pcm, ref_sr, ref_events = synth2
                ref_samples = _pcm_to_samples(ref_pcm)
                ref_16k = _resample_to_rate(ref_samples, ref_sr, _FEAT_SR)
                ref_f_all, ref_v_all = _extract_features(ref_16k)
                if not ref_f_all:
                    return None

    ref_word_spans = _map_espeak_word_spans(token_spans, ref_events, ref_samples, ref_sr)
    if len(ref_word_spans) != len(flat_items):
        return None

    # Trim leading/trailing silence from reference and collapse excessive
    # interior silence runs in both streams before running DTW, keeping exact
    # index maps back to original target frames and reference frames.
    ref_trim_lo, ref_trim_hi = _trim_frame_bounds(ref_v_all)
    ref_f_trim = ref_f_all[ref_trim_lo:ref_trim_hi]
    ref_v_trim = ref_v_all[ref_trim_lo:ref_trim_hi]
    c_ref_f, c_ref_v, ref_map = _collapse_interior_silence(ref_f_trim, ref_v_trim)
    c_tgt_f, c_tgt_v, tgt_map = _collapse_interior_silence(tgt_f_trim, tgt_v_trim)
    if not c_ref_f or not c_tgt_f:
        return None

    c_path, mean_dist = _fast_dtw(c_ref_f, c_tgt_f, c_ref_v, c_tgt_v)
    path = [(ref_trim_lo + ref_map[ri], tgt_map[ti]) for ri, ti in c_path]
    confidence = _dtw_confidence(mean_dist, c_path, len(c_ref_f), len(c_tgt_f), c_ref_v, c_tgt_v)
    if confidence < min_confidence:
        return None

    projected = _project_ref_spans_via_dtw(
        ref_word_spans,
        ref_sr,
        path,
        start_sample,
        seg_end,
        sample_rate,
        tgt_frame_offset=tgt_trim_lo,
        tgt_voiced=tgt_v_trim,
    )
    grouped_words: list[list[TimingCue]] = [[] for _ in non_empty]
    for (s_idx, tok), (ss, es) in zip(flat_items, projected):
        seg = non_empty[s_idx]
        grouped_words[s_idx].append(
            TimingCue(
                kind="word",
                display=tok.display,
                spoken=tok.spoken,
                start_sample=ss,
                end_sample=es,
                sample_rate=sample_rate,
                segment_id=seg.id,
                speaker=seg.speaker,
                source_span=tok.source_span,
                source="espeak_dtw",
                estimated=False,
                confidence=confidence,
                language=lang_tag,
            )
        )

    out: list[TimingCue] = []
    for s_idx, seg in enumerate(non_empty):
        wc = grouped_words[s_idx]
        s_lo = wc[0].start_sample if wc else start_sample
        s_hi = wc[-1].end_sample if wc else seg_end
        out.extend(
            _insert_point_cues(
                seg,
                wc,
                seg_start=s_lo,
                seg_end=s_hi,
                sample_rate=sample_rate,
                source="espeak_dtw",
                estimated=False,
                confidence=confidence,
                language=lang_tag,
            )
        )
    return out, confidence


# ---------------------------------------------------------------------------
# Step 3: Speech-region pause alignment (phonotope_pause / envelope_pause)
# ---------------------------------------------------------------------------


def detect_speech_regions_envelope(
    pcm: bytes,
    sample_rate: int,
) -> list[tuple[int, int]]:
    """Detect active speech spans in integer samples via 20 ms peak envelope.

    Mirrors ``fari_align_passage_sentences`` in ``gui/ui_layout.c``:
    threshold ``max(0.012, 0.08 * max_peak)``, ignoring interior silence dips
    shorter than 60 ms (3 bins at 20 ms).
    """
    samples = _pcm_to_samples(pcm)
    n = len(samples)
    if n == 0:
        return []
    bin_samples = max(1, int(round(sample_rate * _ENV_BIN_SECONDS)))
    peaks: list[float] = []
    scale = 1.0 / 32768.0
    for i in range(0, n, bin_samples):
        chunk = samples[i : i + bin_samples]
        if not chunk:
            continue
        p = max(abs(max(chunk)), abs(min(chunk))) * scale
        peaks.append(p)
    if not peaks:
        return []
    max_p = max(peaks)
    if max_p < 0.005:
        return []
    thresh = max(_ENV_FLOOR, _ENV_PEAK_RATIO * max_p)
    active = [p > thresh for p in peaks]
    if not any(active):
        return []

    first_v = next(i for i, a in enumerate(active) if a)
    last_v = len(active) - 1 - next(i for i, a in enumerate(reversed(active)) if a)
    # Bridge brief consonant closures (< 60 ms) inside [first_v, last_v].
    idx = first_v
    while idx <= last_v:
        if active[idx]:
            idx += 1
            continue
        gs = idx
        while idx <= last_v and not active[idx]:
            idx += 1
        ge = idx
        if ge - gs < _ENV_MIN_GAP_BINS:
            for k in range(gs, ge):
                active[k] = True

    regions: list[tuple[int, int]] = []
    idx = first_v
    while idx <= last_v:
        if not active[idx]:
            idx += 1
            continue
        rs = idx
        while idx <= last_v and active[idx]:
            idx += 1
        re_bin = idx
        s0 = min(n, rs * bin_samples)
        s1 = min(n, re_bin * bin_samples)
        if s1 > s0:
            regions.append((s0, s1))
    return regions


def detect_speech_regions_phonotope(
    pcm: bytes,
    sample_rate: int,
    *,
    executable: str | None = None,
    threshold_dbfs: float = -40.0,
    min_silence_ms: int = 60,
) -> list[tuple[int, int]] | None:
    """Invoke ``phonotope`` energy pass on 16 kHz mono WAV for speech spans."""
    exe = executable if executable is not None else shutil.which("phonotope")
    if not exe or not pcm:
        return None
    pcm_16k = (
        pcm
        if sample_rate == _FEAT_SR
        else playback.resample_s16le_mono(pcm, sample_rate, _FEAT_SR)
    )
    n_16k = len(pcm_16k) // SAMPLE_WIDTH
    if n_16k <= 0:
        return None
    total_src_samples = len(pcm) // SAMPLE_WIDTH
    min_silence_samples = max(160, int(round(_FEAT_SR * (min_silence_ms / 1000.0))))

    with tempfile.TemporaryDirectory(prefix="fari-phonotope-") as td:
        wav_path = Path(td) / "input.wav"
        bundle_dir = Path(td) / "bundle"
        with wave.open(str(wav_path), "wb") as wav:
            wav.setnchannels(CHANNELS)
            wav.setsampwidth(SAMPLE_WIDTH)
            wav.setframerate(_FEAT_SR)
            wav.writeframes(pcm_16k)
        digest = hashlib.sha256(wav_path.read_bytes()).hexdigest()
        clock = json.dumps({"offset": 0.0, "rate": 1.0 / _FEAT_SR}, separators=(",", ":"))
        cmd = [
            exe,
            "--json",
            "detect",
            "--pcm",
            str(wav_path),
            "--clock",
            clock,
            "--sha256",
            digest,
            "--samples",
            str(n_16k),
            "--out",
            str(bundle_dir),
            "--passes",
            "energy",
            "--threshold-dbfs",
            str(threshold_dbfs),
            "--min-silence-samples",
            str(min_silence_samples),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode not in (0, 8):
            return None
        part_path = bundle_dir / "partition.json"
        if not part_path.is_file():
            return None
        try:
            payload = json.loads(part_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return None
        cells = payload.get("partition")
        if not isinstance(cells, list):
            return None
        regions: list[tuple[int, int]] = []
        for cell in cells:
            if not isinstance(cell, Mapping):
                continue
            labels = cell.get("labels")
            if not isinstance(labels, list) or not labels:
                continue
            names = {
                str(item.get("label", "")).strip().lower()
                for item in labels
                if isinstance(item, Mapping)
            }
            if "silence" in names and len(names) == 1:
                continue
            span = cell.get("span")
            if not isinstance(span, Mapping):
                continue
            raw_s = span.get("start")
            raw_e = span.get("end")
            if isinstance(raw_s, bool) or isinstance(raw_e, bool):
                continue
            if not isinstance(raw_s, int) or not isinstance(raw_e, int) or raw_e <= raw_s:
                continue
            s0 = max(0, min(total_src_samples, int(round(raw_s * sample_rate / _FEAT_SR))))
            s1 = max(s0, min(total_src_samples, int(round(raw_e * sample_rate / _FEAT_SR))))
            if s1 > s0:
                if regions and s0 <= regions[-1][1]:
                    regions[-1] = (regions[-1][0], max(regions[-1][1], s1))
                else:
                    regions.append((s0, s1))
        return regions


def _distribute_words_in_regions(
    segments: Sequence[script.Segment],
    regions: Sequence[tuple[int, int]],
    *,
    start_sample: int,
    end_sample: int,
    sample_rate: int,
    source: str,
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None,
    language: str | None,
) -> list[TimingCue]:
    non_empty = [seg for seg in segments if seg.text and seg.text.strip()]
    if not non_empty:
        return []
    seg_tokens = [tokenize_display_words(seg.text, lexicon=lexicon) for seg in non_empty]
    flat_items: list[tuple[int, _WordToken]] = [
        (s_idx, tok) for s_idx, toks in enumerate(seg_tokens) for tok in toks
    ]
    if not flat_items:
        return []

    clean_regions = [
        (max(0, s0), max(0, s1))
        for s0, s1 in regions
        if s1 > s0
    ]
    if not clean_regions:
        clean_regions = [(0, max(1, end_sample - start_sample))]
    weights = [max(1, len(tok.spoken)) for _, tok in flat_items]
    total_w = sum(weights)
    voiced_total = sum(e - s for s, e in clean_regions)
    raw_spans: list[tuple[int, int]] = []

    if 2 <= len(clean_regions) <= len(flat_items):
        # Partition words into contiguous groups aligned to the detected speech
        # regions so individual words never straddle an interior silence gap.
        num_r = len(clean_regions)
        num_w = len(flat_items)
        cum_w_list = [0] * (num_w + 1)
        for idx, w in enumerate(weights):
            cum_w_list[idx + 1] = cum_w_list[idx] + w
        target_fracs: list[float] = []
        acc_v = 0.0
        for rs, re_s in clean_regions[:-1]:
            acc_v += float(re_s - rs)
            target_fracs.append(acc_v / max(1.0, float(voiced_total)))

        cuts: list[int] = [0]
        prev_cut = 0
        for r_idx, frac in enumerate(target_fracs):
            remaining_regions = num_r - r_idx - 1
            lo_cut = prev_cut + 1
            hi_cut = num_w - remaining_regions
            best_cut = lo_cut
            best_err = float("inf")
            for cand in range(lo_cut, hi_cut + 1):
                err = abs((cum_w_list[cand] / total_w) - frac)
                if err < best_err:
                    best_err = err
                    best_cut = cand
            cuts.append(best_cut)
            prev_cut = best_cut
        cuts.append(num_w)

        for r_idx, (rs, re_s) in enumerate(clean_regions):
            w0, w1 = cuts[r_idx], cuts[r_idx + 1]
            reg_s = start_sample + rs
            reg_e = start_sample + re_s
            reg_len = max(0, reg_e - reg_s)
            sub_total = max(1, cum_w_list[w1] - cum_w_list[w0])
            sub_acc = 0
            cur = reg_s
            for w_idx in range(w0, w1):
                sub_acc += weights[w_idx]
                if w_idx == w1 - 1:
                    end_s = reg_e
                else:
                    end_s = reg_s + int(round(reg_len * (sub_acc / sub_total)))
                    end_s = max(cur, min(reg_e, end_s))
                raw_spans.append((cur, end_s))
                cur = end_s
    else:
        def _voiced_to_sample(pos: float) -> int:
            clamped_pos = max(0.0, min(float(voiced_total), pos))
            acc = 0.0
            for rs, re_s in clean_regions:
                dur = float(re_s - rs)
                if clamped_pos <= acc + dur:
                    return start_sample + int(round(rs + (clamped_pos - acc)))
                acc += dur
            return start_sample + clean_regions[-1][1]

        cum_w = 0
        cursor_v = 0.0
        for idx, w in enumerate(weights):
            cum_w += w
            end_v = voiced_total if idx == len(weights) - 1 else voiced_total * (cum_w / total_w)
            ss = _voiced_to_sample(cursor_v)
            es = _voiced_to_sample(end_v)
            raw_spans.append((ss, max(ss, es)))
            cursor_v = end_v

    clamped = _clamp_monotonic_spans(raw_spans, start_sample, end_sample)
    grouped: list[list[TimingCue]] = [[] for _ in non_empty]
    for (s_idx, tok), (ss, es) in zip(flat_items, clamped):
        seg = non_empty[s_idx]
        lang_tag = language or resolve_espeak_voice(seg.lang)
        grouped[s_idx].append(
            TimingCue(
                kind="word",
                display=tok.display,
                spoken=tok.spoken,
                start_sample=ss,
                end_sample=es,
                sample_rate=sample_rate,
                segment_id=seg.id,
                speaker=seg.speaker,
                source_span=tok.source_span,
                source=source,
                estimated=True,
                confidence=None,
                language=lang_tag,
            )
        )

    out: list[TimingCue] = []
    for s_idx, seg in enumerate(non_empty):
        wc = grouped[s_idx]
        lang_tag = language or resolve_espeak_voice(seg.lang)
        s_lo = wc[0].start_sample if wc else start_sample
        s_hi = wc[-1].end_sample if wc else end_sample
        out.extend(
            _insert_point_cues(
                seg,
                wc,
                seg_start=s_lo,
                seg_end=s_hi,
                sample_rate=sample_rate,
                source=source,
                estimated=True,
                confidence=None,
                language=lang_tag,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Step 4: Character-proportional fallback & fixture alignment
# ---------------------------------------------------------------------------


def align_proportional(
    segments: Sequence[script.Segment],
    sample_rate: int,
    *,
    start_sample: int = 0,
    end_sample: int,
    source: str = "proportional",
    estimated: bool = True,
    confidence: float | None = None,
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    language: str | None = None,
) -> list[TimingCue]:
    """Distribute words proportionally by character count over ``[start_sample, end_sample]``."""
    non_empty = [seg for seg in segments if seg.text and seg.text.strip()]
    if not non_empty:
        return []
    lo = max(0, int(start_sample))
    hi = max(lo, int(end_sample))
    seg_tokens = [tokenize_display_words(seg.text, lexicon=lexicon) for seg in non_empty]
    flat_items: list[tuple[int, _WordToken]] = [
        (s_idx, tok) for s_idx, toks in enumerate(seg_tokens) for tok in toks
    ]
    if not flat_items:
        out_empty: list[TimingCue] = []
        for seg in non_empty:
            lang_tag = language or resolve_espeak_voice(seg.lang)
            out_empty.extend(
                _insert_point_cues(
                    seg,
                    (),
                    seg_start=lo,
                    seg_end=hi,
                    sample_rate=sample_rate,
                    source=source,
                    estimated=estimated,
                    confidence=confidence,
                    language=lang_tag,
                )
            )
        return out_empty

    total_samples = max(0, hi - lo)
    weights = [max(1, len(tok.spoken)) for _, tok in flat_items]
    total_w = sum(weights)
    spans: list[tuple[int, int]] = []
    cursor = lo
    cum_w = 0
    for idx, w in enumerate(weights):
        cum_w += w
        if idx == len(weights) - 1:
            end = hi
        else:
            end = lo + int(round(total_samples * (cum_w / total_w)))
            end = max(cursor, min(hi, end))
        spans.append((cursor, end))
        cursor = end

    grouped: list[list[TimingCue]] = [[] for _ in non_empty]
    for (s_idx, tok), (ss, es) in zip(flat_items, spans):
        seg = non_empty[s_idx]
        lang_tag = language or resolve_espeak_voice(seg.lang)
        grouped[s_idx].append(
            TimingCue(
                kind="word",
                display=tok.display,
                spoken=tok.spoken,
                start_sample=ss,
                end_sample=es,
                sample_rate=sample_rate,
                segment_id=seg.id,
                speaker=seg.speaker,
                source_span=tok.source_span,
                source=source,
                estimated=estimated,
                confidence=confidence,
                language=lang_tag,
            )
        )

    out: list[TimingCue] = []
    for s_idx, seg in enumerate(non_empty):
        wc = grouped[s_idx]
        lang_tag = language or resolve_espeak_voice(seg.lang)
        s_lo = wc[0].start_sample if wc else lo
        s_hi = wc[-1].end_sample if wc else hi
        out.extend(
            _insert_point_cues(
                seg,
                wc,
                seg_start=s_lo,
                seg_end=s_hi,
                sample_rate=sample_rate,
                source=source,
                estimated=estimated,
                confidence=confidence,
                language=lang_tag,
            )
        )
    return out


def align_fixture(
    segments: Sequence[script.Segment],
    sample_rate: int,
    *,
    start_sample: int = 0,
    end_sample: int,
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    language: str | None = None,
) -> list[TimingCue]:
    """Deterministic exact timing generator for ``fixture:silence`` and ``fixture:tone``."""
    return align_proportional(
        segments,
        sample_rate,
        start_sample=start_sample,
        end_sample=end_sample,
        source="fixture",
        estimated=False,
        confidence=1.0,
        lexicon=lexicon,
        language=language,
    )


# ---------------------------------------------------------------------------
# Fallback-chain orchestrator
# ---------------------------------------------------------------------------


def align_segments(
    segments: Sequence[script.Segment],
    pcm: bytes | None,
    sample_rate: int,
    *,
    start_sample: int = 0,
    end_sample: int,
    route: str = "",
    method: str = "auto",
    provider_alignment: Mapping[str, Any] | None = None,
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    language: str | None = None,
    phonotope_exe: str | None = None,
) -> list[TimingCue]:
    """Run the alignment chain for one single- or multi-segment span."""
    if method not in TIMING_METHODS:
        raise ValueError(f"unsupported timing method: {method!r}")
    non_empty = [seg for seg in segments if seg.text and seg.text.strip()]
    if not non_empty:
        return []
    eff_route = route or non_empty[0].route

    if method == "proportional":
        return align_proportional(
            non_empty,
            sample_rate,
            start_sample=start_sample,
            end_sample=end_sample,
            lexicon=lexicon,
            language=language,
        )

    if method == "auto" and eff_route.startswith("fixture:"):
        return align_fixture(
            non_empty,
            sample_rate,
            start_sample=start_sample,
            end_sample=end_sample,
            lexicon=lexicon,
            language=language,
        )

    if method == "auto" and provider_alignment is not None:
        prov_cues = align_elevenlabs_alignment(
            non_empty,
            provider_alignment,
            sample_rate,
            start_sample=start_sample,
            end_sample=end_sample,
            route=eff_route,
            lexicon=lexicon,
            language=language,
        )
        if prov_cues:
            return prov_cues

    if method in ("auto", "espeak_dtw"):
        if method == "espeak_dtw" and not espeak_available():
            raise errors.DependencyError(
                "libespeak-ng is required for --method espeak_dtw"
            )
        if pcm:
            dtw_res = align_espeak_dtw(
                non_empty,
                pcm,
                sample_rate,
                start_sample=start_sample,
                end_sample=end_sample,
                lexicon=lexicon,
                language=language,
            )
            if dtw_res is not None:
                return dtw_res[0]

    if method in ("auto", "pause") and pcm:
        ph_regions = detect_speech_regions_phonotope(
            pcm, sample_rate, executable=phonotope_exe
        )
        if ph_regions:
            return _distribute_words_in_regions(
                non_empty,
                ph_regions,
                start_sample=start_sample,
                end_sample=end_sample,
                sample_rate=sample_rate,
                source="phonotope_pause",
                lexicon=lexicon,
                language=language,
            )
        env_regions = detect_speech_regions_envelope(pcm, sample_rate)
        if env_regions:
            return _distribute_words_in_regions(
                non_empty,
                env_regions,
                start_sample=start_sample,
                end_sample=end_sample,
                sample_rate=sample_rate,
                source="envelope_pause",
                lexicon=lexicon,
                language=language,
            )

    return align_proportional(
        non_empty,
        sample_rate,
        start_sample=start_sample,
        end_sample=end_sample,
        lexicon=lexicon,
        language=language,
    )


# ---------------------------------------------------------------------------
# Take-level timing computation with render-key caching
# ---------------------------------------------------------------------------


def _load_take_object(take_or_path: library.Take | Path | str) -> library.Take:
    if isinstance(take_or_path, library.Take):
        return take_or_path
    path = Path(take_or_path).expanduser().resolve()
    if path.is_file() and path.name == "take.json":
        path = path.parent
    manifest_path = path / "take.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"take manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"invalid take manifest: {manifest_path}")
    reading_dir = path.parent.parent
    reading_manifest_path = reading_dir / "reading.json"
    if reading_manifest_path.is_file():
        reading_manifest = json.loads(reading_manifest_path.read_text(encoding="utf-8"))
        root = reading_dir.parent.parent
    else:
        reading_manifest = {
            "id": str(manifest.get("reading_id") or ""),
            "title": str(manifest.get("title") or ""),
        }
        root = path.parent
    reading = library.Reading(root=root, path=reading_dir, manifest=reading_manifest)
    return library.Take(root=root, reading=reading, path=path, manifest=manifest)


def _load_segments_for_take(
    take: library.Take,
    timeline_entries: Sequence[Mapping[str, Any]],
) -> dict[str, script.Segment]:
    by_id: dict[str, script.Segment] = {}
    script_path = take.script_path
    if script_path is not None and script_path.is_file():
        for seg in script.read_script(script_path):
            by_id[seg.id] = seg
    if by_id:
        return by_id
    # Fallback for minimal synthetic takes without script.json: reconstruct from speech.txt.
    speech_path = take.speech_path
    if speech_path is not None and speech_path.is_file() and timeline_entries:
        full_text = speech_path.read_text(encoding="utf-8")
        if len(timeline_entries) == 1:
            entry = timeline_entries[0]
            sid = str(entry.get("segment_id", "seg-0001"))
            by_id[sid] = script.Segment(
                id=sid,
                render_key=str(entry.get("render_key", "")),
                text=full_text.strip(),
                speaker=str(entry.get("speaker", "narrator")),
                route=str(entry.get("route", take.route)),
                kind=str(entry.get("kind", script.DEFAULT_KIND)),
            )
    return by_id


def _load_take_lexicon(take: library.Take) -> dict[str, str]:
    lex_meta = take.manifest.get("lexicon")
    if isinstance(lex_meta, Mapping):
        words = lex_meta.get("words")
        if isinstance(words, Mapping):
            return {str(k): str(v) for k, v in words.items() if k and v}
    return {}


def _cues_to_relative_records(
    cues: Sequence[TimingCue],
    origin_sample: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for cue in cues:
        rel = cue.shifted(-origin_sample, min_sample=0)
        records.append(rel.to_dict())
    return records


def _relative_records_to_cues(
    records: Sequence[Mapping[str, Any]],
    seg: script.Segment,
    seg_start: int,
    seg_end: int,
) -> list[TimingCue] | None:
    cues: list[TimingCue] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            return None
        try:
            cue = TimingCue.from_dict(rec)
        except (ValueError, TypeError):
            return None
        cues.append(
            cue.shifted(
                seg_start,
                min_sample=seg_start,
                max_sample=seg_end,
                segment_id=seg.id,
                speaker=seg.speaker,
            )
        )
    return cues


def _summarize_cues(
    take: library.Take,
    timing_path: Path,
    cues: Sequence[TimingCue],
    sample_rate: int,
    *,
    cached_segments: int,
    computed_segments: int,
    reused_file: bool,
) -> dict[str, Any]:
    sources: dict[str, int] = {}
    estimated_count = 0
    word_count = 0
    point_cue_count = 0
    for cue in cues:
        sources[cue.source] = sources.get(cue.source, 0) + 1
        if cue.estimated:
            estimated_count += 1
        if cue.kind == "word":
            word_count += 1
        else:
            point_cue_count += 1
    return {
        "schema": TIMING_SCHEMA,
        "take_id": take.id,
        "path": str(timing_path),
        "sample_rate": sample_rate,
        "cue_count": len(cues),
        "word_count": word_count,
        "point_cue_count": point_cue_count,
        "sources": dict(sorted(sources.items())),
        "estimated_count": estimated_count,
        "cached_segments": cached_segments,
        "computed_segments": computed_segments,
        "reused_file": reused_file,
        "cues": [c.to_dict() for c in cues],
    }


def _slice_pcm_bytes(pcm: bytes | None, start_sample: int, end_sample: int) -> bytes | None:
    if not pcm:
        return None
    b0 = max(0, start_sample * SAMPLE_WIDTH)
    b1 = max(b0, min(len(pcm), end_sample * SAMPLE_WIDTH))
    if b1 <= b0:
        return None
    return pcm[b0:b1]


def _resolve_batch_groups(
    take: library.Take,
    timeline_entries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build ordered alignment units from ``take.manifest['batches']`` or ``timeline.jsonl``."""
    raw_batches = take.manifest.get("batches")
    timeline_by_id: dict[str, Mapping[str, Any]] = {
        str(e.get("segment_id", "")): e for e in timeline_entries if e.get("segment_id")
    }
    groups: list[dict[str, Any]] = []
    if isinstance(raw_batches, list) and raw_batches:
        for batch in raw_batches:
            if not isinstance(batch, Mapping):
                continue
            sids = [str(s) for s in (batch.get("segment_ids") or ()) if str(s)]
            bs = batch.get("start_sample")
            be = batch.get("end_sample")
            if (
                not sids
                or isinstance(bs, bool)
                or isinstance(be, bool)
                or not isinstance(bs, int)
                or not isinstance(be, int)
                or be <= bs
            ):
                continue
            groups.append(
                {
                    "segment_ids": sids,
                    "start_sample": bs,
                    "end_sample": be,
                    "cache_key": str(batch.get("cache_key") or ""),
                    "route": (
                        str(timeline_by_id[sids[0]].get("route") or take.route)
                        if sids[0] in timeline_by_id
                        else take.route
                    ),
                }
            )
    if groups:
        return groups
    for entry in timeline_entries:
        sid = str(entry.get("segment_id", ""))
        bs = entry.get("start_sample")
        be = entry.get("end_sample")
        if (
            not sid
            or isinstance(bs, bool)
            or isinstance(be, bool)
            or not isinstance(bs, int)
            or not isinstance(be, int)
            or be <= bs
        ):
            continue
        groups.append(
            {
                "segment_ids": [sid],
                "start_sample": bs,
                "end_sample": be,
                "cache_key": "",
                "route": str(entry.get("route") or take.route),
            }
        )
    return groups


def compute_take_timing(
    take_or_path: library.Take | Path | str,
    *,
    method: str = "auto",
    recompute: bool = False,
    cache_enabled: bool = True,
    environ: Mapping[str, str] | None = None,
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    provider_alignments: Mapping[str, Mapping[str, Any]] | None = None,
    phonotope_exe: str | None = None,
) -> dict[str, Any]:
    """Compute (or load) per-take word and point-cue timings and write ``timing.jsonl``."""
    if method not in TIMING_METHODS:
        raise ValueError(f"unsupported timing method: {method!r}")
    take = _load_take_object(take_or_path)
    timeline_entries = export_mod.read_timeline(take)
    sample_rate = export_mod.take_sample_rate(take, timeline_entries)
    timing_path = take.path / TIMING_FILENAME

    if not recompute and method == "auto" and timing_path.is_file():
        existing_cues = read_timing(timing_path)
        return _summarize_cues(
            take,
            timing_path,
            existing_cues,
            sample_rate,
            cached_segments=0,
            computed_segments=0,
            reused_file=True,
        )

    keep = str(take.manifest.get("keep") or "everything")
    use_cache = bool(cache_enabled) and method == "auto" and keep != "nothing"
    merged_lex = dict(_load_take_lexicon(take))
    if lexicon:
        items = lexicon.items() if isinstance(lexicon, Mapping) else lexicon
        for w, r in items:
            if w and r:
                merged_lex[str(w)] = str(r)

    seg_by_id = _load_segments_for_take(take, timeline_entries)
    groups = _resolve_batch_groups(take, timeline_entries)
    decoded_take_pcm: bytes | None = None
    decoded_checked = False

    def _full_take_pcm() -> bytes | None:
        nonlocal decoded_take_pcm, decoded_checked
        if decoded_checked:
            return decoded_take_pcm
        decoded_checked = True
        lossless = export_mod.assemble_lossless_pcm(take, sample_rate, environ=environ)
        if lossless is not None:
            decoded_take_pcm = lossless
            return decoded_take_pcm
        lossless_file = take.lossless_audio
        if lossless_file is not None and lossless_file.is_file():
            decoded_take_pcm = export_mod.decode_pcm(lossless_file, sample_rate)
            return decoded_take_pcm
        audio_file = take.audio
        if audio_file is not None and audio_file.is_file():
            decoded_take_pcm = export_mod.decode_pcm(audio_file, sample_rate)
        return decoded_take_pcm

    all_cues: list[TimingCue] = []
    cached_segments = 0
    computed_segments = 0

    for group in groups:
        sids: list[str] = group["segment_ids"]
        batch_start: int = group["start_sample"]
        batch_end: int = group["end_sample"]
        batch_route: str = group["route"]
        batch_cache_key: str = group["cache_key"]
        batch_segs = [seg_by_id[sid] for sid in sids if sid in seg_by_id]
        if not batch_segs:
            continue

        # Fast path: single segment cache lookup by render_key.
        if len(batch_segs) == 1 and use_cache and batch_segs[0].render_key:
            seg = batch_segs[0]
            t_key = cache.timing_cache_key(seg.render_key, sample_rate, ALIGNER_VERSION)
            hit = cache.get_timing(t_key, environ=environ)
            duration_samples = batch_end - batch_start
            if (
                hit is not None
                and hit.get("duration_samples") == duration_samples
            ):
                restored = _relative_records_to_cues(
                    hit["cues"], seg, batch_start, batch_end
                )
                if restored is not None:
                    all_cues.extend(restored)
                    cached_segments += 1
                    continue

        batch_pcm: bytes | None = None
        if batch_cache_key:
            batch_pcm = cache.get_audio(batch_cache_key, sample_rate, environ=environ)
        if batch_pcm is None:
            batch_pcm = _slice_pcm_bytes(_full_take_pcm(), batch_start, batch_end)

        prov_align: Mapping[str, Any] | None = None
        if provider_alignments:
            if batch_cache_key and batch_cache_key in provider_alignments:
                prov_align = provider_alignments[batch_cache_key]
            elif len(batch_segs) == 1 and batch_segs[0].id in provider_alignments:
                prov_align = provider_alignments[batch_segs[0].id]

        group_cues = align_segments(
            batch_segs,
            batch_pcm,
            sample_rate,
            start_sample=batch_start,
            end_sample=batch_end,
            route=batch_route,
            method=method,
            provider_alignment=prov_align,
            lexicon=merged_lex,
            phonotope_exe=phonotope_exe,
        )
        all_cues.extend(group_cues)
        computed_segments += len(batch_segs)

        if use_cache:
            cues_by_seg: dict[str, list[TimingCue]] = {}
            for cue in group_cues:
                cues_by_seg.setdefault(cue.segment_id, []).append(cue)
            if len(batch_segs) == 1 and batch_segs[0].render_key:
                seg = batch_segs[0]
                t_key = cache.timing_cache_key(seg.render_key, sample_rate, ALIGNER_VERSION)
                try:
                    cache.put_timing(
                        t_key,
                        {
                            "render_key": seg.render_key,
                            "sample_rate": sample_rate,
                            "aligner_version": ALIGNER_VERSION,
                            "duration_samples": batch_end - batch_start,
                            "cues": _cues_to_relative_records(group_cues, batch_start),
                        },
                        environ=environ,
                    )
                except OSError:
                    pass
            elif len(batch_segs) > 1:
                for seg in batch_segs:
                    sc = cues_by_seg.get(seg.id)
                    if not sc or not seg.render_key:
                        continue
                    seg_lo = sc[0].start_sample
                    seg_hi = sc[-1].end_sample
                    t_key = cache.timing_cache_key(seg.render_key, sample_rate, ALIGNER_VERSION)
                    try:
                        cache.put_timing(
                            t_key,
                            {
                                "render_key": seg.render_key,
                                "sample_rate": sample_rate,
                                "aligner_version": ALIGNER_VERSION,
                                "duration_samples": seg_hi - seg_lo,
                                "cues": _cues_to_relative_records(sc, seg_lo),
                            },
                            environ=environ,
                        )
                    except OSError:
                        pass

    all_cues.sort(key=lambda c: (c.start_sample, 0 if c.kind == "cue" else 1, c.end_sample))
    write_timing(timing_path, all_cues)
    if keep != "nothing":
        take.artifact("timing", TIMING_FILENAME)
    return _summarize_cues(
        take,
        timing_path,
        all_cues,
        sample_rate,
        cached_segments=cached_segments,
        computed_segments=computed_segments,
        reused_file=False,
    )
