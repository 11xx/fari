"""Per-take and per-line lip-sync phoneme and viseme derivation (``fari.lipsync/1``).

Builds on ``fari.timing/1`` word and point-cue timings rather than engine
internals, so every voice route (local Kokoro and cloud providers) produces
synchronized IPA phoneme streams and Rhubarb / Preston Blair 9-shape visemes
(``A``..``H`` plus ``X`` rest).

Coordinates are stored in authoritative integer samples (``start_sample``,
``end_sample``, ``sample_rate``) with derived float seconds rounded to six
decimal places.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import errors, export as export_mod, library, timing

LIPSYNC_SCHEMA = "fari.lipsync/1"
LIPSYNC_FILENAME = "lipsync.json"

VISEME_SETS: tuple[str, ...] = ("rhubarb", "preston-blair")
DEFAULT_VISEME_SET = "rhubarb"
DEFAULT_MIN_REST_MS = 40.0

VISEMES: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H", "X")
VISEME_DESCRIPTIONS: dict[str, str] = {
    "A": "closed bilabial (p, b, m)",
    "B": "clenched or neutral consonants and close front vowels",
    "C": "open-mid vowels",
    "D": "wide-open vowels",
    "E": "rounded mid vowels",
    "F": "puckered lips (u, w, y)",
    "G": "upper teeth on lower lip (f, v)",
    "H": "tongue tip, liquids, and dental fricatives (l, r, th)",
    "X": "silence or closed rest mouth",
}

_PAUSE_CUE_NAMES = frozenset({"pause", "long_pause"})
_CHUNK_SPLIT_RE = re.compile(r"[\s_./|\u2016]+")
_SKIP_IPA_CHARS = frozenset("ˈˌ͜͡˥˦˧˨˩0123456789'\".,;:!?()[]{}-")
_LONG_MARK = "ː"
_HALF_LONG_MARK = "ˑ"

# Multi-character IPA units matched greedily (longest first).
_MULTI_CHAR_PHONEMES: tuple[str, ...] = (
    "tʃ",
    "dʒ",
    "tɕ",
    "dʑ",
    "ts",
    "dz",
    "oʊ",
    "əʊ",
    "aɪ",
    "ɑɪ",
    "aʊ",
    "ɑʊ",
    "ɑu",
    "ɔɪ",
    "eɪ",
    "ju",
    "ɛə",
    "ɪə",
    "ʊə",
)

# Canonical 9-shape mapping shared by rhubarb and preston-blair modes.
# Short "a" maps to C; long "aː" is promoted to D inside map_phoneme_to_viseme.
_PHONEME_TO_VISEME: dict[str, str] = {
    # A: closed bilabial
    "p": "A",
    "b": "A",
    "m": "A",
    # B: clenched / neutral consonants and close front/central vowels
    "k": "B",
    "g": "B",
    "s": "B",
    "z": "B",
    "t": "B",
    "d": "B",
    "n": "B",
    "ŋ": "B",
    "tʃ": "B",
    "dʒ": "B",
    "tɕ": "B",
    "dʑ": "B",
    "ts": "B",
    "dz": "B",
    "ʃ": "B",
    "ʒ": "B",
    "ɕ": "B",
    "ʑ": "B",
    "ʂ": "B",
    "ʐ": "B",
    "ʈ": "B",
    "ɖ": "B",
    "c": "B",
    "ɟ": "B",
    "q": "B",
    "ʔ": "B",
    "x": "B",
    "χ": "B",
    "ç": "B",
    "ɣ": "B",
    "ʝ": "B",
    "ɲ": "B",
    "ɳ": "B",
    "ɴ": "B",
    "h": "B",
    "ɦ": "B",
    "j": "B",
    "ɪ": "B",
    "i": "B",
    "ɨ": "B",
    # C: open-mid vowels
    "ɛ": "C",
    "æ": "C",
    "e": "C",
    "eɪ": "C",
    "ɛə": "C",
    "ə": "C",
    "ʌ": "C",
    "ɜ": "C",
    "ɐ": "C",
    "ɚ": "C",
    "ɝ": "C",
    "ɘ": "C",
    "ɞ": "C",
    "a": "C",
    "ɪə": "C",
    # D: wide-open vowels (plus long aː handled explicitly)
    "ɑ": "D",
    "aɪ": "D",
    "ɑɪ": "D",
    "aʊ": "D",
    "ɑʊ": "D",
    "ɑu": "D",
    # E: rounded mid vowels
    "o": "E",
    "ɔ": "E",
    "oʊ": "E",
    "əʊ": "E",
    "ɔɪ": "E",
    "ɒ": "E",
    "ø": "E",
    "œ": "E",
    "ɵ": "E",
    "ɤ": "E",
    # F: puckered lips
    "u": "F",
    "ʊ": "F",
    "w": "F",
    "y": "F",
    "ʏ": "F",
    "ju": "F",
    "ʉ": "F",
    "ɯ": "F",
    "ɥ": "F",
    "ʍ": "F",
    "ʊə": "F",
    # G: upper teeth on lower lip
    "f": "G",
    "v": "G",
    "ʋ": "G",
    "ɱ": "G",
    "ɸ": "G",
    "β": "G",
    # H: tongue tip, liquids, and dental fricatives
    "l": "H",
    "ɫ": "H",
    "ɭ": "H",
    "ʎ": "H",
    "ʟ": "H",
    "r": "H",
    "ɹ": "H",
    "ɾ": "H",
    "ɻ": "H",
    "ɽ": "H",
    "ʀ": "H",
    "ʁ": "H",
    "θ": "H",
    "ð": "H",
}

# Relative acoustic duration weights so vowels receive naturally longer slices
# than stops and flaps. Length mark ː scales the weight by 1.35x.
_DIPHTHONGS = frozenset(
    {"aɪ", "ɑɪ", "aʊ", "ɑʊ", "ɑu", "ɔɪ", "oʊ", "əʊ", "eɪ", "ju", "ɛə", "ɪə", "ʊə"}
)
_FULL_VOWELS = frozenset(
    {
        "ɑ",
        "a",
        "æ",
        "ɛ",
        "e",
        "i",
        "ɪ",
        "ɨ",
        "o",
        "ɔ",
        "ɒ",
        "u",
        "ʊ",
        "y",
        "ʏ",
        "ø",
        "œ",
        "ɜ",
        "ʌ",
        "ɐ",
        "ɝ",
        "ɚ",
        "ɘ",
        "ɵ",
        "ɞ",
        "ɤ",
        "ʉ",
        "ɯ",
    }
)
_AFFRICATES = frozenset({"tʃ", "dʒ", "tɕ", "dʑ", "ts", "dz"})
_FRICATIVES = frozenset(
    {
        "f",
        "v",
        "θ",
        "ð",
        "s",
        "z",
        "ʃ",
        "ʒ",
        "ɕ",
        "ʑ",
        "ʂ",
        "ʐ",
        "x",
        "χ",
        "ç",
        "h",
        "ɦ",
        "ɸ",
        "β",
        "ɣ",
        "ʝ",
        "ʁ",
    }
)
_NASALS = frozenset({"m", "n", "ŋ", "ɲ", "ɳ", "ɴ", "ɱ"})
_LIQUIDS_AND_GLIDES = frozenset(
    {"l", "ɫ", "ɭ", "ʎ", "ʟ", "r", "ɹ", "ɻ", "ʀ", "w", "j", "ɥ", "ʍ", "ʋ"}
)
_FLAPS = frozenset({"ɾ", "ɽ"})
_PLOSIVES = frozenset({"p", "b", "t", "d", "k", "g", "c", "ɟ", "q", "ʈ", "ɖ", "ʔ"})

# Orthographic digraphs used only when espeak-ng is unavailable or returns empty.
_FALLBACK_DIGRAPHS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ch", ("tʃ",)),
    ("sh", ("ʃ",)),
    ("th", ("θ",)),
    ("ph", ("f",)),
    ("ng", ("ŋ",)),
    ("qu", ("k", "w")),
    ("wh", ("w",)),
    ("oo", ("u",)),
    ("ee", ("i",)),
    ("ea", ("i",)),
    ("ai", ("eɪ",)),
    ("ay", ("eɪ",)),
    ("au", ("ɔ",)),
    ("aw", ("ɔ",)),
    ("oi", ("ɔɪ",)),
    ("oy", ("ɔɪ",)),
    ("ou", ("aʊ",)),
    ("ow", ("aʊ",)),
    ("ck", ("k",)),
)

_FALLBACK_LETTERS: dict[str, tuple[str, ...]] = {
    "a": ("æ",),
    "b": ("b",),
    "c": ("k",),
    "d": ("d",),
    "e": ("ɛ",),
    "f": ("f",),
    "g": ("g",),
    "h": ("h",),
    "i": ("ɪ",),
    "j": ("dʒ",),
    "k": ("k",),
    "l": ("l",),
    "m": ("m",),
    "n": ("n",),
    "o": ("o",),
    "p": ("p",),
    "q": ("k",),
    "r": ("ɹ",),
    "s": ("s",),
    "t": ("t",),
    "u": ("ʊ",),
    "v": ("v",),
    "w": ("w",),
    "x": ("k", "s"),
    "y": ("j",),
    "z": ("z",),
}


@dataclass(frozen=True)
class PhonemeToken:
    """One parsed IPA phoneme with its mapped viseme and duration weight."""

    phoneme: str
    viseme: str
    weight: float
    is_long: bool = False


def _seconds(sample: int, sample_rate: int) -> float:
    return round(int(sample) / int(sample_rate), 6)


def _normalize_ipa_lookup(symbol: str) -> str:
    replaced = symbol.replace("ɡ", "g")
    decomposed = unicodedata.normalize("NFD", replaced)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.lower()


def _phoneme_weight(normalized: str, *, length_scale: float = 1.0) -> float:
    if normalized in _DIPHTHONGS:
        base = 1.9
    elif normalized == "ə":
        base = 1.0
    elif normalized in _FULL_VOWELS:
        base = 1.5
    elif normalized in _AFFRICATES:
        base = 1.1
    elif normalized in _FRICATIVES:
        base = 1.0
    elif normalized in _NASALS:
        base = 0.9
    elif normalized in _LIQUIDS_AND_GLIDES:
        base = 0.85
    elif normalized in _FLAPS:
        base = 0.45
    elif normalized in _PLOSIVES:
        base = 0.65
    else:
        base = 0.9
    return round(base * length_scale, 4)


def map_phoneme_to_viseme(
    phoneme: str,
    *,
    is_long: bool = False,
    viseme_set: str = DEFAULT_VISEME_SET,
) -> str:
    """Map an IPA phoneme symbol to a canonical viseme code (``A``..``H``, ``X``)."""
    if viseme_set not in VISEME_SETS:
        raise ValueError(f"unsupported viseme set: {viseme_set!r}")
    raw = phoneme.strip()
    if not raw:
        return "X"
    long_flag = is_long or _LONG_MARK in raw
    cleaned = raw.replace(_LONG_MARK, "").replace(_HALF_LONG_MARK, "")
    cleaned = cleaned.replace("ˈ", "").replace("ˌ", "").strip()
    if not cleaned:
        return "X"
    norm = _normalize_ipa_lookup(cleaned)
    if norm == "a" and long_flag:
        return "D"
    return _PHONEME_TO_VISEME.get(norm, "B")


def _split_ipa_units(chunk: str) -> list[tuple[str, float]]:
    """Split a chunk into ``(base_plus_combining, length_scale)`` units."""
    units: list[tuple[str, float]] = []
    for ch in chunk:
        if ch in _SKIP_IPA_CHARS:
            continue
        if ch == _LONG_MARK:
            if units:
                prev_sym, prev_scale = units[-1]
                units[-1] = (prev_sym, max(prev_scale, 1.35))
            continue
        if ch == _HALF_LONG_MARK:
            if units:
                prev_sym, prev_scale = units[-1]
                units[-1] = (prev_sym, max(prev_scale, 1.15))
            continue
        if unicodedata.category(ch) == "Mn":
            if units:
                prev_sym, prev_scale = units[-1]
                units[-1] = (prev_sym + ch, prev_scale)
            continue
        if ch.isalpha() or ch in ("ʔ", "ɾ", "ɹ", "ʁ", "ʃ", "ʒ", "θ", "ð", "ŋ", "ɡ"):
            units.append((ch, 1.0))
    return units


def tokenize_ipa_phonemes(
    ipa: str,
    *,
    viseme_set: str = DEFAULT_VISEME_SET,
) -> list[PhonemeToken]:
    """Parse an IPA string (optionally ``_``-separated) into ``PhonemeToken`` items."""
    if viseme_set not in VISEME_SETS:
        raise ValueError(f"unsupported viseme set: {viseme_set!r}")
    if not ipa or not ipa.strip():
        return []
    tokens: list[PhonemeToken] = []
    for chunk in _CHUNK_SPLIT_RE.split(ipa.strip()):
        if not chunk:
            continue
        units = _split_ipa_units(chunk)
        norm_units = [_normalize_ipa_lookup(sym) for sym, _ in units]
        idx = 0
        count = len(units)
        while idx < count:
            matched_len = 1
            matched_norm = norm_units[idx]
            if idx + 1 < count:
                pair = norm_units[idx] + norm_units[idx + 1]
                if pair in _MULTI_CHAR_PHONEMES:
                    matched_len = 2
                    matched_norm = pair
            if matched_len == 2:
                raw_sym = units[idx][0] + units[idx + 1][0]
                scale = max(units[idx][1], units[idx + 1][1])
            else:
                raw_sym = units[idx][0]
                scale = units[idx][1]
            # Normalize precomposed/decomposed display symbol cleanly by dropping
            # only stress/length markers already excluded above and script-g.
            clean_sym = raw_sym.replace("ɡ", "g")
            is_long = scale >= 1.3
            viseme = map_phoneme_to_viseme(
                matched_norm, is_long=is_long, viseme_set=viseme_set
            )
            weight = _phoneme_weight(matched_norm, length_scale=scale)
            tokens.append(
                PhonemeToken(
                    phoneme=clean_sym,
                    viseme=viseme,
                    weight=weight,
                    is_long=is_long,
                )
            )
            idx += matched_len
    return tokens


def orthographic_to_phonemes(
    word: str,
    *,
    viseme_set: str = DEFAULT_VISEME_SET,
) -> list[PhonemeToken]:
    """Best-effort grapheme fallback when ``espeak-ng`` is unavailable or empty."""
    if viseme_set not in VISEME_SETS:
        raise ValueError(f"unsupported viseme set: {viseme_set!r}")
    decomposed = unicodedata.normalize("NFKD", word or "")
    ascii_letters = "".join(
        ch.lower() for ch in decomposed if ch.isascii() and ch.isalpha()
    )
    if not ascii_letters:
        return [
            PhonemeToken(
                phoneme="ə",
                viseme=map_phoneme_to_viseme("ə", viseme_set=viseme_set),
                weight=_phoneme_weight("ə"),
                is_long=False,
            )
        ]

    tokens: list[PhonemeToken] = []
    idx = 0
    n = len(ascii_letters)
    while idx < n:
        matched = False
        if idx + 1 < n:
            digraph = ascii_letters[idx : idx + 2]
            for key, phones in _FALLBACK_DIGRAPHS:
                if digraph == key:
                    for ph in phones:
                        norm = _normalize_ipa_lookup(ph)
                        tokens.append(
                            PhonemeToken(
                                phoneme=ph,
                                viseme=map_phoneme_to_viseme(norm, viseme_set=viseme_set),
                                weight=_phoneme_weight(norm),
                                is_long=False,
                            )
                        )
                    idx += 2
                    matched = True
                    break
        if matched:
            continue
        letter = ascii_letters[idx]
        phones = _FALLBACK_LETTERS.get(letter, ())
        for ph in phones:
            norm = _normalize_ipa_lookup(ph)
            tokens.append(
                PhonemeToken(
                    phoneme=ph,
                    viseme=map_phoneme_to_viseme(norm, viseme_set=viseme_set),
                    weight=_phoneme_weight(norm),
                    is_long=False,
                )
            )
        idx += 1
    if not tokens:
        return [
            PhonemeToken(
                phoneme="ə",
                viseme=map_phoneme_to_viseme("ə", viseme_set=viseme_set),
                weight=_phoneme_weight("ə"),
                is_long=False,
            )
        ]
    return tokens


def word_to_phonemes(
    word: str,
    *,
    language: str | None = None,
    viseme_set: str = DEFAULT_VISEME_SET,
) -> tuple[list[PhonemeToken], str, bool]:
    """Convert one word to ``(tokens, g2p_source, estimated)``."""
    voice = timing.resolve_espeak_voice(language)
    text = (word or "").strip()
    if text:
        raw_ipa = timing.text_to_phonemes(text, voice=voice)
        if raw_ipa:
            parsed = tokenize_ipa_phonemes(raw_ipa, viseme_set=viseme_set)
            if parsed:
                return parsed, "espeak-ng", False
    return orthographic_to_phonemes(text, viseme_set=viseme_set), "orthographic", True


def distribute_weighted_spans(
    start_sample: int,
    end_sample: int,
    weights: Sequence[float],
) -> list[tuple[int, int]]:
    """Partition ``[start_sample, end_sample]`` monotonically by ``weights``.

    Conserves integer samples exactly: ``sum(e - s) == end_sample - start_sample``
    with zero gaps and zero overlaps. When ``total_samples >= len(weights)``,
    every item receives at least one sample.
    """
    n = len(weights)
    if n == 0:
        return []
    lo = int(start_sample)
    hi = max(lo, int(end_sample))
    total_samples = hi - lo
    clean_weights = [max(0.01, float(w)) for w in weights]
    total_w = sum(clean_weights)
    if total_samples == 0:
        return [(lo, lo)] * n
    ensure_one = total_samples >= n

    spans: list[tuple[int, int]] = []
    cursor = lo
    cum_w = 0.0
    for idx, w in enumerate(clean_weights):
        cum_w += w
        if idx == n - 1:
            end = hi
        else:
            raw_end = lo + int(round(total_samples * (cum_w / total_w)))
            if ensure_one:
                remaining = n - 1 - idx
                end = max(cursor + 1, min(hi - remaining, raw_end))
            else:
                end = max(cursor, min(hi, raw_end))
        spans.append((cursor, end))
        cursor = end
    return spans


def distribute_word_phonemes(
    word: str,
    start_sample: int,
    end_sample: int,
    sample_rate: int,
    *,
    spoken: str | None = None,
    language: str | None = None,
    timing_estimated: bool = False,
    viseme_set: str = DEFAULT_VISEME_SET,
) -> tuple[list[dict[str, Any]], bool]:
    """Derive timed phoneme records for one word spanning ``[start_sample, end_sample]``."""
    g2p_input = (spoken or word).strip()
    tokens, g2p_source, g2p_estimated = word_to_phonemes(
        g2p_input,
        language=language,
        viseme_set=viseme_set,
    )
    spans = distribute_weighted_spans(
        start_sample,
        end_sample,
        [tok.weight for tok in tokens],
    )
    is_est = bool(timing_estimated or g2p_estimated)
    records: list[dict[str, Any]] = []
    for tok, (ps, pe) in zip(tokens, spans):
        records.append(
            {
                "phoneme": tok.phoneme,
                "viseme": tok.viseme,
                "start_sample": ps,
                "end_sample": pe,
                "start_seconds": _seconds(ps, sample_rate),
                "end_seconds": _seconds(pe, sample_rate),
                "word": word,
                "spoken": g2p_input,
                "g2p": g2p_source,
                "estimated": is_est,
            }
        )
    return records, is_est


def _make_mouth_cue(
    start_sample: int,
    end_sample: int,
    sample_rate: int,
    value: str,
    *,
    speaker: str | None,
    segment_id: str | None,
    phonemes: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "start": _seconds(start_sample, sample_rate),
        "end": _seconds(end_sample, sample_rate),
        "start_sample": int(start_sample),
        "end_sample": int(end_sample),
        "value": value,
        "speaker": speaker,
        "segment_id": segment_id,
        "phonemes": list(phonemes),
    }


def _to_line_viseme(cue: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "start": cue["start"],
        "end": cue["end"],
        "start_sample": cue["start_sample"],
        "end_sample": cue["end_sample"],
        "value": cue["value"],
        "phonemes": list(cue.get("phonemes") or ()),
    }


def coalesce_visemes(
    cues: Sequence[Mapping[str, Any]],
    sample_rate: int,
    *,
    match_owner: bool = True,
) -> list[dict[str, Any]]:
    """Coalesce adjacent positive-duration cues sharing the same viseme value."""
    out: list[dict[str, Any]] = []
    for raw in cues:
        ss = int(raw["start_sample"])
        es = int(raw["end_sample"])
        if es <= ss:
            continue
        value = str(raw["value"])
        speaker = raw.get("speaker")
        segment_id = raw.get("segment_id")
        phones = [str(p) for p in (raw.get("phonemes") or ())]
        if (
            out
            and out[-1]["value"] == value
            and out[-1]["end_sample"] == ss
            and (
                not match_owner
                or (
                    out[-1]["speaker"] == speaker
                    and out[-1]["segment_id"] == segment_id
                )
            )
        ):
            out[-1]["end_sample"] = es
            out[-1]["end"] = _seconds(es, sample_rate)
            out[-1]["phonemes"].extend(phones)
        else:
            out.append(
                _make_mouth_cue(
                    ss,
                    es,
                    sample_rate,
                    value,
                    speaker=speaker,
                    segment_id=segment_id,
                    phonemes=phones,
                )
            )
    return out


def _quantize_sample(sample: int, sample_rate: int, fps: float, max_sample: int) -> int:
    frame = round(sample * fps / sample_rate)
    quantized = int(round(frame * sample_rate / fps))
    return max(0, min(max_sample, quantized))


def quantize_mouth_cues(
    cues: Sequence[Mapping[str, Any]],
    sample_rate: int,
    fps: float,
    *,
    total_samples: int,
) -> list[dict[str, Any]]:
    """Quantize mouth-cue boundaries to ``fps`` frame ticks without losing monotonicity."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be a positive finite number, got {fps!r}")
    max_sample = max(0, int(total_samples))
    if cues:
        max_sample = max(max_sample, max(int(c["end_sample"]) for c in cues))
    quantized: list[dict[str, Any]] = []
    cursor = 0
    for raw in cues:
        orig_s = int(raw["start_sample"])
        orig_e = int(raw["end_sample"])
        if orig_e <= orig_s:
            continue
        q_s = _quantize_sample(orig_s, sample_rate, fps, max_sample)
        q_e = _quantize_sample(orig_e, sample_rate, fps, max_sample)
        q_s = max(cursor, min(max_sample, q_s))
        q_e = max(q_s, min(max_sample, q_e))
        if q_e <= q_s:
            continue
        quantized.append(
            _make_mouth_cue(
                q_s,
                q_e,
                sample_rate,
                str(raw["value"]),
                speaker=raw.get("speaker"),
                segment_id=raw.get("segment_id"),
                phonemes=raw.get("phonemes") or (),
            )
        )
        cursor = q_e
    return coalesce_visemes(quantized, sample_rate, match_owner=True)


def _cue_record(cue: timing.TimingCue) -> dict[str, Any]:
    return {
        "cue": cue.spoken,
        "display": cue.display,
        "start_sample": cue.start_sample,
        "end_sample": cue.end_sample,
        "start_seconds": cue.start_seconds,
        "end_seconds": cue.end_seconds,
        "segment_id": cue.segment_id,
        "speaker": cue.speaker,
    }


def _has_pause_cue_in_span(
    pause_cues: Sequence[timing.TimingCue],
    gap_start: int,
    gap_end: int,
) -> bool:
    for pc in pause_cues:
        if pc.start_sample <= gap_end and pc.end_sample >= gap_start:
            return True
    return False


def _assemble_line_visemes(
    word_entries: Sequence[tuple[timing.TimingCue, list[dict[str, Any]]]],
    pause_cues: Sequence[timing.TimingCue],
    sample_rate: int,
    min_rest_samples: int,
    *,
    speaker: str,
    segment_id: str,
) -> list[dict[str, Any]]:
    """Build coalesced mouth cues (with interior ``X`` rests) for one line."""
    raw_events: list[dict[str, Any]] = []
    for wc, phonemes in word_entries:
        for ph in phonemes:
            if ph["end_sample"] > ph["start_sample"]:
                raw_events.append(
                    _make_mouth_cue(
                        ph["start_sample"],
                        ph["end_sample"],
                        sample_rate,
                        ph["viseme"],
                        speaker=speaker,
                        segment_id=segment_id,
                        phonemes=[ph["phoneme"]],
                    )
                )
    for pc in pause_cues:
        if pc.end_sample > pc.start_sample:
            raw_events.append(
                _make_mouth_cue(
                    pc.start_sample,
                    pc.end_sample,
                    sample_rate,
                    "X",
                    speaker=speaker,
                    segment_id=segment_id,
                )
            )
    if not raw_events:
        return []

    raw_events.sort(
        key=lambda c: (
            c["start_sample"],
            0 if c["value"] == "X" else 1,
            c["end_sample"],
        )
    )

    filled: list[dict[str, Any]] = []
    for ev in raw_events:
        ss = ev["start_sample"]
        es = ev["end_sample"]
        if not filled:
            filled.append(ev)
            continue
        prev = filled[-1]
        if ss < prev["end_sample"]:
            # Clamp minor overlap (e.g. provider tag overlapping neighboring word).
            if es <= prev["end_sample"]:
                continue
            ev["start_sample"] = prev["end_sample"]
            ev["start"] = _seconds(ev["start_sample"], sample_rate)
            filled.append(ev)
            continue
        gap = ss - prev["end_sample"]
        if gap > 0:
            if gap >= min_rest_samples or _has_pause_cue_in_span(
                pause_cues, prev["end_sample"], ss
            ):
                filled.append(
                    _make_mouth_cue(
                        prev["end_sample"],
                        ss,
                        sample_rate,
                        "X",
                        speaker=speaker,
                        segment_id=segment_id,
                    )
                )
            else:
                prev["end_sample"] = ss
                prev["end"] = _seconds(ss, sample_rate)
        filled.append(ev)

    return coalesce_visemes(filled, sample_rate, match_owner=True)


def build_lipsync(
    cues: Sequence[timing.TimingCue],
    *,
    take_id: str,
    reading_id: str,
    sample_rate: int,
    total_samples: int | None = None,
    viseme_set: str = DEFAULT_VISEME_SET,
    fps: float | None = None,
    min_rest_ms: float = DEFAULT_MIN_REST_MS,
    segment_texts: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build a ``fari.lipsync/1`` document from ``TimingCue`` records."""
    if viseme_set not in VISEME_SETS:
        raise ValueError(f"unsupported viseme set: {viseme_set!r}")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive integer, got {sample_rate!r}")
    if not math.isfinite(min_rest_ms) or min_rest_ms < 0:
        raise ValueError(f"min_rest_ms must be non-negative and finite, got {min_rest_ms!r}")
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError(f"fps must be a positive finite number, got {fps!r}")

    min_rest_samples = int(round(sample_rate * (min_rest_ms / 1000.0)))
    if total_samples is None:
        eff_total = max((c.end_sample for c in cues), default=0)
    else:
        eff_total = max(int(total_samples), max((c.end_sample for c in cues), default=0))

    sorted_cues = sorted(
        cues,
        key=lambda c: (c.start_sample, 0 if c.kind == "cue" else 1, c.end_sample),
    )

    by_seg: dict[str, list[timing.TimingCue]] = {}
    seg_order: list[str] = []
    for cue in sorted_cues:
        sid = cue.segment_id
        if sid not in by_seg:
            by_seg[sid] = []
            seg_order.append(sid)
        by_seg[sid].append(cue)

    lines: list[dict[str, Any]] = []
    all_non_speech_cues: list[dict[str, Any]] = []
    all_pause_cues: list[timing.TimingCue] = []
    raw_mouth_cues: list[dict[str, Any]] = []
    any_estimated = False

    # Sort segments chronologically by their first cue.
    seg_order.sort(key=lambda sid: (by_seg[sid][0].start_sample, by_seg[sid][0].end_sample))

    for sid in seg_order:
        seg_cues = by_seg[sid]
        word_cues = [c for c in seg_cues if c.kind == "word"]
        point_cues = [c for c in seg_cues if c.kind == "cue"]
        pause_cues = [c for c in point_cues if c.spoken.lower() in _PAUSE_CUE_NAMES]
        all_pause_cues.extend(pause_cues)
        speaker = seg_cues[0].speaker if seg_cues else "narrator"

        line_phonemes: list[dict[str, Any]] = []
        word_entries: list[tuple[timing.TimingCue, list[dict[str, Any]]]] = []
        line_estimated = False
        for wc in word_cues:
            phones, word_est = distribute_word_phonemes(
                wc.display,
                wc.start_sample,
                wc.end_sample,
                sample_rate,
                spoken=wc.spoken,
                language=wc.language,
                timing_estimated=wc.estimated,
                viseme_set=viseme_set,
            )
            line_phonemes.extend(phones)
            word_entries.append((wc, phones))
            if word_est:
                line_estimated = True
        if any(c.estimated for c in seg_cues):
            line_estimated = True
        if line_estimated:
            any_estimated = True

        line_visemes = _assemble_line_visemes(
            word_entries,
            pause_cues,
            sample_rate,
            min_rest_samples,
            speaker=speaker,
            segment_id=sid,
        )

        # Insert inter-line or leading X rests into the flat take stream.
        if line_visemes:
            first_start = line_visemes[0]["start_sample"]
            if not raw_mouth_cues:
                if first_start >= min_rest_samples or (
                    first_start > 0 and _has_pause_cue_in_span(all_pause_cues, 0, first_start)
                ):
                    raw_mouth_cues.append(
                        _make_mouth_cue(
                            0,
                            first_start,
                            sample_rate,
                            "X",
                            speaker=None,
                            segment_id=None,
                        )
                    )
            else:
                prev_cue = raw_mouth_cues[-1]
                prev_end = prev_cue["end_sample"]
                if first_start < prev_end:
                    # Clamp minor overlap across segment boundaries.
                    trimmed: list[dict[str, Any]] = []
                    for vc in line_visemes:
                        if vc["end_sample"] <= prev_end:
                            continue
                        if vc["start_sample"] < prev_end:
                            vc = dict(vc)
                            vc["start_sample"] = prev_end
                            vc["start"] = _seconds(prev_end, sample_rate)
                        trimmed.append(vc)
                    line_visemes = trimmed
                else:
                    gap = first_start - prev_end
                    if gap > 0:
                        if gap >= min_rest_samples or _has_pause_cue_in_span(
                            all_pause_cues, prev_end, first_start
                        ):
                            raw_mouth_cues.append(
                                _make_mouth_cue(
                                    prev_end,
                                    first_start,
                                    sample_rate,
                                    "X",
                                    speaker=None,
                                    segment_id=None,
                                )
                            )
                        else:
                            prev_cue["end_sample"] = first_start
                            prev_cue["end"] = _seconds(first_start, sample_rate)
            raw_mouth_cues.extend(line_visemes)

        cue_records = [_cue_record(c) for c in point_cues]
        all_non_speech_cues.extend(cue_records)

        if word_cues:
            line_start = word_cues[0].start_sample
            line_end = word_cues[-1].end_sample
        else:
            line_start = seg_cues[0].start_sample
            line_end = seg_cues[-1].end_sample
        if segment_texts and sid in segment_texts:
            line_text = segment_texts[sid]
        else:
            line_text = " ".join(wc.display for wc in word_cues)

        lines.append(
            {
                "segment_id": sid,
                "speaker": speaker,
                "start_sample": line_start,
                "end_sample": line_end,
                "start_seconds": _seconds(line_start, sample_rate),
                "end_seconds": _seconds(line_end, sample_rate),
                "text": line_text,
                "estimated": line_estimated,
                "phonemes": line_phonemes,
                "visemes": [_to_line_viseme(v) for v in line_visemes],
                "cues": cue_records,
            }
        )

    # Trailing silence (or full-take rest when there are no speech visemes).
    if not raw_mouth_cues:
        if eff_total > 0 and (
            eff_total >= min_rest_samples
            or _has_pause_cue_in_span(all_pause_cues, 0, eff_total)
        ):
            raw_mouth_cues.append(
                _make_mouth_cue(
                    0,
                    eff_total,
                    sample_rate,
                    "X",
                    speaker=None,
                    segment_id=None,
                )
            )
    else:
        tail_start = raw_mouth_cues[-1]["end_sample"]
        tail_gap = eff_total - tail_start
        if tail_gap > 0 and (
            tail_gap >= min_rest_samples
            or _has_pause_cue_in_span(all_pause_cues, tail_start, eff_total)
        ):
            raw_mouth_cues.append(
                _make_mouth_cue(
                    tail_start,
                    eff_total,
                    sample_rate,
                    "X",
                    speaker=None,
                    segment_id=None,
                )
            )

    mouth_cues = coalesce_visemes(raw_mouth_cues, sample_rate, match_owner=True)
    if fps is not None:
        mouth_cues = quantize_mouth_cues(
            mouth_cues,
            sample_rate,
            fps,
            total_samples=eff_total,
        )

    # Always project lines[].visemes[] from the finalized mouth_cues so both
    # views agree on every boundary (including bridged inter-line gaps and fps).
    by_line_visemes: dict[str, list[dict[str, Any]]] = {}
    for mc in mouth_cues:
        sid = mc.get("segment_id")
        if sid is not None:
            by_line_visemes.setdefault(sid, []).append(_to_line_viseme(mc))
    for line in lines:
        line["visemes"] = by_line_visemes.get(line["segment_id"], [])

    # Drop the internal phonemes list only? No, keep phonemes on lines[].visemes[]
    # and keep flat mouth_cues[] Rhubarb-compatible with the documented fields.
    flat_mouth_cues = [
        {
            "start": mc["start"],
            "end": mc["end"],
            "start_sample": mc["start_sample"],
            "end_sample": mc["end_sample"],
            "value": mc["value"],
            "speaker": mc["speaker"],
            "segment_id": mc["segment_id"],
        }
        for mc in mouth_cues
    ]

    all_non_speech_cues.sort(
        key=lambda c: (c["start_sample"], c["end_sample"], c["cue"])
    )

    return {
        "schema": LIPSYNC_SCHEMA,
        "take_id": take_id,
        "reading_id": reading_id,
        "sample_rate": sample_rate,
        "total_samples": eff_total,
        "viseme_set": viseme_set,
        "fps": None if fps is None else float(fps),
        "estimated": any_estimated,
        "lines": lines,
        "non_speech_cues": all_non_speech_cues,
        "mouth_cues": flat_mouth_cues,
    }


def resolve_output_path(out: str | Path, *, cwd: Path | None = None) -> Path:
    """Resolve an explicit ``--out`` path (writing ``lipsync.json`` inside a directory)."""
    base_cwd = Path.cwd() if cwd is None else cwd
    raw = str(out)
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = base_cwd / candidate
    resolved = Path(os.path.abspath(str(candidate)))
    if resolved.is_dir() or raw.endswith(("/", os.sep)):
        return resolved / LIPSYNC_FILENAME
    return resolved


def write_lipsync(
    path: Path,
    payload: Mapping[str, Any],
    *,
    force: bool = False,
) -> Path:
    """Write a ``fari.lipsync/1`` JSON document atomically."""
    if path.exists() and not force:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"output file already exists: {path} (use --force to overwrite)",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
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
            handle.write(text)
            handle.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return path


def _take_total_samples(
    take: library.Take,
    timeline_entries: Sequence[Mapping[str, Any]],
    cues: Sequence[timing.TimingCue],
) -> int:
    candidates: list[int] = [c.end_sample for c in cues]
    for entry in timeline_entries:
        end_s = entry.get("end_sample")
        if not isinstance(end_s, bool) and isinstance(end_s, int) and end_s >= 0:
            candidates.append(end_s)
    batches = take.manifest.get("batches")
    if isinstance(batches, list):
        for batch in batches:
            if not isinstance(batch, Mapping):
                continue
            end_s = batch.get("end_sample")
            if not isinstance(end_s, bool) and isinstance(end_s, int) and end_s >= 0:
                candidates.append(end_s)
    return max(candidates, default=0)


def compute_take_lipsync(
    take_or_path: library.Take | Path | str,
    *,
    viseme_set: str = DEFAULT_VISEME_SET,
    fps: float | None = None,
    min_rest_ms: float = DEFAULT_MIN_REST_MS,
    recompute_timing: bool = False,
    timing_method: str = "auto",
    cache_enabled: bool = True,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compute ``fari.lipsync/1`` data for a take (auto-computing timing if needed)."""
    if viseme_set not in VISEME_SETS:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported viseme set: {viseme_set!r}",
        )
    if not math.isfinite(min_rest_ms) or min_rest_ms < 0:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"--min-rest-ms must be a non-negative finite number, got {min_rest_ms!r}",
        )
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"--fps must be a positive finite number, got {fps!r}",
        )

    take = timing._load_take_object(take_or_path)
    timing_summary = timing.compute_take_timing(
        take,
        method=timing_method,
        recompute=recompute_timing,
        cache_enabled=cache_enabled,
        environ=environ,
    )
    cues = [timing.TimingCue.from_dict(rec) for rec in timing_summary["cues"]]
    sample_rate = int(timing_summary["sample_rate"])
    timeline_entries = export_mod.read_timeline(take)
    total_samples = _take_total_samples(take, timeline_entries, cues)
    segments_by_id = timing._load_segments_for_take(take, timeline_entries)
    segment_texts = {sid: seg.text for sid, seg in segments_by_id.items()}

    return build_lipsync(
        cues,
        take_id=take.id,
        reading_id=take.reading.id,
        sample_rate=sample_rate,
        total_samples=total_samples,
        viseme_set=viseme_set,
        fps=fps,
        min_rest_ms=min_rest_ms,
        segment_texts=segment_texts,
    )
