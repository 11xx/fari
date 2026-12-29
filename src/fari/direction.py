"""How an accent is worded for a speech model, and where it joins a delivery.

Every accent sent to a model is decided here, so all segments and requests of
one reading carry the same words in the same place, or the same language code.
Wording, position and code are data because models differ in what they hold.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import re

SUPPORT_LEVELS: tuple[str, ...] = ("native", "directed", "unverified", "unavailable")
LEAD = "lead"
TRAIL = "trail"


@dataclass(frozen=True)
class Wording:
    """One accent as a model is asked for it, in words, by a code, or both."""

    phrase: str = ""
    position: str = TRAIL
    # BCP-47 code sent in the speech config on APIs that accept one, or empty.
    language_code: str = ""


# Accent id to display label, in listing order.
LABELS: dict[str, str] = {
    "american": "American",
    "british": "British",
    "irish": "Irish",
    "scottish": "Scottish",
    "australian": "Australian",
    "indian": "Indian English",
}
# Accents every route is asked about; further ones are listed where a route has voices for them.
COMMON = tuple(LABELS)

WORDINGS: dict[str, Wording] = {
    "american": Wording("Speak with an american accent"),
    "british": Wording("Speak with a british accent"),
    "irish": Wording("Speak with an irish accent"),
    "scottish": Wording("Speak with a scottish accent"),
    "australian": Wording("Speak with an australian accent"),
    "indian": Wording("Speak with an indian accent"),
}

# The Gemini API holds an accent by its language code, and accent words in the
# style work against it. Only codes heard to work belong here: the API takes
# others, such as en-IE, and ignores them.
_GEMINI_CODES: dict[str, Wording] = {
    "american": Wording(language_code="en-US"),
    "british": Wording(language_code="en-GB"),
    "australian": Wording(language_code="en-AU"),
    "indian": Wording(language_code="en-IN"),
}

# Overrides by the route's model name, then accent id. A model behind another
# provider has its own name and its own entry, because its API may differ.
MODEL_WORDINGS: dict[str, dict[str, Wording]] = {
    "gemini-3.8-flash-tts": _GEMINI_CODES,
    "gemini-3.8-flash-lite-tts": _GEMINI_CODES,
}

# Words in a delivery that were heard to turn a requested accent back into the
# model's own, by the route's model name. "deliberate" does it beside other solemn
# words more often than alone, and "sober" was only heard to beside "deliberate".
# Extend it by measurement only.
_GEMINI_BREAKING = frozenset({"sober", "deliberate"})
ACCENT_BREAKING_WORDS: dict[str, frozenset[str]] = {
    "gemini-3.8-flash-tts": _GEMINI_BREAKING,
    "gemini-3.8-flash-lite-tts": _GEMINI_BREAKING,
}
# Accents a model falls back to, which no delivery word can lose.
_DEFAULT_ACCENTS = frozenset({"", "neutral", "american"})

_SEPARATOR = "; "
_PHRASE_BREAK = re.compile(r"(\s*[,;]\s*(?:(?:and|but)\s+)?|\s+(?:and|but)\s+)", re.IGNORECASE)
_UNLISTED_PHRASE = re.compile(r"Speak with an? [^;,]+ accent")


def label(accent: str) -> str:
    """Return the display label for a normalized accent id."""
    return LABELS.get(accent, accent.title())


def wording(accent: str, model: str = "") -> Wording:
    """Return the wording for a normalized accent id on ``model``."""
    override = MODEL_WORDINGS.get(model, {}).get(accent)
    if override is not None:
        return override
    if accent in WORDINGS:
        return WORDINGS[accent]
    article = "an" if accent[:1] in set("aeiou") else "a"
    return Wording(f"Speak with {article} {accent} accent")


def is_sent(accent: str, support: str) -> bool:
    """Report whether an accent needs a direction at this level of support."""
    if support not in SUPPORT_LEVELS:
        raise ValueError(f"accent support must be one of {', '.join(SUPPORT_LEVELS)}, not {support!r}")
    return bool(accent) and accent != "neutral" and support in {"directed", "unverified"}


def hold_accent(delivery: str, accent: str, model: str = "") -> str:
    """Drop the phrases of ``delivery`` that would make ``model`` lose ``accent``.

    ``accent`` is the one the listener should hear, native voices included. The
    whole phrase around a breaking word goes, so what is left still reads as a
    direction. Every direction sent beside an accent passes through here.
    """
    words = ACCENT_BREAKING_WORDS.get(model)
    if not words or accent in _DEFAULT_ACCENTS:
        return delivery
    breaking = re.compile(rf"\b(?:{'|'.join(map(re.escape, sorted(words)))})\b", re.IGNORECASE)
    if not breaking.search(delivery):
        return delivery
    # Phrases sit at even places and the separators between them at odd ones.
    pieces = _PHRASE_BREAK.split(delivery.strip())
    kept = ""
    for i in range(0, len(pieces), 2):
        if pieces[i] and not breaking.search(pieces[i]):
            kept += (pieces[i - 1] if kept else "") + pieces[i]
    return kept


def compose(delivery: str, accent: str, *, support: str, model: str = "") -> str:
    """Join ``delivery`` with the direction for a normalized accent id.

    A native voice needs no direction and an unavailable accent gains nothing
    from one, so neither adds words. Composing twice is the same as composing
    once.
    """
    base = strip(delivery)
    if support != "unavailable":
        base = hold_accent(base, accent, model)
    if not is_sent(accent, support):
        return base
    chosen = wording(accent, model)
    if not (base and chosen.phrase):
        return base or chosen.phrase
    pair = (chosen.phrase, base) if chosen.position == LEAD else (base, chosen.phrase)
    return _SEPARATOR.join(pair)


def language_code(accent: str, model: str = "") -> str:
    """Return the structured language code ``model`` takes for an accent, or empty."""
    return wording(accent, model).language_code if accent else ""


def accepts_code(code: str, model: str) -> bool:
    """Report whether ``model`` is known to take ``code``."""
    return any(w.language_code == code for w in MODEL_WORDINGS.get(model, {}).values())


def _phrases(position: str | None = None) -> set[str]:
    tables = [WORDINGS, *MODEL_WORDINGS.values()]
    return {w.phrase for t in tables for w in t.values() if w.phrase and position in {None, w.position}}


def strip(style: str) -> str:
    """Return ``style`` without an accent direction composed into it."""
    known = _phrases()
    text = str(style or "").strip()
    for phrase in sorted(known, key=len, reverse=True):
        if text == phrase:
            return ""
        if text.startswith(phrase + _SEPARATOR):
            return text[len(phrase + _SEPARATOR) :].strip()
        if text.endswith(_SEPARATOR + phrase):
            return text[: -len(_SEPARATOR + phrase)].strip()
    head, separator, tail = text.rpartition(_SEPARATOR)
    if _UNLISTED_PHRASE.fullmatch(tail):
        return head.strip() if separator else ""
    return text


def join(pieces: Iterable[str]) -> str:
    """Join a request style with segment styles, keeping a leading accent first."""
    ordered = list(dict.fromkeys(p.strip() for p in pieces if p.strip()))
    leading = _phrases(LEAD)
    accents: list[str] = []
    rest: list[str] = []
    for piece in ordered:
        phrase = next(
            (p for p in leading if piece == p or piece.startswith(p + _SEPARATOR)), ""
        )
        if phrase:
            accents.append(phrase)
            piece = strip(piece)
        if piece:
            rest.append(piece)
    return _SEPARATOR.join(dict.fromkeys([*accents, *rest]))
