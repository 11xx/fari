"""Route voice families, roster metadata, and cast pin lookup."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
from typing import Any, NamedTuple

from . import catalog, direction, engine, language, script, synth, voice_library
from .catalog import route_family

# Canonical family ids (one per distinct voice roster) and display labels.
FAMILY_LABELS: dict[str, str] = {
    "kokoro": "Kokoro",
    "gemini": "Gemini",
    "openai": "OpenAI",
    "elevenlabs": "ElevenLabs",
    "openrouter-qwen3": "Qwen3",
}

FAMILY_ORDER: tuple[str, ...] = (
    "kokoro",
    "gemini",
    "openai",
    "elevenlabs",
    "openrouter-qwen3",
)

KOKORO_LANGUAGES: dict[str, str] = {
    "a": "American",
    "b": "British",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "j": "Japanese",
    "p": "Portuguese",
    "z": "Mandarin",
}

KOKORO_LANGUAGE_TAGS: dict[str, str] = {
    "a": "en", "b": "en", "e": "es", "f": "fr", "h": "hi", "i": "it", "j": "ja", "p": "pt", "z": "zh",
}

KOKORO_GENDERS: dict[str, str] = {
    "f": "female",
    "m": "male",
}

# Short descriptions and gender tags for cloud rosters, matching provider catalogs.
GEMINI_VOICE_META: dict[str, tuple[str, str]] = {
    "Zephyr": ("Bright", "female"),
    "Puck": ("Upbeat", "male"),
    "Charon": ("Informative", "male"),
    "Kore": ("Firm", "female"),
    "Fenrir": ("Excitable", "male"),
    "Leda": ("Youthful", "female"),
    "Orus": ("Firm", "male"),
    "Aoede": ("Breezy", "female"),
    "Callirrhoe": ("Easy-going", "female"),
    "Autonoe": ("Bright", "female"),
    "Enceladus": ("Breathy", "male"),
    "Iapetus": ("Clear", "male"),
    "Umbriel": ("Easy-going", "male"),
    "Algieba": ("Smooth", "male"),
    "Despina": ("Smooth", "female"),
    "Erinome": ("Clear", "female"),
    "Algenib": ("Gravelly", "male"),
    "Rasalgethi": ("Informative", "male"),
    "Laomedeia": ("Upbeat", "female"),
    "Achernar": ("Soft", "female"),
    "Alnilam": ("Firm", "male"),
    "Schedar": ("Even", "male"),
    "Gacrux": ("Mature", "female"),
    "Pulcherrima": ("Forward", "female"),
    "Achird": ("Friendly", "male"),
    "Zubenelgenubi": ("Casual", "male"),
    "Vindemiatrix": ("Gentle", "female"),
    "Sadachbia": ("Lively", "male"),
    "Sadaltager": ("Knowledgeable", "male"),
    "Sulafat": ("Warm", "female"),
}

OPENAI_VOICE_META: dict[str, tuple[str, str]] = {
    "alloy": ("Neutral, balanced", "neutral"),
    "ash": ("Warm, male", "male"),
    "ballad": ("Expressive, warm", "male"),
    "coral": ("Clear, female", "female"),
    "echo": ("Smooth, male", "male"),
    "fable": ("Storytelling, British", "neutral"),
    "nova": ("Bright, female", "female"),
    "onyx": ("Deep, male", "male"),
    "sage": ("Calm, measured", "female"),
    "shimmer": ("Soft, female", "female"),
    "verse": ("Versatile, expressive", "male"),
}

ELEVENLABS_VOICE_META: dict[str, tuple[str, str]] = {
    "Sarah": ("Soft, female", "female"),
    "George": ("Warm, British male", "male"),
    "Roger": ("Confident, male", "male"),
    "Laura": ("Upbeat, female", "female"),
    "Charlie": ("Casual, Australian male", "male"),
    "Callum": ("Hoarse, male", "male"),
    "River": ("Calm, neutral", "neutral"),
    "Harry": ("Anxious, male", "male"),
    "Liam": ("Articulate, male", "male"),
    "Alice": ("Confident, British female", "female"),
    "Matilda": ("Warm, female", "female"),
    "Will": ("Friendly, male", "male"),
    "Jessica": ("Expressive, female", "female"),
    "Eric": ("Friendly, male", "male"),
    "Bella": ("Soft, female", "female"),
    "Chris": ("Casual, male", "male"),
    "Brian": ("Deep, male", "male"),
    "Daniel": ("Authoritative, British male", "male"),
    "Lily": ("Warm, British female", "female"),
    "Adam": ("Deep, male", "male"),
    "Bill": ("Trustworthy, male", "male"),
}

QWEN3_VOICE_META: dict[str, tuple[str, str]] = {
    "vivian": ("Bright, female", "female"),
    "serena": ("Warm, female", "female"),
    "uncle_fu": ("Deep, mature male", "male"),
    "dylan": ("Clear, male", "male"),
    "eric": ("Steady, male", "male"),
    "ryan": ("Dynamic, male", "male"),
    "aiden": ("Warm, male", "male"),
    "ono_anna": ("Japanese, female", "female"),
    "sohee": ("Korean, female", "female"),
}


OPENAI_VOICE_ACCENTS: dict[str, str] = {
    "alloy": "neutral",
    "ash": "american",
    "ballad": "american",
    "coral": "american",
    "echo": "american",
    "fable": "british",
    "nova": "american",
    "onyx": "american",
    "sage": "american",
    "shimmer": "american",
    "verse": "american",
}

ELEVENLABS_VOICE_ACCENTS: dict[str, str] = {
    "Sarah": "american",
    "George": "british",
    "Roger": "american",
    "Laura": "american",
    "Charlie": "australian",
    "Callum": "american",
    "River": "neutral",
    "Harry": "american",
    "Liam": "american",
    "Alice": "british",
    "Matilda": "american",
    "Will": "american",
    "Jessica": "american",
    "Eric": "american",
    "Bella": "american",
    "Chris": "american",
    "Brian": "american",
    "Daniel": "british",
    "Lily": "british",
    "Adam": "american",
    "Bill": "american",
}

# Languages these voices natively speak, which says nothing about an English accent.
QWEN3_VOICE_LANGUAGES: dict[str, str] = {
    "ono_anna": "ja",
    "sohee": "ko",
}

_ACCENT_ALIASES: dict[str, str] = {
    "natural": "",
    "us": "american",
    "usa": "american",
    "en-us": "american",
    "american english": "american",
    "uk": "british",
    "gb": "british",
    "en-gb": "british",
    "brit": "british",
    "british english": "british",
    "au": "australian",
    "aus": "australian",
    "en-au": "australian",
    "aussie": "australian",
    "ie": "irish",
    "en-ie": "irish",
    "england": "british",
    "winchester": "british",
    "ireland": "irish",
    "dublin": "irish",
    "australia": "australian",
    "scotland": "scottish",
    "glasgow": "scottish",
    "glaswegian": "scottish",
    "india": "indian",
    "canada": "canadian",
    "en-ca": "canadian",
    "en-nz": "new zealand",
    "kiwi": "new zealand",
    "en-za": "south african",
    "south africa": "south african",
    "geordie": "newcastle",
    "scouse": "liverpool",
    "mancunian": "manchester",
    "scot": "scottish",
    "en-sc": "scottish",
    "in": "indian",
    "en-in": "indian",
    "indian english": "indian",
    "es": "spanish",
    "fr": "french",
    "hi": "hindi",
    "it": "italian",
    "ja": "japanese",
    "jp": "japanese",
    "pt": "portuguese",
    "zh": "mandarin",
    "cmn": "mandarin",
    "ko": "korean",
}

VOICE_VARIETY_MODES: tuple[str, ...] = ("off", "rotate", "random", "any")
# Accent entry that leaves a speaker to the voice's own accent.
OWN_ACCENT = "natural"
VOICE_VARIETY_STATE_FILE = "voice-variety.json"


def normalize_accent(accent: str) -> str:
    """Normalize an accent preference label case-insensitively."""
    cleaned = " ".join(str(accent or "").strip().lower().split())
    if not cleaned:
        return ""
    return _ACCENT_ALIASES.get(cleaned, cleaned)


def accent_direction(accent: str, *, support: str = "directed", model: str = "") -> str:
    """Return the delivery instruction for ``accent``, or empty string."""
    return compose_accent_style("", accent, support=support, model=model)


def compose_accent_style(
    base_style: str, accent: str, *, support: str = "directed", model: str = ""
) -> str:
    """Join ``base_style`` with the direction for ``accent``."""
    return direction.compose(base_style, normalize_accent(accent), support=support, model=model)


@dataclass(frozen=True)
class VoiceInfo:
    """Display and matching metadata for one voice in a route family roster."""

    id: str
    label: str
    description: str
    gender: str = ""
    # Engine language code where the voice id carries one.
    lang: str = ""
    # English accent, empty for voices without one.
    accent: str = ""
    # Language tag of a voice made for one language, empty for multilingual voices.
    language: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "gender": self.gender,
            "accent": self.accent,
        }

    def to_catalog_dict(self, family: str) -> dict[str, str]:
        return {
            "id": self.id,
            "label": self.label,
            "family": family,
            "gender": self.gender,
            "lang": self.lang,
            "language": self.language,
            "accent": self.accent,
            "description": self.description,
        }


def scene_accent(speech: Mapping[str, Any], spec: catalog.RouteSpec) -> str:
    """Resolve the accent for the backend that will synthesize this request.

    A voice family's entry comes before the global one. An empty entry inherits
    and "natural" asks for no accent.
    """
    shared = (speech.get("accents") or {}).get(route_family(spec))
    return normalize_accent(str(shared or speech.get("accent") or ""))


def speaker_accent(cast_cfg: Mapping[str, Any] | None, speaker: str, scene: str) -> str:
    """Return the accent asked of ``speaker``: their own cast entry, then the scene's.

    An entry of "natural" asks for none, whatever the scene has.
    """
    entry = cast_entry_for(cast_cfg, speaker)
    own = str((entry or {}).get("accent") or "").strip()
    return normalize_accent(own if own else scene)


def heard_accent(spec: catalog.RouteSpec, accent: str, voice: str) -> str:
    """Return the English accent a request for ``voice`` should come out with, or empty."""
    info = describe_voice(route_family(spec), voice)
    if info.language not in {"", "en"}:
        return ""
    return normalize_accent(accent) or info.accent


def directed_style(spec: catalog.RouteSpec, delivery: str, accent: str, voice: str) -> str:
    """Return the direction sent for ``delivery`` when ``voice`` is asked for ``accent``."""
    norm = normalize_accent(accent)
    if norm:
        delivery = direction.compose(
            delivery, norm, support=accent_support(spec, norm, voice), model=spec.model
        )
    return direction.hold_accent(delivery, heard_accent(spec, norm, voice), spec.model)


_ENGLISH_ACCENTS = frozenset(direction.LABELS) | frozenset(voice_library.ACCENT_IDS.values())


def settle_language(
    configuration: dict[str, Any], text: str, spec: catalog.RouteSpec | None, *, known: str = ""
) -> list[str]:
    """Fix the language of one reading in its own settings, and say what gives way to it.

    A language in the settings wins, then ``known`` from an earlier reading of
    the same script, then what ``text`` is surely written in. Accents of English
    and saved voices made for another language do not reach a text that is not
    English. A voice named for this reading and cast pins stay.
    """
    speech = configuration["speech"]
    tag = language.normalize(speech.get("language", ""))
    if tag == language.AUTO:
        if str(speech.get("gen_lang") or "a") not in engine.ENGLISH:
            # The local synthesizer was told how to pronounce this reading.
            return []
        tag = known or language.detect(text)
    speech["language"] = tag or language.AUTO
    target = language.foreign(speech)
    if not target:
        return []
    dropped: list[str] = []
    if spec is not None:
        accent = scene_accent(speech, spec)
        if accent in _ENGLISH_ACCENTS:
            dropped.append(f"the {direction.label(accent)} accent")
    if normalize_accent(str(speech.get("accent") or "")) in _ENGLISH_ACCENTS:
        speech["accent"] = ""
    speech["accents"] = {
        family: accent
        for family, accent in (speech.get("accents") or {}).items()
        if normalize_accent(str(accent)) not in _ENGLISH_ACCENTS
    }
    general = str(speech.get("gen_voice") or "").strip()
    saved = catalog.saved_voice(spec, speech)[0] if spec is not None else ""
    voices: dict[str, Any] = {}
    for key, value in (speech.get("voices") or {}).items():
        voice, exact = str(value or "").strip(), ":" in str(key)
        made_for = describe_voice(route_family(str(key)) if exact else str(key), voice).language
        if made_for in {"", target} or (exact and voice == general):
            voices[key] = value
    speech["voices"] = voices
    if spec is not None and saved and not catalog.saved_voice(spec, speech)[0]:
        dropped.append(f"voice {saved}")
    configuration["cast"] = {
        name: {k: v for k, v in entry.items() if k != "accent" or normalize_accent(str(v)) not in _ENGLISH_ACCENTS}
        if isinstance(entry, Mapping)
        else entry
        for name, entry in (configuration.get("cast") or {}).items()
    }
    if not dropped:
        return []
    verb = "is" if len(dropped) == 1 else "are"
    return [f"The text is in {language.label(target)}, so {' and '.join(dropped)} {verb} left out."]


def speaks(spec: catalog.RouteSpec, tag: str, roster: Sequence[str] = ()) -> bool:
    """Report whether ``spec`` can read a text in the language ``tag``.

    A multilingual voice is taken to speak every language, unless the catalog
    lists those of its model.
    """
    if spec.languages:
        return tag in spec.languages
    voices = roster or spec.voices
    made_for = {describe_voice(route_family(spec), v).language for v in voices}
    return not voices or bool(made_for & {"", tag}) or _library_speaks(spec, tag)


def _library_speaks(spec: catalog.RouteSpec, tag: str) -> bool:
    library = voice_library.load(spec.voice_library) if spec.voice_library else {}
    return any(language.primary(v.language_code) == tag for v in library.values())


def language_refusal(
    spec: catalog.RouteSpec, tag: str, *, routes: Mapping[str, catalog.RouteSpec] | None = None
) -> str:
    """Say that ``spec`` cannot read a language, and which routes are known to."""
    name = language.label(tag)
    ranked = [s for s in catalog.rank_routes(dict(routes) if routes else None) if s.route != spec.route]
    family = {s.route: {describe_voice(route_family(s), v).language for v in s.voices} for s in ranked}
    sure = [s.route for s in ranked if tag in s.languages or tag in family[s.route] or _library_speaks(s, tag)]
    likely = [s.route for s in ranked if s.voices and speaks(s, tag)]
    if sure:
        others = f"--route {sure[0]} can" + (f", and so can {' and '.join(sure[1:3])}" if sure[1:] else "")
    elif likely:
        others = f"a multilingual route such as {likely[0]} may"
    else:
        others = "no route in the catalog is known to"
    return (
        f"The text is in {name}, which {spec.route} cannot speak; {others}. "
        "If the text is in English, pass --language en."
    )


def language_mismatch(spec: catalog.RouteSpec, tag: str, voice: str) -> str:
    """Say that a chosen voice was made for another language than the text's, or nothing."""
    made_for = describe_voice(route_family(spec), voice).language
    if made_for in {"", tag}:
        return ""
    return (
        f"Voice {voice} was chosen, but it speaks {language.label(made_for)} and the text is in "
        f"{language.label(tag)}, so words may sound wrong."
    )


class VoicePool(NamedTuple):
    """Voices a speaker may be given, and whether the wanted gender had to be given up."""

    voices: tuple[str, ...]
    # Whether they natively have the wanted accent.
    native: bool = False
    gender_relaxed: bool = False


def voice_pool(
    family: str,
    roster: Sequence[str],
    *,
    library: str = "",
    accent: str = "",
    gender: str = "",
    avoided: Collection[str] = (),
    everything: bool = False,
    language: str = "en",
    text_language: str = "",
) -> VoicePool:
    """Return every voice that fits the listed traits, usable catalog voices first.

    ``roster`` holds the usable voices of the route and ``library`` names a
    larger listing it accepts. An accent is looked for in both. Without one, the
    roster is what the route offers. ``everything`` takes both whatever their
    accent or language. A trait nobody has is given up, gender before accent.
    ``text_language`` is the language of a text known not to be English, which
    every voice in the pool then speaks.
    """
    language = text_language or language
    shunned = {v.strip().lower() for v in avoided}
    listed = {v.lower() for v in roster}
    further = [v for v in (voice_library.load(library) if library else {}) if v not in listed]
    usable = [describe_voice(family, v) for v in roster if v.lower() not in shunned]
    larger = [describe_voice(family, v) for v in further if v not in shunned]
    norm = normalize_accent(accent)
    native: list[VoiceInfo] = []
    if everything:
        pool = [i for i in usable + larger if not text_language or i.language in {"", text_language}]
    else:
        pool = [info for info in usable if info.language in {"", language}]
        if text_language and not pool:
            pool = [info for info in larger if info.language == text_language]
        if norm:
            preferred = {v: i for i, v in enumerate(voice_library.narrators(library, norm))}
            native = [info for info in pool + larger if voice_matches_accent(info, norm)]
            pool = sorted(native, key=lambda i: preferred.get(i.id, len(preferred))) or pool
    fitting = [info for info in pool if info.gender == gender] if gender else pool
    # A listing without genders has none to miss.
    relaxed = not fitting and any(info.gender for info in pool)
    return VoicePool(tuple(info.id for info in fitting or pool), bool(native), relaxed)


def avoided_voices(speech: Mapping[str, Any], family: str) -> tuple[str, ...]:
    """Return the voices of ``family`` that are never drawn."""
    listed = (speech.get("voices_avoided") or {}).get(family)
    return tuple(str(v) for v in listed or ())


def gender_notice(spec: catalog.RouteSpec, gender: str, accent: str, text_language: str = "") -> str:
    """Say that no voice has both the wanted gender and accent, or speaks the text's language."""
    norm = normalize_accent(accent)
    kind = f"{gender} {language.label(text_language)}" if text_language else gender
    described = f"{kind} voice" + (f" with a {direction.label(norm)} accent" if norm else "")
    return f"{spec.route} has no {described}, using another gender"


def described_cast(cast: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Add to each cast entry the voice's display label and who its listing says it portrays."""
    out: dict[str, dict[str, Any]] = {}
    for speaker, entry in cast.items():
        family, voice = str(entry.get("family") or ""), str(entry.get("voice") or "")
        info = describe_voice(family, voice) if family and voice else None
        extra = {"label": info.label, "about": voice_library.about(info.description)} if info else {}
        out[speaker] = {**entry, **{k: v for k, v in extra.items() if v}}
    return out


def native_voices(
    spec: catalog.RouteSpec, accent: str, roster: Sequence[str] | None = None
) -> list[str]:
    """Return every voice of ``spec`` that natively has ``accent``.

    ``roster`` narrows the catalog voices to the usable ones. Voices from the
    route's library follow them.
    """
    norm = normalize_accent(accent)
    listed = spec.voices if roster is None else roster
    return [
        *voices_matching_accent(listed, route_family(spec), norm),
        *voice_library.with_accent(spec.voice_library, norm),
    ]


def all_voices(spec: catalog.RouteSpec) -> list[str]:
    """Return the catalog voices of ``spec`` and then the rest of its library, English first."""
    featured = {v.lower() for v in spec.voices}
    library = voice_library.load(spec.voice_library) if spec.voice_library else {}
    return [*spec.voices, *(v for v in library if v not in featured)]


def usable_voice(spec: catalog.RouteSpec, voice: str, roster: Sequence[str]) -> str:
    """Return the canonical id of ``voice`` when ``spec`` can speak with it, or empty string."""
    canonical = catalog._canonical_voice_name(spec, voice.strip()) if voice.strip() else None
    if canonical is None:
        return ""
    if canonical in roster or voice_library.find(spec.voice_library, canonical) is not None:
        return canonical
    return ""


def closest_voice(spec: catalog.RouteSpec, voices: Sequence[str], reference: str) -> str:
    """Return the voice most like ``reference``, by gender and then pitch."""
    family = route_family(spec)
    gender = describe_voice(family, reference).gender
    pitches = voice_library.PITCHES

    def distance(voice: str) -> tuple[bool, int]:
        pair = [voice_library.pitch(spec.voice_library, v) for v in (voice, reference)]
        steps = abs(pitches.index(pair[0]) - pitches.index(pair[1])) if set(pair) <= set(pitches) else 0
        return describe_voice(family, voice).gender != gender, steps

    return min(voices, key=distance)


def accent_support(spec: catalog.RouteSpec, accent: str, voice: str = "") -> str:
    """Return how ``spec`` delivers ``accent``, one of ``direction.SUPPORT_LEVELS``.

    Without ``voice`` the answer covers the whole voice pool. With one it says
    what that voice needs, so a pool with a few native voices still directs the
    others where the engine takes directions.
    """
    norm = normalize_accent(accent)
    if voice:
        info = describe_voice(route_family(spec), voice)
        native = voice_matches_accent(info, norm)
        if info.language not in {"", "en"}:
            return "unavailable"
    else:
        native = bool(native_voices(spec, norm))
    if native:
        return "native"
    declared = dict(spec.accents).get(norm, "")
    # What listening settled holds for the featured voices, not for a library
    # voice made with yet another accent.
    if declared and declared != "native" and not voice_library.find(spec.voice_library, voice):
        return declared
    return "unverified" if {"style", "audio_tags"} & set(spec.capabilities) else "unavailable"


def language_code(spec: catalog.RouteSpec, accent: str, voice: str) -> str:
    """Return the language code a request for ``voice`` with ``accent`` sends, or empty.

    A library voice brings its own code unless another accent is asked of it.
    One made for another language takes none, since an English code would undo
    what makes it itself.
    """
    norm = normalize_accent(accent)
    listed = voice_library.find(spec.voice_library, voice)
    if listed is not None and listed.language != "en":
        return ""
    if listed is not None and norm in {"", listed.accent_id}:
        code = listed.language_code
        return code if direction.accepts_code(code, spec.model) else ""
    return direction.language_code(norm, spec.model)


def request_params(
    params: Mapping[str, Any], code: str, *, style: str | None = None
) -> dict[str, Any]:
    """Return render parameters that tell apart what a request sends beside its text.

    ``style`` is the baseline style sent in place of the configured one, or
    ``None`` where that one is sent as it is.
    """
    out = {**params, "language_code": code} if code else dict(params)
    if style is not None and "style" in out:
        out["style"] = style
    return out


def baseline_style(spec: catalog.RouteSpec, style: str, accent: str, voice: str) -> str | None:
    """Return the baseline style to send in place of ``style``, or ``None`` to send it as it is."""
    held = direction.hold_accent(style, heard_accent(spec, accent, voice), spec.model)
    return None if held == style else held


def accents_for_route(spec: catalog.RouteSpec) -> list[dict[str, str]]:
    """List the accents offered for ``spec`` with their level of support."""
    ids = dict.fromkeys(
        [
            *direction.COMMON,
            *(accent for accent, _ in spec.accents),
            *voice_library.accents(spec.voice_library),
        ]
    )
    return [
        {"id": a, "label": direction.label(a), "support": accent_support(spec, a)} for a in ids
    ]


def accent_notice(
    spec: catalog.RouteSpec,
    accent: str,
    *,
    voice: str = "",
    substituted: bool = False,
    routes: Mapping[str, catalog.RouteSpec] | None = None,
) -> str:
    """Say what an accent the route cannot simply apply means for a reading, or nothing.

    ``substituted`` marks a voice taken for the accent in place of the default.

    A voice made for another language has no English accent to miss.
    """
    norm = normalize_accent(accent)
    if not norm or norm == "neutral":
        return ""
    family = route_family(spec)
    if voice and describe_voice(family, voice).language not in {"", "en"}:
        return ""
    label = direction.label(norm)
    support = accent_support(spec, norm, voice)
    if voice and substituted and support == "native":
        return f"reading with voice {voice}, which has a native {label} accent"
    if support != "unavailable":
        library = voice_library.with_accent(spec.voice_library, norm)
        if not (voice and library) or support in {"native", "directed"}:
            return ""
        other = closest_voice(spec, library, voice)
        return f"voice {voice} may not hold a {label} accent; voice {other} has it natively"
    native = native_voices(spec, norm)
    if native:
        return (
            f"voice {voice} has no {label} accent and {spec.route} cannot add one; "
            f"voice {native[0]} has it"
        )
    loaded = catalog.load_catalog() if routes is None else dict(routes)
    for candidate in catalog.rank_routes(loaded):
        if accent_support(candidate, norm) in {"native", "directed"}:
            return (
                f"{spec.route} has no {label} accent, continuing without it; "
                f"{candidate.route} can speak with one"
            )
    return f"{spec.route} has no {label} accent, continuing without it"


def variety_mode(speech: Mapping[str, Any], *, interactive: bool = False) -> str:
    """Return the effective voice variety mode.

    An unset preference varies readings that someone asked to hear and keeps
    every other reading on its default voice.
    """
    mode = str(speech.get("voice_variety") or "").strip().lower()
    return mode or ("random" if interactive else "off")


def choose_for_one_reading(
    speech: dict[str, Any], *, accent: str = "", gender: str = "", variety: str = ""
) -> None:
    """Let what one reading asks of its voice count over what is saved.

    A gender or a way of drawing puts the saved voices aside, and a trait turns
    a saved mode that ignores traits into one that follows them. An accent alone
    is asked of the saved voice.
    """
    if gender:
        speech["voice_gender"] = gender
    if variety:
        speech["voice_variety"] = variety
    elif (accent or gender) and variety_mode(speech) == "any":
        speech["voice_variety"] = "random"
    if gender or variety not in {"", "off"}:
        speech["voices"] = {}


def family_label(family: str) -> str:
    """Human-readable label for a voice family key."""
    if family in FAMILY_LABELS:
        return FAMILY_LABELS[family]
    if family.startswith("openrouter-"):
        tail = family[len("openrouter-") :]
        return tail.replace("-", " ").title()
    return family.capitalize()


def kokoro_lang_for_voice(voice_id: str, fallback: str = "a") -> str:
    """Infer Kokoro G2P language code from a voice id prefix (e.g. ``bf_emma`` -> ``b``)."""
    primary = voice_id.split(",", 1)[0].strip().lower()
    if len(primary) >= 2 and primary[0] in KOKORO_LANGUAGES and primary[1] in KOKORO_GENDERS:
        return primary[0]
    return fallback


def kokoro_speaks(voice_id: str) -> bool:
    """Report whether the local synthesizer can pronounce the language of ``voice_id``."""
    lang = kokoro_lang_for_voice(voice_id)
    return lang in engine.ENGLISH or lang in engine.ESPEAK_LANGUAGES


def describe_voice(family: str, voice_id: str) -> VoiceInfo:
    """Return display label, short description, gender, and language for one voice."""
    vid = voice_id.strip()
    if family == "kokoro":
        low = vid.lower()
        lang_code = low[0] if len(low) >= 2 and low[0] in KOKORO_LANGUAGES else ""
        gen_code = low[1] if len(low) >= 2 and low[1] in KOKORO_GENDERS else ""
        lang_name = KOKORO_LANGUAGES.get(lang_code, "")
        gender = KOKORO_GENDERS.get(gen_code, "")
        desc = f"{lang_name} {gender}".strip() or "Kokoro voice"
        if "_" in vid:
            label = vid.split("_", 1)[1].replace("_", " ").title()
        else:
            label = vid
        return VoiceInfo(
            id=vid,
            label=label,
            description=desc,
            gender=gender,
            lang=lang_code,
            accent=lang_name.lower() if lang_code in {"a", "b"} else "",
            language=KOKORO_LANGUAGE_TAGS.get(lang_code, ""),
        )

    if family == "gemini":
        if vid in GEMINI_VOICE_META:
            desc, gender = GEMINI_VOICE_META[vid]
            return VoiceInfo(id=vid, label=vid, description=desc, gender=gender, accent="american")
        listed = voice_library.find("gemini", vid)
        if listed is not None:
            return VoiceInfo(
                id=listed.id,
                label=f"{listed.display_name} ({listed.accent})",
                description=listed.description,
                gender=listed.gender,
                lang=listed.language_code,
                accent=listed.accent_id,
                language=listed.language,
            )
        return VoiceInfo(id=vid, label=vid, description="Gemini voice")

    if family == "openai":
        desc, gender = OPENAI_VOICE_META.get(vid.lower(), ("OpenAI voice", ""))
        accent = OPENAI_VOICE_ACCENTS.get(vid.lower(), "")
        return VoiceInfo(id=vid, label=vid.capitalize(), description=desc, gender=gender, accent=accent)

    if family == "elevenlabs":
        match = next((k for k in ELEVENLABS_VOICE_META if k.lower() == vid.lower()), None)
        if match is not None:
            desc, gender = ELEVENLABS_VOICE_META[match]
            accent = ELEVENLABS_VOICE_ACCENTS.get(match, "")
            return VoiceInfo(id=vid, label=match, description=desc, gender=gender, accent=accent)
        return VoiceInfo(id=vid, label=vid.capitalize(), description="ElevenLabs voice")

    if family == "openrouter-qwen3":
        desc, gender = QWEN3_VOICE_META.get(vid.lower(), ("Qwen3 voice", ""))
        language = QWEN3_VOICE_LANGUAGES.get(vid.lower(), "")
        label = vid.replace("_", " ").title()
        return VoiceInfo(id=vid, label=label, description=desc, gender=gender, language=language)

    return VoiceInfo(id=vid, label=vid, description="")


def voice_matches_accent(info: VoiceInfo, accent: str) -> bool:
    """Report whether ``info`` natively has the English ``accent``."""
    norm = normalize_accent(accent)
    return bool(norm) and info.accent == norm


def voices_matching_accent(
    roster: Sequence[str],
    family: str,
    accent: str,
) -> list[str]:
    """Return voices from ``roster`` matching ``accent`` in roster order."""
    norm = normalize_accent(accent)
    if not norm:
        return []
    return [v for v in roster if voice_matches_accent(describe_voice(family, v), norm)]


def list_voices_for_route(
    spec: catalog.RouteSpec,
    *,
    accent: str = "",
    kokoro_model_root: Path | None = None,
    daemon_python: str = "",
) -> list[VoiceInfo]:
    """Return catalog ``VoiceInfo`` entries for ``spec``, optionally filtered by ``accent``."""
    family = route_family(spec)
    if spec.route == "local:kokoro":
        installed = installed_kokoro_voices(
            spec.voices,
            model_root=kokoro_model_root,
            daemon_python=daemon_python,
        )
        roster = installed if installed else list(spec.voices)
    elif spec.voices:
        roster = list(spec.voices)
    elif spec.default_voice:
        roster = [spec.default_voice]
    else:
        roster = []
    norm_accent = normalize_accent(accent)
    if norm_accent:
        roster = native_voices(spec, norm_accent, roster)
    return [describe_voice(family, v) for v in roster]


def cast_entry_for(
    cast_cfg: Mapping[str, Any] | None,
    speaker: str,
) -> Mapping[str, Any] | None:
    """Return the cast configuration entry for ``speaker`` (case-insensitive), or ``None``."""
    if not isinstance(cast_cfg, Mapping) or not speaker.strip():
        return None
    entry = cast_cfg.get(speaker)
    if isinstance(entry, Mapping):
        return entry
    needle = speaker.strip().lower()
    for name, candidate in cast_cfg.items():
        if str(name).strip().lower() == needle and isinstance(candidate, Mapping):
            return candidate
    return None


def cast_pin_for(
    cast_cfg: Mapping[str, Any] | None,
    speaker: str,
    family: str,
) -> str:
    """Return the pinned voice id for ``speaker`` in ``family``, or empty string."""
    if not family.strip():
        return ""
    entry = cast_entry_for(cast_cfg, speaker)
    if entry is None:
        return ""
    voices = entry.get("voices")
    if not isinstance(voices, Mapping):
        return ""
    val = voices.get(family)
    return str(val).strip() if val is not None else ""


def cast_accent_for(cast_cfg: Mapping[str, Any] | None, speaker: str) -> str:
    """Return the normalized accent configured for ``speaker``, or empty string."""
    entry = cast_entry_for(cast_cfg, speaker)
    if entry is None:
        return ""
    val = entry.get("accent")
    return normalize_accent(str(val)) if isinstance(val, str) else ""


def cast_style_for(cast_cfg: Mapping[str, Any] | None, speaker: str) -> str:
    """Return the default style instruction configured for ``speaker``, or empty string."""
    entry = cast_entry_for(cast_cfg, speaker)
    if entry is None:
        return ""
    val = entry.get("style")
    return val.strip() if isinstance(val, str) else ""


def cast_route_for(cast_cfg: Mapping[str, Any] | None, speaker: str) -> str:
    """Return the default route configured for ``speaker``, or empty string."""
    entry = cast_entry_for(cast_cfg, speaker)
    if entry is None:
        return ""
    val = entry.get("route")
    return val.strip() if isinstance(val, str) else ""


def voice_variety_state_path(
    environ: Mapping[str, str] | None = None,
    path: Path | None = None,
) -> Path:
    """Return the JSON state file tracking the last chosen variety voice per route."""
    if path is not None:
        return Path(path)
    env = os.environ if environ is None else environ
    raw = (env.get("XDG_STATE_HOME") or "").strip()
    base = Path(raw) if raw else (Path.home() / ".local" / "state")
    return base / "fari" / VOICE_VARIETY_STATE_FILE


def load_last_voice(
    route: str,
    *,
    environ: Mapping[str, str] | None = None,
    path: Path | None = None,
) -> str:
    """Read the last variety voice chosen for ``route``, or empty string."""
    target = voice_variety_state_path(environ=environ, path=path)
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return ""
    if not isinstance(data, Mapping):
        return ""
    val = data.get(route)
    return val.strip() if isinstance(val, str) else ""


def save_last_voice(
    route: str,
    voice: str,
    *,
    environ: Mapping[str, str] | None = None,
    path: Path | None = None,
) -> None:
    """Persist the last variety voice chosen for ``route`` atomically."""
    if not route.strip() or not voice.strip():
        return
    target = voice_variety_state_path(environ=environ, path=path)
    try:
        existing: dict[str, str] = {}
        if target.is_file():
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping):
                existing = {str(k): str(v) for k, v in raw.items() if isinstance(v, str)}
        existing[route] = voice
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(existing, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
        os.replace(tmp_path, target)
    except (OSError, json.JSONDecodeError, ValueError):
        pass


def _rank(seed: str, voice: str) -> bytes:
    """Order voices for one seed so that removing a voice moves only those who had it."""
    return hashlib.sha256(f"{seed}\n{voice}".encode("utf-8")).digest()


def text_seed(text: str) -> str:
    """Return the seed that makes a repeated reading of ``text`` draw the same voices."""
    normal = " ".join(text.split())
    return hashlib.sha256(normal.encode("utf-8")).hexdigest() if normal else ""


def pick_variety_voice(
    roster: Sequence[str],
    *,
    family: str,
    mode: str,
    last_voice: str = "",
    accent: str = "",
    rng: random.Random | None = None,
    seed: str = "",
) -> tuple[str, list[str]]:
    """Choose a varied voice from ``roster`` according to ``mode`` and optional ``accent``.

    Returns ``(voice, notices)``. Avoids repeating ``last_voice`` whenever more
    than one candidate voice is available. A random choice with a ``seed`` is
    the same each time and ignores ``last_voice``.
    """
    norm_mode = str(mode or "off").strip().lower()
    if norm_mode not in VOICE_VARIETY_MODES:
        allowed = ", ".join(VOICE_VARIETY_MODES)
        raise ValueError(f"voice_variety must be one of {allowed}, not {mode!r}")
    if norm_mode == "off" or not roster:
        return "", []
    notices: list[str] = []
    norm_accent = normalize_accent(accent)
    pool = list(roster)
    if norm_accent and family != "gemini":
        matched = voices_matching_accent(pool, family, norm_accent)
        if matched:
            pool = matched
        else:
            notices.append(
                f"no {norm_accent} voice found in {family} roster; using full roster"
            )
    if len(pool) == 1:
        return pool[0], notices
    if norm_mode == "rotate":
        if last_voice in pool:
            idx = (pool.index(last_voice) + 1) % len(pool)
            return pool[idx], notices
        return pool[0], notices
    if seed and rng is None:
        return min(pool, key=lambda v: _rank(seed, v)), notices
    candidates = [v for v in pool if v != last_voice] or pool
    chooser = rng if rng is not None else random.SystemRandom()
    return chooser.choice(candidates), notices


def narrator_is_chosen(
    spec: catalog.RouteSpec,
    speech: Mapping[str, Any],
    cast_cfg: Mapping[str, Any] | None = None,
) -> bool:
    """Report whether a saved voice, one-reading voice, or narrator pin decides the narrator."""
    pin = cast_pin_for(cast_cfg, "narrator", route_family(spec))
    return bool(
        catalog.saved_voice(spec, speech)[0]
        or (pin and catalog._canonical_voice_name(spec, pin) is not None)
    )


def select_narrator_voice(
    spec: catalog.RouteSpec,
    *,
    variety_mode: str = "off",
    accent: str = "",
    gender: str = "",
    avoided: Collection[str] = (),
    explicit_voice: str = "",
    family_voice: str = "",
    configured_voice: str = "",
    voice_hint: str = "",
    cast_cfg: Mapping[str, Any] | None = None,
    kokoro_model_root: Path | None = None,
    daemon_python: str = "",
    state_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    rng: random.Random | None = None,
    text: str = "",
    text_language: str = "",
) -> tuple[str, list[str]]:
    """Resolve the narrator voice, or an empty string to keep the configured one.

    An explicit voice wins, then the narrator's cast pin, then the family's
    saved voice. Only without any of them do the accent, ``gender`` and variety
    choose, never one of ``avoided``. ``voice_hint`` supplies the gender where
    none is preferred. A random choice made for ``text`` is the same whenever
    that text is read again, so a repeated reading keeps its voice and reuses
    its audio. ``text_language`` is the language of a text known not to be
    English, which replaces a configured voice that cannot speak it.
    """
    if explicit_voice.strip():
        return "", []
    family = route_family(spec)
    norm_mode = str(variety_mode or "off").strip().lower()
    narr_accent = speaker_accent(cast_cfg, "narrator", accent)
    narr_pin = cast_pin_for(cast_cfg, "narrator", family)
    roster = available_roster(
        spec,
        kokoro_model_root=kokoro_model_root,
        daemon_python=daemon_python,
    )
    if not roster:
        return (narr_pin, []) if narr_pin else ("", [])
    notices: list[str] = []
    if narr_pin:
        if usable_voice(spec, narr_pin, roster):
            return usable_voice(spec, narr_pin, roster), []
        notices.append(f"narrator voice {narr_pin} is not available on {spec.route}")
    if family_voice.strip():
        return "", notices
    voice_language = describe_voice(family, configured_voice).language or "en"
    if text_language or voice_language != "en":
        # A voice made for another language has no English accent to look for.
        narr_accent = ""
    everything = norm_mode == "any"
    drawn = norm_mode != "off"
    wanted = str(gender or "").strip().lower() or (hinted_gender(voice_hint) if drawn else "")
    if everything:
        narr_accent = wanted = ""
    pool, native, relaxed = voice_pool(
        family,
        roster,
        library=spec.voice_library,
        accent=narr_accent,
        gender=wanted,
        avoided=avoided,
        everything=everything,
        language=voice_language,
        text_language=text_language,
    )
    if not pool:
        if drawn:
            notices.append(f"{spec.route} has no other voice to choose from")
        return "", notices
    if relaxed:
        notices.append(gender_notice(spec, wanted, narr_accent if native else "", text_language))
    if not drawn:
        current = usable_voice(spec, configured_voice, roster)
        info = describe_voice(family, current)
        if (
            current
            and current.lower() not in {v.strip().lower() for v in avoided}
            and (not native or info.accent == narr_accent)
            and (not text_language or info.language in {"", text_language})
            and (not wanted or relaxed or info.gender == wanted)
        ):
            return (current if native else ""), notices
        if not (native or wanted or avoided or text_language):
            return "", notices
        steady = [v for v in voice_library.narrators(spec.voice_library, narr_accent) if v in pool]
        return closest_voice(spec, steady or pool, configured_voice or spec.default_voice), notices

    pinned = pinned_voices(spec, cast_cfg)
    pool = tuple(v for v in pool if v not in pinned) or pool
    picked, pick_notices = pick_variety_voice(
        pool,
        family=family,
        mode=norm_mode,
        last_voice=load_last_voice(spec.route, environ=environ, path=state_path),
        rng=rng,
        seed=text_seed(text),
    )
    if picked:
        save_last_voice(spec.route, picked, environ=environ, path=state_path)
    return picked, [*notices, *pick_notices]


def pinned_voices(spec: catalog.RouteSpec, cast_cfg: Mapping[str, Any] | None) -> set[str]:
    """Return the voices of ``spec`` that cast pins give to characters."""
    family = route_family(spec)
    names = [n for n in (cast_cfg or {}) if str(n).strip().lower() != "narrator"]
    pins = (cast_pin_for(cast_cfg, str(name), family) for name in names)
    return {v for v in (catalog._canonical_voice_name(spec, p) for p in pins if p) if v}


def varied_narrator(brief: script.DocumentBrief | None, family: str) -> str:
    """Return the voice chance gave the narrator when ``brief`` was read, or empty string."""
    for member in brief.cast if brief is not None else ():
        if member.varied and member.is_narrator:
            return member.voices.get(family, "")
    return ""


_FEMALE_HINT_WORDS = frozenset(
    {
        "female",
        "woman",
        "girl",
        "feminine",
        "she",
        "her",
        "lady",
        "mother",
        "sister",
        "daughter",
        "soprano",
        "alto",
    }
)
_MALE_HINT_WORDS = frozenset(
    {
        "male",
        "man",
        "boy",
        "masculine",
        "he",
        "him",
        "gentleman",
        "father",
        "brother",
        "son",
        "baritone",
        "bass",
        "tenor",
    }
)
_NEUTRAL_HINT_WORDS = frozenset({"neutral", "androgynous", "nonbinary"})

_HINT_SYNONYMS: dict[str, frozenset[str]] = {
    "light": frozenset({"light", "bright", "breezy", "soft", "gentle", "youthful", "clear"}),
    "warm": frozenset({"warm", "smooth", "friendly", "gentle", "soft", "easy-going"}),
    "deep": frozenset({"deep", "gravelly", "firm", "mature", "authoritative", "hoarse"}),
    "rough": frozenset({"gravelly", "hoarse", "deep", "firm"}),
    "raspy": frozenset({"gravelly", "hoarse", "breathy"}),
    "calm": frozenset({"calm", "even", "smooth", "gentle", "easy-going", "measured", "steady"}),
    "energetic": frozenset({"upbeat", "lively", "excitable", "dynamic", "bright"}),
    "lively": frozenset({"lively", "upbeat", "excitable", "dynamic", "bright"}),
    "young": frozenset({"youthful", "bright", "upbeat", "breezy"}),
    "youthful": frozenset({"youthful", "bright", "upbeat", "breezy"}),
    "old": frozenset({"mature", "knowledgeable", "authoritative", "deep"}),
    "older": frozenset({"mature", "knowledgeable", "authoritative", "deep"}),
    "elderly": frozenset({"mature", "knowledgeable", "authoritative", "deep"}),
    "gentle": frozenset({"gentle", "soft", "warm", "calm"}),
    "soft": frozenset({"soft", "gentle", "breathy", "calm"}),
    "firm": frozenset({"firm", "confident", "authoritative", "clear"}),
}

_HINT_WORD_RE = re.compile(r"[a-z]+(?:-[a-z]+)?")


def hinted_gender(voice_hint: str) -> str:
    """Return the gender a free-text ``voice_hint`` plainly names, or empty string."""
    tokens = set(_HINT_WORD_RE.findall(voice_hint.lower()))
    female, male = bool(tokens & _FEMALE_HINT_WORDS), bool(tokens & _MALE_HINT_WORDS)
    if female == male:
        return ""
    return "female" if female else "male"


def voice_hint_score(info: VoiceInfo, voice_hint: str) -> int:
    """Score how well ``info`` matches a short free-text ``voice_hint`` phrase."""
    if not voice_hint or not voice_hint.strip():
        return 0
    tokens = set(_HINT_WORD_RE.findall(voice_hint.lower()))
    if not tokens:
        return 0
    score = 0
    wants_female = bool(tokens & _FEMALE_HINT_WORDS)
    wants_male = bool(tokens & _MALE_HINT_WORDS)
    wants_neutral = bool(tokens & _NEUTRAL_HINT_WORDS)
    if wants_female and not wants_male:
        if info.gender == "female":
            score += 10
        elif info.gender == "male":
            score -= 5
    elif wants_male and not wants_female:
        if info.gender == "male":
            score += 10
        elif info.gender == "female":
            score -= 5
    elif wants_neutral and info.gender == "neutral":
        score += 6

    desc_words = set(_HINT_WORD_RE.findall(info.description.lower()))
    expanded: set[str] = set(tokens)
    for tok in tokens:
        expanded.update(_HINT_SYNONYMS.get(tok, ()))
    # Exclude gender words already scored above so style matches break ties cleanly.
    style_overlap = (expanded - _FEMALE_HINT_WORDS - _MALE_HINT_WORDS - _NEUTRAL_HINT_WORDS) & desc_words
    score += 3 * len(style_overlap)
    return score


def kokoro_model_roots(
    *,
    model_root: Path | None = None,
    daemon_python: str = "",
) -> list[Path]:
    """Return candidate Kokoro asset directories in lookup order."""
    if model_root is not None:
        return [Path(model_root)]
    roots: list[Path] = []
    explicit_py = (os.environ.get("FARI_SYNTH_PYTHON") or daemon_python or "").strip()
    if explicit_py:
        roots.append(engine.model_root(Path(explicit_py).expanduser().parent.parent))
    roots.append(engine.model_root(synth.environment()))
    roots.append(engine.model_root())
    deduped: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root not in seen:
            seen.add(root)
            deduped.append(root)
    return deduped


def installed_kokoro_voices(
    catalog_voices: Sequence[str],
    *,
    model_root: Path | None = None,
    daemon_python: str = "",
) -> list[str]:
    """Return Kokoro catalog voices whose ``voices/<id>.bin`` asset exists on disk."""
    for root in kokoro_model_roots(model_root=model_root, daemon_python=daemon_python):
        voices_dir = root / "voices"
        if voices_dir.is_dir():
            return [
                v
                for v in catalog_voices
                if (voices_dir / f"{v}.bin").is_file() and kokoro_speaks(v)
            ]
    return []


def available_roster(
    spec: catalog.RouteSpec,
    *,
    kokoro_model_root: Path | None = None,
    daemon_python: str = "",
) -> list[str]:
    """Return voices usable for automatic casting on ``spec``."""
    if spec.route == "local:kokoro":
        return installed_kokoro_voices(
            spec.voices,
            model_root=kokoro_model_root,
            daemon_python=daemon_python,
        )
    if spec.voices:
        return list(spec.voices)
    if spec.default_voice:
        return [spec.default_voice]
    return []


class RunCaster:
    """Deterministic, collision-free speaker-to-voice assignment for one run and family."""

    def __init__(
        self,
        *,
        family: str,
        narrator_voice: str,
        narrator_lang: str = "a",
        roster: Sequence[str] = (),
        pins: Mapping[str, Any] | None = None,
        spec: catalog.RouteSpec | None = None,
        accent: str = "",
        routes: Mapping[str, catalog.RouteSpec] | None = None,
        avoided: Collection[str] = (),
        everything: bool = False,
        seed: str = "",
        drawn: Collection[str] = (),
        text_language: str = "",
    ) -> None:
        """``everything`` draws from the full listing and leaves voices to their own accent.

        ``seed`` ties the choice to one text. Without it a name gets the same
        voice in every reading. ``drawn`` names speakers whose pin is an earlier
        draw rather than somebody's choice. ``text_language`` is the language
        of a text known not to be English.
        """
        self._text_language = text_language
        self.family = family
        self._avoided = tuple(avoided)
        self._everything = everything
        self._seed = seed
        self._drawn = {" ".join(name.split()).lower() for name in drawn}
        self._own_accent: set[str] = set()
        self._narrators: set[str] = set()
        self._routes = routes
        self._spec = spec
        self._pins = pins or {}
        self.accent = normalize_accent(accent)
        self.notices: list[str] = []
        self._warned_accents: set[str] = set()
        self.narrator_voice = self._canonical(narrator_voice) or narrator_voice
        self.narrator_lang = (
            kokoro_lang_for_voice(self.narrator_voice, narrator_lang)
            if family == "kokoro"
            else narrator_lang
        )
        deduped: list[str] = []
        seen: set[str] = set()
        for v in roster:
            cv = self._canonical(v) or v
            if cv and cv not in seen:
                seen.add(cv)
                deduped.append(cv)
        if not deduped and self.narrator_voice:
            deduped = [self.narrator_voice]
        self.roster: tuple[str, ...] = tuple(deduped)
        self._info: dict[str, VoiceInfo] = {
            v: describe_voice(family, v) for v in self.roster
        }
        self._assigned: dict[str, str] = {}
        # Pinned voices stay free for the characters they were pinned to.
        self._reserved = pinned_voices(spec, self._pins) if spec is not None else set()
        self._used: set[str] = {self.narrator_voice} if self.narrator_voice else set()

    def _canonical(self, voice: str) -> str:
        cleaned = voice.strip()
        if not cleaned:
            return ""
        if self._spec is not None and self._spec.voices:
            matched = catalog._canonical_voice_name(self._spec, cleaned)
            if matched is not None:
                return matched
        return cleaned

    def _describe(self, voice: str) -> VoiceInfo:
        return self._info.get(voice) or describe_voice(self.family, voice)

    def _match_in_roster(self, voice: str) -> str | None:
        cleaned = self._canonical(voice)
        if not cleaned:
            return None
        if cleaned in self.roster:
            return cleaned
        if self._spec is not None and usable_voice(self._spec, cleaned, self.roster):
            return cleaned
        lowered = cleaned.lower()
        for cand in self.roster:
            if cand.lower() == lowered:
                return cand
        return None

    def _probe(self, speaker_key: str, pool: Sequence[str]) -> str | None:
        if not pool:
            return None
        seed = int.from_bytes(hashlib.sha256(speaker_key.encode("utf-8")).digest()[:8], "big")
        start = seed % len(pool)
        n = len(pool)
        if self._seed:
            free = [v for v in pool if v not in self._used]
            return min(free, key=lambda v: _rank(f"{self._seed}\n{speaker_key}", v), default=None)
        for step in range(n):
            cand = pool[(start + step) % n]
            if cand not in self._used:
                return cand
        return None

    def _pick_from_tier(self, speaker_key: str, tier: Sequence[str], voice_hint: str) -> str | None:
        tier = [v for v in tier if v not in self._reserved] or tier
        unused = [v for v in tier if v not in self._used]
        if not unused:
            return None
        if voice_hint.strip():
            scores = {
                v: voice_hint_score(self._describe(v), voice_hint)
                for v in tier
            }
            best = max(scores[v] for v in unused)
            subpool = [v for v in tier if scores[v] == best]
            picked = self._probe(speaker_key, subpool)
            if picked is not None:
                return picked
        return self._probe(speaker_key, tier)

    def accent_for(self, speaker: str) -> str:
        """Return effective accent for ``speaker`` (per-character pin over scene default)."""
        key = " ".join(speaker.split()).lower()
        if key in self._own_accent:
            return ""
        if key in self._narrators and cast_entry_for(self._pins, speaker) is None:
            speaker = "narrator"
        return speaker_accent(self._pins, speaker, self.accent)

    def was_drawn(self, speaker: str) -> bool:
        """Report whether chance gave ``speaker`` their voice."""
        return " ".join(speaker.split()).lower() in self._drawn

    def assign(
        self,
        speaker: str,
        *,
        voice_hint: str = "",
        is_narrator: bool = False,
        brief: script.DocumentBrief | None = None,
    ) -> str:
        """Assign or return the run-stable voice for ``speaker`` and record it in ``brief``."""
        cleaned_name = " ".join(speaker.split()) or "narrator"
        key = cleaned_name.lower()
        narrator_flag = is_narrator or key == "narrator"
        if key in self._assigned:
            self._record(brief, cleaned_name, voice_hint, narrator_flag)
            return self._assigned[key]

        if narrator_flag:
            chosen = self.narrator_voice
            self._narrators.add(key)
        else:
            raw_pin = cast_pin_for(self._pins, cleaned_name, self.family)
            if not raw_pin and brief is not None:
                alias = script.speaker_alias(cleaned_name, self._pins)
                if alias and brief.canonical_speaker(alias).lower() == key:
                    raw_pin = cast_pin_for(self._pins, alias, self.family)
            pinned = self._match_in_roster(raw_pin) if raw_pin else None
            if pinned is not None:
                chosen = pinned
            else:
                if raw_pin and self._spec is not None:
                    self.notices.append(
                        f"voice {raw_pin} pinned to {cleaned_name} is not available on "
                        f"{self._spec.route}; choosing another"
                    )
                chosen = self._auto_pick(key, voice_hint, accent=self.accent_for(cleaned_name))
                self._drawn.add(key)
                if self._everything and not cast_accent_for(self._pins, cleaned_name):
                    self._own_accent.add(key)

        self._assigned[key] = chosen
        if chosen:
            self._used.add(chosen)
        self._record(brief, cleaned_name, voice_hint, narrator_flag)
        return chosen

    def _record(
        self, brief: script.DocumentBrief | None, name: str, voice_hint: str, is_narrator: bool
    ) -> None:
        """Write the assigned voice, and whether chance gave it, into ``brief``."""
        key = name.lower()
        voice = self._assigned[key]
        if brief is None:
            return
        brief.set_voice(name, self.family, voice, voice_hint=voice_hint, is_narrator=is_narrator)
        if voice and not is_narrator:
            member = brief.ensure_speaker(name)
            member.varied = key in self._drawn
            if key in self._own_accent:
                member.accent = OWN_ACCENT

    def _pool(self, accent: str, gender: str, *, everything: bool = False) -> VoicePool:
        return voice_pool(
            self.family,
            self.roster,
            library=self._spec.voice_library if self._spec is not None else "",
            accent=accent,
            gender=gender,
            avoided=self._avoided,
            everything=everything,
            language=describe_voice(self.family, self.narrator_voice).language or "en",
            text_language=self._text_language,
        )

    def _auto_pick(self, speaker_key: str, voice_hint: str, *, accent: str = "") -> str:
        tiers: list[list[str]] = []
        norm_accent = normalize_accent(accent)
        gender = hinted_gender(voice_hint)
        if self._everything and not cast_accent_for(self._pins, speaker_key):
            pool = self._pool("", gender, everything=True).voices
            # A style hint would narrow the draw to the few voices described with its words.
            return self._pick_from_tier(speaker_key, pool, gender) or self._reuse(speaker_key, pool)
        wanted = self._pool(norm_accent, gender)
        if wanted.gender_relaxed and self._spec is not None:
            notice = gender_notice(
                self._spec, gender, norm_accent if wanted.native else "", self._text_language
            )
            if notice not in self.notices:
                self.notices.append(notice)
        if norm_accent:
            if wanted.native:
                # Another gender of the same accent comes before a second character with one voice.
                return (
                    self._pick_from_tier(speaker_key, wanted.voices, voice_hint)
                    or self._pick_from_tier(speaker_key, self._pool(norm_accent, "").voices, voice_hint)
                    or self._reuse(speaker_key, wanted.voices)
                )
            if self._spec is not None and norm_accent not in self._warned_accents:
                self._warned_accents.add(norm_accent)
                notice = accent_notice(
                    self._spec, norm_accent, voice=self.narrator_voice, routes=self._routes
                )
                if notice:
                    self.notices.append(notice)
        roster = list(self._pool("", "").voices)
        if self.family == "kokoro":
            same_lang = [v for v in roster if self._info[v].lang == self.narrator_lang]
            if same_lang:
                tiers.append(same_lang)
            if self.narrator_lang in {"a", "b"}:
                other_en = "b" if self.narrator_lang == "a" else "a"
                alt_en = [v for v in roster if self._info[v].lang == other_en]
                if alt_en:
                    tiers.append(alt_en)
            if not tiers:
                return self.narrator_voice
        else:
            tiers.append(roster)

        for tier in tiers:
            picked = self._pick_from_tier(speaker_key, tier, voice_hint)
            if picked is not None:
                return picked

        return self._reuse(speaker_key, tiers[0])

    def _reuse(self, speaker_key: str, pool: Sequence[str]) -> str:
        """Keep exhausted casts inside the requested voice pool."""
        fallback_pool = [v for v in pool if v != self.narrator_voice] or list(pool)
        if not fallback_pool:
            return self.narrator_voice
        seed = int.from_bytes(hashlib.sha256(speaker_key.encode("utf-8")).digest()[:8], "big")
        return fallback_pool[seed % len(fallback_pool)]

