"""Route voice families, roster metadata, and cast pin lookup."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
from typing import Any

from . import catalog, direction, engine, script, synth, voice_library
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

VOICE_VARIETY_MODES: tuple[str, ...] = ("off", "rotate", "random")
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
        native = voice_matches_accent(describe_voice(route_family(spec), voice), norm)
    else:
        native = bool(native_voices(spec, norm))
    if native:
        return "native"
    declared = dict(spec.accents).get(norm, "")
    if declared and declared != "native":
        return declared
    return "unverified" if {"style", "audio_tags"} & set(spec.capabilities) else "unavailable"


def language_code(spec: catalog.RouteSpec, accent: str, voice: str) -> str:
    """Return the language code a request for ``voice`` with ``accent`` sends, or empty.

    A library voice brings its own code unless another accent is asked of it.
    """
    norm = normalize_accent(accent)
    listed = voice_library.find(spec.voice_library, voice)
    if listed is not None and norm in {"", listed.accent_id}:
        code = listed.language_code
        return code if direction.accepts_code(code, spec.model) else ""
    return direction.language_code(norm, spec.model)


def request_params(params: Mapping[str, Any], code: str) -> dict[str, Any]:
    """Return render parameters that tell apart audio made with a language code."""
    return {**params, "language_code": code} if code else dict(params)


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
        library = voice_library.narrators(spec.voice_library, norm)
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


def variety_mode(speech: Mapping[str, Any], *, prepared_interactively: bool = False) -> str:
    """Return the effective voice variety mode.

    An unset preference varies readings that someone listens to and preparation
    has understood, and keeps every other reading on its default voice.
    """
    mode = str(speech.get("voice_variety") or "").strip().lower()
    return mode or ("random" if prepared_interactively else "off")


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


def pick_variety_voice(
    roster: Sequence[str],
    *,
    family: str,
    mode: str,
    last_voice: str = "",
    accent: str = "",
    rng: random.Random | None = None,
) -> tuple[str, list[str]]:
    """Choose a varied voice from ``roster`` according to ``mode`` and optional ``accent``.

    Returns ``(voice, notices)``. Avoids repeating ``last_voice`` whenever more
    than one candidate voice is available.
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
) -> tuple[str, list[str]]:
    """Resolve the narrator voice, or an empty string to keep the configured one.

    An explicit voice wins, then the narrator's cast pin, then the family's
    saved voice. Only without any of them do the accent and variety choose.
    A random choice made for ``text`` is the same whenever that text is read
    again, so a repeated reading keeps its voice and reuses its audio.
    """
    if explicit_voice.strip():
        return "", []
    family = route_family(spec)
    norm_mode = str(variety_mode or "off").strip().lower()
    narr_accent = cast_accent_for(cast_cfg, "narrator") or normalize_accent(accent)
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
    if family == "kokoro":
        lang = kokoro_lang_for_voice(configured_voice, "a")
        languages = engine.ENGLISH if lang in engine.ENGLISH else {lang}
        if lang not in engine.ENGLISH:
            narr_accent = ""
        roster = [v for v in roster if kokoro_lang_for_voice(v, "") in languages]
        if not roster:
            if norm_mode != "off":
                notices.append("no matching Kokoro voices available for automatic variety")
            return "", notices
    listed = voices_matching_accent(roster, family, narr_accent)
    matched = [*listed, *voice_library.narrators(spec.voice_library, narr_accent)]
    if norm_mode == "off":
        if not matched:
            return "", notices
        current = usable_voice(spec, configured_voice, roster)
        if current and voice_matches_accent(describe_voice(family, current), narr_accent):
            return current, notices
        return closest_voice(spec, matched, configured_voice or spec.default_voice), notices

    pool = matched or roster
    gender = hinted_gender(voice_hint)
    pool = [v for v in pool if describe_voice(family, v).gender == gender] or pool
    pinned = pinned_voices(spec, cast_cfg)
    pool = [v for v in pool if v not in pinned] or pool
    last_voice = load_last_voice(spec.route, environ=environ, path=state_path)
    if norm_mode == "random" and rng is None and text:
        last_voice = ""
        rng = random.Random(hashlib.sha256(" ".join(text.split()).encode("utf-8")).digest())
        pool = sorted(pool)
    picked, pick_notices = pick_variety_voice(
        pool, family=family, mode=norm_mode, last_voice=last_voice, rng=rng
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
    """Return the voice variety gave the narrator when ``brief`` was read, or empty string."""
    for member in brief.cast if brief is not None else ():
        if member.varied:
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
    ) -> None:
        self.family = family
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
                v: voice_hint_score(
                    self._info.get(v) or describe_voice(self.family, v), voice_hint
                )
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
        return cast_accent_for(self._pins, speaker) or self.accent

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
            voice = self._assigned[key]
            if brief is not None:
                brief.set_voice(
                    cleaned_name,
                    self.family,
                    voice,
                    voice_hint=voice_hint,
                    is_narrator=narrator_flag,
                )
            return voice

        if narrator_flag:
            chosen = self.narrator_voice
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

        self._assigned[key] = chosen
        if chosen:
            self._used.add(chosen)
        if brief is not None:
            brief.set_voice(
                cleaned_name,
                self.family,
                chosen,
                voice_hint=voice_hint,
                is_narrator=narrator_flag,
            )
        return chosen

    def _auto_pick(self, speaker_key: str, voice_hint: str, *, accent: str = "") -> str:
        tiers: list[list[str]] = []
        norm_accent = normalize_accent(accent)
        if norm_accent:
            matched_accent = (
                native_voices(self._spec, norm_accent, self.roster)
                if self._spec is not None
                else voices_matching_accent(self.roster, self.family, norm_accent)
            )
            if matched_accent:
                # Voices known to hold the accent come before the rest of the library.
                library = self._spec.voice_library if self._spec is not None else ""
                steady = [v for v in voice_library.narrators(library, norm_accent) if v in matched_accent]
                return self._pick_from_tier(speaker_key, steady, voice_hint) or self._pick_from_tier(
                    speaker_key, matched_accent, voice_hint
                ) or self._reuse(
                    speaker_key, matched_accent
                )
            if self._spec is not None and norm_accent not in self._warned_accents:
                self._warned_accents.add(norm_accent)
                notice = accent_notice(
                    self._spec, norm_accent, voice=self.narrator_voice, routes=self._routes
                )
                if notice:
                    self.notices.append(notice)
        if self.family == "kokoro":
            same_lang = [v for v in self.roster if self._info[v].lang == self.narrator_lang]
            if same_lang:
                tiers.append(same_lang)
            if self.narrator_lang in {"a", "b"}:
                other_en = "b" if self.narrator_lang == "a" else "a"
                alt_en = [v for v in self.roster if self._info[v].lang == other_en]
                if alt_en:
                    tiers.append(alt_en)
            if not tiers:
                return self.narrator_voice
        else:
            tiers.append(list(self.roster))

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

