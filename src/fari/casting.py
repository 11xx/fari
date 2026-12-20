"""Route voice families, roster metadata, and cast pin lookup."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from . import catalog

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


@dataclass(frozen=True)
class VoiceInfo:
    """Display and matching metadata for one voice in a route family roster."""

    id: str
    label: str
    description: str
    gender: str = ""
    lang: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
        }


def route_family(spec_or_route: catalog.RouteSpec | str) -> str:
    """Map a catalog ``RouteSpec`` or route id to its canonical voice family key."""
    if isinstance(spec_or_route, catalog.RouteSpec):
        route_id = spec_or_route.route
        adapter = spec_or_route.adapter
        provider = spec_or_route.provider
        model = spec_or_route.model
    else:
        route_id = str(spec_or_route).strip()
        adapter = ""
        provider = route_id.split(":", 1)[0] if ":" in route_id else ""
        model = route_id.split(":", 1)[1] if ":" in route_id else route_id

    low_route = route_id.lower()
    low_model = model.lower()
    if adapter == "fixture" or provider == "fixture" or low_route.startswith("fixture:"):
        return "fixture"
    if adapter == "local_kokoro" or "kokoro" in low_route or "kokoro" in low_model:
        return "kokoro"
    if adapter == "gemini" or provider == "gemini" or "gemini" in low_route or "gemini" in low_model:
        return "gemini"
    if adapter == "elevenlabs" or provider == "elevenlabs" or "eleven" in low_route or "eleven" in low_model:
        return "elevenlabs"
    if provider == "openai":
        return "openai"
    if provider == "openrouter":
        if "qwen3" in low_route or "qwen3" in low_model:
            return "openrouter-qwen3"
        slug = low_route.split(":", 1)[1] if ":" in low_route else low_model
        slug = slug.split("/", 1)[-1].replace("_", "-")
        return f"openrouter-{slug}" if slug else "openrouter"
    return provider or "plain"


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
        return VoiceInfo(id=vid, label=label, description=desc, gender=gender, lang=lang_code)

    if family == "gemini":
        desc, gender = GEMINI_VOICE_META.get(vid, ("Gemini voice", ""))
        return VoiceInfo(id=vid, label=vid, description=desc, gender=gender)

    if family == "openai":
        desc, gender = OPENAI_VOICE_META.get(vid.lower(), ("OpenAI voice", ""))
        return VoiceInfo(id=vid, label=vid.capitalize(), description=desc, gender=gender)

    if family == "elevenlabs":
        match = next((k for k in ELEVENLABS_VOICE_META if k.lower() == vid.lower()), None)
        if match is not None:
            desc, gender = ELEVENLABS_VOICE_META[match]
            return VoiceInfo(id=vid, label=match, description=desc, gender=gender)
        return VoiceInfo(id=vid, label=vid.capitalize(), description="ElevenLabs voice")

    if family == "openrouter-qwen3":
        desc, gender = QWEN3_VOICE_META.get(vid.lower(), ("Qwen3 voice", ""))
        label = vid.replace("_", " ").title()
        return VoiceInfo(id=vid, label=label, description=desc, gender=gender)

    return VoiceInfo(id=vid, label=vid, description="")


def cast_pin_for(
    cast_cfg: Mapping[str, Any] | None,
    speaker: str,
    family: str,
) -> str:
    """Return the pinned voice id for ``speaker`` in ``family``, or empty string."""
    if not isinstance(cast_cfg, Mapping) or not speaker.strip() or not family.strip():
        return ""
    entry = cast_cfg.get(speaker)
    if not isinstance(entry, Mapping):
        needle = speaker.strip().lower()
        for name, candidate in cast_cfg.items():
            if str(name).strip().lower() == needle and isinstance(candidate, Mapping):
                entry = candidate
                break
    if not isinstance(entry, Mapping):
        return ""
    voices = entry.get("voices")
    if not isinstance(voices, Mapping):
        return ""
    val = voices.get(family)
    return str(val).strip() if val is not None else ""
