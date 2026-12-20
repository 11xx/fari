"""Route voice families, roster metadata, and cast pin lookup."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
from typing import Any

from . import catalog, engine, script, synth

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
            return [v for v in catalog_voices if (voices_dir / f"{v}.bin").is_file()]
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
    ) -> None:
        self.family = family
        self._spec = spec
        self._pins = pins or {}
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
        unused = [v for v in tier if v not in self._used]
        if not unused:
            return None
        if voice_hint.strip():
            scores = {v: voice_hint_score(self._info[v], voice_hint) for v in tier}
            best = max(scores[v] for v in unused)
            subpool = [v for v in tier if scores[v] == best]
            picked = self._probe(speaker_key, subpool)
            if picked is not None:
                return picked
        return self._probe(speaker_key, tier)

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
            pinned = self._match_in_roster(raw_pin) if raw_pin else None
            if pinned is not None:
                chosen = pinned
            else:
                chosen = self._auto_pick(key, voice_hint)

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

    def _auto_pick(self, speaker_key: str, voice_hint: str) -> str:
        tiers: list[list[str]] = []
        if self.family == "kokoro":
            same_lang = [v for v in self.roster if self._info[v].lang == self.narrator_lang]
            if same_lang:
                tiers.append(same_lang)
            if self.narrator_lang in {"a", "b"}:
                other_en = "b" if self.narrator_lang == "a" else "a"
                alt_en = [v for v in self.roster if self._info[v].lang == other_en]
                if alt_en:
                    tiers.append(alt_en)
            tiers.append(list(self.roster))
        else:
            tiers.append(list(self.roster))

        for tier in tiers:
            picked = self._pick_from_tier(speaker_key, tier, voice_hint)
            if picked is not None:
                return picked

        # Roster exhausted: deterministically pick a non-narrator voice when possible.
        fallback_pool = [v for v in self.roster if v != self.narrator_voice] or list(self.roster)
        if not fallback_pool:
            return self.narrator_voice
        seed = int.from_bytes(hashlib.sha256(speaker_key.encode("utf-8")).digest()[:8], "big")
        return fallback_pool[seed % len(fallback_pool)]

