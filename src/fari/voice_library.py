"""Provider voice libraries too large for the route catalog.

A library is a bundled table read on first use, so commands and readings that
never need a library voice do not pay for it. ``scripts/refresh_gemini_voices.py``
rebuilds the Gemini table.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources
import re
from typing import NamedTuple

COLUMNS = ("id", "display_name", "language_code", "accent", "gender", "pitch", "persona", "description")
PITCHES = ("low", "medium", "high")

# Provider accent names to accent ids. Each city accent is its own choice, and
# the ids for a whole country name its standard accent.
ACCENT_IDS: dict[str, str] = {
    "Winchester English": "british",
    "Bristol English": "bristol",
    "Liverpool English": "liverpool",
    "Manchester English": "manchester",
    "Newcastle English": "newcastle",
    "Glasgow English": "scottish",
    "Dublin English": "irish",
    "Sydney English": "australian",
    "Auckland New Zealand English": "new zealand",
    "Indian English": "indian",
    "Cape Town English": "south african",
    "Toronto English": "canadian",
    "Vancouver English": "canadian",
    "East African English": "east african",
    "Filipino English": "filipino",
    "East Coast": "east coast",
    "Gulf Coast": "gulf coast",
    "Inland Southern": "southern",
    "Midwest": "midwestern",
    "Northwest": "northwestern",
    "West Coast": "west coast",
}

# Voices suited to narration, in order of preference, for the reading that keeps
# one voice. Drawing a voice is not limited to them.
NARRATORS: dict[str, dict[str, tuple[str, ...]]] = {
    "gemini": {
        "british": (
            "en-gb-tutor-13", "en-gb-tutor-9", "en-gb-podcaster-2", "en-gb-training-1",
            "en-gb-training-3", "en-gb-tutor-14", "en-gb-training-10",
        ),
        "irish": (
            "en-ie-podcaster-1", "en-ie-storyteller-3", "en-ie-storyteller-5", "en-ie-storyteller-1",
            "en-ie-storyteller-4",
        ),
        "scottish": ("en-gb-training-7", "en-gb-podcaster-8", "en-gb-podcaster-5"),
        "australian": (
            "en-au-storyteller-4", "en-au-podcaster-3", "en-au-storyteller-3", "en-au-storyteller-1",
            "en-au-podcaster-2",
        ),
        "indian": (
            "en-in-storyteller-1", "en-in-storyteller-2", "en-in-training-10", "en-in-storyteller-9",
            "en-in-storyteller-10",
        ),
    },
}

_LIBRARY_ID = re.compile(r"[a-z]{2,3}-[a-z0-9]+-[a-z0-9-]+")


class LibraryVoice(NamedTuple):
    id: str
    display_name: str
    language_code: str
    accent: str
    gender: str
    pitch: str
    persona: str
    description: str

    @property
    def language(self) -> str:
        return self.language_code.split("-", 1)[0]

    @property
    def accent_id(self) -> str:
        return ACCENT_IDS.get(self.accent, "")


# "33-year-old Therapist from Winchester." or "Early 50s Private math tutor from Lviv."
_ABOUT = re.compile(
    r"(\d+-year-old|Adult|Young adult|(?:Early|Mid|Late) \d0s) ([^.]+?) from ([^.]+)\."
)


def about(description: str) -> str:
    """Return who a listed voice portrays in a few words, or empty where the listing does not say."""
    match = _ABOUT.match(description)
    if match is None:
        return ""
    age, role, place = match.groups()
    role = " ".join(w if len(w) > 1 and w.isupper() else w.lower() for w in role.split())
    return f"{age[0].lower()}{age[1:]} {role} from {place}"


@lru_cache(maxsize=4)
def load(library: str) -> dict[str, LibraryVoice]:
    """Return ``{voice_id: voice}`` for a bundled library."""
    table = resources.files("fari.assets").joinpath(f"{library}-voices.tsv")
    rows = table.read_text(encoding="utf-8").splitlines()[1:]
    voices = (LibraryVoice(*row.split("\t")) for row in rows)
    return {voice.id: voice for voice in voices}


def find(library: str, voice: str) -> LibraryVoice | None:
    """Look up a library voice id, without reading the table for other names."""
    key = voice.strip().lower()
    if not library or not _LIBRARY_ID.fullmatch(key):
        return None
    return load(library).get(key)


def pitch(library: str, voice: str) -> str:
    """Return the pitch class of any voice in the library, featured ones included."""
    entry = load(library).get(voice.strip().lower()) if library else None
    return entry.pitch if entry is not None else ""


@lru_cache(maxsize=64)
def with_accent(library: str, accent: str) -> tuple[str, ...]:
    """Return library voice ids that natively have ``accent``, narrators first."""
    if not library or accent not in ACCENT_IDS.values():
        return ()
    ids = [v.id for v in load(library).values() if v.accent_id == accent]
    preferred = [v for v in NARRATORS.get(library, {}).get(accent, ()) if v in ids]
    return tuple(dict.fromkeys([*preferred, *ids]))


def narrators(library: str, accent: str) -> tuple[str, ...]:
    """Return the voices to prefer when one voice reads everything with ``accent``."""
    return NARRATORS.get(library, {}).get(accent, ())


def accents(library: str) -> list[str]:
    """Return the accent ids the library has voices for."""
    if not library:
        return []
    present = {v.accent_id for v in load(library).values()}
    return [a for a in dict.fromkeys(ACCENT_IDS.values()) if a in present]
