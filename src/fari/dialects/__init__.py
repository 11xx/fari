"""Compact per-family dialect capability profiles loaded from bundled TOML files."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources


@dataclass(frozen=True)
class DialectProfile:
    """Capability profile for one synthesis dialect."""

    id: str
    label: str
    max_speakers: int
    honors_delivery: bool
    cues: tuple[str, ...]
    examples: tuple[str, ...]

    def allowed_cues(self, expression: str) -> frozenset[str]:
        if expression != "directed":
            return frozenset()
        return frozenset(self.cues)

    def prompt_block(self, expression: str) -> str:
        """Render a compact (~100-token) capability block for the prep prompt."""
        if expression == "speakers":
            cue_list = "none"
            delivery_note = "empty (speakers mode)"
            examples = [
                '{"speaker": "narrator", "delivery": "", "kind": "prose", "text": "The harbour was still.", "cues": []}',
                '{"speaker": "Mara", "delivery": "", "kind": "dialogue", "text": "Listen. Did you hear that?", "cues": []}',
            ]
        else:
            cue_list = ", ".join(self.cues) if self.cues else "none"
            delivery_note = (
                "honored in audio (2 to 5 plain words, empty for ordinary narration)"
                if self.honors_delivery
                else "not rendered on this route, still record 2 to 5 plain words on mood shifts (empty for ordinary narration)"
            )
            examples = list(self.examples)
        lines = [
            f"Route capability profile ({self.label}):",
            f"- speakers allowed: up to {self.max_speakers}",
            f"- allowed cues: {cue_list}",
            f"- delivery: {delivery_note}",
            "- examples:",
            *(f"  {ex}" for ex in examples[:2]),
        ]
        return "\n".join(lines)


@lru_cache(maxsize=16)
def load_dialect(name: str) -> DialectProfile:
    """Load a bundled dialect TOML profile by name."""
    key = name.strip().lower()
    raw = tomllib.loads(
        resources.files("fari.dialects").joinpath(f"{key}.toml").read_text(encoding="utf-8")
    )
    return DialectProfile(
        id=str(raw["id"]),
        label=str(raw.get("label", raw["id"])),
        max_speakers=int(raw.get("max_speakers", 8)),
        honors_delivery=bool(raw.get("honors_delivery", False)),
        cues=tuple(str(c).strip().lower() for c in raw.get("cues", ()) if str(c).strip()),
        examples=tuple(str(ex) for ex in raw.get("examples", ())),
    )


def dialect_for_route(route: str) -> DialectProfile:
    """Resolve the active dialect profile for ``route``."""
    if route.strip() == "local:kokoro":
        return load_dialect("kokoro")
    return load_dialect("plain")
