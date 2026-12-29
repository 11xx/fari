"""Compact per-family dialect capability profiles, escaping, and tag rendering."""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import resources
from typing import TYPE_CHECKING

from .. import breaks

if TYPE_CHECKING:
    from .. import catalog, script

_SPACED_LT = re.compile(r"(?<=\S) < (?=\S)")
_SPACED_GT = re.compile(r"(?<=\S) > (?=\S)")
_SPACED_PIPE = re.compile(r"\s+\|\s+")
_ANGLE_SPAN = re.compile(r"<([^<>\n]+)>")
_PIPE_SPAN = re.compile(r"\|([^|\n]+)\|")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")


@dataclass(frozen=True)
class DialectProfile:
    """Capability profile for one synthesis dialect."""

    id: str
    label: str
    max_speakers: int
    honors_delivery: bool
    cues: tuple[str, ...]
    examples: tuple[str, ...]
    delivery_channel: str = "none"
    cue_syntax: tuple[tuple[str, str], ...] = ()
    reads_inline_tags: bool = False
    guidance: str = ""
    version: int = 1
    # Whether respellings recorded in the document lexicon reach the engine.
    honors_lexicon: bool = False
    # Filled in by ``capability_profile`` for one effective route.
    max_chars: int = 0
    voice_pool: str = ""

    def cue_syntax_map(self) -> dict[str, str]:
        """Return ``{neutral_cue: engine_tag}`` for this dialect."""
        return dict(self.cue_syntax)

    def tag_for_cue(self, cue: str) -> str:
        """Return the engine's inline tag syntax for neutral ``cue``, or empty string."""
        needle = str(cue).strip().lower()
        for name, tag in self.cue_syntax:
            if name == needle:
                return tag
        return ""

    def allowed_cues(self, expression: str) -> frozenset[str]:
        if expression != "directed":
            return frozenset()
        return frozenset(self.cues)

    def prompt_block(self, expression: str) -> str:
        """Render the compact capability block for the prep prompt."""
        directed = expression == "directed"
        if not directed:
            delivery = "empty (speakers mode)"
        elif self.honors_delivery:
            delivery = _DELIVERY_NOTES.get(self.delivery_channel, "honored in audio")
        else:
            delivery = "not rendered on this route, still record it on mood shifts"
        plural = "voice" if self.max_speakers == 1 else "voices"
        size = f" and {self.max_chars} characters" if self.max_chars else ""
        cues = self.allowed_cues(expression)
        lines = [
            f"Route capability profile ({self.label}):",
            "- cast: no limit, name every speaker; the text is split afterwards into requests "
            f"of up to {self.max_speakers} {plural}{size}",
            f"- allowed cues: {', '.join(c for c in self.cues if c in cues) or 'none'}",
            f"- delivery: {delivery}",
            "- pronunciation: "
            + (
                "lexicon respellings are spoken"
                if self.honors_lexicon
                else "lexicon respellings are recorded, not spoken on this route"
            ),
        ]
        if self.voice_pool:
            lines.append(f"- voices to cast from: {self.voice_pool}")
        if directed and self.guidance:
            lines.append(f"- notes: {self.guidance}")
        lines.append("- examples:")
        for raw in self.examples[:2]:
            example = json.loads(raw)
            if not directed:
                example["delivery"] = ""
            example["cues"] = [c for c in example.get("cues", ()) if c["cue"] in cues]
            lines.append(f"  {json.dumps(example, ensure_ascii=False)}")
        return "\n".join(lines)

    def identity(self) -> str:
        """Digest what this profile means to preparation, independent of the route's name.

        Routes with equal capabilities share an identity and so share prepared text.
        """
        encoded = json.dumps([self.id, self.version, self.prompt_block("directed")])
        return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# How a direction reaches the engine, by ``delivery_channel``.
_DELIVERY_NOTES = {
    "speech_metadata": "honored in audio, separately for each turn",
    "instructions": "honored in audio, one direction for a whole request",
    "inline_bracket": "honored in audio, as a short audio tag before the segment",
}


@lru_cache(maxsize=16)
def load_dialect(name: str) -> DialectProfile:
    """Load a bundled dialect TOML profile by name."""
    key = name.strip().lower()
    raw = tomllib.loads(
        resources.files("fari.dialects").joinpath(f"{key}.toml").read_text(encoding="utf-8")
    )
    raw_syntax = raw.get("cue_syntax")
    syntax_pairs: list[tuple[str, str]] = []
    if isinstance(raw_syntax, Mapping):
        for cue_name, tag in raw_syntax.items():
            cname = str(cue_name).strip().lower()
            tval = str(tag).strip()
            if cname and tval:
                syntax_pairs.append((cname, tval))
    return DialectProfile(
        id=str(raw["id"]),
        label=str(raw.get("label", raw["id"])),
        max_speakers=int(raw.get("max_speakers", 8)),
        honors_delivery=bool(raw.get("honors_delivery", False)),
        cues=tuple(str(c).strip().lower() for c in raw.get("cues", ()) if str(c).strip()),
        examples=tuple(str(ex) for ex in raw.get("examples", ())),
        delivery_channel=str(raw.get("delivery_channel", "none") or "none").strip().lower(),
        cue_syntax=tuple(syntax_pairs),
        reads_inline_tags=bool(raw.get("reads_inline_tags", False)),
        guidance=str(raw.get("guidance", "") or "").strip(),
        version=int(raw.get("version", 1)),
        honors_lexicon=bool(raw.get("honors_lexicon", False)),
    )


@lru_cache(maxsize=1)
def _default_catalog() -> dict[str, catalog.RouteSpec]:
    from .. import catalog as catalog_mod

    return catalog_mod.load_catalog()


def dialect_for_route(
    route: str,
    spec: catalog.RouteSpec | None = None,
) -> DialectProfile:
    """Resolve the active dialect profile for ``route``, honoring catalog capabilities."""
    route_id = (spec.route if spec is not None else route).strip()
    resolved_spec = spec if spec is not None else _default_catalog().get(route_id)
    low_route = route_id.lower()
    low_model = resolved_spec.model.lower() if resolved_spec is not None else ""
    adapter = resolved_spec.adapter if resolved_spec is not None else ""
    provider = resolved_spec.provider if resolved_spec is not None else (
        route_id.split(":", 1)[0].lower() if ":" in route_id else ""
    )

    if route_id == "local:kokoro" or adapter == "local_kokoro":
        return load_dialect("kokoro")
    if low_route.startswith("fixture:") or adapter == "fixture":
        return load_dialect("plain")

    caps = set(resolved_spec.capabilities) if resolved_spec is not None else None

    if adapter == "gemini" or provider == "gemini" or "gemini" in low_route or "gemini" in low_model:
        base = load_dialect("gemini")
        if caps is None:
            return base
        if "style" not in caps:
            return replace(
                base,
                max_speakers=1,
                honors_delivery=False,
                honors_lexicon=False,
                delivery_channel="none",
                reads_inline_tags=False,
                cues=(),
                cue_syntax=(),
            )
        if adapter == "gemini" and "multi_speaker_2" in caps:
            return base
        return replace(
            base,
            max_speakers=1,
            honors_delivery=True,
            delivery_channel="instructions",
            reads_inline_tags=True,
        )

    if adapter == "elevenlabs" or provider == "elevenlabs" or "eleven" in low_route or "eleven" in low_model:
        base = load_dialect("elevenlabs")
        if caps is None:
            return base
        if "audio_tags" not in caps:
            return replace(
                base,
                max_speakers=1,
                honors_delivery=False,
                delivery_channel="none",
                reads_inline_tags=False,
                cues=(),
                cue_syntax=(),
            )
        if adapter == "elevenlabs" and "multi_speaker_10" in caps:
            return base
        return replace(
            base,
            max_speakers=1,
            honors_delivery=True,
            delivery_channel="inline_bracket",
            reads_inline_tags=True,
        )

    if provider == "openai" or low_route.startswith("openai:"):
        base = load_dialect("openai")
        if caps is not None and "style" not in caps:
            return replace(
                base,
                max_speakers=1,
                honors_delivery=False,
                delivery_channel="none",
            )
        return base

    if "kokoro" in low_route or "kokoro" in low_model:
        return replace(
            load_dialect("kokoro"),
            max_speakers=1,
            honors_delivery=False,
            delivery_channel="none",
            cues=(),
            cue_syntax=(),
            reads_inline_tags=False,
        )

    if "qwen3" in low_route or "qwen3" in low_model:
        base = load_dialect("qwen3")
        if caps is None or "style" in caps:
            return base
        return replace(base, honors_delivery=False, delivery_channel="none")

    base = load_dialect("plain")
    if caps is not None and "style" in caps:
        return replace(
            base,
            max_speakers=1,
            honors_delivery=True,
            delivery_channel="instructions",
        )
    return base


def capability_profile(route: str, spec: catalog.RouteSpec | None = None) -> DialectProfile:
    """Return the full capability profile preparation needs for one effective route."""
    resolved = spec if spec is not None else _default_catalog().get(route.strip())
    profile = dialect_for_route(route, resolved)
    if resolved is None:
        return profile
    return replace(profile, max_chars=resolved.max_chars, voice_pool=_voice_pool(resolved))


def _voice_pool(spec: catalog.RouteSpec) -> str:
    """Summarize a route's voices as counts by gender and accent."""
    from .. import casting

    voices = casting.list_voices_for_route(spec)
    if not voices:
        return ""
    parts = [str(len(voices))]
    for counts in (
        Counter(v.gender for v in voices if v.gender),
        Counter(v.accent for v in voices if v.accent),
    ):
        if counts:
            parts.append(", ".join(f"{n} {name}" for name, n in sorted(counts.items())))
    return "; ".join(parts)


def escape_inline_tags(text: str) -> str:
    """Neutralize literal ``<...>``, ``[...]``, and ``|...|`` in source text.

    Tag-reading engines (Gemini 3.8 and ElevenLabs v4) treat literal angle
    brackets, square brackets, and pipe pairs as control directives or
    backchannels. Escaping runs on source text slices before verified dialect
    tags are inserted so no literal brackets or pipes reach the engine.
    """
    if not text:
        return ""
    if not any(ch in text for ch in "<>[]|"):
        return text
    out = _SPACED_LT.sub(" less than ", text)
    out = _SPACED_GT.sub(" greater than ", out)
    out = _SPACED_PIPE.sub(", ", out)
    out = _ANGLE_SPAN.sub(r"(\1)", out)
    out = _PIPE_SPAN.sub(r"(\1)", out)
    out = out.replace("[", "(").replace("]", ")")
    out = out.replace("<", " less than ").replace(">", " greater than ").replace("|", ", ")
    lines = out.split("\n")
    cleaned_lines = [_MULTI_SPACE.sub(" ", line) for line in lines]
    return "\n".join(cleaned_lines)


def render_segment_text(
    segment: script.Segment,
    dialect: DialectProfile,
    *,
    include_delivery: bool = True,
) -> str:
    """Render one ``Segment`` into dialect-appropriate text for synthesis.

    ``Segment.text`` stays pure spoken text; escaping and verified inline tags
    are materialized only in the returned payload string.
    """
    raw_text = segment.text
    if not dialect.reads_inline_tags:
        return raw_text

    syntax = dialect.cue_syntax_map()
    active_cues = [pc for pc in segment.cues if pc.cue in syntax]
    if not active_cues:
        rendered = escape_inline_tags(raw_text)
    else:
        pieces: list[str] = []
        cursor = 0
        for pc in active_cues:
            tag = syntax[pc.cue]
            pos = max(cursor, min(len(raw_text), int(pc.at)))
            if pos > cursor:
                pieces.append(escape_inline_tags(raw_text[cursor:pos]))
            if pieces and pieces[-1] and not pieces[-1][-1].isspace():
                pieces.append(" ")
            pieces.append(tag)
            cursor = pos
        if cursor < len(raw_text):
            tail = escape_inline_tags(raw_text[cursor:])
            if tail:
                if pieces and pieces[-1] and not pieces[-1][-1].isspace() and not tail[0].isspace():
                    pieces.append(" ")
                pieces.append(tail)
        rendered = "".join(pieces)

    if include_delivery and dialect.delivery_channel == "inline_bracket":
        delivery = " ".join(segment.style.split()).strip()
        if delivery and not any(ch in delivery for ch in "[]<>\n\r"):
            rendered = f"[{delivery}] {rendered}" if rendered else f"[{delivery}]"
    return rendered


def lexicon_guide_for_text(
    text: str,
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]],
) -> str:
    """Build a short pronunciation instruction for lexicon words present in ``text``.

    Returns e.g. ``"Pronounce Pneuma as NOO-muh; Pronounce Xyris as ZYE-riss"``
    for matched words, or empty string when no lexicon words appear.
    """
    if not text or not lexicon:
        return ""
    items = lexicon.items() if isinstance(lexicon, Mapping) else lexicon
    guides: list[str] = []
    seen: set[str] = set()
    for raw_word, raw_respelling in items:
        word = " ".join(str(raw_word).split()).strip()
        respelling = " ".join(str(raw_respelling).split()).strip()
        if not word or not respelling:
            continue
        if any(ch in word or ch in respelling for ch in "[]<>\n\r"):
            continue
        key = word.lower()
        if key in seen:
            continue
        # A word written without spaces around it has letters beside it.
        before = "" if breaks.is_wide(word[0]) else r"(?<!\w)"
        after = "" if breaks.is_wide(word[-1]) else r"(?!\w)"
        if re.search(rf"{before}{re.escape(word)}{after}", text, flags=re.IGNORECASE):
            seen.add(key)
            guides.append(f"Pronounce {word} as {respelling}")
    return "; ".join(guides)
