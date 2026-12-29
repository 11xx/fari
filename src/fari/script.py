"""Performance script, render keys, and append-only segment timeline.

Every spoken run models its work as ordered segments tied back to source spans
and keyed by content hashes. Retained runs write ``script.json`` and append
segment timings to ``timeline.jsonl`` as synthesis progresses; ephemeral runs
keep the timeline in memory only.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import breaks, ids

SCRIPT_SCHEMA = "fari/script-2"
BRIEF_SCHEMA = "fari/brief-1"
TIMELINE_SCHEMA = "fari/timeline-1"
KEY_VERSION = "fari/render-key-2"

_ALIAS_RE = re.compile(r"^[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9])?$")

DEFAULT_KIND = "prose"
KNOWN_KINDS = frozenset({"prose", "dialogue", "heading", "verse", "footnote", "code"})
KNOWN_CUES = frozenset({"pause", "long_pause", "sigh", "gasp", "laugh", "chuckle", "cough", "breath"})


def normalize_alias(value: str) -> str:
    """Validate and normalize a short human-readable line alias."""
    cleaned = str(value).strip().lower()
    if not cleaned:
        return ""
    if not _ALIAS_RE.fullmatch(cleaned):
        raise ValueError(
            f"invalid line alias {value!r}; expected 1-64 lowercase letters, digits, '.', '_', or '-'"
        )
    return cleaned


def _slugify_alias(value: str, *, max_len: int = 20, fallback: str = "line") -> str:
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", normalized.lower()).strip("-")
    if len(slug) > max_len:
        slug = slug[:max_len].rstrip("-")
    return slug or fallback


def derive_line_alias(
    speaker: str,
    index: int,
    *,
    existing: set[str] | None = None,
) -> str:
    """Derive a unique short human-readable alias such as ``alice-01``."""
    base_slug = _slugify_alias(speaker, max_len=20, fallback="line")
    candidate = f"{base_slug}-{max(1, int(index)):02d}"
    if existing is None:
        return candidate
    if candidate not in existing:
        existing.add(candidate)
        return candidate
    counter = 2
    while f"{candidate}-{counter}" in existing:
        counter += 1
    unique = f"{candidate}-{counter}"
    existing.add(unique)
    return unique


def derive_group_titles(segments: Sequence[Segment | Mapping[str, Any]]) -> dict[int, str]:
    """Derive ordered section titles per group from explicit ``group_title`` or headings."""
    explicit: dict[int, str] = {}
    headings: dict[int, str] = {}
    for seg in segments:
        if isinstance(seg, Mapping):
            raw_group = seg.get("group", 1)
            group = int(raw_group) if raw_group is not None and not isinstance(raw_group, bool) else 1
            title = " ".join(str(seg.get("group_title", "") or "").split()).strip()
            kind = str(seg.get("kind", DEFAULT_KIND) or DEFAULT_KIND).strip().lower()
            text = str(seg.get("text", "") or "")
        else:
            group = int(seg.group)
            title = " ".join(seg.group_title.split()).strip()
            kind = seg.kind.strip().lower()
            text = seg.text
        if title and group not in explicit:
            explicit[group] = title
        elif kind == "heading" and group not in headings:
            first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
            cleaned = " ".join(first_line.split()).strip()
            if cleaned:
                headings[group] = cleaned
    out: dict[int, str] = dict(headings)
    out.update(explicit)
    return out


@dataclass(frozen=True)
class PointCue:
    """One structured point cue anchored to a character offset in ``Segment.text``."""

    at: int
    cue: str

    def to_dict(self) -> dict[str, Any]:
        return {"at": int(self.at), "cue": str(self.cue)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PointCue:
        raw_at = data.get("at")
        if isinstance(raw_at, bool) or raw_at is None:
            raise ValueError(f"invalid point cue offset: {raw_at!r}")
        at = int(raw_at)
        if at < 0:
            raise ValueError(f"point cue offset must be non-negative: {at}")
        cue = str(data.get("cue", "")).strip().lower()
        if not cue:
            raise ValueError("point cue name cannot be empty")
        return cls(at=at, cue=cue)


def normalize_cues(
    cues: Sequence[PointCue | Mapping[str, Any]] | None,
) -> tuple[PointCue, ...]:
    """Coerce, sort canonically by ``(at, cue)``, and deduplicate structured cues."""
    if not cues:
        return ()
    items: list[PointCue] = []
    for entry in cues:
        if isinstance(entry, PointCue):
            pc = PointCue(at=int(entry.at), cue=str(entry.cue).strip().lower())
            if pc.at < 0 or not pc.cue:
                raise ValueError(f"invalid point cue: {entry!r}")
            items.append(pc)
        elif isinstance(entry, Mapping):
            items.append(PointCue.from_dict(entry))
        else:
            raise TypeError(f"cues must be PointCue or mapping objects, not {entry!r}")
    unique = sorted(set(items), key=lambda c: (c.at, c.cue))
    return tuple(unique)


def normalize_text(text: str) -> str:
    """Canonicalize whitespace for render-key hashing without altering wording."""
    return " ".join(text.split())


def effective_kind(kind: str) -> str:
    """Resolve an open-ended segment kind, falling back to ``prose``."""
    return kind if kind in KNOWN_KINDS else DEFAULT_KIND


def matching_lexicon_digest(
    text: str,
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None,
) -> str | None:
    """Return a ``sha256:`` digest of lexicon entries occurring as whole words in ``text``.

    Returns ``None`` when ``lexicon`` is empty or no lexicon word matches
    ``text`` (case-insensitive whole-word match).
    """
    if not text or not lexicon:
        return None
    norm_text = normalize_text(text)
    if not norm_text:
        return None
    items = lexicon.items() if isinstance(lexicon, Mapping) else lexicon
    matched: dict[str, str] = {}
    lower_to_key: dict[str, str] = {}
    for raw_word, raw_respelling in items:
        word = " ".join(str(raw_word).split()).strip()
        respelling = " ".join(str(raw_respelling).split()).strip()
        if not word or not respelling:
            continue
        if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", norm_text, flags=re.IGNORECASE):
            existing = lower_to_key.get(word.lower())
            if existing is not None and existing != word:
                del matched[existing]
            matched[word] = respelling
            lower_to_key[word.lower()] = word
    if not matched:
        return None
    canonical = json.dumps(
        {k: matched[k] for k in sorted(matched)},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def split_text_with_cues(
    text: str,
    cues: Sequence[PointCue | Mapping[str, Any]] | None,
    max_chars: int,
) -> list[tuple[str, tuple[PointCue, ...]]]:
    """Split ``text`` into pieces no longer than ``max_chars`` and rebase ``cues``.

    Splits at sentence boundaries first, then word boundaries (commas first in
    scripts without spaces), falling back to
    a hard character cut only for a single unspaced token longer than
    ``max_chars``. Every cue is preserved on the piece containing its anchor
    offset, with its ``at`` offset rebased to the piece's local coordinates.
    """
    norm_cues = normalize_cues(cues)
    if max_chars <= 0 or len(text) <= max_chars:
        return [(text, norm_cues)]

    n = len(text)
    spans: list[tuple[int, int]] = []
    pos = 0
    while pos < n and text[pos].isspace():
        pos += 1
    while pos < n:
        if n - pos <= max_chars:
            end = n
            while end > pos and text[end - 1].isspace():
                end -= 1
            if end > pos:
                spans.append((pos, end))
            break

        window_end = min(n, pos + max_chars + 1)
        window = text[pos:window_end]
        cut: int | None = None

        # Prefer the last sentence boundary fitting within max_chars.
        for match in breaks.SENTENCE_BOUNDARY.finditer(window):
            candidate = pos + match.end()
            if candidate > pos and candidate <= pos + max_chars:
                cut = candidate

        # Also consider a paragraph break (\n\n) if no sentence boundary was found.
        if cut is None:
            para_idx = window[:max_chars].rfind("\n\n")
            if para_idx > 0:
                cut = pos + para_idx

        # Next prefer a word boundary (whitespace).
        if cut is None:
            if breaks.has_wide(window):
                cut = pos + breaks.clause_cut(text[pos:window_end], max_chars)
                cut = cut if cut <= pos + max_chars else None
            elif pos + max_chars < n and text[pos + max_chars].isspace():
                cut = pos + max_chars
            else:
                for idx in range(pos + max_chars - 1, pos, -1):
                    if text[idx].isspace():
                        cut = idx
                        break

        # Hard cut only when a single token exceeds max_chars.
        if cut is None or cut <= pos:
            cut = pos + max_chars

        end = cut
        while end > pos and text[end - 1].isspace():
            end -= 1
        if end > pos:
            spans.append((pos, end))

        pos = cut
        while pos < n and text[pos].isspace():
            pos += 1

    if not spans:
        return [(text, norm_cues)]

    piece_cues: list[list[PointCue]] = [[] for _ in spans]
    last_idx = len(spans) - 1
    for pc in norm_cues:
        target = last_idx
        for idx in range(last_idx):
            if pc.at < spans[idx + 1][0]:
                target = idx
                break
        sk, ek = spans[target]
        rebased = max(0, min(ek, pc.at) - sk)
        piece_cues[target].append(PointCue(at=rebased, cue=pc.cue))

    return [
        (text[sk:ek], normalize_cues(piece_cues[idx]))
        for idx, (sk, ek) in enumerate(spans)
    ]


def render_key(
    *,
    route: str,
    model: str,
    model_revision: str,
    sample_rate: int,
    lang: str,
    voice_spec: str,
    render_params: dict[str, Any] | None,
    style: str,
    cues: Sequence[PointCue | Mapping[str, Any]],
    text: str,
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    variant: int = 0,
    seed: int | None = None,
) -> str:
    """Compute a repeatable versioned content hash for one rendered segment."""
    if isinstance(variant, bool) or not isinstance(variant, int) or variant < 0:
        raise ValueError(f"variant must be a non-negative int, got {variant!r}")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"seed must be an int or None, got {seed!r}")
    canonical_cues = [c.to_dict() for c in normalize_cues(cues)]
    norm_text = normalize_text(text)
    payload: dict[str, Any] = {
        "key_version": KEY_VERSION,
        "route": route,
        "model": model,
        "model_revision": model_revision,
        "sample_rate": sample_rate,
        "lang": lang,
        "voice_spec": voice_spec,
        "render_params": render_params or {},
        "style": style,
        "cues": canonical_cues,
        "text": norm_text,
    }
    lex_hash = matching_lexicon_digest(norm_text, lexicon)
    if lex_hash is not None:
        payload["lexicon"] = lex_hash
    if variant > 0:
        payload["variant"] = int(variant)
    if seed is not None:
        payload["seed"] = int(seed)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_target_seconds(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"target_seconds must be a positive number, got {value!r}")
    num = float(value)
    if not (num > 0.0 and num != float("inf")):
        raise ValueError(f"target_seconds must be a positive finite number, got {value!r}")
    return num


@dataclass(frozen=True)
class LineVariation:
    """One recorded alternate synthesis variation for a script segment."""

    variant: int
    render_key: str
    audio_seconds: float | None = None
    seed: int | None = None
    created_at: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.variant, bool) or not isinstance(self.variant, int) or self.variant < 0:
            raise ValueError(f"variation variant must be a non-negative int, got {self.variant!r}")
        rk = str(self.render_key).strip()
        if not rk:
            raise ValueError("variation render_key cannot be empty")
        object.__setattr__(self, "render_key", rk)
        if self.audio_seconds is not None:
            if isinstance(self.audio_seconds, bool) or not isinstance(self.audio_seconds, (int, float)):
                raise ValueError(f"variation audio_seconds must be a number, got {self.audio_seconds!r}")
            secs = float(self.audio_seconds)
            if not (secs >= 0.0 and secs != float("inf")):
                raise ValueError(f"variation audio_seconds must be finite and >= 0, got {self.audio_seconds!r}")
            object.__setattr__(self, "audio_seconds", secs)
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int)):
            raise ValueError(f"variation seed must be an int or None, got {self.seed!r}")
        if self.created_at:
            object.__setattr__(self, "created_at", str(self.created_at).strip())
        if self.notes:
            object.__setattr__(self, "notes", str(self.notes).strip())

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "variant": int(self.variant),
            "render_key": self.render_key,
        }
        if self.audio_seconds is not None:
            record["audio_seconds"] = self.audio_seconds
        if self.seed is not None:
            record["seed"] = int(self.seed)
        if self.created_at:
            record["created_at"] = self.created_at
        if self.notes:
            record["notes"] = self.notes
        return record

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LineVariation:
        raw_variant = data.get("variant")
        if isinstance(raw_variant, bool) or raw_variant is None:
            raise ValueError(f"invalid variation variant: {raw_variant!r}")
        raw_seed = data.get("seed")
        if raw_seed is not None and (isinstance(raw_seed, bool) or not isinstance(raw_seed, int)):
            raise ValueError(f"invalid variation seed: {raw_seed!r}")
        return cls(
            variant=int(raw_variant),
            render_key=str(data.get("render_key", "")),
            audio_seconds=data.get("audio_seconds"),
            seed=raw_seed,
            created_at=str(data.get("created_at", "") or ""),
            notes=str(data.get("notes", "") or ""),
        )


def normalize_variations(
    variations: Sequence[LineVariation | Mapping[str, Any]] | None,
) -> tuple[LineVariation, ...]:
    """Coerce and canonically order line variations by variant number."""
    if not variations:
        return ()
    by_variant: dict[int, LineVariation] = {}
    for item in variations:
        if isinstance(item, LineVariation):
            entry = item
        elif isinstance(item, Mapping):
            entry = LineVariation.from_dict(item)
        else:
            raise TypeError(f"variations must be LineVariation or mapping objects, not {item!r}")
        by_variant[entry.variant] = entry
    return tuple(by_variant[k] for k in sorted(by_variant))


@dataclass(frozen=True)
class Segment:
    """One synthesizable unit inside a performance script.

    ``id`` is stable and unique within its script so identical repeated lines
    never collide. ``render_key`` is a repeatable content hash shared whenever
    two segments carry identical synthesis inputs. ``text`` is pure spoken text
    and never carries inline markup; ``style`` holds the delivery direction and
    ``cues`` holds structured point cues anchored by character offset.
    """

    id: str
    render_key: str
    text: str
    speaker: str = "narrator"
    lang: str = "a"
    style: str = ""
    cues: tuple[PointCue, ...] = ()
    kind: str = DEFAULT_KIND
    source_span: tuple[int, int] | None = None
    route: str = ""
    group: int = 1
    line_id: str = ""
    alias: str = ""
    group_title: str = ""
    target_seconds: float | None = None
    variant: int = 0
    variations: tuple[LineVariation, ...] = ()

    def __post_init__(self) -> None:
        if self.cues:
            object.__setattr__(self, "cues", normalize_cues(self.cues))
        if isinstance(self.group, bool) or not isinstance(self.group, int) or self.group < 0:
            raise ValueError(f"segment group must be a non-negative int, got {self.group!r}")
        if self.line_id:
            cleaned_lid = str(self.line_id).strip()
            ids.parse_id(cleaned_lid, prefix="line")
            object.__setattr__(self, "line_id", cleaned_lid)
        if self.alias:
            object.__setattr__(self, "alias", normalize_alias(self.alias))
        if self.group_title:
            object.__setattr__(self, "group_title", " ".join(str(self.group_title).split()).strip())
        if self.target_seconds is not None:
            object.__setattr__(self, "target_seconds", _validate_target_seconds(self.target_seconds))
        if isinstance(self.variant, bool) or not isinstance(self.variant, int) or self.variant < 0:
            raise ValueError(f"segment variant must be a non-negative int, got {self.variant!r}")
        if self.variations:
            object.__setattr__(self, "variations", normalize_variations(self.variations))

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "id": self.id,
            "render_key": self.render_key,
            "text": self.text,
            "speaker": self.speaker,
            "lang": self.lang,
            "style": self.style,
            "cues": [c.to_dict() for c in normalize_cues(self.cues)],
            "kind": self.kind,
            "group": int(self.group),
        }
        if self.line_id:
            record["line_id"] = self.line_id
        if self.alias:
            record["alias"] = self.alias
        if self.group_title:
            record["group_title"] = self.group_title
        if self.target_seconds is not None:
            record["target_seconds"] = self.target_seconds
        if self.variant > 0:
            record["variant"] = int(self.variant)
        if self.variations:
            record["variations"] = [v.to_dict() for v in normalize_variations(self.variations)]
        if self.route:
            record["route"] = self.route
        if self.source_span is not None:
            record["source_span"] = [self.source_span[0], self.source_span[1]]
        return record

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Segment:
        span_raw = data.get("source_span")
        span = (
            (int(span_raw[0]), int(span_raw[1]))
            if isinstance(span_raw, list) and len(span_raw) == 2
            else None
        )
        raw_group = data.get("group")
        if raw_group is None:
            group_val = 1
        elif isinstance(raw_group, bool):
            raise ValueError(f"invalid segment group: {raw_group!r}")
        else:
            group_val = int(raw_group)
            if group_val < 0:
                raise ValueError(f"segment group must be non-negative: {group_val}")
        raw_variant = data.get("variant")
        if raw_variant is None:
            variant_val = 0
        elif isinstance(raw_variant, bool):
            raise ValueError(f"invalid segment variant: {raw_variant!r}")
        else:
            variant_val = int(raw_variant)
            if variant_val < 0:
                raise ValueError(f"segment variant must be non-negative: {variant_val}")
        return cls(
            id=str(data["id"]),
            render_key=str(data["render_key"]),
            text=str(data["text"]),
            speaker=str(data.get("speaker", "narrator")),
            lang=str(data.get("lang", "a")),
            style=str(data.get("style", "")),
            cues=normalize_cues(data.get("cues", ())),
            kind=str(data.get("kind", DEFAULT_KIND)),
            source_span=span,
            route=str(data.get("route", "")),
            group=group_val,
            line_id=str(data.get("line_id", "") or ""),
            alias=str(data.get("alias", "") or ""),
            group_title=str(data.get("group_title", "") or ""),
            target_seconds=data.get("target_seconds"),
            variant=variant_val,
            variations=normalize_variations(data.get("variations", ())),
        )


def altered_fields(change_summary: str | None) -> dict[str, Any]:
    """Mark content that differs from its source; empty when the text is as given."""
    return {} if change_summary is None else {"altered": True, "change_summary": change_summary}


def read_change_summary(path: Path | None) -> str | None:
    """Return a script's change summary, or ``None`` when its text was not changed."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8")) if path is not None else None
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("altered") is not True:
        return None
    return str(payload.get("change_summary") or "")


def write_script(path: Path, segments: list[Segment], *, change_summary: str | None = None) -> None:
    """Write ``script.json`` atomically."""
    payload = {
        "schema": SCRIPT_SCHEMA,
        **altered_fields(change_summary),
        "segments": [segment.to_dict() for segment in segments],
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_script(path: Path) -> list[Segment]:
    """Read ``script.json`` into ordered ``Segment`` records."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_segments = payload.get("segments", []) if isinstance(payload, dict) else []
    return [Segment.from_dict(item) for item in raw_segments if isinstance(item, dict)]


@dataclass
class CastMember:
    """One speaker entry in a run's document brief."""

    name: str
    voice_hint: str = ""
    is_narrator: bool = False
    voices: dict[str, str] = field(default_factory=dict)
    # Set when chance, not a preference, chose the voice.
    varied: bool = False
    # Accent the speaker keeps whatever the scene asks for. "natural" leaves the
    # voice to its own, as for one drawn without regard to accent.
    accent: str = ""

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "name": self.name,
            "voice_hint": self.voice_hint,
        }
        if self.is_narrator:
            record["is_narrator"] = True
        if self.voices:
            record["voices"] = dict(sorted(self.voices.items()))
        if self.varied:
            record["varied"] = True
        if self.accent:
            record["accent"] = self.accent
        return record

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CastMember:
        name = str(data.get("name", "")).strip()
        hint = str(data.get("voice_hint", "") or "").strip()
        raw_voices = data.get("voices")
        voices: dict[str, str] = {}
        if isinstance(raw_voices, Mapping):
            for fam, vid in raw_voices.items():
                fam_s = str(fam).strip()
                vid_s = str(vid).strip()
                if fam_s and vid_s:
                    voices[fam_s] = vid_s
        return cls(
            name=name,
            voice_hint=hint,
            is_narrator=bool(data.get("is_narrator", False)),
            voices=voices,
            varied=bool(data.get("varied", False)),
            accent=str(data.get("accent", "") or "").strip(),
        )


def speaker_alias(name: str, known: Iterable[str]) -> str:
    """Match a first name to one unambiguous two-part name in the cast."""
    if not name.strip():
        return ""
    first, *rest = name.lower().split()
    if not first.isalpha() or len(rest) > 1 or first in {
        "captain", "chief", "detective", "doctor", "dr", "guest", "host", "mr", "mrs",
        "ms", "narrator", "officer", "professor", "speaker", "step", "note", "warning",
    }:
        return ""
    matches = {n.lower(): n for n in known if n.lower().split()[:1] == [first]}
    if len(matches) != 1:
        return ""
    candidate = next(iter(matches.values()))
    suffix = rest or candidate.lower().split()[1:]
    if len(suffix) != 1 or not suffix[0].isalpha() or suffix[0] in {"jr", "sr", "ii", "iii", "iv"}:
        return ""
    if rest and candidate.lower() != first:
        return ""
    return candidate


@dataclass
class DocumentBrief:
    """Scene-level context and cast assignments stored in ``brief.json``."""

    kind: str = ""
    register: str = ""
    cast: list[CastMember] = field(default_factory=list)
    lexicon: dict[str, str] = field(default_factory=dict)
    narrator: str = ""
    # Tag of the language the text is in where it is known, so that one line rendered
    # again is spoken like the rest.
    language: str = ""
    schema: str = BRIEF_SCHEMA

    def _find_member(self, name: str) -> CastMember | None:
        needle = name.strip().lower()
        if not needle:
            return None
        for member in self.cast:
            if member.name.strip().lower() == needle:
                return member
        return None

    def ensure_speaker(
        self,
        name: str,
        *,
        voice_hint: str = "",
        is_narrator: bool = False,
    ) -> CastMember:
        cleaned = " ".join(name.split())
        if not cleaned:
            cleaned = "narrator"
        existing = self._find_member(cleaned)
        if existing is not None:
            if voice_hint and not existing.voice_hint:
                existing.voice_hint = voice_hint.strip()
            if is_narrator:
                existing.is_narrator = True
                if not self.narrator:
                    self.narrator = existing.name
            return existing
        member = CastMember(
            name=cleaned,
            voice_hint=voice_hint.strip(),
            is_narrator=is_narrator,
        )
        if is_narrator:
            self.cast.insert(0, member)
            if not self.narrator:
                self.narrator = member.name
        else:
            self.cast.append(member)
        return member

    def canonical_speaker(self, name: str) -> str:
        if name.strip().lower() == "narrator" and self.narrator:
            return self.narrator
        existing = self._find_member(name)
        if existing is not None:
            return existing.name
        cleaned = " ".join(name.split())
        if " " not in cleaned:
            return speaker_alias(cleaned, (member.name for member in self.cast)) or cleaned or "narrator"
        return cleaned

    def voice_hint_for(self, name: str) -> str:
        existing = self._find_member(name)
        return existing.voice_hint if existing is not None else ""

    def set_voice(
        self,
        name: str,
        family: str,
        voice: str,
        *,
        voice_hint: str = "",
        is_narrator: bool = False,
    ) -> None:
        member = self.ensure_speaker(name, voice_hint=voice_hint, is_narrator=is_narrator)
        if family and voice:
            member.voices[family] = voice

    def merge(self, other: DocumentBrief) -> None:
        """Merge incremental brief updates from later chunks without dropping prior data."""
        if other.kind and not self.kind:
            self.kind = other.kind
        if other.register and not self.register:
            self.register = other.register
        if other.narrator and not self.narrator:
            self.narrator = other.narrator
        self.language = self.language or other.language
        for member in other.cast:
            if not member.name.strip():
                continue
            target = self.ensure_speaker(
                member.name,
                voice_hint=member.voice_hint,
                is_narrator=member.is_narrator,
            )
            for fam, vid in member.voices.items():
                if fam and vid and fam not in target.voices:
                    target.voices[fam] = vid
                    target.varied = target.varied or member.varied
            target.accent = target.accent or member.accent
        for word, respelling in other.lexicon.items():
            w = word.strip()
            r = respelling.strip()
            if w and r and w not in self.lexicon:
                self.lexicon[w] = r

    def prompt_context(self) -> dict[str, Any]:
        """Compact representation passed as context to later chunk prep calls."""
        ctx: dict[str, Any] = {
            "kind": self.kind,
            "register": self.register,
            "cast": [
                {"name": m.name, "voice_hint": m.voice_hint}
                for m in self.cast
                if m.name
            ],
            "lexicon": dict(self.lexicon),
        }
        if self.narrator:
            ctx["narrator"] = self.narrator
        return ctx

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": self.schema or BRIEF_SCHEMA,
            "kind": self.kind,
            "register": self.register,
            "cast": [m.to_dict() for m in self.cast],
            "lexicon": dict(self.lexicon),
        }
        if self.narrator:
            payload["narrator"] = self.narrator
        if self.language:
            payload["language"] = self.language
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DocumentBrief:
        cast_members: list[CastMember] = []
        raw_cast = data.get("cast")
        if isinstance(raw_cast, list):
            for entry in raw_cast:
                if isinstance(entry, Mapping):
                    member = CastMember.from_dict(entry)
                    if member.name:
                        cast_members.append(member)
        lexicon: dict[str, str] = {}
        raw_lex = data.get("lexicon")
        if isinstance(raw_lex, Mapping):
            for word, respelling in raw_lex.items():
                w = str(word).strip()
                r = str(respelling).strip()
                if w and r:
                    lexicon[w] = r
        elif isinstance(raw_lex, list):
            for entry in raw_lex:
                if isinstance(entry, Mapping):
                    w = str(entry.get("word", "")).strip()
                    r = str(entry.get("respelling", "")).strip()
                    if w and r:
                        lexicon[w] = r
        narrator = str(data.get("narrator", "") or "").strip()
        if narrator:
            for member in cast_members:
                if member.name.lower() == narrator.lower():
                    member.is_narrator = True
        return cls(
            kind=str(data.get("kind", "") or "").strip(),
            language=str(data.get("language", "") or "").strip(),
            register=str(data.get("register", "") or "").strip(),
            cast=cast_members,
            lexicon=lexicon,
            narrator=narrator,
            schema=str(data.get("schema", BRIEF_SCHEMA) or BRIEF_SCHEMA),
        )


def write_brief(path: Path, brief: DocumentBrief) -> None:
    """Write ``brief.json`` atomically beside ``script.json``."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(brief.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_brief(path: Path) -> DocumentBrief | None:
    """Read ``brief.json`` when present and valid, else return ``None``."""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(payload, Mapping):
        return None
    return DocumentBrief.from_dict(payload)


@dataclass(frozen=True)
class TimelineEntry:
    """Audio extent produced for one script segment."""

    segment_id: str
    render_key: str
    sample_rate: int
    start_sample: int
    end_sample: int
    speaker: str = "narrator"
    kind: str = DEFAULT_KIND
    source_span: tuple[int, int] | None = None
    route: str = ""
    extent: str = ""
    partial: bool = False
    line_id: str = ""
    alias: str = ""
    group: int | None = None
    group_title: str = ""

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "schema": TIMELINE_SCHEMA,
            "segment_id": self.segment_id,
            "render_key": self.render_key,
            "sample_rate": self.sample_rate,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "start_seconds": round(self.start_sample / self.sample_rate, 6),
            "end_seconds": round(self.end_sample / self.sample_rate, 6),
            "speaker": self.speaker,
            "kind": self.kind,
        }
        if self.line_id:
            record["line_id"] = self.line_id
        if self.alias:
            record["alias"] = self.alias
        if self.group is not None:
            record["group"] = int(self.group)
        if self.group_title:
            record["group_title"] = self.group_title
        if self.route:
            record["route"] = self.route
        if self.extent:
            record["extent"] = self.extent
        if self.partial:
            record["partial"] = True
        if self.source_span is not None:
            record["source_span"] = [self.source_span[0], self.source_span[1]]
        return record


class TimelineWriter:
    """Append-only segment timeline per run, backed by ``timeline.jsonl`` or memory."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.entries: list[TimelineEntry] = []
        # Truncate when a run opens so reusing a destination directory cannot
        # mix stale timeline entries with a freshly written script.json.
        self._handle = path.open("w", encoding="utf-8") if path is not None else None

    def append(self, entry: TimelineEntry) -> None:
        self.entries.append(entry)
        if self._handle is not None:
            self._handle.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
            self._handle.flush()

    def close(self) -> None:
        if self._handle is not None and not self._handle.closed:
            self._handle.close()
