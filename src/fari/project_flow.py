"""Chapters of one project: shared cast and pronunciations, planning, and selective rendering.

A chapter is an ordinary reading registered in ``fari.json``. Its script
versions, picks, takes and exports are those of any other reading.
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

from . import (
    cache,
    casting,
    catalog,
    config as configlib,
    dialects,
    errors,
    export,
    ids,
    joins,
    language,
    library,
    pipeline,
    policy,
    script,
    validate,
    variations,
)
from .protocol import SAMPLE_WIDTH

Catalog = dict[str, catalog.RouteSpec]


@dataclass
class Chapter:
    """One registered chapter with its newest script."""

    source: str
    reading: library.Reading
    script_id: str
    segments: list[script.Segment]
    brief: script.DocumentBrief


@dataclass
class ChapterPlan:
    """What rendering a chapter would synthesize, reuse and join anew."""

    chapter: Chapter
    script: pipeline.ScriptPlan
    changed: set[str] = field(default_factory=set)
    joins: list[tuple[str, str]] = field(default_factory=list)
    up_to_date: bool = False

    @property
    def missing_chars(self) -> int:
        return sum(req.chars for req in self.script.missing)

    def estimated_usd(self, *, today: date | None = None) -> float:
        if not self.script.metered or self.script.spec is None:
            return 0.0
        return self.script.spec.estimate_usd(self.missing_chars, today=today)

    def to_dict(self, *, today: date | None = None) -> dict[str, Any]:
        picks = {seg.alias: seg.variant for seg in self.chapter.segments if seg.variant}
        return {
            "source": self.chapter.source,
            "reading_id": self.chapter.reading.id,
            "script_id": self.chapter.script_id,
            "up_to_date": self.up_to_date,
            "lines": len(self.script.segments),
            "render": [
                {
                    "alias": seg.alias,
                    "speaker": seg.speaker,
                    "voice": dict(req.request.speaker_voices).get(seg.speaker, req.request.voice),
                    "text": seg.text,
                }
                for req in self.script.missing
                for seg in req.segments
            ],
            "changed": [seg.alias for seg in self.script.segments if seg.alias in self.changed],
            "changed_joins": [list(pair) for pair in self.joins],
            "picks": picks,
            "chars": self.missing_chars,
            "estimated_usd": round(self.estimated_usd(today=today), 6),
        }


def load_chapters(root: Path, references: Sequence[str] = ()) -> list[Chapter]:
    """Open the chosen chapters, or all of them, in project order."""
    entries = library.load_chapters(root)
    if references:
        chosen = []
        for ref in references:
            match = library.find_chapter(root, ref) or next(
                (entry for entry in entries if entry["reading_id"] == ref), None
            )
            if match is None:
                raise errors.FariError(errors.INVALID_REQUEST, f"no chapter matches {ref!r}")
            chosen.append(match["reading_id"])
        entries = [entry for entry in entries if entry["reading_id"] in chosen]
    out: list[Chapter] = []
    for entry in entries:
        reading = library.Reading.open(root, entry["reading_id"])
        script_id = library.resolve_reading_script(reading, prefer="newest_script")
        directory = reading.script_dir(script_id)
        out.append(
            Chapter(
                entry["source"],
                reading,
                script_id,
                script.read_script(directory / "script.json"),
                script.read_brief(directory / "brief.json") or script.DocumentBrief(),
            )
        )
    return out


def _require_chapters(root: Path, references: Sequence[str] = ()) -> list[Chapter]:
    chapters = load_chapters(root, references)
    if not chapters:
        raise errors.FariError(
            errors.INVALID_REQUEST, "this project has no chapters; run 'fari project prepare FILE...'"
        )
    return chapters


def _base_config(configuration: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the setup and hold the narrator still across chapters and renders.

    A cast drawn from every voice still finds voices for new characters there.
    """
    cfg = deepcopy(dict(configuration))
    setup = str(cfg.get("routing", {}).get("setup", "")).strip()
    if setup:
        configlib.apply_setup(cfg, setup)
        cfg["routing"]["setup"] = ""
    if casting.variety_mode(cfg["speech"]) != "any":
        cfg["speech"]["voice_variety"] = "off"
    return cfg


def _draw_narrator(
    root: Path,
    cfg: Mapping[str, Any],
    mode: str,
    brief: script.DocumentBrief,
    text: str,
    route_catalog: Catalog | None,
) -> tuple[dict[str, Any], list[str]]:
    """Draw the voice that narrates a whole project, as a cast entry, or nothing where one is chosen."""
    speech = cfg["speech"]
    routes = catalog.load_catalog() if route_catalog is None else route_catalog
    spec = routes.get(str(speech.get("route") or "local:kokoro"))
    cast = library.merge_cast_pins(cfg.get("cast"), library.load_project_cast(root))
    if spec is None:
        return {}, []
    own = {"speech": deepcopy(speech), "cast": cast}
    casting.settle_language(own, text, spec, known=brief.language)
    speech, cast = own["speech"], own["cast"]
    if mode == "off" or casting.narrator_is_chosen(spec, speech, cast):
        return {}, []
    family = casting.route_family(spec)
    voice, notices = casting.select_narrator_voice(
        spec,
        variety_mode=mode,
        accent=casting.scene_accent(speech, spec),
        gender=str(speech.get("voice_gender") or ""),
        avoided=casting.avoided_voices(speech, family),
        configured_voice=catalog.resolve_route_voice(spec, speech),
        voice_hint=brief.voice_hint_for(brief.narrator or "narrator"),
        cast_cfg=cast,
        daemon_python=str(cfg.get("daemon", {}).get("python", "")),
        text=text,
        text_language=language.foreign(speech),
    )
    if not voice:
        return {}, notices
    entry: dict[str, Any] = {"voices": {family: voice}}
    if mode == "any" and not casting.cast_accent_for(cast, "narrator"):
        entry["accent"] = casting.OWN_ACCENT
    return entry, notices


def _pin_cast(
    root: Path,
    cfg: Mapping[str, Any],
    plan: pipeline.ScriptPlan,
    narrator: Mapping[str, Any],
) -> None:
    """Keep the voices found for a project in its cast, beside those already pinned."""
    project = library.load_project_cast(root)
    effective = library.merge_cast_pins(cfg.get("cast"), project)
    found: dict[str, Any] = {"narrator": dict(narrator)} if narrator else {}
    accents = {member.name.lower(): member.accent for member in plan.brief.cast}
    for name, entry in plan.cast.items():
        if _is_narrator(name, plan.brief) or casting.cast_pin_for(effective, name, entry["family"]):
            continue
        found[name] = {
            "voices": {entry["family"]: entry["voice"]},
            "accent": accents.get(name.lower(), ""),
        }
    if found:
        library.save_project_cast(root, library.merge_cast_pins(found, project))


def _shared_brief(briefs: Sequence[script.DocumentBrief]) -> script.DocumentBrief:
    merged = script.DocumentBrief()
    for brief in briefs:
        merged.merge(brief)
    return merged


def _propose_cast(
    root: Path,
    cfg: Mapping[str, Any],
    scripts: Sequence[tuple[Sequence[script.Segment], script.DocumentBrief]],
    *,
    today: date | None = None,
    route_catalog: Catalog | None = None,
) -> tuple[pipeline.ScriptPlan, dict[str, dict[str, str]]]:
    """Cast every chapter together, so one character has one voice in all of them."""
    lines = [seg for segments, _ in scripts for seg in segments]
    if not lines:
        return pipeline.ScriptPlan(), {}
    plan = pipeline.plan_script(
        lines,
        _shared_brief([brief for _, brief in scripts]),
        cfg,
        root=root,
        today=today,
        route_catalog=route_catalog,
    )
    return plan, plan.cast


def _is_narrator(name: str, brief: script.DocumentBrief) -> bool:
    return name.strip().lower() in {"narrator", (brief.narrator or "narrator").strip().lower()}


def project_config(
    root: Path,
    configuration: Mapping[str, Any],
    *,
    reading: library.Reading | None = None,
    today: date | None = None,
    route_catalog: Catalog | None = None,
) -> dict[str, Any]:
    """Configuration in which every chapter renders with the project's shared cast.

    A ``reading`` that is not a chapter keeps the given configuration.
    """
    entries = library.load_chapters(root)
    if not entries or (
        reading is not None and reading.id not in {entry["reading_id"] for entry in entries}
    ):
        return dict(configuration)
    cfg = _base_config(configuration)
    chapters = load_chapters(root)
    scripts = [(chapter.segments, chapter.brief) for chapter in chapters]
    plan, cast = _propose_cast(root, cfg, scripts, today=today, route_catalog=route_catalog)
    merged = _shared_brief([brief for _, brief in scripts])
    proposals = {
        name: {
            "voices": {entry["family"]: entry["voice"]},
            "accent": next((m.accent for m in plan.brief.cast if m.name == name), ""),
        }
        for name, entry in cast.items()
        if not _is_narrator(name, merged)
    }
    cfg["cast"] = library.merge_cast_pins(proposals, cfg.get("cast"))
    return cfg


def _prepared_lines(
    plan: pipeline.ScriptPlan, cfg: Mapping[str, Any], root: Path
) -> list[script.Segment]:
    """Neutral script lines: the delivery asked for, without voice, accent or route wording."""
    cast = library.merge_cast_pins(cfg.get("cast"), library.load_project_cast(root))
    expression = str(cfg["speech"].get("expression", "directed"))
    assert plan.spec is not None
    dialect = dialects.dialect_for_route(plan.spec.route, plan.spec)
    register = (
        ""
        if str(cfg["speech"].get("style", "") or "").strip()
        else validate.register_delivery(plan.brief.register, expression=expression, dialect=dialect)
    )
    lines: list[script.Segment] = []
    for req in plan.requests:
        for item, seg in zip(req.items, req.segments):
            delivery = item.delivery.strip() if item.prep_seg is not None else ""
            if not delivery and item.prep_seg is not None:
                delivery = "" if casting.cast_style_for(cast, seg.speaker) else register
            lines.append(replace(seg, render_key="", route="", style=delivery, cues=item.cues))
    return lines


def _match_lines(old: Sequence[script.Segment], new: Sequence[script.Segment]) -> dict[int, int]:
    """Pair new lines with old lines of identical text, in order first and moved lines after."""
    old_text = [script.normalize_text(seg.text) for seg in old]
    new_text = [script.normalize_text(seg.text) for seg in new]
    pairs: dict[int, int] = {}
    matcher = difflib.SequenceMatcher(None, old_text, new_text, autojunk=False)
    for block in matcher.get_matching_blocks():
        pairs.update((block.b + k, block.a + k) for k in range(block.size))
    free: dict[str, list[int]] = {}
    for index in sorted(set(range(len(old))) - set(pairs.values())):
        free.setdefault(old_text[index], []).append(index)
    for index, text in enumerate(new_text):
        if index not in pairs and free.get(text):
            pairs[index] = free[text].pop(0)
    return pairs


def merge_prepared(
    base: Sequence[script.Segment],
    current: Sequence[script.Segment],
    fresh: Sequence[script.Segment],
) -> tuple[list[script.Segment], list[script.Segment]]:
    """Carry picks, line identity and manual edits from ``current`` onto a new preparation.

    ``base`` is the preparation ``current`` was edited from. Returns the merged
    script and ``fresh`` with matching line ids, the base of the next merge.
    """
    pairs = _match_lines(base, fresh)
    by_id = {seg.line_id: seg for seg in current if seg.line_id}
    base_ids = {seg.line_id for seg in base}
    used = {seg.alias for seg in current if seg.alias}
    merged: list[script.Segment] = []
    next_base: list[script.Segment] = []
    for index, line in enumerate(fresh):
        old = base[pairs[index]] if index in pairs else None
        if old is None:
            line = replace(line, alias=script.derive_line_alias(line.speaker, index + 1, existing=used))
            merged.append(line)
            next_base.append(line)
            continue
        next_base.append(replace(line, line_id=old.line_id, alias=old.alias))
        kept = by_id.get(old.line_id)
        if kept is None:
            continue
        edits: dict[str, Any] = {
            name: getattr(kept, name)
            for name in ("speaker", "style", "kind", "group_title")
            if getattr(kept, name) != getattr(old, name)
        }
        if (kept.text, kept.cues) != (old.text, old.cues):
            edits.update(text=kept.text, cues=kept.cues)
        merged.append(
            replace(
                line,
                line_id=kept.line_id,
                alias=kept.alias,
                target_seconds=kept.target_seconds,
                variant=kept.variant,
                variations=kept.variations,
                **edits,
            )
        )
    previous = ""
    for seg in current:
        if seg.line_id not in base_ids:
            at = next((i + 1 for i, line in enumerate(merged) if line.line_id == previous), None)
            if at is None:
                at = 0 if not previous else len(merged)
            group = merged[at - 1].group if at else (merged[0].group if merged else 1)
            merged.insert(at, replace(seg, group=group))
        previous = seg.line_id
    merged = [replace(seg, id=f"seg-{i:04d}") for i, seg in enumerate(merged, start=1)]
    return merged, next_base


def _source_key(root: Path, path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return str(resolved.relative_to(root.resolve()))
    except ValueError:
        return str(resolved)


def _known(briefs: Sequence[script.DocumentBrief]) -> script.DocumentBrief | None:
    """Cast and pronunciations of earlier chapters, without their voices or register."""
    if not briefs:
        return None
    merged = _shared_brief(briefs)
    return script.DocumentBrief(
        cast=[script.CastMember(name=m.name, voice_hint=m.voice_hint) for m in merged.cast],
        lexicon=dict(merged.lexicon),
    )


def prepare(
    root: Path,
    configuration: Mapping[str, Any],
    files: Sequence[str | Path] = (),
    *,
    force: bool = False,
    today: date | None = None,
    route_catalog: Catalog | None = None,
) -> dict[str, Any]:
    """Prepare new and changed chapters into script versions without synthesizing.

    The first preparation draws the narrator, and every one pins the voices it
    finds in the project's cast, where later chapters and renders read them.
    Nothing is saved unless every chapter was prepared.
    """
    if not (root / library.MARKER).is_file():
        raise library.LibraryError(f"no initialized fari root at {root}; run 'fari init'")
    cfg = _base_config(configuration)
    # Preparing is asked for by a person, so an unset preference draws here too.
    mode = casting.variety_mode(configuration["speech"], interactive=True)
    # Nobody is waiting to hear the opening, so it gets a full-sized chunk.
    cfg["prep"]["first_chunk_chars"] = cfg["prep"]["chunk_chars"]
    entries = library.load_chapters(root)
    selected = [_source_key(root, Path(name)) for name in files]
    for key in selected:
        if key not in {entry["source"] for entry in entries}:
            entries.append({"source": key})
    if not entries:
        raise errors.FariError(errors.INVALID_REQUEST, "name the chapter files to prepare")

    briefs: list[script.DocumentBrief] = []
    scripts: list[list[script.Segment]] = []
    pending: dict[int, dict[str, Any]] = {}
    report: list[dict[str, Any]] = []
    notices: list[str] = []
    existing = {chapter.source: chapter for chapter in load_chapters(root)}
    for index, entry in enumerate(entries):
        source, chapter = entry["source"], existing.get(entry["source"])
        text = None
        if not selected or source in selected:
            text = (root / source).read_text(encoding="utf-8")
            if not text.strip():
                raise ValueError(f"{source} has no text")
        unchanged = chapter is not None and (
            text is None or library.text_digest(text) == chapter.reading.source_digest
        )
        if chapter is not None and (text is None or (unchanged and not force)):
            briefs.append(chapter.brief)
            scripts.append(chapter.segments)
            report.append({"source": source, "changed": False, "lines": len(chapter.segments)})
            continue
        assert text is not None
        plan, result = pipeline.prepare_script(
            text,
            {**cfg, "speech": {**cfg["speech"], "voice_variety": "off"}},
            root=root,
            known=_known(briefs),
            today=today,
            route_catalog=route_catalog,
        )
        failed = next(
            (
                p for p in result.preparations
                if p.applied_backend == "deterministic" and p.requested_backend not in {"", "none"}
            ),
            None,
        )
        if failed is not None:
            raise errors.FariError(
                errors.PROVIDER_FAILED,
                f"{source} could not be prepared ({failed.error or 'no accepted result'}); "
                "nothing was saved, and finished parts are cached",
            )
        notices.extend(n for n in result.notices if n not in notices)
        fresh = _prepared_lines(plan, cfg, root)
        brief = plan.brief
        for member in brief.cast:
            member.voices, member.varied, member.accent = {}, False, ""
        lines, base = fresh, fresh
        dropped: list[str] = []
        if chapter is not None:
            brief.merge(script.DocumentBrief(cast=chapter.brief.cast))
            prepared = chapter.reading.script_dir(entry.get("prepared_script", "-")) / "prepared.json"
            old_base = script.read_script(prepared) if prepared.is_file() else chapter.segments
            lines, base = merge_prepared(old_base, chapter.segments, fresh)
            survivors = {seg.line_id for seg in lines}
            dropped = [s.alias for s in chapter.segments if s.variant and s.line_id not in survivors]
        pending[index] = {"text": text, "base": base, "chapter": chapter}
        briefs.append(brief)
        scripts.append(lines)
        report.append(
            {
                "source": source,
                "changed": True,
                "lines": len(lines),
                "picks_kept": [seg.alias for seg in lines if seg.variant],
                "picks_dropped": dropped,
            }
        )

    if pending:
        narrator: dict[str, Any] = {}
        if not existing:
            narrator, pick_notices = _draw_narrator(
                root, cfg, mode, _shared_brief(briefs), pending[min(pending)]["text"], route_catalog
            )
            notices.extend(n for n in pick_notices if n not in notices)
            if narrator:
                cfg["cast"] = library.merge_cast_pins(cfg.get("cast"), {"narrator": narrator})
        plan, cast = _propose_cast(
            root, cfg, list(zip(scripts, briefs)), today=today, route_catalog=route_catalog
        )
        if "no_pack" not in library.load_project_settings(root):
            # One request per line keeps a correction from touching its neighbours.
            library.save_project_settings(root, {"no_pack": True})
        for index, work in pending.items():
            entry, chapter, brief = entries[index], work["chapter"], briefs[index]
            for member in brief.cast:
                found = cast.get(member.name)
                if found and not _is_narrator(member.name, brief):
                    member.voices[found["family"]] = found["voice"]
            if chapter is None:
                reading = library.create_reading(
                    root,
                    kind="speak",
                    source="project",
                    title_text=Path(entry["source"]).stem,
                    source_text=work["text"],
                )
            else:
                reading = chapter.reading
                reading.source_path.write_text(work["text"], encoding="utf-8")
                reading.set_source_digest(library.text_digest(work["text"]))
            script_id = ids.new_id("script")
            directory = reading.add_script(script_id, parent=chapter.script_id if chapter else None)
            script.write_script(directory / "script.json", scripts[index])
            script.write_script(directory / "prepared.json", work["base"])
            script.write_brief(directory / "brief.json", brief)
            entry.update(reading_id=reading.id, prepared_script=script_id)
        library.save_chapters(root, entries)
        _pin_cast(root, cfg, plan, narrator)
    for item, entry in zip(report, entries):
        item["reading_id"] = entry["reading_id"]
    return {"chapters": report, "notices": notices}


def cast_evidence(
    root: Path,
    configuration: Mapping[str, Any],
    *,
    samples: int = 3,
    today: date | None = None,
    route_catalog: Catalog | None = None,
) -> list[dict[str, Any]]:
    """Who speaks, how much, on which lines, and the voice each would get."""
    chapters = _require_chapters(root)
    cfg = _base_config(configuration)
    brief = _shared_brief([chapter.brief for chapter in chapters])
    _, cast = _propose_cast(
        root, cfg, [(c.segments, c.brief) for c in chapters], today=today, route_catalog=route_catalog
    )
    pins = library.merge_cast_pins(cfg.get("cast"), library.load_project_cast(root))
    out: dict[str, dict[str, Any]] = {}
    for chapter in chapters:
        for seg in chapter.segments:
            name = brief.canonical_speaker(seg.speaker)
            proposed = cast.get(name, {})
            family = proposed.get("family", "")
            entry = out.setdefault(
                name,
                {
                    "speaker": name,
                    "lines": 0,
                    "chapters": {},
                    "voice_hint": brief.voice_hint_for(name),
                    "family": family,
                    "voice": proposed.get("voice", ""),
                    "accent": proposed.get("accent", ""),
                    "pinned": bool(casting.cast_pin_for(pins, name, family)),
                    "samples": [],
                },
            )
            entry["lines"] += 1
            entry["chapters"][chapter.source] = entry["chapters"].get(chapter.source, 0) + 1
            if len(entry["samples"]) < samples:
                entry["samples"].append(
                    {"chapter": chapter.source, "line": seg.alias or seg.id, "text": seg.text}
                )
    return sorted(out.values(), key=lambda item: -item["lines"])


def audition(
    root: Path,
    configuration: Mapping[str, Any],
    speaker: str,
    *,
    voices: Sequence[str] = (),
    count: int = 3,
    accent: str = "",
    line: str = "",
    out_dir: str | Path | None = None,
    play: bool = False,
    today: date | None = None,
    route_catalog: Catalog | None = None,
) -> dict[str, Any]:
    """Speak one of a character's own lines in several voices, without changing the project.

    Audio is cached under the key a render uses, so a pinned choice is not paid for twice.
    """
    chapters = _require_chapters(root)
    brief = _shared_brief([chapter.brief for chapter in chapters])
    name = brief.canonical_speaker(speaker)
    own = [
        (chapter, seg)
        for chapter in chapters
        for seg in chapter.segments
        if brief.canonical_speaker(seg.speaker).lower() == name.lower()
    ]
    if line:
        own = [(c, seg) for c, seg in own if line in {seg.line_id, seg.alias}]
    if not own:
        raise errors.FariError(
            errors.INVALID_REQUEST, f"{speaker!r} has no line {line!r}" if line else f"{speaker!r} has no lines"
        )
    chapter, seg = min(own, key=lambda pair: abs(len(pair[1].text) - 120))
    seg = replace(seg, variant=0, variations=())
    cfg = project_config(root, configuration, today=today, route_catalog=route_catalog)
    cfg["cast"] = library.merge_cast_pins(cfg.get("cast"), library.load_project_cast(root))

    def plan_for(pins: Mapping[str, Any]) -> pipeline.ScriptPlan:
        return pipeline.plan_script(
            [seg], chapter.brief, cfg, root=root, pins=pins, no_pack=True,
            today=today, route_catalog=route_catalog,
        )

    current = plan_for({})
    assert current.spec is not None
    family = casting.route_family(current.spec)
    casting.settle_language(cfg, "", current.spec, known=current.brief.language if current.brief else "")
    wanted = casting.normalize_accent(accent) or casting.speaker_accent(
        cfg["cast"], name, casting.scene_accent(cfg["speech"], current.spec)
    )
    now = current.requests[0].request.voice
    pool = casting.voice_pool(
        family,
        casting.available_roster(
            current.spec, daemon_python=str(cfg.get("daemon", {}).get("python", ""))
        ),
        library=current.spec.voice_library,
        accent=wanted,
        gender=casting.hinted_gender(brief.voice_hint_for(name)),
        avoided=casting.avoided_voices(cfg["speech"], family),
        everything=casting.variety_mode(cfg["speech"]) == "any" and not accent,
        text_language=language.foreign(cfg["speech"]),
    )
    infos = (
        []
        if accent and not pool.native
        else [casting.describe_voice(family, voice) for voice in pool.voices]
    )
    if voices:
        chosen = []
        for voice in voices:
            canonical = catalog._canonical_voice_name(current.spec, voice)
            if canonical is None and current.spec.voices:
                raise errors.FariError(
                    errors.INVALID_REQUEST, f"{current.spec.route} has no voice {voice!r}"
                )
            chosen.append(canonical or voice)
    else:
        hint = brief.voice_hint_for(name)
        ranked = sorted(infos, key=lambda info: -casting.voice_hint_score(info, hint))
        chosen = [now] if any(info.id == now for info in infos) else []
        chosen = (chosen + [info.id for info in ranked if info.id not in chosen])[: max(1, count)]
    if not chosen:
        raise errors.FariError(errors.INVALID_REQUEST, f"{current.spec.route} lists no matching voices")

    directory = Path(out_dir).expanduser() if out_dir else root / "auditions" / export.slugify(name)
    results = []
    for voice in chosen:
        entry: dict[str, Any] = {"voices": {family: voice}}
        if accent:
            entry["accent"] = casting.normalize_accent(accent)
        plan = plan_for({name: entry})
        trial = {**cfg, "cast": library.merge_cast_pins(cfg["cast"], {name: entry})}
        pcm = b""
        with variations.open_route(
            trial,
            opening=seg.text,
            est_chars=len(seg.text) * len(chosen),
            route_catalog=route_catalog,
            today=today,
        ) as state:
            for req in plan.requests:
                part = cache.get_audio(req.cache_key, plan.sample_rate) if req.cached else None
                if part is None:
                    part = variations.synthesize_line(state, req.request, trial)
                    if bool(cfg.get("cache", {}).get("enabled", True)):
                        cache.put_audio(req.cache_key, plan.sample_rate, part)
                pcm += part
            path = directory / f"{export.slugify(voice)}.wav"
            variations._write_wav_atomic(path, plan.sample_rate, pcm)
            if play:
                variations.play_pcm(pcm, state, cfg)
        results.append({"voice": voice, "path": str(path)})
    return {
        "speaker": name,
        "family": family,
        "accent": accent,
        "chapter": chapter.source,
        "line": seg.alias,
        "text": seg.text,
        "voices": results,
    }


def _takes(reading: library.Reading) -> list[library.Take]:
    """Finished takes of a reading, newest first."""
    found = []
    for path in reading.takes_dir.glob("*/take.json"):
        take = library.Take.open_path(path.parent, root=reading.root)
        if take.manifest.get("phase") == "complete":
            found.append(take)
    return sorted(found, key=lambda take: (take.created_at, take.id), reverse=True)


def _restore_audio(reading: library.Reading, plan: pipeline.ScriptPlan) -> None:
    """Refill evicted cache entries from the exact line extents of lossless takes."""
    wanted = {
        req.segments[0].render_key: i
        for i, req in enumerate(plan.requests)
        if not req.cached and len(req.segments) == 1
    }
    for take in _takes(reading) if wanted else ():
        source = take.lossless_audio
        entries = [
            entry
            for entry in export.read_timeline(take)
            if entry.get("render_key") in wanted
            and not entry.get("extent")
            and not entry.get("partial")
            and entry.get("sample_rate") == plan.sample_rate
        ]
        if source is None or not entries:
            continue
        try:
            pcm = export.decode_pcm(source, plan.sample_rate)
        except (OSError, ValueError, RuntimeError):
            continue
        for entry in entries:
            index = wanted.pop(entry["render_key"], None)
            line = pcm[entry["start_sample"] * SAMPLE_WIDTH : entry["end_sample"] * SAMPLE_WIDTH]
            if index is None or len(line) != (entry["end_sample"] - entry["start_sample"]) * SAMPLE_WIDTH:
                continue
            cache.put_audio(plan.requests[index].cache_key, plan.sample_rate, line, evict=False)
            plan.requests[index] = replace(plan.requests[index], cached=True)


def plan_render(
    root: Path,
    configuration: Mapping[str, Any],
    references: Sequence[str] = (),
    *,
    today: date | None = None,
    route_catalog: Catalog | None = None,
) -> tuple[list[ChapterPlan], dict[str, Any]]:
    """Say which lines would be synthesized and which joins would change, and make no request."""
    chapters = _require_chapters(root, references)
    cfg = project_config(root, configuration, today=today, route_catalog=route_catalog)
    plans: list[ChapterPlan] = []
    for chapter in chapters:
        plan = pipeline.plan_script(
            chapter.segments, chapter.brief, cfg, root=root, today=today, route_catalog=route_catalog
        )
        if bool(cfg.get("cache", {}).get("enabled", True)):
            _restore_audio(chapter.reading, plan)
        takes = _takes(chapter.reading)
        before = export.read_timeline(takes[0]) if takes else []
        old_keys = {str(entry.get("alias")): entry["render_key"] for entry in before}
        old_order = [str(entry.get("alias")) for entry in before]
        lines = plan.segments
        order = [seg.alias for seg in lines]
        changed = {seg.alias for seg in lines if old_keys.get(seg.alias) != seg.render_key}
        old_pairs = set(zip(old_order, old_order[1:]))
        plans.append(
            ChapterPlan(
                chapter,
                plan,
                changed=changed,
                joins=[
                    pair
                    for pair in zip(order, order[1:])
                    if pair not in old_pairs or changed & set(pair)
                ],
                up_to_date=bool(takes) and not changed and order == old_order,
            )
        )
    return plans, cfg


def render(
    root: Path,
    plans: Sequence[ChapterPlan],
    cfg: dict[str, Any],
    *,
    today: date | None = None,
    route_catalog: Catalog | None = None,
) -> list[dict[str, Any]]:
    """Render planned chapters into new takes and check their joins."""
    todo = [plan for plan in plans if not plan.up_to_date]
    total = sum(plan.estimated_usd(today=today) for plan in todo)
    ceiling = float(cfg.get("routing", {}).get("max_cost_usd", 0.25))
    if total > ceiling:
        raise policy.CostLimitError(
            f"rendering is estimated at ${total:.4f}, above the ceiling ${ceiling:.4f}; pass --max-cost to raise it"
        )
    out: list[dict[str, Any]] = []
    for plan in plans:
        item: dict[str, Any] = {**plan.to_dict(today=today), "take_id": None, "joins": []}
        out.append(item)
        if plan.up_to_date:
            item["take_id"] = _takes(plan.chapter.reading)[0].id
            continue
        result = pipeline.render_script(
            plan.chapter.reading,
            plan.chapter.script_id,
            cfg,
            play=False,
            uncached_chars=plan.missing_chars,
            today=today,
            route_catalog=route_catalog,
        )
        item.update(
            take_id=result.take_id,
            usage=result.usage_totals,
            cached_lines=len(result.cached_segment_ids),
            notices=list(result.notices),
        )
        if result.audio_path is not None and result.take_id:
            item["joins"] = joins.check_take(library.find_take_for_ref(root, result.take_id))
    return out


__all__ = [
    "audition",
    "cast_evidence",
    "load_chapters",
    "merge_prepared",
    "plan_render",
    "prepare",
    "project_config",
    "render",
]
