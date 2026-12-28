"""Per-line synthesis variations and durable variant selection for scripts."""

from __future__ import annotations

import hashlib
import os
import wave
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from . import (
    audio,
    cache,
    casting,
    catalog,
    dialects,
    errors,
    ids,
    library,
    pipeline,
    script,
    usage,
)
from .adapters.contract import SynthesisRequest
from .protocol import CHANNELS, SAMPLE_WIDTH

VARIATIONS_SCHEMA = "fari.variations/1"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def deterministic_variant_seed(line_key: str, variant: int) -> int:
    """Derive a stable positive 31-bit integer seed for one ``(line, variant)`` pair."""
    digest = hashlib.sha256(f"{line_key}:{int(variant)}".encode("utf-8")).digest()
    raw = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
    return raw if raw > 0 else 1


def resolve_segment_index(segments: Sequence[script.Segment], line_ref: str) -> int:
    """Resolve a segment index by exact ``line_id``, normalized ``alias``, or ``id``."""
    needle = str(line_ref or "").strip()
    if not needle:
        raise errors.FariError(errors.INVALID_REQUEST, "--line cannot be empty")
    for idx, seg in enumerate(segments):
        if seg.line_id and seg.line_id == needle:
            return idx
    norm_needle = needle.lower()
    for idx, seg in enumerate(segments):
        if seg.alias and seg.alias.lower() == norm_needle:
            return idx
    for idx, seg in enumerate(segments):
        if seg.id == needle:
            return idx
    raise errors.FariError(
        errors.INVALID_REQUEST,
        f"line {line_ref!r} not found in script (match by line_id, alias, or segment_id)",
    )


def _write_wav_atomic(path: Path, sample_rate: int, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".wav.tmp")
    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _resolve_line_voice(
    seg: script.Segment,
    state: pipeline._RouteState,
    configured: Mapping[str, Any],
    brief: script.DocumentBrief | None,
    *,
    expressive_mode: bool,
) -> tuple[str, str]:
    if not expressive_mode:
        return state.voice_name, state.lang_code
    family = casting.route_family(state.spec)
    narrator_voice = state.voice_name
    if not casting.narrator_is_chosen(state.spec, configured["speech"], configured.get("cast")):
        narrator_voice = casting.varied_narrator(brief, family) or narrator_voice
    pins = dict(configured.get("cast", {}) or {})
    if brief is not None:
        narr_lower = (brief.narrator or "narrator").strip().lower()
        brief_pins: dict[str, dict[str, dict[str, str]]] = {}
        for member in brief.cast:
            mname = member.name.strip()
            if not mname or member.is_narrator or mname.lower() in {"narrator", narr_lower}:
                continue
            v_for_fam = member.voices.get(family, "").strip()
            if v_for_fam and v_for_fam.lower() != narrator_voice.lower():
                brief_pins[mname] = {"voices": {family: v_for_fam}}
        if brief_pins:
            pins = library.merge_cast_pins(brief_pins, pins)
    scene_accent = casting.scene_accent(configured["speech"], state.spec)
    roster = casting.available_roster(
        state.spec,
        daemon_python=str(configured.get("daemon", {}).get("python", "")),
    )
    caster = casting.RunCaster(
        family=family,
        narrator_voice=narrator_voice,
        narrator_lang=state.lang_code,
        roster=roster,
        pins=pins,
        spec=state.spec,
        accent=scene_accent,
    )
    canonical = brief.canonical_speaker(seg.speaker) if brief is not None else seg.speaker
    is_narr = (
        bool(brief is not None and brief.narrator and canonical.lower() == brief.narrator.lower())
        or canonical.lower() == "narrator"
    )
    voice = caster.assign(
        canonical,
        voice_hint=brief.voice_hint_for(canonical) if brief is not None else "",
        is_narrator=is_narr,
        brief=None,
    )
    lang = (
        casting.kokoro_lang_for_voice(voice, state.lang_code)
        if state.route == "local:kokoro"
        else state.lang_code
    )
    return voice, lang


def vary_line(
    reading: library.Reading,
    script_id: str,
    configuration: Mapping[str, Any],
    *,
    line_ref: str,
    count: int,
    out_dir: str | Path | None = None,
    play: bool = False,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    today: date | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Synthesize ``count`` alternate variations for one script line and record them."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"--count must be a positive integer, got {count!r}",
        )
    sdir = reading.script_dir(script_id)
    script_file = sdir / "script.json"
    if not script_file.is_file():
        raise FileNotFoundError(f"script {script_id} not found in reading {reading.id}")
    segments = script.read_script(script_file)
    if not segments:
        raise errors.FariError(errors.INVALID_REQUEST, f"script {script_id} contains no segments")
    brief = script.read_brief(sdir / "brief.json")

    target_idx = resolve_segment_index(segments, line_ref)
    target_seg = segments[target_idx]

    resolved_cfg = deepcopy(dict(configuration))
    setup_name = str(resolved_cfg.get("routing", {}).get("setup", "")).strip()
    if setup_name:
        from . import config as configlib

        configlib.apply_setup(resolved_cfg, setup_name)
    project_cast = library.load_project_cast(reading.root)
    if project_cast:
        resolved_cfg["cast"] = library.merge_cast_pins(resolved_cfg.get("cast"), project_cast)
    project_lexicon = library.load_project_lexicon(reading.root)
    merged_lex = library.merge_lexicon(brief.lexicon if brief is not None else {}, project_lexicon)

    route_id = str(resolved_cfg.get("speech", {}).get("route", "local:kokoro") or "local:kokoro")
    loaded_catalog = catalog.load_catalog() if route_catalog is None else route_catalog
    use_explicit_catalog = route_catalog is not None
    priv_policy = pipeline._privacy_policy(resolved_cfg)
    max_cost_usd = float(resolved_cfg.get("routing", {}).get("max_cost_usd", 0.25))
    now_date = date.today() if today is None else today
    expression = str(resolved_cfg.get("speech", {}).get("expression", "clean") or "clean").strip().lower()
    expressive_mode = expression != "clean" or any(
        s.speaker.lower() != "narrator" or s.style or s.cues for s in segments
    )

    state, _ = pipeline._prepare_route_state(
        route_id,
        resolved_cfg,
        priv_policy=priv_policy,
        opening=target_seg.text,
        now_date=now_date,
        max_cost_usd=max_cost_usd,
        est_chars=len(target_seg.text) * count,
        extra_usd=0.0,
        loaded_catalog=loaded_catalog,
        use_explicit_catalog=use_explicit_catalog,
    )
    try:
        route_dialect = dialects.dialect_for_route(state.route, state.spec)
        voice, lang = _resolve_line_voice(
            target_seg, state, resolved_cfg, brief, expressive_mode=expressive_mode
        )
        accent = casting.cast_accent_for(
            resolved_cfg.get("cast"), target_seg.speaker
        ) or casting.scene_accent(resolved_cfg["speech"], state.spec)
        language_code = casting.language_code(state.spec, accent, voice)
        allowed_cues = route_dialect.allowed_cues(expression)
        effective_cues = tuple(c for c in target_seg.cues if c.cue in allowed_cues)
        cache_enabled = bool(resolved_cfg.get("cache", {}).get("enabled", True))
        keep_logs = bool(resolved_cfg.get("logs", {}).get("keep", True))
        sample_rate = state.adapter.sample_rate
        line_key = target_seg.line_id or target_seg.alias or target_seg.id

        existing_max = max(
            [target_seg.variant, *(v.variant for v in target_seg.variations)],
            default=0,
        )
        preview_dir = Path(out_dir).expanduser() if out_dir is not None else None
        if preview_dir is not None:
            preview_dir.mkdir(parents=True, exist_ok=True)

        new_records: list[script.LineVariation] = []
        reported: list[dict[str, Any]] = []
        prev_text = segments[target_idx - 1].text[-200:] if target_idx > 0 else ""
        next_text = segments[target_idx + 1].text[:200] if target_idx + 1 < len(segments) else ""

        for offset in range(1, count + 1):
            variant_num = existing_max + offset
            seed = deterministic_variant_seed(line_key, variant_num)
            rkey = script.render_key(
                route=state.route,
                model=state.model_id,
                model_revision=state.model_revision,
                sample_rate=sample_rate,
                lang=lang,
                voice_spec=voice,
                render_params=casting.request_params(state.render_params, language_code),
                style=target_seg.style,
                cues=effective_cues,
                text=target_seg.text,
                lexicon=merged_lex,
                variant=variant_num,
                seed=seed,
            )
            var_seg = script.Segment(
                id=target_seg.id,
                render_key=rkey,
                text=target_seg.text,
                speaker=target_seg.speaker,
                lang=lang,
                style=target_seg.style,
                cues=effective_cues,
                kind=target_seg.kind,
                source_span=target_seg.source_span,
                route=state.route,
                group=target_seg.group,
                line_id=target_seg.line_id,
                alias=target_seg.alias,
                group_title=target_seg.group_title,
                target_seconds=target_seg.target_seconds,
                variant=variant_num,
                variations=target_seg.variations,
            )
            req = SynthesisRequest(
                segments=(var_seg,),
                voice=voice,
                lang=lang,
                speed=state.gen_speed,
                device=str(resolved_cfg.get("speech", {}).get("gen_device", "cpu") or "cpu"),
                style=target_seg.style,
                previous_text=prev_text,
                next_text=next_text,
                speaker_voices=((target_seg.speaker, voice),) if target_seg.speaker else (),
                lexicon=tuple(merged_lex.items()) if merged_lex else (),
                seed=seed,
                language_code=language_code,
            )
            chunks: list[bytes] = []
            with state.adapter.frames(req) as stream:
                for chunk in stream:
                    if chunk:
                        chunks.append(chunk)
            pcm = b"".join(chunks)
            usable = len(pcm) - (len(pcm) % SAMPLE_WIDTH)
            pcm = pcm[:usable]
            audio_seconds = (usable // SAMPLE_WIDTH) / sample_rate if sample_rate > 0 else 0.0
            batch_cache_key = cache.audio_cache_key(sample_rate, [rkey])
            cache_path: Path | None = None
            if cache_enabled and pcm:
                cache_path = cache.put_audio(batch_cache_key, sample_rate, pcm, environ=environ)
            preview_path: Path | None = None
            if preview_dir is not None and pcm:
                label = target_seg.alias or target_seg.line_id or target_seg.id
                preview_path = preview_dir / f"{label}-v{variant_num}.wav"
                _write_wav_atomic(preview_path, sample_rate, pcm)
            if play and pcm:
                player = audio.Player(
                    command=str(resolved_cfg.get("speech", {}).get("player", "") or ""),
                    window=False,
                    speed=float(resolved_cfg.get("speech", {}).get("speed", 1.0)),
                    sample_rate=sample_rate,
                    route=state.route,
                    preempt=False,
                )
                try:
                    player.write(pcm)
                finally:
                    player.close()
                player.wait()

            cost_usd = getattr(state.adapter, "last_cost_usd", None)
            if keep_logs and cost_usd is not None and cost_usd > 0:
                try:
                    usage.record(
                        usage.Receipt(
                            stage="vary",
                            route=state.route,
                            model=state.model_id,
                            provider=state.spec.provider,
                            key_fingerprint=getattr(getattr(state.adapter, "credential", None), "fingerprint", ""),
                            credential_source=getattr(getattr(state.adapter, "credential", None), "source", ""),
                            declared_tier=state.adapter.declared_tier(),
                            privacy_claims=state.adapter.privacy_claims(),
                            policy_satisfied=priv_policy.policy_label(),
                            cost_basis=state.adapter.cost_basis(),
                            estimated_units={"chars": len(target_seg.text)},
                            actual_units={"chars": len(target_seg.text), "audio_seconds": round(audio_seconds, 3)},
                            estimated_usd=0.0,
                            actual_usd=float(cost_usd),
                            ephemeral=False,
                            outcome="complete",
                        )
                    )
                except OSError:
                    pass

            rec = script.LineVariation(
                variant=variant_num,
                render_key=rkey,
                audio_seconds=round(audio_seconds, 6),
                seed=seed,
                created_at=_utc_now_iso(),
            )
            new_records.append(rec)
            entry: dict[str, Any] = {
                "variant": variant_num,
                "render_key": rkey,
                "seed": seed,
                "audio_seconds": round(audio_seconds, 6),
                "cache_key": batch_cache_key,
                "cache_path": str(cache_path) if cache_path is not None else None,
            }
            if preview_path is not None:
                entry["path"] = str(preview_path)
            reported.append(entry)

        updated_target = script.Segment(
            id=target_seg.id,
            render_key=target_seg.render_key,
            text=target_seg.text,
            speaker=target_seg.speaker,
            lang=target_seg.lang,
            style=target_seg.style,
            cues=target_seg.cues,
            kind=target_seg.kind,
            source_span=target_seg.source_span,
            route=target_seg.route,
            group=target_seg.group,
            line_id=target_seg.line_id,
            alias=target_seg.alias,
            group_title=target_seg.group_title,
            target_seconds=target_seg.target_seconds,
            variant=target_seg.variant,
            variations=(*target_seg.variations, *new_records),
        )
        updated_segments = list(segments)
        updated_segments[target_idx] = updated_target
        new_script_id = ids.new_id("script")
        new_dir = reading.add_script(new_script_id, parent=script_id)
        script.write_script(new_dir / "script.json", updated_segments)
        if brief is not None:
            script.write_brief(new_dir / "brief.json", brief)

        return {
            "schema": VARIATIONS_SCHEMA,
            "reading_id": reading.id,
            "script_id": new_script_id,
            "parent_script_id": script_id,
            "line_id": updated_target.line_id,
            "segment_id": updated_target.id,
            "alias": updated_target.alias,
            "route": state.route,
            "sample_rate": sample_rate,
            "variations": reported,
        }
    finally:
        close_fn = getattr(state.adapter, "close", None)
        if callable(close_fn):
            close_fn()


def pick_variation(
    reading: library.Reading,
    script_id: str,
    *,
    line_ref: str,
    variant: int,
) -> dict[str, Any]:
    """Record the chosen ``variant`` on one script line in a new script revision."""
    if isinstance(variant, bool) or not isinstance(variant, int) or variant < 0:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"--variant must be a non-negative integer, got {variant!r}",
        )
    sdir = reading.script_dir(script_id)
    script_file = sdir / "script.json"
    if not script_file.is_file():
        raise FileNotFoundError(f"script {script_id} not found in reading {reading.id}")
    segments = script.read_script(script_file)
    if not segments:
        raise errors.FariError(errors.INVALID_REQUEST, f"script {script_id} contains no segments")
    brief = script.read_brief(sdir / "brief.json")

    target_idx = resolve_segment_index(segments, line_ref)
    target_seg = segments[target_idx]
    picked_rkey = ""
    if variant > 0:
        match = next((v for v in target_seg.variations if v.variant == variant), None)
        if match is None:
            available = ", ".join(str(v.variant) for v in target_seg.variations) or "none"
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"variant {variant} is not recorded for line {line_ref!r} (available: {available}; use 0 for original)",
            )
        picked_rkey = match.render_key

    updated_target = script.Segment(
        id=target_seg.id,
        render_key=picked_rkey if variant > 0 else "",
        text=target_seg.text,
        speaker=target_seg.speaker,
        lang=target_seg.lang,
        style=target_seg.style,
        cues=target_seg.cues,
        kind=target_seg.kind,
        source_span=target_seg.source_span,
        route=target_seg.route,
        group=target_seg.group,
        line_id=target_seg.line_id,
        alias=target_seg.alias,
        group_title=target_seg.group_title,
        target_seconds=target_seg.target_seconds,
        variant=variant,
        variations=target_seg.variations,
    )
    updated_segments = list(segments)
    updated_segments[target_idx] = updated_target
    new_script_id = ids.new_id("script")
    new_dir = reading.add_script(new_script_id, parent=script_id)
    script.write_script(new_dir / "script.json", updated_segments)
    if brief is not None:
        script.write_brief(new_dir / "brief.json", brief)

    return {
        "reading_id": reading.id,
        "script_id": new_script_id,
        "parent_script_id": script_id,
        "line_id": updated_target.line_id,
        "segment_id": updated_target.id,
        "alias": updated_target.alias,
        "picked_variant": int(variant),
        "render_key": picked_rkey,
    }


__all__ = [
    "VARIATIONS_SCHEMA",
    "deterministic_variant_seed",
    "pick_variation",
    "resolve_segment_index",
    "vary_line",
]
