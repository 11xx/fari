"""Per-line synthesis variations and durable variant selection for scripts."""

from __future__ import annotations

import contextlib
import hashlib
import os
import wave
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from . import (
    audio,
    cache,
    casting,
    catalog,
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


@contextlib.contextmanager
def open_route(
    resolved_cfg: dict[str, Any],
    *,
    opening: str,
    est_chars: int,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    today: date | None = None,
) -> Iterator[pipeline._RouteState]:
    """Open the configured speech route for single-line requests after policy and cost checks."""
    state, _ = pipeline._prepare_route_state(
        str(resolved_cfg.get("speech", {}).get("route", "local:kokoro") or "local:kokoro"),
        resolved_cfg,
        priv_policy=pipeline._privacy_policy(resolved_cfg),
        opening=opening,
        now_date=date.today() if today is None else today,
        max_cost_usd=float(resolved_cfg.get("routing", {}).get("max_cost_usd", 0.25)),
        est_chars=est_chars,
        extra_usd=0.0,
        loaded_catalog=catalog.load_catalog() if route_catalog is None else route_catalog,
        use_explicit_catalog=route_catalog is not None,
    )
    try:
        yield state
    finally:
        close_fn = getattr(state.adapter, "close", None)
        if callable(close_fn):
            close_fn()


def synthesize_line(
    state: pipeline._RouteState, request: SynthesisRequest, configuration: Mapping[str, Any]
) -> bytes:
    """Synthesize one request and record its metered cost."""
    with state.adapter.frames(request) as stream:
        pcm = b"".join(chunk for chunk in stream if chunk)
    pcm = pcm[: len(pcm) - (len(pcm) % SAMPLE_WIDTH)]
    cost_usd = getattr(state.adapter, "last_cost_usd", None)
    if not bool(configuration.get("logs", {}).get("keep", True)) or not cost_usd or cost_usd <= 0:
        return pcm
    credential = getattr(state.adapter, "credential", None)
    chars = len(request.text)
    seconds = (len(pcm) // SAMPLE_WIDTH) / state.adapter.sample_rate
    try:
        usage.record(
            usage.Receipt(
                stage="vary",
                route=state.route,
                model=state.model_id,
                provider=state.spec.provider,
                key_fingerprint=getattr(credential, "fingerprint", ""),
                credential_source=getattr(credential, "source", ""),
                declared_tier=state.adapter.declared_tier(),
                privacy_claims=state.adapter.privacy_claims(),
                policy_satisfied=state.policy_label,
                cost_basis=state.adapter.cost_basis(),
                estimated_units={"chars": chars},
                actual_units={"chars": chars, "audio_seconds": round(seconds, 3)},
                estimated_usd=0.0,
                actual_usd=float(cost_usd),
                ephemeral=False,
                outcome="complete",
            )
        )
    except OSError:
        pass
    return pcm


def play_pcm(pcm: bytes, state: pipeline._RouteState, configuration: Mapping[str, Any]) -> None:
    """Play one preview to its end."""
    speech = configuration.get("speech", {})
    player = audio.Player(
        command=str(speech.get("player", "") or ""),
        window=False,
        speed=float(speech.get("speed", 1.0)),
        sample_rate=state.adapter.sample_rate,
        route=state.route,
        preempt=False,
    )
    try:
        player.write(pcm)
    finally:
        player.close()
    player.wait()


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
    # The render path resolves voice, delivery and pronunciation, so a picked
    # variation carries the key that a render of the script asks for.
    planned_line = replace(
        target_seg, variant=0, variations=(), line_id=target_seg.line_id or ids.new_id("line")
    )
    planned = pipeline.plan_script(
        [planned_line if idx == target_idx else seg for idx, seg in enumerate(segments)],
        brief,
        resolved_cfg,
        root=reading.root,
        no_pack=True,
        today=today,
        route_catalog=route_catalog,
    )
    planned_request = next(
        req for req in planned.requests if req.segments[0].line_id == planned_line.line_id
    )
    base_seg = planned_request.segments[0]
    if base_seg.text != target_seg.text:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"line {line_ref!r} is longer than one request on {planned.spec.route}; split it first",
        )
    with open_route(
        resolved_cfg,
        opening=target_seg.text,
        est_chars=len(target_seg.text) * count,
        route_catalog=route_catalog,
        today=today,
    ) as state:
        cache_enabled = bool(resolved_cfg.get("cache", {}).get("enabled", True))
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

        for offset in range(1, count + 1):
            variant_num = existing_max + offset
            seed = deterministic_variant_seed(line_key, variant_num)
            rkey = script.render_key(
                route=state.route,
                model=state.model_id,
                model_revision=state.model_revision,
                sample_rate=sample_rate,
                lang=base_seg.lang,
                voice_spec=planned_request.request.voice,
                render_params=casting.request_params(
                    state.render_params,
                    planned_request.request.language_code,
                    style=(
                        planned_request.request.style
                        if planned_request.request.style != planned.style
                        else None
                    ),
                ),
                style=base_seg.style,
                cues=base_seg.cues,
                text=target_seg.text,
                lexicon=dict(planned_request.request.lexicon),
                variant=variant_num,
                seed=seed,
            )
            var_seg = replace(base_seg, render_key=rkey, variant=variant_num)
            pcm = synthesize_line(
                state,
                replace(planned_request.request, segments=(var_seg,), seed=seed),
                resolved_cfg,
            )
            audio_seconds = (len(pcm) // SAMPLE_WIDTH) / sample_rate if sample_rate > 0 else 0.0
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
                play_pcm(pcm, state, resolved_cfg)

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
        script.write_script(
            new_dir / "script.json",
            updated_segments,
            change_summary=script.read_change_summary(script_file),
        )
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
    script.write_script(
        new_dir / "script.json",
        updated_segments,
        change_summary=script.read_change_summary(script_file),
    )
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
