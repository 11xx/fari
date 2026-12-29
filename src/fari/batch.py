"""First-class Batch API lifecycle (submit, status, fetch, resume, cancel)."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from . import (
    adapters,
    audio,
    cache,
    casting,
    catalog,
    config as configlib,
    continuity,
    credentials,
    ids,
    jobs,
    language,
    library,
    packing,
    pipeline,
    policy,
    prep,
    script,
    synth,
    text as textlib,
    usage,
)
from .adapters.contract import CancelToken, SynthesisRequest
from .adapters.gemini import GeminiTTSAdapter, inline_pcm
from .adapters.http_transport import PersistentHttpsClient
from .protocol import SAMPLE_WIDTH


@dataclass(frozen=True)
class BatchSegmentResult:
    segment_id: str
    render_key: str
    pcm: bytes | None = None
    actual_usd: float | None = None
    error: str = ""


@dataclass(frozen=True)
class BatchPollResult:
    state: str  # "pending" | "running" | "succeeded" | "failed" | "expired" | "cancelled"
    results: tuple[BatchSegmentResult, ...] = ()
    error: str = ""


class BatchAdapter(Protocol):
    """Provider batch transport contract."""

    def submit(self, job: jobs.JobRecord, segments: list[jobs.JobSegment]) -> str: ...
    def poll(self, job: jobs.JobRecord) -> BatchPollResult: ...
    def cancel(self, job: jobs.JobRecord) -> None: ...


def segment_request(job: jobs.JobRecord, seg: jobs.JobSegment) -> SynthesisRequest:
    """The request for one job line, with its own voice, delivery and pronunciations."""
    line = script.Segment(
        id=seg.id,
        render_key=seg.render_key,
        text=seg.text,
        speaker=seg.speaker,
        lang=seg.lang,
        style=seg.style,
        cues=seg.cues,
        kind=seg.kind,
        source_span=seg.source_span,
    )
    voice = seg.voice or job.voice
    style = job.style if job.script_id else seg.style
    if seg.request_style is not None:
        style = seg.request_style
    return SynthesisRequest(
        segments=(line,),
        voice=voice,
        lang=seg.lang,
        style=style,
        no_style=seg.request_style == "",
        speaker_voices=((seg.speaker, voice),) if job.script_id else (),
        lexicon=tuple(job.lexicon.items()),
        seed=seg.seed,
        language_code=seg.language_code,
    )


class GeminiBatchAdapter:
    """Stdlib-only Gemini Developer API batchGenerateContent adapter."""

    def __init__(
        self,
        spec: catalog.RouteSpec,
        credential: credentials.ResolvedCredential,
        *,
        voice: str = "",
        style: str = "",
        cast: dict[str, dict[str, Any]] | None = None,
        timeout: float = 60.0,
        client: PersistentHttpsClient | None = None,
    ) -> None:
        self.spec = spec
        self.credential = credential
        self.voice = voice or spec.default_voice or "Kore"
        self.style = style
        self.cast = cast or {}
        self._client = client or PersistentHttpsClient(spec.base_url, timeout=timeout)
        self._tts = GeminiTTSAdapter(
            spec,
            credential,
            voice=self.voice,
            style=self.style,
            cast=self.cast,
            client=self._client,
        )

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self.credential.secret,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def submit(self, job: jobs.JobRecord, segments: list[jobs.JobSegment]) -> str:
        requests_list = []
        for seg in segments:
            requests_list.append(
                {
                    "request": self._tts.build_payload(segment_request(job, seg)),
                    "metadata": {"segment_id": seg.id, "render_key": seg.render_key},
                }
            )
        payload = {
            "batch": {
                "displayName": f"fari-{job.job_id}",
                "inputConfig": {"requests": {"requests": requests_list}},
            }
        }
        body = json.dumps(payload).encode("utf-8")
        path = f"/models/{self.spec.model}:batchGenerateContent"
        with self._client.request_stream("POST", path, headers=self._headers(), body=body, max_retries=0) as (_, resp):
            parsed = json.loads(resp.read().decode("utf-8"))
        batch_name = str(parsed.get("name", "")).strip()
        if not batch_name:
            raise RuntimeError("Gemini batchGenerateContent returned no batch job name")
        return batch_name

    def poll(self, job: jobs.JobRecord) -> BatchPollResult:
        batch_name = job.provider_batch_id
        path = batch_name if batch_name.startswith("/") else f"/{batch_name}"
        with self._client.request_stream("GET", path, headers=self._headers(), max_retries=1) as (_, resp):
            parsed = json.loads(resp.read().decode("utf-8"))
        raw_state = str(parsed.get("metadata", {}).get("state") or parsed.get("state") or "PENDING").upper()
        state_map = {
            "JOB_STATE_PENDING": "pending",
            "PENDING": "pending",
            "JOB_STATE_RUNNING": "running",
            "RUNNING": "running",
            "JOB_STATE_SUCCEEDED": "succeeded",
            "SUCCEEDED": "succeeded",
            "JOB_STATE_FAILED": "failed",
            "FAILED": "failed",
            "JOB_STATE_EXPIRED": "expired",
            "EXPIRED": "expired",
            "JOB_STATE_CANCELLED": "cancelled",
            "CANCELLED": "cancelled",
        }
        norm_state = state_map.get(raw_state, "running")
        if norm_state in {"pending", "running"}:
            return BatchPollResult(state=norm_state)
        if norm_state in {"expired", "cancelled"}:
            return BatchPollResult(state=norm_state, error=str(parsed.get("error", {}).get("message", "")))

        responses = (
            parsed.get("response", {}).get("inlinedResponses", {}).get("inlinedResponses")
            or parsed.get("dest", {}).get("inlinedResponses")
            or []
        )
        items: list[BatchSegmentResult] = []
        for entry in responses:
            meta = entry.get("metadata", {}) if isinstance(entry, dict) else {}
            seg_id = str(meta.get("segment_id", ""))
            rkey = str(meta.get("render_key", ""))
            if entry.get("error"):
                items.append(
                    BatchSegmentResult(
                        segment_id=seg_id,
                        render_key=rkey,
                        error=str(entry["error"].get("message", entry["error"])),
                    )
                )
                continue
            resp_obj = entry.get("response", {}) if isinstance(entry, dict) else {}
            pcm_chunks: list[bytes] = []
            for cand in resp_obj.get("candidates", []):
                for part in cand.get("content", {}).get("parts", []):
                    inline = part.get("inlineData") or part.get("inline_data") or {}
                    b64 = inline.get("data")
                    if b64:
                        pcm_chunks.append(inline_pcm(base64.b64decode(b64), str(inline.get("mimeType") or "")))
            pcm = b"".join(pcm_chunks)
            usage_meta = resp_obj.get("usageMetadata", {}) if isinstance(resp_obj, dict) else {}
            in_tok = int(usage_meta.get("promptTokenCount", 0) or 0)
            out_tok = int(usage_meta.get("candidatesTokenCount", 0) or 0)
            actual_cost = (
                self.spec.actual_usd(input_tokens=in_tok, output_tokens=out_tok, batch=True)
                if (in_tok or out_tok)
                else None
            )
            items.append(
                BatchSegmentResult(
                    segment_id=seg_id,
                    render_key=rkey,
                    pcm=pcm,
                    actual_usd=actual_cost,
                    error="" if pcm else "empty audio payload in batch response",
                )
            )
        return BatchPollResult(
            state=norm_state,
            results=tuple(items),
            error=str(parsed.get("error", {}).get("message", "")),
        )

    def cancel(self, job: jobs.JobRecord) -> None:
        batch_name = job.provider_batch_id
        if not batch_name:
            return
        path = batch_name if batch_name.startswith("/") else f"/{batch_name}"
        with self._client.request_stream("POST", f"{path}:cancel", headers=self._headers(), body=b"{}", max_retries=0):
            pass


BatchAdapterFactory = Callable[[catalog.RouteSpec, credentials.ResolvedCredential, dict[str, Any]], BatchAdapter]


def default_batch_adapter_factory(
    spec: catalog.RouteSpec,
    cred: credentials.ResolvedCredential,
    configuration: dict[str, Any],
) -> BatchAdapter:
    if spec.adapter == "gemini":
        speech = configuration["speech"]
        return GeminiBatchAdapter(
            spec,
            cred,
            voice=catalog.resolve_route_voice(spec, speech),
            style=str(speech.get("style", "")),
            cast=configuration.get("cast", {}),
        )
    raise ValueError(f"route {spec.route!r} uses adapter {spec.adapter!r}, which does not implement batch submission")


def _resolve_batch_spec_and_cred(
    configuration: dict[str, Any],
    *,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
) -> tuple[catalog.RouteSpec, credentials.ResolvedCredential]:
    route_name = str(configuration["speech"].get("route", "")).strip()
    if not route_name or route_name == adapters.LOCAL_ROUTE:
        raise ValueError("batch submission requires a cloud route with batch capability (pass --route or --setup)")
    spec = catalog.get_route(route_name, catalog=route_catalog)
    if "batch" not in spec.capabilities:
        raise ValueError(f"route {spec.route!r} does not support batch synthesis")
    cred = credentials.resolve_credential(
        spec.provider,
        auth_host=spec.auth_host,
        env_vars=spec.env_vars,
        keys_config=configuration.get("keys", {}),
    )
    return spec, cred


def _privacy_policy(configuration: dict[str, Any]) -> policy.PrivacyPolicy:
    routing = configuration.get("routing", {})
    return policy.PrivacyPolicy(
        zdr=bool(routing.get("zdr", False)),
        allow_training=str(routing.get("training", "forbid")).strip().lower() == "allow",
        allow_batch_retention=str(routing.get("batch_retention", "forbid")).strip().lower() == "allow",
        allow_subscription_cli=bool(routing.get("allow_subscription_cli", False)),
        public_preview=bool(routing.get("public_preview", False)),
    )


def _script_lines(plan: pipeline.ScriptPlan, take_dir: Path) -> list[jobs.JobSegment]:
    """Job lines for a planned script; lines with existing audio are already complete."""
    lines: list[jobs.JobSegment] = []
    for req in plan.requests:
        seg = req.segments[0]
        line = jobs.JobSegment(
            id=seg.id,
            render_key=seg.render_key,
            text=seg.text,
            speaker=seg.speaker,
            lang=seg.lang,
            style=seg.style,
            cues=seg.cues,
            kind=seg.kind,
            source_span=seg.source_span,
            voice=req.request.voice,
            line_id=seg.line_id,
            alias=seg.alias,
            group=seg.group,
            group_title=seg.group_title,
            seed=req.request.seed,
            language_code=req.request.language_code,
            request_style=req.request.style if req.request.style != plan.style else None,
        )
        pcm = cache.get_audio(req.cache_key, plan.sample_rate) if req.cached else None
        if pcm is not None:
            _store_line(line, pcm, take_dir, plan.sample_rate)
        lines.append(line)
    return lines


def _store_line(seg: jobs.JobSegment, pcm: bytes, take_dir: Path, sample_rate: int) -> None:
    """Keep one line's verified audio with its job."""
    path = take_dir / "segments" / f"{seg.id}.pcm"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pcm)
    seg.audio_path = f"segments/{seg.id}.pcm"
    seg.audio_sha256 = jobs.sha256_bytes(pcm)
    seg.audio_seconds = (len(pcm) // SAMPLE_WIDTH) / sample_rate
    seg.error = ""
    seg.state = "complete"


def submit_job(
    source_text: str,
    configuration: dict[str, Any],
    *,
    source: str = "text",
    verify_hook: str = "none",
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    adapter_factory: BatchAdapterFactory = default_batch_adapter_factory,
    root: Path | str | None = None,
    keep: str | None = None,
    reading: library.Reading | None = None,
    script_id: str | None = None,
) -> jobs.JobRecord:
    """Validate policy & ceiling, create reading + take + job.json, and submit batch segments.

    With ``reading`` and ``script_id`` the prepared lines are submitted as they
    are, under the keys a realtime render uses. Lines that already have audio
    join the job complete.
    """
    prepared: list[script.Segment] = []
    known_language = ""
    if reading is not None and script_id is not None:
        stored = script.read_brief(reading.script_dir(script_id) / "brief.json")
        known_language = stored.language if stored is not None else ""
        root = reading.root
        prepared = script.read_script(reading.script_dir(script_id) / "script.json")
        source_text = "\n\n".join(seg.text for seg in prepared)
    if not source_text.strip():
        raise ValueError("no text to submit")
    resolved_cfg = deepcopy(configuration)
    setup_name = str(resolved_cfg.get("routing", {}).get("setup", "")).strip()
    if setup_name:
        configlib.apply_setup(resolved_cfg, setup_name)

    lib_root = library.resolve_root(root).path
    project_cast = library.load_project_cast(lib_root)
    if project_cast:
        resolved_cfg["cast"] = library.merge_cast_pins(
            resolved_cfg.get("cast"), project_cast
        )
    resolved_keep = library.effective_keep(
        lib_root,
        str(resolved_cfg.get("library", {}).get("keep", "everything")),
        explicit_keep=keep,
    )
    if resolved_keep != "everything":
        raise policy.PolicyError(
            "batch jobs require library.keep = 'everything'; --keep text/nothing is not supported"
        )

    now_date = date.today() if today is None else today
    spec, cred = _resolve_batch_spec_and_cred(resolved_cfg, route_catalog=route_catalog)
    priv_policy = _privacy_policy(resolved_cfg)
    claims = spec.privacy_for_tier(cred.declared_tier, today=now_date)
    pol_label = policy.check_privacy(
        stage="synth",
        route_name=spec.route,
        claims=claims,
        policy=priv_policy,
        is_local=spec.is_local,
        is_batch=True,
        text_sample=source_text,
        today=now_date,
        tier_warning=cred.tier_warning,
    )

    casting.settle_language(resolved_cfg, source_text, spec, known=known_language)
    text_language = language.foreign(resolved_cfg["speech"])
    if text_language and not casting.speaks(spec, text_language):
        raise policy.PolicyError(casting.language_refusal(spec, text_language, routes=route_catalog))

    # Nobody waits for the opening, so every request takes the later size.
    chunk_limit = packing.resolve(spec, resolved_cfg).ramp[1]
    plan: pipeline.ScriptPlan | None = None
    if prepared:
        assert reading is not None and script_id is not None
        plan = pipeline.plan_script(
            prepared,
            script.read_brief(reading.script_dir(script_id) / "brief.json"),
            resolved_cfg,
            root=lib_root,
            no_pack=True,
            today=now_date,
            route_catalog=route_catalog,
        )
        parts = [req.segments[0].text for req in plan.missing]
        if not parts:
            raise ValueError("every line already has audio; render the script instead")
    else:
        parts = textlib.chunks(source_text, chunk_limit)
    if not parts:
        raise ValueError("no text chunks to submit")

    max_cost_usd = float(resolved_cfg.get("routing", {}).get("max_cost_usd", 0.25))
    known_bal = cred.known_balance_usd if (cred.known_balance_usd is not None and cred.known_balance_usd >= 0) else None
    guard = policy.CostGuard(
        route=spec,
        max_cost_usd=max_cost_usd,
        known_balance_usd=known_bal,
        today=now_date,
        batch=True,
    )
    total_chars = sum(len(p) for p in parts)
    est_usd = guard.check_preflight(total_chars)
    reserved_ceiling = round(est_usd * guard.retry_headroom, 6)

    speech_cfg = resolved_cfg["speech"]
    family = casting.route_family(spec)
    cast_cfg = resolved_cfg.get("cast")
    configured_voice, origin = catalog.voice_preference(spec, speech_cfg)
    picked_voice, _ = casting.select_narrator_voice(
        spec,
        accent=casting.scene_accent(speech_cfg, spec),
        gender=str(speech_cfg.get("voice_gender") or ""),
        avoided=casting.avoided_voices(speech_cfg, family),
        explicit_voice=configured_voice if origin == "route" or catalog.asked_voice(spec, speech_cfg) else "",
        family_voice=configured_voice if origin == "family" else "",
        configured_voice=configured_voice,
        cast_cfg=cast_cfg,
        text_language=text_language,
    )
    voice = picked_voice or configured_voice
    narr_accent = casting.speaker_accent(cast_cfg, "narrator", casting.scene_accent(speech_cfg, spec))
    narr_cast_style = casting.cast_style_for(cast_cfg, "narrator")
    style = str(speech_cfg.get("style", "") or "").strip() or narr_cast_style
    asked_style = style
    if "style" in spec.capabilities:
        style = casting.directed_style(spec, style, narr_accent, voice)
    language_code = casting.language_code(spec, narr_accent, voice)
    lang = text_language or str(speech_cfg.get("gen_lang", "a"))
    model_str = f"{spec.model}@{spec.model_revision}" if spec.model_revision else spec.model

    lib_cfg = resolved_cfg.get("library", configlib.DEFAULTS["library"])
    opus_bitrate = int(lib_cfg.get("opus_bitrate", 24))
    audio_format, downgrade = audio.retained_format("opus")
    if reading is None or script_id is None:
        reading = library.create_reading(
            lib_root,
            kind="batch",
            source=source,
            title_text=library.title(source_text),
            source_text=source_text,
        )
        script_id = ids.new_id("script")
        reading.add_script(script_id, parent=None)
    script_dir = reading.script_dir(script_id)
    proj_lexicon = library.load_project_lexicon(lib_root)
    audio_meta: dict[str, Any] = {"format": audio_format}
    if audio_format == "opus":
        audio_meta["bitrate"] = opus_bitrate
    narr_cast_entry: dict[str, str] = {"family": family, "voice": voice}
    if narr_accent:
        narr_cast_entry["accent"] = narr_accent
    take = library.create_take(
        reading,
        script_id=script_id,
        keep="everything",
        settings={
            "chunks": len(plan.requests) if plan is not None else len(parts),
            "mode": "batch",
            "prep": dict(resolved_cfg["prep"]),
            "speech": dict(speech_cfg),
            "library": dict(lib_cfg),
            "logs": dict(resolved_cfg.get("logs", configlib.DEFAULTS["logs"])),
        },
        synthesizer={
            "engine": spec.adapter,
            "route": spec.route,
            "provider": spec.provider,
            "model": model_str,
            "voice": voice,
            "sample_rate": spec.sample_rate,
        },
        audio_meta=audio_meta,
        source=source,
        title_text=reading.title or library.title(source_text),
        cast=plan.cast if plan is not None else {"narrator": narr_cast_entry},
        lexicon=proj_lexicon,
        extra_fields={"language": tag} if (tag := language.known(speech_cfg)) else None,
    )
    take.artifact("source", "../../source.txt")
    take.artifact("job", "job.json")
    take.artifact("script", f"../../scripts/{script_id}/script.json")

    segments: list[jobs.JobSegment] = []
    script_segments: list[script.Segment] = []
    if plan is not None:
        segments = _script_lines(plan, take.path)
    spans = textlib.source_spans(source_text, parts) if plan is None else []
    for idx, part in enumerate(parts if plan is None else (), start=1):
        clean_part = prep.unwrap(part) if bool(resolved_cfg["prep"]["unwrap"]) else prep.clean(part)
        rkey = script.render_key(
            route=spec.route,
            model=model_str,
            model_revision=spec.model_revision,
            sample_rate=spec.sample_rate,
            lang=lang,
            voice_spec=voice,
            render_params=casting.request_params(
                {"provider": spec.provider, "output": spec.output, "style": style, "batch": True},
                language_code,
            ),
            style=style,
            cues=(),
            text=clean_part,
        )
        seg_id = f"seg-{idx:04d}"
        segments.append(
            jobs.JobSegment(
                id=seg_id,
                render_key=rkey,
                text=clean_part,
                source_span=spans[idx - 1],
                speaker="narrator",
                lang=lang,
                style=style,
                state="pending",
                language_code=language_code,
                request_style="" if asked_style and not style else None,
            )
        )
        script_segments.append(
            script.Segment(
                id=seg_id,
                render_key=rkey,
                text=clean_part,
                source_span=spans[idx - 1],
                speaker="narrator",
                lang=lang,
                style=style,
            )
        )
    if plan is None:
        script.write_script(script_dir / "script.json", script_segments)
    elif (script_dir / "brief.json").is_file():
        take.artifact("brief", f"../../scripts/{script_id}/brief.json")

    job = jobs.JobRecord(
        job_id=take.id,
        run_path=str(take.path),
        route=spec.route,
        model=model_str,
        voice=voice,
        style=style if plan is None else str(speech_cfg.get("style", "") or "").strip(),
        sample_rate=spec.sample_rate,
        status="pending",
        policy_satisfied=pol_label,
        declared_tier=cred.declared_tier,
        key_fingerprint=cred.fingerprint,
        credential_source=cred.source,
        privacy_claims=claims.as_dict(),
        reserved_ceiling_usd=reserved_ceiling,
        estimated_usd=est_usd,
        audio_format=audio_format,
        opus_bitrate=opus_bitrate,
        verify_hook=verify_hook,
        segments=segments,
        script_id=script_id if plan is not None else "",
        lexicon=dict(plan.requests[0].request.lexicon) if plan is not None else {},
    )
    jobs.save_job(job)

    adapter = adapter_factory(spec, cred, resolved_cfg)
    waiting = [seg for seg in segments if seg.state == "pending"]
    provider_id = adapter.submit(job, waiting)
    job.provider_batch_id = provider_id
    job.status = "submitted"
    for seg in waiting:
        seg.state = "submitted"
        seg.provider_request_id = provider_id
    jobs.save_job(job)
    take.phase(
        "submitted",
        provider_batch_id=provider_id,
        notices=[downgrade] if downgrade else [],
    )
    return job


def _assemble_completed_job(job: jobs.JobRecord, run_dir: Path) -> None:
    """Verify segment SHA-256 hashes, write audio + timeline + speech.txt, and update manifest."""
    segments_dir = run_dir / "segments"
    audio_name = audio.audio_filename(job.audio_format)
    audio_path = run_dir / audio_name
    timeline_path = run_dir / "timeline.jsonl"
    speech_path = run_dir / "speech.txt"

    # Re-verify every segment's hash on disk before assembling.
    pcm_list: list[tuple[jobs.JobSegment, bytes]] = []
    for seg in job.segments:
        if seg.state not in {"complete", "verified"}:
            raise RuntimeError(f"cannot assemble incomplete segment {seg.id} (state={seg.state})")
        pcm_file = run_dir / seg.audio_path if seg.audio_path else (segments_dir / f"{seg.id}.pcm")
        data = pcm_file.read_bytes()
        if jobs.sha256_bytes(data) != seg.audio_sha256:
            seg.state = "failed"
            seg.error = "segment PCM hash mismatch before assembly"
            jobs.save_job(job)
            raise RuntimeError(f"segment {seg.id} failed SHA-256 verification before assembly")
        pcm_list.append((seg, data))

    source_file = run_dir.parent.parent / "source.txt"
    # A script render classifies pauses without the source text.
    source = (
        source_file.read_text(encoding="utf-8") if source_file.is_file() and not job.script_id else ""
    )
    sink = audio.open_sink(audio_path, job.audio_format, job.opus_bitrate)
    timeline = script.TimelineWriter(timeline_path)
    total_samples = 0
    batches: list[dict[str, Any]] = []
    pauses = continuity.RequestPauses(job.sample_rate)
    previous = None
    try:
        for seg, data in pcm_list:
            pauses.begin(continuity.pause_ms(previous, seg, source))
            previous = seg
            gap, data = pauses.feed(data)
            data += pauses.finish()
            if sink is not None and gap:
                sink.write(bytes(gap * SAMPLE_WIDTH))
            total_samples += gap
            start_sample = total_samples
            if sink is not None:
                sink.write(data)
            seg_samples = len(data) // SAMPLE_WIDTH
            total_samples += seg_samples
            timeline.append(
                script.TimelineEntry(
                    segment_id=seg.id,
                    render_key=seg.render_key,
                    sample_rate=job.sample_rate,
                    start_sample=start_sample,
                    end_sample=total_samples,
                    speaker=seg.speaker,
                    kind=seg.kind,
                    source_span=seg.source_span,
                    route=job.route if job.script_id else "",
                    line_id=seg.line_id,
                    alias=seg.alias,
                    group=seg.group,
                    group_title=seg.group_title,
                )
            )
            if job.script_id:
                key = cache.audio_cache_key(job.sample_rate, [seg.render_key])
                cache.put_audio(key, job.sample_rate, data, evict=False)
                batches.append(
                    {
                        "cache_key": key,
                        "start_sample": start_sample,
                        "end_sample": total_samples,
                        "segment_ids": [seg.id],
                        "cached": False,
                        "complete": True,
                    }
                )
    finally:
        timeline.close()
        if sink is not None:
            sink.close()

    speech_path.write_text(
        "\n\n".join(seg.text.strip() for seg, _ in pcm_list if seg.text.strip()) + "\n",
        encoding="utf-8",
    )

    jobs.run_verify_stage(job, run_dir)
    if job.status != "verified":
        job.status = "complete"
    jobs.save_job(job)

    take_path = run_dir / "take.json"
    if take_path.exists():
        take = library.Take.open_path(run_dir)
        if batches:
            take.manifest["batches"] = batches
        take.manifest.setdefault("artifacts", {}).update(
            {
                "audio": audio_name,
                "speech": "speech.txt",
                "timeline": "timeline.jsonl",
                "job": "job.json",
            }
        )
        take.phase(
            "complete",
            completed_at=library.utc_iso(),
            audio_seconds=round(total_samples / job.sample_rate, 3),
            usage={
                "synth_usd": round(job.settled_usd, 6),
                "prep_usd": 0.0,
                "total_usd": round(job.settled_usd, 6),
                "chars": sum(len(s.text) for s in job.segments if s.state in {"complete", "verified"}),
            },
        )
        take.link_latest()


def _settle_batch_receipt(job: jobs.JobRecord, *, outcome: str, keep_logs: bool = True) -> None:
    if job.receipt_settled:
        return
    settled = round(sum(seg.actual_usd for seg in job.segments if seg.state in {"complete", "verified"}), 6)
    job.settled_usd = settled
    total_chars = sum(len(seg.text) for seg in job.segments if seg.state in {"complete", "verified"})
    total_secs = round(sum(seg.audio_seconds for seg in job.segments if seg.state in {"complete", "verified"}), 3)
    if keep_logs:
        usage.record(
            usage.Receipt(
                stage="synth",
                route=job.route,
                model=job.model,
                key_fingerprint=job.key_fingerprint,
                credential_source=job.credential_source,
                declared_tier=job.declared_tier,
                privacy_claims=dict(job.privacy_claims),
                policy_satisfied=job.policy_satisfied,
                cost_basis="metered",
                estimated_units={"chars": sum(len(s.text) for s in job.segments), "segments": len(job.segments)},
                actual_units={"chars": total_chars, "audio_seconds": total_secs},
                estimated_usd=round(job.estimated_usd, 6),
                actual_usd=settled,
                run_id=job.job_id,
                ephemeral=False,
                outcome=outcome,
            )
        )
    job.receipt_settled = True
    jobs.save_job(job)


def fetch_job(
    target: str,
    configuration: dict[str, Any],
    *,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    adapter_factory: BatchAdapterFactory = default_batch_adapter_factory,
) -> jobs.JobRecord:
    """Poll provider batch, verify hashes and audio plausibility, settle spend, and assemble."""
    job = jobs.resolve_job(target)
    if job.status in {"complete", "verified"}:
        return job
    if job.status == "cancelled":
        return job

    now_date = date.today() if today is None else today
    keep_logs = bool(configuration.get("logs", {}).get("keep", True))
    cfg = deepcopy(configuration)
    cfg["speech"]["route"] = job.route
    spec, cred = _resolve_batch_spec_and_cred(cfg, route_catalog=route_catalog)
    adapter = adapter_factory(spec, cred, cfg)
    poll = adapter.poll(job)

    if poll.state in {"pending", "running"}:
        job.status = "submitted"
        jobs.save_job(job)
        return job

    if poll.state == "expired":
        for seg in job.segments:
            if seg.state in {"pending", "submitted"}:
                seg.state = "expired"
                seg.error = poll.error or "batch job expired"
        job.status = "expired"
        jobs.save_job(job)
        _settle_batch_receipt(job, outcome="failed", keep_logs=keep_logs)
        return job

    if poll.state == "cancelled":
        for seg in job.segments:
            if seg.state in {"pending", "submitted"}:
                seg.state = "cancelled"
        job.status = "cancelled"
        jobs.save_job(job)
        _settle_batch_receipt(job, outcome="stopped", keep_logs=keep_logs)
        return job

    run_dir = Path(job.run_path)
    seg_dir = run_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    by_id = {seg.id: seg for seg in job.segments}
    seen_ids: set[str] = set()

    for res in poll.results:
        seg = by_id.get(res.segment_id)
        if seg is None:
            continue
        seen_ids.add(seg.id)
        if seg.state in {"complete", "verified"}:
            continue
        if res.render_key and res.render_key != seg.render_key:
            seg.state = "failed"
            seg.error = f"render_key mismatch (got {res.render_key!r}, expected {seg.render_key!r})"
            continue
        if res.error or not res.pcm:
            seg.state = "failed"
            seg.error = res.error or "empty PCM response"
            continue
        audio_sec = (len(res.pcm) // SAMPLE_WIDTH) / job.sample_rate
        try:
            policy.check_audio_plausibility(seg.text, audio_sec, spec.chars_per_second)
        except policy.PlausibilityError as exc:
            seg.state = "failed"
            seg.error = str(exc)
            continue
        _store_line(seg, res.pcm, run_dir, job.sample_rate)
        if job.script_id:
            # A finished line is reusable even while others in the job have failed.
            cache.put_audio(
                cache.audio_cache_key(job.sample_rate, [seg.render_key]),
                job.sample_rate,
                res.pcm,
                evict=False,
            )
        seg.actual_usd = (
            float(res.actual_usd)
            if res.actual_usd is not None
            else spec.actual_usd(chars=len(seg.text), audio_seconds=audio_sec, today=now_date, batch=True)
        )

    # Any submitted segment missing from a terminal response is marked failed.
    for seg in job.segments:
        if seg.state == "submitted" and seg.id not in seen_ids:
            seg.state = "failed"
            seg.error = poll.error or "missing from terminal batch response"

    job.settled_usd = round(
        sum(seg.actual_usd for seg in job.segments if seg.state in {"complete", "verified"}),
        6,
    )
    if all(seg.state in {"complete", "verified"} for seg in job.segments):
        _assemble_completed_job(job, run_dir)
        _settle_batch_receipt(job, outcome="complete", keep_logs=keep_logs)
    elif any(seg.state in {"complete", "verified"} for seg in job.segments):
        job.status = "partial"
        jobs.save_job(job)
    else:
        job.status = "failed"
        jobs.save_job(job)
        _settle_batch_receipt(job, outcome="failed", keep_logs=keep_logs)
    return job


def resume_job(
    target: str,
    configuration: dict[str, Any],
    *,
    realtime_fallback: bool = False,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    adapter_factory: BatchAdapterFactory = default_batch_adapter_factory,
    realtime_resolver: Callable[..., Any] | None = None,
) -> jobs.JobRecord:
    """Resubmit only failed/expired/pending segments, or run them realtime with explicit consent."""
    job = jobs.resolve_job(target)
    run_dir = Path(job.run_path)

    # Re-verify already-completed segments on disk; corrupt files revert to failed.
    for seg in job.segments:
        if seg.state in {"complete", "verified"}:
            pcm_file = run_dir / seg.audio_path if seg.audio_path else (run_dir / "segments" / f"{seg.id}.pcm")
            if not pcm_file.exists() or jobs.sha256_bytes(pcm_file.read_bytes()) != seg.audio_sha256:
                seg.state = "failed"
                seg.error = "cached segment file missing or hash mismatch"

    keep_logs = bool(configuration.get("logs", {}).get("keep", True))
    todo = [seg for seg in job.segments if seg.state in {"pending", "failed", "expired"}]
    if not todo:
        if job.status not in {"complete", "verified"}:
            _assemble_completed_job(job, run_dir)
            _settle_batch_receipt(job, outcome="complete", keep_logs=keep_logs)
        return job

    now_date = date.today() if today is None else today
    cfg = deepcopy(configuration)
    cfg["speech"]["route"] = job.route
    cfg["speech"]["gen_voice"] = job.voice
    cfg["speech"]["style"] = job.style
    spec, cred = _resolve_batch_spec_and_cred(cfg, route_catalog=route_catalog)
    priv_policy = _privacy_policy(cfg)
    claims = spec.privacy_for_tier(cred.declared_tier, today=now_date)
    remaining_chars = sum(len(seg.text) for seg in todo)

    if realtime_fallback:
        rt_policy_label = policy.check_privacy(
            stage="synth",
            route_name=spec.route,
            claims=claims,
            policy=priv_policy,
            is_local=spec.is_local,
            is_batch=False,
            text_sample=todo[0].text,
            today=now_date,
            tier_warning=cred.tier_warning,
        )
        max_cost = float(cfg.get("routing", {}).get("max_cost_usd", 0.25))
        guard = policy.CostGuard(route=spec, max_cost_usd=max_cost, today=now_date, batch=False)
        guard.actual_synth_usd = job.settled_usd
        guard.check_preflight(remaining_chars)
        resolver = adapters.resolve if realtime_resolver is None else realtime_resolver
        rt_adapter = resolver(cfg, kokoro_builder=synth.build, route_catalog=route_catalog)
        seg_dir = run_dir / "segments"
        seg_dir.mkdir(parents=True, exist_ok=True)
        rt_spend = 0.0
        rt_chars = 0
        rt_secs = 0.0
        for seg in todo:
            guard.check_before_chunk(len(seg.text))
            req = segment_request(job, seg)
            chunks: list[bytes] = []
            with rt_adapter.frames(req, CancelToken()) as stream:
                for frame in stream:
                    if frame:
                        chunks.append(frame)
            pcm = b"".join(chunks)
            secs = (len(pcm) // SAMPLE_WIDTH) / job.sample_rate
            policy.check_audio_plausibility(seg.text, secs, spec.chars_per_second)
            out_file = seg_dir / f"{seg.id}.pcm"
            out_file.write_bytes(pcm)
            cost = getattr(rt_adapter, "last_cost_usd", None)
            seg_cost = float(cost) if cost is not None else spec.actual_usd(chars=len(seg.text), audio_seconds=secs, today=now_date)
            guard.record_actual(seg_cost)
            seg.audio_path = f"segments/{seg.id}.pcm"
            seg.audio_sha256 = jobs.sha256_bytes(pcm)
            seg.audio_seconds = secs
            seg.actual_usd = seg_cost
            seg.error = ""
            seg.state = "complete"
            rt_spend += seg_cost
            rt_chars += len(seg.text)
            rt_secs += secs
        if keep_logs:
            usage.record(
                usage.Receipt(
                    stage="synth",
                    route=job.route,
                    model=job.model,
                    key_fingerprint=cred.fingerprint,
                    credential_source=cred.source,
                    declared_tier=cred.declared_tier,
                    privacy_claims=claims.as_dict(),
                    policy_satisfied=rt_policy_label,
                    cost_basis="metered",
                    estimated_units={"chars": remaining_chars, "mode": "batch-realtime-fallback"},
                    actual_units={"chars": rt_chars, "audio_seconds": round(rt_secs, 3)},
                    estimated_usd=round(guard.estimated_synth_usd, 6),
                    actual_usd=round(rt_spend, 6),
                    run_id=job.job_id,
                    ephemeral=False,
                    outcome="complete",
                )
            )
        job.settled_usd = round(sum(s.actual_usd for s in job.segments if s.state in {"complete", "verified"}), 6)
        _assemble_completed_job(job, run_dir)
        job.receipt_settled = True
        jobs.save_job(job)
        return job

    policy.check_privacy(
        stage="synth",
        route_name=spec.route,
        claims=claims,
        policy=priv_policy,
        is_local=spec.is_local,
        is_batch=True,
        text_sample=todo[0].text,
        today=now_date,
        tier_warning=cred.tier_warning,
    )
    max_cost = float(cfg.get("routing", {}).get("max_cost_usd", 0.25))
    guard = policy.CostGuard(route=spec, max_cost_usd=max_cost, today=now_date, batch=True)
    guard.actual_synth_usd = job.settled_usd
    guard.check_preflight(remaining_chars)

    adapter = adapter_factory(spec, cred, cfg)
    provider_id = adapter.submit(job, todo)
    job.provider_batch_id = provider_id
    job.status = "submitted"
    job.receipt_settled = False
    for seg in todo:
        seg.state = "submitted"
        seg.error = ""
        seg.provider_request_id = provider_id
    jobs.save_job(job)
    return job


def cancel_job(
    target: str,
    configuration: dict[str, Any],
    *,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    adapter_factory: BatchAdapterFactory = default_batch_adapter_factory,
) -> jobs.JobRecord:
    """Cancel an active batch job on the provider and settle any already-completed spend."""
    job = jobs.resolve_job(target)
    if job.status in {"complete", "verified", "cancelled"}:
        return job
    cfg = deepcopy(configuration)
    cfg["speech"]["route"] = job.route
    if job.provider_batch_id:
        try:
            spec, cred = _resolve_batch_spec_and_cred(cfg, route_catalog=route_catalog)
            adapter = adapter_factory(spec, cred, cfg)
            adapter.cancel(job)
        except Exception:
            pass
    for seg in job.segments:
        if seg.state in {"pending", "submitted"}:
            seg.state = "cancelled"
    job.status = "cancelled"
    jobs.save_job(job)
    _settle_batch_receipt(
        job,
        outcome="stopped",
        keep_logs=bool(configuration.get("logs", {}).get("keep", True)),
    )
    return job
