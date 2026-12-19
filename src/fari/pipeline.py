"""Turn text into speech that starts before the text has finished preparing.

The stages — chunking, preparation, synthesis, playback — run concurrently over
a stream of ordered chunks rather than in sequence over the whole document. The
listener waits only for the first chunk; everything after it is produced while
earlier audio is still playing.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from . import (
    adapters,
    artifacts,
    audio,
    catalog,
    config as configlib,
    credentials,
    playback as playback_mod,
    policy,
    prep,
    protocol,
    script,
    status as status_mod,
    synth,
    telemetry,
    text as textlib,
    usage,
)
from .adapters.contract import Adapter, CancelToken, SynthesisRequest
from .adapters.http_transport import (
    HttpRequestError,
    QuotaExhaustedError,
    RateLimitError,
    format_http_error,
)
from .protocol import SAMPLE_RATE, SAMPLE_WIDTH

# A status line must fit the overlay's 16 KiB line buffer after JSON escaping.
TEXT_EVENT_CHARS = 3000


@dataclass
class Timings:
    """Wall-clock marks relative to the start of the run, in seconds."""

    started: float
    first_prepared: float | None = None
    first_audio: float | None = None
    completed: float | None = None

    def mark(self) -> float:
        return time.monotonic() - self.started

    def report(self) -> dict[str, float | None]:
        return {
            "first_prepared_seconds": _round(self.first_prepared),
            "first_audio_seconds": _round(self.first_audio),
            "total_seconds": _round(self.completed),
        }


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


@dataclass
class Result:
    speech: str
    run_path: Path | None
    timings: Timings
    synth_source: str
    preparations: list[prep.Preparation] = field(default_factory=list)
    audio_seconds: float = 0.0
    notices: list[str] = field(default_factory=list)
    stopped: bool = False
    segments: list[script.Segment] = field(default_factory=list)
    timeline: list[script.TimelineEntry] = field(default_factory=list)

    @property
    def fallbacks(self) -> list[str]:
        return [p.error for p in self.preparations if p.error]

    def report(self) -> dict[str, Any]:
        """The run's outcome, shaped for an embedding program's manifest."""
        return {
            "timings": self.timings.report(),
            "audio_seconds": round(self.audio_seconds, 3),
            "synthesis": self.synth_source,
            "notices": list(self.notices),
            "preparation": preparation_report(self.preparations),
        }


def preparation_report(results: list[prep.Preparation]) -> list[dict[str, Any]]:
    report: list[dict[str, Any]] = []
    for p in results:
        entry: dict[str, Any] = {
            "requested_backend": p.requested_backend,
            "applied_backend": p.applied_backend,
            "accepted": p.accepted,
            "model": p.model,
            "error": p.error,
            "prep_entry": p.prep_entry,
            "prep_fallback_used": p.prep_fallback_used,
        }
        if p.session_ref:
            entry["session_ref"] = p.session_ref
        report.append(entry)
    return report


def _prepared(
    configuration: dict[str, Any],
    chunks: Iterable[str],
    *,
    api_keys: dict[str, str] | None = None,
    declared_tiers: dict[str, str] | None = None,
    budget_hook: Any = None,
    prep_targets: tuple[prep.PrepTarget, prep.PrepTarget | None, str] | None = None,
):
    prep_config = configuration["prep"]
    primary, fallback, primary_unavail = (
        prep.resolve_prep_targets(configuration) if prep_targets is None else prep_targets
    )
    return prep.prepare_stream(
        chunks,
        primary.backend or "none",
        primary.model,
        concurrency=int(prep_config["concurrency"]),
        max_in_flight=int(prep_config["max_in_flight"]),
        should_unwrap=bool(prep_config["unwrap"]),
        timeout=float(prep_config["timeout"]),
        effort=primary.effort,
        entry_id=primary.entry_id,
        fallback=fallback,
        primary_unavailable=primary_unavail,
        api_keys=api_keys,
        declared_tiers=declared_tiers,
        budget_hook=budget_hook,
    )


def _place(
    run: artifacts.Run | artifacts.NullRun,
    directory: Path | None,
    name: str,
    filename: str,
) -> Path | None:
    """Register an artifact with the run and return where to write it."""
    run.artifact(name, filename)
    return None if directory is None else directory / filename


def _source_spans(source_text: str, parts: list[str]) -> list[tuple[int, int] | None]:
    """Locate each chunk's approximate character span inside ``source_text``."""
    spans: list[tuple[int, int] | None] = []
    cursor = 0
    for part in parts:
        probe = part.strip()[:48]
        if not probe:
            spans.append(None)
            continue
        start = source_text.find(probe, cursor)
        if start < 0:
            first_word = probe.split()[0] if probe.split() else ""
            start = source_text.find(first_word, cursor) if first_word else -1
        if start < 0:
            spans.append(None)
            continue
        end = min(len(source_text), start + len(part))
        spans.append((start, end))
        cursor = end
    return spans


def _peek_stream(source: Iterable[str]) -> tuple[str, Iterator[str]]:
    """Consume until the first non-empty piece so empty streams fail upfront."""
    it = iter(source)
    for piece in it:
        if piece and piece.strip():
            return piece, itertools.chain((piece,), it)
    raise ValueError("no text to speak")


def _tee_source(
    source: Iterator[str],
    source_path: Path | None,
    counter: list[int],
) -> Iterator[str]:
    """Stream incoming text pieces while recording them to ``source.txt``."""
    handle = source_path.open("w", encoding="utf-8") if source_path is not None else None
    try:
        for piece in source:
            if piece:
                counter[0] += len(piece)
                if handle is not None:
                    handle.write(piece)
                    handle.flush()
                yield piece
    finally:
        if handle is not None:
            handle.close()


@dataclass(frozen=True)
class _PrepBackendPolicy:
    backend: str
    policy_label: str
    declared_tier: str
    key_fingerprint: str | None
    api_key: str | None
    privacy_claims: dict[str, Any]


def _record_prep_receipts(
    results: list[prep.Preparation],
    *,
    run_id: str | None,
    ephemeral: bool,
    outcome: str,
    notices: list[str],
    prep_policies: dict[str, _PrepBackendPolicy] | None = None,
) -> None:
    policies = prep_policies or {}
    grouped: dict[tuple[str, str], dict[str, int]] = {}
    for item in results:
        if item.requested_backend in {"none", "deterministic"}:
            continue
        applied = item.applied_backend
        if applied == "deterministic" and not item.usage_units:
            continue
        backend = item.requested_backend if applied == "deterministic" else applied
        key = (backend, item.model)
        acc = grouped.setdefault(key, {"chunks": 0, "input_chars": 0, "output_chars": 0})
        acc["chunks"] += 1
        acc["input_chars"] += int(item.usage_units.get("input_chars", 0))
        acc["output_chars"] += int(item.usage_units.get("output_chars", 0))
    for (backend, model), units in grouped.items():
        decision = policies.get(backend)
        base_cost_basis = prep.backend_cost_basis(backend)
        tier = (
            decision.declared_tier
            if decision is not None
            else ("subscription" if base_cost_basis == "subscription" else "unknown")
        )
        cost_basis = prep.backend_cost_basis(backend, declared_tier=tier)
        est_usd = round(
            prep.estimate_prep_usd(backend, units["input_chars"], declared_tier=tier), 6
        )
        fp = (
            decision.key_fingerprint
            if (decision is not None and cost_basis in {"metered", "free-tier"})
            else None
        )
        claims = (
            dict(decision.privacy_claims)
            if decision is not None
            else prep.backend_privacy_claims(backend, declared_tier=tier)
        )
        pol_label = (
            "local"
            if cost_basis == "local"
            else (decision.policy_label if decision is not None else "unknown")
        )
        receipt = usage.Receipt(
            stage="prep",
            route=f"prep:{backend}",
            model=model or backend,
            key_fingerprint=fp,
            declared_tier=tier,
            privacy_claims=claims,
            policy_satisfied=pol_label,
            cost_basis=cost_basis,
            estimated_units={"chunks": units["chunks"], "chars": units["input_chars"]},
            actual_units=units,
            estimated_usd=est_usd,
            actual_usd=est_usd,
            run_id=run_id,
            ephemeral=ephemeral,
            outcome=outcome,
        )
        try:
            usage.record(receipt)
        except OSError as error:
            notices.append(f"could not record prep receipt: {error}")


def _privacy_policy(configuration: dict[str, Any]) -> policy.PrivacyPolicy:
    routing = configuration.get("routing", {})
    return policy.PrivacyPolicy(
        zdr=bool(routing.get("zdr", True)),
        allow_training=str(routing.get("training", "forbid")).strip().lower() == "allow",
        allow_batch_retention=str(routing.get("batch_retention", "forbid")).strip().lower() == "allow",
        allow_subscription_cli=bool(routing.get("allow_subscription_cli", False)),
        public_preview=bool(routing.get("public_preview", False)),
    )


def _check_single_prep_backend(
    backend: str,
    configuration: dict[str, Any],
    priv_policy: policy.PrivacyPolicy,
    text_sample: str,
    today: date,
) -> _PrepBackendPolicy:
    spec = prep.backend_spec(backend)
    declared_tier = "subscription" if spec.is_subscription_cli else "unknown"
    key_fp: str | None = None
    api_key: str | None = None
    tier_warning: str | None = None
    if spec.kind == "http":
        try:
            cred = credentials.resolve_credential(
                spec.name,
                auth_host=spec.auth_host,
                env_vars=spec.env_vars,
                keys_config=configuration.get("keys", {}),
            )
            declared_tier = cred.declared_tier
            key_fp = cred.fingerprint
            api_key = cred.secret
            tier_warning = cred.tier_warning
        except ValueError:
            _, entry = credentials.lookup_key_entry(
                configuration.get("keys"), spec.name, spec.auth_host
            )
            if isinstance(entry, dict) and str(entry.get("tier", "")).strip().lower() == "free":
                declared_tier = "free"
            else:
                declared_tier = "unknown"
    raw_claims = spec.privacy_claims(declared_tier)
    claims = catalog.PrivacyClaims(
        training_claim=str(raw_claims.get("training", "unknown")),
        retention_claim=str(raw_claims.get("retention", "unknown")),
        observed_on=today,
    )
    label = policy.check_privacy(
        stage="prep",
        route_name=f"prep:{spec.name}",
        claims=claims,
        policy=priv_policy,
        is_local=False,
        is_subscription_cli=spec.is_subscription_cli,
        text_sample=text_sample,
        today=today,
        tier_warning=tier_warning,
    )
    return _PrepBackendPolicy(
        backend=spec.name,
        policy_label=label,
        declared_tier=declared_tier,
        key_fingerprint=key_fp,
        api_key=api_key,
        privacy_claims=raw_claims,
    )


def _requested_prep_label(configured: dict[str, Any]) -> str:
    """The preparation backend a run will use, or ``none`` when preparation is off."""
    try:
        primary, _, _ = prep.resolve_prep_targets(configured)
        return primary.backend or "none"
    except ValueError:
        prep_cfg = configured.get("prep", {})
        return str(prep_cfg.get("backend", "") or "none")


def _check_prep_policies(
    configuration: dict[str, Any],
    priv_policy: policy.PrivacyPolicy,
    text_sample: str,
    today: date,
    *,
    prep_targets: tuple[prep.PrepTarget, prep.PrepTarget | None, str] | None = None,
) -> dict[str, _PrepBackendPolicy]:
    """Validate privacy, tier, and credentials for the primary and optional fallback prep entries."""
    prep_cfg = configuration["prep"]
    if not bool(prep_cfg.get("enabled", False)):
        return {}
    primary, fallback, primary_unavail = (
        prep.resolve_prep_targets(configuration) if prep_targets is None else prep_targets
    )
    if not primary.backend or primary.backend == "none":
        raise ValueError(
            "preparation is enabled, but no prep.backend is configured; "
            "pass --prep-backend NAME or set [prep] backend"
        )
    policies: dict[str, _PrepBackendPolicy] = {}
    if not primary_unavail:
        policies[primary.backend] = _check_single_prep_backend(
            primary.backend, configuration, priv_policy, text_sample, today
        )
    if fallback is not None and fallback.backend not in policies:
        policies[fallback.backend] = _check_single_prep_backend(
            fallback.backend, configuration, priv_policy, text_sample, today
        )
    return policies


def _collect_bounded_preview(source: Iterable[str]) -> str:
    """Read a streaming source bounded to the longest built-in preview sentence."""
    max_len = max(len(s) for s in policy.BUILTIN_PREVIEW_SENTENCES) + 32
    chunks: list[str] = []
    total = 0
    for piece in source:
        if not piece:
            continue
        chunks.append(piece)
        total += len(piece)
        if total > max_len:
            raise policy.PolicyError(
                "--public-preview may only be used with a fixed built-in preview sentence; "
                "user-supplied text is always treated as private"
            )
    full = "".join(chunks)
    if not full.strip():
        raise ValueError("no text to speak")
    if not policy.is_builtin_preview_text(full):
        raise policy.PolicyError(
            "--public-preview may only be used with a fixed built-in preview sentence; "
            "user-supplied text is always treated as private"
        )
    return full


def _route_spec_for(adapter: Adapter, route_catalog: dict[str, catalog.RouteSpec]) -> catalog.RouteSpec:
    spec = getattr(adapter, "spec", None)
    if isinstance(spec, catalog.RouteSpec):
        return spec
    if adapter.route in route_catalog:
        return route_catalog[adapter.route]
    return catalog.RouteSpec(
        route=adapter.route,
        adapter="custom",
        provider="local" if adapter.declared_tier() == "local" else "cloud",
        model=str(adapter.identity().get("model", adapter.route)),
        sample_rate=adapter.sample_rate,
        price_unit="none" if adapter.cost_basis() != "metered" else "per_char",
        privacy=catalog.PrivacyClaims(
            training_claim=str(adapter.privacy_claims().get("training", "none")),
            retention_claim=str(adapter.privacy_claims().get("retention", "zero")),
            observed_on=date.today(),
        ),
    )


def _classify_error(
    error: BaseException,
    route: str | None = None,
) -> tuple[str, int, str, str]:
    """Return ``(outcome, exit_code, error_class, one_line_message)`` for telemetry & status."""
    err_class = type(error).__name__
    if isinstance(error, KeyboardInterrupt):
        return "interrupted", 130, err_class, "interrupted"
    if isinstance(error, (policy.PolicyError, policy.CostLimitError)):
        return "refused", 2, err_class, " ".join(str(error).split())
    if isinstance(error, policy.PrepayExhaustedError):
        return "refused", 1, err_class, " ".join(str(error).split())
    if isinstance(error, (HttpRequestError, RateLimitError, QuotaExhaustedError)):
        if route and not getattr(error, "route", None):
            error.route = route
        return "failed", 1, err_class, format_http_error(error, route)
    if isinstance(error, (protocol.SynthesisError, policy.PlausibilityError)):
        return "failed", 1, err_class, " ".join(str(error).split())
    if isinstance(error, (OSError, ValueError)):
        return "failed", 2, err_class, " ".join(str(error).split())
    return "failed", 1, err_class, " ".join(str(error).split())


def _safe_record_telemetry(
    *,
    surface: str,
    route: str,
    prep_backend: str,
    outcome: str,
    exit_code: int,
    run_id: str | None = None,
    stage_timings: dict[str, float | None] | None = None,
    error_class: str | None = None,
    error_message: str | None = None,
    prep_entry: str = "",
    prep_fallback_used: bool = False,
    extra_secrets: tuple[str, ...] = (),
) -> None:
    try:
        telemetry.record(
            telemetry.TelemetryEvent(
                surface=surface,
                route=route,
                prep_backend=prep_backend,
                outcome=outcome,
                exit_code=exit_code,
                run_id=run_id,
                stage_timings=stage_timings or {},
                error_class=error_class,
                error_message=error_message,
                prep_entry=prep_entry,
                prep_fallback_used=prep_fallback_used,
            ),
            extra_secrets=extra_secrets,
        )
    except OSError:
        pass


def _summarize_prep_outcome(results: list[prep.Preparation]) -> tuple[str, bool]:
    """Return ``(prep_entry, prep_fallback_used)`` for a completed run."""
    fallback_used = any(r.prep_fallback_used for r in results)
    if fallback_used:
        for r in results:
            if r.prep_fallback_used and r.prep_entry:
                return r.prep_entry, True
    for r in results:
        if r.prep_entry:
            return r.prep_entry, fallback_used
    return "", fallback_used


def speak(
    source_text: str | Iterable[str],
    configuration: dict[str, Any],
    source: str = "text",
    play: bool | None = None,
    destination: Path | None = None,
    retain_source: bool = True,
    cancel: CancelToken | None = None,
    *,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    status: status_mod.StatusEmitter | None = None,
    surface: str | None = None,
    pcm_fd: int | None = None,
) -> Result:
    """Speak ``source_text`` (string or stream), returning once synthesis completes.

    ``destination`` lets an embedding program own the run directory: artifacts
    are written there and reported back, and no separate run is recorded. Such a
    caller often already keeps the input under a name of its own, and clears
    ``retain_source`` rather than have the same text stored twice.
    """
    timings = Timings(started=time.monotonic())
    resolved_surface = telemetry.infer_surface(source, surface)
    resolved_cfg = deepcopy(configuration)
    requested_route = str(resolved_cfg.get("speech", {}).get("route", "local:kokoro") or "local:kokoro")
    requested_prep = _requested_prep_label(resolved_cfg)
    pcm_fd_handed_off = False
    try:
        setup_name = str(resolved_cfg.get("routing", {}).get("setup", "")).strip()
        if setup_name:
            configlib.apply_setup(resolved_cfg, setup_name)
        requested_route = str(resolved_cfg.get("speech", {}).get("route", "local:kokoro") or "local:kokoro")
        requested_prep = _requested_prep_label(resolved_cfg)

        clip = textlib.parse_clip(str(resolved_cfg["speech"].get("clip", "")))
        now_date = date.today() if today is None else today
        priv_policy = _privacy_policy(resolved_cfg)
        if isinstance(source_text, str):
            if not source_text.strip():
                raise ValueError("no text to speak")
            opening = source_text
            stream_source: str | Iterator[str] = source_text
        elif priv_policy.public_preview:
            # Verify the entire streamed input against the built-in preview set so
            # private text following a preview opening line cannot bypass policy.
            opening = _collect_bounded_preview(source_text)
            stream_source = opening
        else:
            opening, stream_source = _peek_stream(source_text)

        prep_targets = prep.resolve_prep_targets(resolved_cfg)
        requested_prep = prep_targets[0].backend or "none"
        prep_policies = _check_prep_policies(
            resolved_cfg, priv_policy, opening, now_date, prep_targets=prep_targets
        )

        daemon = resolved_cfg["daemon"]
        loaded_catalog = catalog.load_catalog() if route_catalog is None else route_catalog
        if route_catalog is None:
            adapter = adapters.resolve(resolved_cfg, kokoro_builder=synth.build)
        else:
            adapter = adapters.resolve(
                resolved_cfg, kokoro_builder=synth.build, route_catalog=loaded_catalog
            )
        requested_route = adapter.route
        spec = _route_spec_for(adapter, loaded_catalog)
        cred = getattr(adapter, "credential", None)
        tier_warning = getattr(cred, "tier_warning", None)
        known_balance = getattr(cred, "known_balance_usd", None)
        if known_balance is not None and known_balance < 0:
            known_balance = None

        tier_claims = spec.privacy_for_tier(adapter.declared_tier(), today=now_date)
        effective_raw = adapter.privacy_claims()
        synth_claims = catalog.PrivacyClaims(
            training_claim=str(effective_raw.get("training", tier_claims.training_claim)),
            retention_claim=str(effective_raw.get("retention", tier_claims.retention_claim)),
            retention_days=effective_raw.get("retention_days", tier_claims.retention_days),
            observed_on=tier_claims.observed_on,
            sources=tier_claims.sources,
        )
        synth_policy_label = policy.check_privacy(
            stage="synth",
            route_name=adapter.route,
            claims=synth_claims,
            policy=priv_policy,
            is_local=spec.is_local,
            text_sample=opening,
            today=now_date,
            tier_warning=tier_warning,
        )

        max_cost_usd = float(resolved_cfg.get("routing", {}).get("max_cost_usd", 0.25))
        cost_guard = policy.CostGuard(
            route=spec,
            max_cost_usd=max_cost_usd,
            known_balance_usd=known_balance,
            today=now_date,
            free_tier=adapter.cost_basis() == "free-tier",
        )
        est_chars = len(stream_source) if isinstance(stream_source, str) else len(opening)
        if clip is not None and clip[0] == "chars":
            est_chars = min(est_chars, int(clip[1]))
        elif clip is not None and clip[0] == "seconds":
            est_chars = min(est_chars, max(1, int(round(clip[1] * spec.chars_per_second))))
        prep_est_usd = max(
            (
                prep.estimate_prep_usd(name, est_chars, declared_tier=decision.declared_tier)
                for name, decision in prep_policies.items()
            ),
            default=0.0,
        )
        cost_guard.check_preflight(est_chars, extra_usd=prep_est_usd)
    except BaseException as error:
        timings.completed = timings.mark()
        outcome, exit_code, err_cls, err_msg = _classify_error(error, requested_route)
        if status is not None:
            event_name = "refused" if outcome == "refused" else "failed"
            status.emit(
                event_name,
                route=requested_route,
                prep_backend=requested_prep,
                error_class=err_cls,
                reason=err_msg,
                message=err_msg,
            )
        _safe_record_telemetry(
            surface=resolved_surface,
            route=requested_route,
            prep_backend=requested_prep,
            outcome=outcome,
            exit_code=exit_code,
            stage_timings=timings.report(),
            error_class=err_cls,
            error_message=err_msg,
        )
        try:
            setattr(error, "_fari_telemetry_recorded", True)
        except Exception:
            pass
        if pcm_fd is not None and not pcm_fd_handed_off:
            try:
                import os as _os

                _os.close(pcm_fd)
            except OSError:
                pass
        raise

    if status is not None:
        status.emit(
            "accepted",
            route=adapter.route,
            prep_backend=requested_prep,
            surface=resolved_surface,
        )

    preflight_notices: list[str] = []
    if spec.promo_expired(now_date) and spec.promotion is not None:
        preflight_notices.append(
            f"promotion for {spec.route} ended {spec.promotion.last_day.isoformat()}; "
            "using standard pricing without changing route or voice"
        )
    if tier_warning and not spec.is_local:
        preflight_notices.append(tier_warning)

    # Start before chunking and file setup. Only routes backed by a resident
    # local daemon incur pre-warming; cloud and fixture routes never touch it.
    pcm_fd_handed_off = True
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fari-prewarm") as pool:
        warming = None
        if adapter.use_daemon and daemon["enabled"] and float(daemon["idle_timeout"]) > 0:
            warming = pool.submit(adapter.ping)
        return _speak(
            stream_source,
            opening,
            resolved_cfg,
            source,
            play,
            destination,
            retain_source,
            adapter,
            spec,
            cost_guard,
            synth_policy_label,
            prep_policies,
            preflight_notices,
            warming,
            timings,
            cancel or CancelToken(),
            clip,
            status=status,
            surface=resolved_surface,
            prep_backend=requested_prep,
            prep_targets=prep_targets,
            pcm_fd=pcm_fd,
        )


def _fetch_cloud_chunk(
    adapter: Adapter,
    request: SynthesisRequest,
    cancel: CancelToken,
) -> tuple[list[bytes], float | None]:
    """Fetch one cloud chunk's PCM frames for bounded depth-1 lookahead."""
    frames: list[bytes] = []
    with adapter.frames(request, cancel) as stream:
        for frame in stream:
            if cancel.is_cancelled:
                break
            if frame:
                frames.append(frame)
    return frames, getattr(adapter, "last_cost_usd", None)


def _speak(
    stream_source: str | Iterator[str],
    opening_text: str,
    configuration: dict[str, Any],
    source: str,
    play: bool | None,
    destination: Path | None,
    retain_source: bool,
    adapter: Adapter,
    spec: catalog.RouteSpec,
    cost_guard: policy.CostGuard,
    synth_policy_label: str,
    prep_policies: dict[str, _PrepBackendPolicy],
    preflight_notices: list[str],
    warming: Future[bool] | None,
    timings: Timings,
    cancel: CancelToken,
    clip: tuple[str, float] | None,
    *,
    status: status_mod.StatusEmitter | None = None,
    surface: str = "cli",
    prep_backend: str = "none",
    prep_targets: tuple[prep.PrepTarget, prep.PrepTarget | None, str] | None = None,
    pcm_fd: int | None = None,
) -> Result:
    prep_config = configuration["prep"]
    speech_config = configuration["speech"]
    artifact_config = configuration["artifacts"]
    should_play = speech_config["play"] if play is None else play
    is_streaming = not isinstance(stream_source, str)
    source_chars = [len(stream_source) if isinstance(stream_source, str) else 0]

    chunk_limit = int(prep_config["chunk_chars"])
    first_limit = int(prep_config["first_chunk_chars"])
    if not spec.is_local:
        if chunk_limit == configlib.DEFAULTS["prep"]["chunk_chars"]:
            chunk_limit = spec.chunk_chars
        if first_limit == configlib.DEFAULTS["prep"]["first_chunk_chars"]:
            first_limit = spec.first_chunk_chars
        chunk_limit = min(chunk_limit, spec.max_chars)
        first_limit = min(first_limit, chunk_limit)

    spans: list[tuple[int, int] | None] = []
    if not is_streaming:
        assert isinstance(stream_source, str)
        units = textlib.chunks(stream_source, chunk_limit)
        if clip is not None and clip[0] == "chars":
            units = list(textlib.clip_chars(units, int(clip[1])))
        parts_list = textlib.ramp(units, first_limit, chunk_limit)
        spans = _source_spans(stream_source, parts_list)
        parts_iter: Iterable[str] = parts_list
        initial_chunk_count: int | None = len(parts_list)
    else:
        initial_chunk_count = None

    sample_rate = adapter.sample_rate
    max_audio_bytes: int | None = None
    if clip is not None and clip[0] == "seconds":
        max_samples = int(round(clip[1] * sample_rate))
        if max_samples < 1:
            raise ValueError(f"clip duration {clip[1]}s is shorter than one audio sample at {sample_rate} Hz")
        max_audio_bytes = max_samples * SAMPLE_WIDTH

    run_cancel = CancelToken()
    caller_cancel = cancel

    audio_format, downgrade = audio.retained_format(str(artifact_config["audio_format"]))
    run: artifacts.Run | artifacts.NullRun
    identity = adapter.identity()
    if destination is not None:
        # An embedding caller keeps its own record of the run, so this one
        # writes its files into the caller's directory and claims no manifest.
        destination.mkdir(parents=True, exist_ok=True)
        run = artifacts.NullRun()
        directory: Path | None = destination
    elif artifact_config["retain"]:
        run = artifacts.Run.create(
            source,
            _settings(configuration, initial_chunk_count),
            title=artifacts.title(opening_text),
            synthesizer=identity,
            audio=_audio(audio_format, int(artifact_config["opus_bitrate"])),
        )
        directory = run.path
    else:
        run = artifacts.NullRun()
        directory = None

    notices = list(preflight_notices)
    if downgrade and directory is not None:
        notices.append(downgrade)
    source_path: Path | None = None
    if retain_source:
        source_path = _place(run, directory, "source", "source.txt")
        if source_path is not None and not is_streaming:
            assert isinstance(stream_source, str)
            source_path.write_text(stream_source, encoding="utf-8")

    if is_streaming:
        assert not isinstance(stream_source, str)
        teed = _tee_source(stream_source, source_path if retain_source else None, source_chars)
        unit_stream = textlib.iter_chunks(teed, chunk_limit)
        if clip is not None and clip[0] == "chars":
            unit_stream = textlib.clip_chars(unit_stream, int(clip[1]))
        parts_iter = textlib.iter_ramp(unit_stream, first_limit, chunk_limit)

    audio_path = _place(run, directory, "audio", audio.audio_filename(audio_format))
    speech_path = _place(run, directory, "speech", "speech.txt")
    script_path = _place(run, directory, "script", "script.json") if directory is not None else None
    timeline_path = (
        _place(run, directory, "timeline", "timeline.jsonl") if directory is not None else None
    )

    player = None
    spoken: list[str] = []
    results: list[prep.Preparation] = []
    segments: list[script.Segment] = []
    timeline_writer = script.TimelineWriter(timeline_path)
    frames_written = 0
    clip_hit = False
    model_id = str(identity.get("model", adapter.route))
    model_revision = model_id.partition("@")[2]
    voice_name = str(identity.get("voice", speech_config["gen_voice"]))
    lang_code = str(identity.get("lang", speech_config["gen_lang"]))
    gen_speed = float(identity.get("gen_speed", speech_config["gen_speed"]))
    gen_device = str(speech_config["gen_device"])
    style_text = str(speech_config.get("style", ""))
    render_params = adapter.render_params()
    outcome = "complete"
    telemetry_error: BaseException | None = None
    prep_emitted = False
    synth_emitted = False
    first_audio_emitted = False
    playing_emitted = False
    extra_secrets: list[str] = []
    cred_obj = getattr(adapter, "credential", None)
    if cred_obj is not None and getattr(cred_obj, "secret", None):
        extra_secrets.append(str(cred_obj.secret))
    for decision in prep_policies.values():
        if decision.api_key:
            extra_secrets.append(str(decision.api_key))
    try:
        caller_cancel.register_closer(run_cancel.cancel)
        with ExitStack() as stack:
            stack.callback(caller_cancel.unregister_closer, run_cancel.cancel)
            stack.callback(timeline_writer.close)
            run.phase("speaking")
            speech_file = None
            if speech_path is not None:
                speech_file = stack.enter_context(speech_path.open("w", encoding="utf-8"))
            prep_api_keys = {
                name: decision.api_key
                for name, decision in prep_policies.items()
                if decision.api_key is not None
            }
            prep_tiers = {
                name: decision.declared_tier for name, decision in prep_policies.items()
            }

            def _prep_budget_hook(backend_name: str, chars: int):
                tier = prep_tiers.get(backend_name, "unknown")
                est = prep.estimate_prep_usd(backend_name, chars, declared_tier=tier)
                reserved = cost_guard.reserve_prep_chunk(est)
                return lambda actual: cost_guard.settle_prep_chunk(reserved, actual)

            prepared_stream = _prepared(
                configuration,
                parts_iter,
                api_keys=prep_api_keys or None,
                declared_tiers=prep_tiers or None,
                budget_hook=_prep_budget_hook,
                prep_targets=prep_targets,
            )
            stack.callback(prepared_stream.close)
            if speech_file is not None:
                stack.callback(lambda: speech_file.write("\n") if any(spoken) else None)
            # Started before the first chunk exists so its own startup overlaps
            # preparation rather than delaying the first audible sample.
            if pcm_fd is not None and should_play:
                player = audio.FdPlayer(pcm_fd, sample_rate=sample_rate)
            else:
                player_opts = playback(speech_config)
                catalog_json: Path | None = None
                if should_play:
                    try:
                        catalog_json = playback_mod.write_ui_snapshot(configuration)
                    except OSError:
                        catalog_json = None
                player_opts.update(
                    sample_rate=sample_rate,
                    route=adapter.route,
                    setup=str(configuration.get("routing", {}).get("setup", "")),
                    run_path=directory,
                    timeline_path=timeline_path,
                    catalog_json=catalog_json,
                )
                player = audio.Player(**player_opts) if should_play else None
            if player is not None:
                stack.callback(player.close)
                player_status = getattr(player, "status_emitter", None)
                if player_status is not None:
                    status = (
                        status_mod.MultiStatusEmitter(status, player_status)
                        if status is not None
                        else player_status
                    )
            sink = audio.open_sink(
                audio_path,
                audio_format,
                int(artifact_config["opus_bitrate"]),
                sample_rate,
            )
            if sink is not None:
                stack.callback(sink.close)

            horizon_seconds = float(speech_config.get("horizon_seconds", 90.0))

            def _wait_synthesis_horizon() -> None:
                if (
                    player is None
                    or spec.is_local
                    or horizon_seconds <= 0.0
                    or run_cancel.is_cancelled
                ):
                    return
                playhead_fn = getattr(player, "playhead_seconds", None)
                if not callable(playhead_fn):
                    return
                while not run_cancel.is_cancelled and not player.stopped:
                    synthesized = _seconds(frames_written, sample_rate)
                    playhead = playhead_fn()
                    if playhead is None or (synthesized - playhead) <= horizon_seconds:
                        return
                    time.sleep(0.1)

            prepared_iter = iter(prepared_stream)
            use_lookahead = not spec.is_local and not is_streaming
            lookahead_pool = (
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="fari-synth-ahead")
                if use_lookahead
                else None
            )
            completed_loop = False
            if lookahead_pool is not None:
                # Register non-blocking pool shutdown first and conditional cancel
                # second so LIFO exit on errors cancels any in-flight HTTP socket
                # BEFORE releasing the pool without blocking on slow reads.
                stack.callback(lookahead_pool.shutdown, wait=False, cancel_futures=True)
                stack.callback(lambda: None if completed_loop else run_cancel.cancel())

            def _make_segment(idx: int, prep_item: prep.Preparation) -> tuple[script.Segment, SynthesisRequest]:
                span = spans[idx - 1] if idx - 1 < len(spans) else None
                seg = script.Segment(
                    id=f"seg-{idx:04d}",
                    render_key=script.render_key(
                        route=adapter.route,
                        model=model_id,
                        model_revision=model_revision,
                        sample_rate=sample_rate,
                        lang=lang_code,
                        voice_spec=voice_name,
                        render_params=render_params,
                        style=style_text,
                        cues=(),
                        text=prep_item.text,
                    ),
                    text=prep_item.text,
                    speaker="narrator",
                    lang=lang_code,
                    style=style_text,
                    cues=(),
                    kind=script.DEFAULT_KIND,
                    source_span=span,
                )
                req = SynthesisRequest(
                    segments=(seg,),
                    voice=voice_name,
                    lang=lang_code,
                    speed=gen_speed,
                    device=gen_device,
                    style=style_text,
                )
                return seg, req

            pending_next: tuple[int, prep.Preparation, script.Segment, Future[tuple[list[bytes], float | None]]] | None = None
            index = 0
            try:
                while True:
                    if run_cancel.is_cancelled:
                        break
                    if pending_next is not None:
                        index, prepared, segment, future = pending_next
                        pending_next = None
                    else:
                        if status is not None and not prep_emitted and prep_backend != "none":
                            prep_emitted = True
                            status.emit("prepping", route=adapter.route, prep_backend=prep_backend)
                        try:
                            prepared = next(prepared_iter)
                        except StopIteration:
                            break
                        index += 1
                        future = None
                        segment, request = _make_segment(index, prepared)

                    if timings.first_prepared is None:
                        timings.first_prepared = timings.mark()
                        if warming is not None and not warming.result():
                            adapter.use_daemon = False
                    results.append(prepared)
                    text = prepared.text.strip()
                    if text and speech_file is not None:
                        speech_file.write(("\n\n" if any(spoken) else "") + text)
                        speech_file.flush()
                    spoken.append(text)

                    segments.append(segment)
                    if script_path is not None:
                        script.write_script(script_path, segments)

                    start_sample = frames_written // SAMPLE_WIDTH
                    if status is not None and text:
                        # The player shows what is actually spoken (post-prep) and lights the
                        # passage under the playhead, so each chunk carries its first sample.
                        status.emit(
                            "text",
                            index=index,
                            start_sample=start_sample,
                            sample_rate=sample_rate,
                            text=text[:TEXT_EVENT_CHARS],
                            title=prepared.title if index == 1 else None,
                        )
                    chunk_cost: float | None = None
                    chunk_cost_recorded = False
                    if future is not None:
                        try:
                            prefetched_frames, chunk_cost = future.result()
                        except InterruptedError:
                            if run_cancel.is_cancelled:
                                break
                            raise
                        prefetched_seconds = (
                            sum(len(f) for f in prefetched_frames) // SAMPLE_WIDTH
                        ) / sample_rate
                        if chunk_cost is not None:
                            cost_guard.record_actual(float(chunk_cost))
                        elif adapter.cost_basis() == "metered":
                            cost_guard.record_actual(
                                spec.actual_usd(
                                    chars=len(segment.text), audio_seconds=prefetched_seconds
                                )
                            )
                        chunk_cost_recorded = True
                        frame_iter: Iterable[bytes] = prefetched_frames
                        frame_ctx = None
                    else:
                        _wait_synthesis_horizon()
                        if run_cancel.is_cancelled or (player is not None and player.stopped):
                            break
                        cost_guard.check_before_chunk(len(segment.text))
                        if status is not None and not synth_emitted:
                            synth_emitted = True
                            status.emit("synthesizing", route=adapter.route, prep_backend=prep_backend)
                        frame_ctx = adapter.frames(request, run_cancel)
                        frame_iter = ()

                    def _emit_frames(stream_frames: Iterable[bytes]) -> None:
                        nonlocal frames_written, clip_hit, first_audio_emitted, playing_emitted
                        for frame in stream_frames:
                            if max_audio_bytes is not None:
                                remaining_bytes = max_audio_bytes - frames_written
                                if remaining_bytes <= 0:
                                    clip_hit = True
                                    run_cancel.cancel()
                                    break
                                if len(frame) >= remaining_bytes:
                                    frame = frame[: remaining_bytes - (remaining_bytes % SAMPLE_WIDTH)]
                                    clip_hit = True
                            if frame:
                                if timings.first_audio is None:
                                    timings.first_audio = timings.mark()
                                    if status is not None and not first_audio_emitted:
                                        first_audio_emitted = True
                                        status.emit(
                                            "first_audio",
                                            route=adapter.route,
                                            first_audio_seconds=round(timings.first_audio, 3),
                                        )
                                frames_written += len(frame)
                                if player is not None:
                                    player.write(frame)
                                    if status is not None and not playing_emitted and not player.stopped:
                                        playing_emitted = True
                                        status.emit(
                                            "playing",
                                            route=adapter.route,
                                            sample_rate=sample_rate,
                                        )
                                if sink is not None:
                                    sink.write(frame)
                            if clip_hit:
                                run_cancel.cancel()
                                break
                            if player is not None and player.stopped:
                                run_cancel.cancel()
                                break
                            if run_cancel.is_cancelled:
                                break

                    def _maybe_prefetch_next() -> None:
                        nonlocal pending_next
                        if (
                            lookahead_pool is None
                            or pending_next is not None
                            or clip_hit
                            or run_cancel.is_cancelled
                            or (player is not None and player.stopped)
                        ):
                            return
                        _wait_synthesis_horizon()
                        if run_cancel.is_cancelled or (player is not None and player.stopped):
                            return
                        try:
                            nxt_prep = next(prepared_iter)
                        except StopIteration:
                            return
                        nxt_index = index + 1
                        nxt_seg, nxt_req = _make_segment(nxt_index, nxt_prep)
                        cost_guard.check_before_chunk(len(nxt_seg.text))
                        nxt_future = lookahead_pool.submit(_fetch_cloud_chunk, adapter, nxt_req, run_cancel)
                        pending_next = (nxt_index, nxt_prep, nxt_seg, nxt_future)

                    deferred_prefetch_error: BaseException | None = None
                    if frame_ctx is not None:
                        try:
                            with frame_ctx as stream:
                                _emit_frames(stream)
                        except InterruptedError:
                            if not run_cancel.is_cancelled:
                                raise
                        chunk_cost = getattr(adapter, "last_cost_usd", None)
                    else:
                        try:
                            _maybe_prefetch_next()
                        except (policy.CostLimitError, policy.PrepayExhaustedError) as err:
                            # Play the already-fetched, already-paid current chunk first,
                            # then raise the ceiling error before advancing to the next chunk.
                            deferred_prefetch_error = err
                        _emit_frames(frame_iter)

                    end_sample = frames_written // SAMPLE_WIDTH
                    seg_seconds = (end_sample - start_sample) / sample_rate
                    if not chunk_cost_recorded:
                        if chunk_cost is not None:
                            cost_guard.record_actual(float(chunk_cost))
                        elif adapter.cost_basis() == "metered":
                            cost_guard.record_actual(
                                spec.actual_usd(chars=len(segment.text), audio_seconds=seg_seconds)
                            )
                    if not spec.is_local and not clip_hit and not run_cancel.is_cancelled:
                        policy.check_audio_plausibility(
                            segment.text,
                            seg_seconds,
                            spec.chars_per_second,
                        )
                    if end_sample > start_sample:
                        timeline_writer.append(
                            script.TimelineEntry(
                                segment_id=segment.id,
                                render_key=segment.render_key,
                                sample_rate=sample_rate,
                                start_sample=start_sample,
                                end_sample=end_sample,
                                speaker=segment.speaker,
                                kind=segment.kind,
                                source_span=segment.source_span,
                            )
                        )
                    if deferred_prefetch_error is not None:
                        raise deferred_prefetch_error
                    if clip_hit or (player is not None and player.stopped) or run_cancel.is_cancelled:
                        break
                    if frame_ctx is not None:
                        _maybe_prefetch_next()
                completed_loop = True
            finally:
                if pending_next is not None:
                    _, _, p_seg, p_fut = pending_next
                    if p_fut.done() and not p_fut.cancelled() and p_fut.exception() is None:
                        p_frames, p_cost = p_fut.result()
                        if p_cost is not None:
                            cost_guard.record_actual(float(p_cost))
                        elif adapter.cost_basis() == "metered":
                            p_sec = (sum(len(f) for f in p_frames) // SAMPLE_WIDTH) / sample_rate
                            cost_guard.record_actual(
                                spec.actual_usd(chars=len(p_seg.text), audio_seconds=p_sec)
                            )
        if not clip_hit and ((player is not None and player.stopped) or run_cancel.is_cancelled):
            outcome = "stopped"
    except KeyboardInterrupt as error:
        outcome = "interrupted"
        telemetry_error = error
        run_cancel.cancel()
        run.phase("interrupted", audio_seconds=_seconds(frames_written, sample_rate))
        raise
    except BaseException as error:
        outcome = "failed"
        telemetry_error = error
        run_cancel.cancel()
        run.fail(error)
        raise
    finally:
        close_adapter = getattr(adapter, "close", None)
        if callable(close_adapter):
            try:
                close_adapter()
            except Exception:
                pass
        run_id = run.manifest.get("id") if isinstance(run, artifacts.Run) else None
        seconds_so_far = _seconds(frames_written, sample_rate)
        key_fp_fn = getattr(adapter, "key_fingerprint", None)
        receipt = usage.Receipt(
            stage="synth",
            route=adapter.route,
            model=model_id,
            key_fingerprint=key_fp_fn() if callable(key_fp_fn) else None,
            declared_tier=adapter.declared_tier(),
            privacy_claims=adapter.privacy_claims(),
            policy_satisfied=synth_policy_label,
            cost_basis=adapter.cost_basis(),
            estimated_units={"chars": source_chars[0]},
            actual_units={
                "chars": sum(len(s.text) for s in segments),
                "audio_seconds": round(seconds_so_far, 3),
            },
            estimated_usd=round(cost_guard.estimated_synth_usd, 6),
            actual_usd=round(cost_guard.actual_synth_usd, 6),
            run_id=run_id,
            ephemeral=directory is None,
            outcome=outcome,
        )
        try:
            usage.record(receipt)
        except OSError as ledger_error:
            if adapter.cost_basis() == "metered":
                if outcome in {"complete", "stopped"}:
                    raise
            else:
                notices.append(f"could not record usage receipt: {ledger_error}")
        _record_prep_receipts(
            results,
            run_id=run_id,
            ephemeral=directory is None,
            outcome=outcome,
            notices=notices,
            prep_policies=prep_policies,
        )
        if telemetry_error is not None:
            timings.completed = timings.mark()
            t_outcome, t_exit, t_cls, t_msg = _classify_error(telemetry_error, adapter.route)
            if status is not None:
                event_name = "refused" if t_outcome == "refused" else "failed"
                status.emit(
                    event_name,
                    route=adapter.route,
                    prep_backend=prep_backend,
                    run_id=run_id,
                    error_class=t_cls,
                    reason=t_msg,
                    message=t_msg,
                )
            err_prep_entry, err_prep_fb = _summarize_prep_outcome(results)
            if not err_prep_entry and prep_targets is not None:
                err_prep_entry = prep_targets[0].entry_id
            _safe_record_telemetry(
                surface=surface,
                route=adapter.route,
                prep_backend=prep_backend,
                outcome=t_outcome,
                exit_code=t_exit,
                run_id=run_id,
                stage_timings=timings.report(),
                error_class=t_cls,
                error_message=t_msg,
                prep_entry=err_prep_entry,
                prep_fallback_used=err_prep_fb,
                extra_secrets=tuple(extra_secrets),
            )
            try:
                setattr(telemetry_error, "_fari_telemetry_recorded", True)
            except Exception:
                pass
    if warming is not None and adapter.source == "oneshot":
        notices.append(
            "the synthesis daemon was unavailable. Using a fresh process can delay speech. "
            "Check `fari daemon status` for the log location."
        )
    speech = "\n\n".join(part for part in spoken if part) + "\n"
    stopped = outcome == "stopped"
    timings.completed = timings.mark()
    seconds = _seconds(frames_written, sample_rate)
    run_id = run.manifest.get("id") if isinstance(run, artifacts.Run) else None
    if isinstance(run, artifacts.Run) and run.manifest["settings"].get("chunks") is None:
        run.manifest["settings"]["chunks"] = len(segments)
    run_prep_entry, run_prep_fallback_used = _summarize_prep_outcome(results)
    run.phase(
        "stopped" if stopped else "complete",
        completed_at=datetime.now(UTC).isoformat(),
        timings=timings.report(),
        audio_seconds=round(seconds, 3),
        synthesis=adapter.source,
        preparation=preparation_report(results),
        prep_entry=run_prep_entry,
        prep_fallback_used=run_prep_fallback_used,
    )
    result = Result(
        speech=speech,
        run_path=directory,
        timings=timings,
        synth_source=adapter.source,
        preparations=results,
        audio_seconds=seconds,
        notices=notices,
        stopped=stopped,
        segments=segments,
        timeline=list(timeline_writer.entries),
    )
    # Synthesis outruns playback by roughly sevenfold, so the pipeline finishes
    # with most of the audio still unheard. Waiting keeps a foreground command
    # honest about when the speech is over; detaching returns to the caller.
    if player is not None and not stopped and speech_config["wait"]:
        player.wait()
    if status is not None:
        status.emit(
            "complete",
            route=adapter.route,
            prep_backend=prep_backend,
            run_id=run_id,
            audio_seconds=round(seconds, 3),
            stopped=stopped,
        )
    _safe_record_telemetry(
        surface=surface,
        route=adapter.route,
        prep_backend=prep_backend,
        outcome="stopped" if stopped else "complete",
        exit_code=0,
        run_id=run_id,
        stage_timings=timings.report(),
        prep_entry=run_prep_entry,
        prep_fallback_used=run_prep_fallback_used,
        extra_secrets=tuple(extra_secrets),
    )
    return result


def _seconds(frames_written: int, sample_rate: int = SAMPLE_RATE) -> float:
    return frames_written / (sample_rate * SAMPLE_WIDTH)


def _audio(audio_format: str, bitrate: int) -> dict[str, Any]:
    described: dict[str, Any] = {"format": audio_format}
    if audio_format == "opus":
        described["bitrate"] = bitrate
    return described


def playback(speech: dict[str, Any]) -> dict[str, Any]:
    """How to start the player: the command, linger policy, and what the window shows."""
    window = bool(speech["window"])
    linger_raw = speech.get("linger", "600")
    return {
        "command": str(speech["player"]),
        "window": window,
        "cover": audio.cover_path(str(speech["cover"])) if window else None,
        "speed": float(speech["speed"]),
        "linger": playback_mod.parse_linger(linger_raw),
    }


def _settings(configuration: dict[str, Any], chunks: int | None) -> dict[str, Any]:
    return {
        "chunks": chunks,
        "prep": dict(configuration["prep"]),
        "speech": dict(configuration["speech"]),
        "artifacts": dict(configuration["artifacts"]),
    }
