"""Turn text into speech that starts before the text has finished preparing.

The stages — chunking, preparation, synthesis, playback — run concurrently over
a stream of ordered chunks rather than in sequence over the whole document. The
listener waits only for the first chunk; everything after it is produced while
earlier audio is still playing.
"""

from __future__ import annotations

import http.client
import itertools
import shutil
import socket
import ssl
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from . import (
    adapters,
    audio,
    background,
    breaks,
    cache,
    casting,
    catalog,
    config as configlib,
    continuity,
    contract,
    credentials,
    deletion,
    dialects,
    direction,
    errors,
    ids,
    language,
    library,
    packing,
    playback as playback_mod,
    policy,
    prep,
    protocol,
    script,
    status as status_mod,
    steer as steer_mod,
    synth,
    telemetry,
    text as textlib,
    usage,
    validate,
)
from .adapters.contract import Adapter, CancelToken, SynthesisRequest
from .adapters.http_transport import (
    HttpRequestError,
    MissingPermissionError,
    PersistentHttpsClient,
    QuotaExhaustedError,
    RateLimitError,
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
    brief: script.DocumentBrief | None = None
    reading_id: str | None = None
    take_id: str | None = None
    script_id: str | None = None
    cached_segment_ids: frozenset[str] = field(default_factory=frozenset)
    route: str = ""
    root: Path | None = None
    audio_path: Path | None = None
    keep: str = "everything"
    usage_totals: dict[str, Any] = field(
        default_factory=lambda: {
            "synth_usd": 0.0,
            "prep_usd": 0.0,
            "total_usd": 0.0,
            "chars": 0,
        }
    )
    speech_fallbacks: list[dict[str, Any]] = field(default_factory=list)
    caller: str | None = None
    operation_key: str | None = None
    tags: dict[str, str] = field(default_factory=dict)
    request_digest: str | None = None
    replayed: bool = False
    # What changed when the spoken text differs from the source, else None.
    change_summary: str | None = None
    # Tag of the text's language where it is known, else empty.
    language: str = ""

    @property
    def fallbacks(self) -> list[str]:
        return [p.error for p in self.preparations if p.error]

    def speak_result(self) -> dict[str, Any]:
        """Return the ``fari.speak-result/1`` payload for this run."""
        kept_audio = (
            self.audio_path
            if (self.audio_path is not None and self.audio_path.is_file())
            else None
        )
        return contract.build_speak_result(
            reading_id=self.reading_id,
            take_id=self.take_id,
            script_id=self.script_id,
            root=self.root,
            take_path=self.run_path,
            audio_path=kept_audio,
            audio_seconds=self.audio_seconds,
            outcome="stopped" if self.stopped else "complete",
            route=self.route or self.synth_source,
            speech_fallbacks=self.speech_fallbacks,
            prep_fallbacks=self.fallbacks,
            notices=self.notices,
            usage_totals=self.usage_totals,
            cached_segments=len(self.cached_segment_ids),
            keep=self.keep,
            caller=self.caller,
            operation_key=self.operation_key,
            tags=self.tags,
            request_digest=self.request_digest,
            replayed=self.replayed,
            change_summary=self.change_summary,
            language=self.language,
        )

    def report(self) -> dict[str, Any]:
        """The run's outcome, shaped for an embedding program's manifest."""
        return {
            "timings": self.timings.report(),
            "audio_seconds": round(self.audio_seconds, 3),
            "synthesis": self.synth_source,
            "notices": list(self.notices),
            "preparation": preparation_report(self.preparations),
            **script.altered_fields(self.change_summary),
            **({"language": self.language} if self.language else {}),
            "segments": [
                {
                    "id": seg.id,
                    "route": seg.route,
                    **({"cached": True} if seg.id in self.cached_segment_ids else {}),
                }
                for seg in self.segments
            ],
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
        if p.cached:
            entry["cached"] = True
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
    pin: prep.PrepPin | prep.PinGuard | None = None,
    fallback_pin: prep.PrepPin | prep.PinGuard | None = None,
    expression: str = "clean",
    dialect: Callable[[], dialects.DialectProfile] | dialects.DialectProfile | None = None,
    opening_excerpt: str | None = None,
    cancel: CancelToken | None = None,
    cache_read: bool = False,
    cache_write: bool = False,
    cache_max_bytes: int | None = None,
    cache_evict: bool = True,
    on_cache_write: Callable[[], None] | None = None,
    on_cache_notice: Callable[[str], None] | None = None,
    known_brief: script.DocumentBrief | None = None,
):
    prep_config = configuration["prep"]
    primary, fallback, primary_unavail = (
        prep.resolve_prep_targets(configuration) if prep_targets is None else prep_targets
    )
    resolved_pin = primary.pin if pin is None else pin
    resolved_fb_pin = (fallback.pin if fallback is not None else None) if fallback_pin is None else fallback_pin
    extra_opts: dict[str, Any] = {}
    if expression in {"speakers", "directed"}:
        extra_opts["expression"] = expression
        if dialect is not None:
            extra_opts["dialect"] = dialect
        if opening_excerpt:
            extra_opts["opening_excerpt"] = opening_excerpt
        if known_brief is not None:
            extra_opts["known_brief"] = known_brief
    if cancel is not None:
        extra_opts["cancel"] = cancel
    if cache_read:
        extra_opts["cache_read"] = True
    if cache_write:
        extra_opts["cache_write"] = True
    if cache_max_bytes is not None:
        extra_opts["cache_max_bytes"] = cache_max_bytes
    if not cache_evict:
        extra_opts["cache_evict"] = False
    routing_cfg = configuration.get("routing", {})
    extra_opts["zdr"] = bool(routing_cfg.get("zdr", False))
    extra_opts["allow_training"] = (
        str(routing_cfg.get("training", "forbid")).strip().lower() == "allow"
    )
    if on_cache_write is not None:
        extra_opts["on_cache_write"] = on_cache_write
    if on_cache_notice is not None:
        extra_opts["on_cache_notice"] = on_cache_notice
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
        pin=resolved_pin,
        fallback_pin=resolved_fb_pin,
        **extra_opts,
    )


def _place(
    run: library.Take | library.NullTake,
    directory: Path | None,
    name: str,
    filename: str,
) -> Path | None:
    """Register an artifact with the take and return where to write it."""
    run.artifact(name, filename)
    return None if directory is None else directory / filename


def _peek_stream(source: Iterable[str]) -> tuple[str, Iterator[str]]:
    """Consume until the first non-empty piece so empty streams fail upfront."""
    it = iter(source)
    for piece in it:
        if piece and piece.strip():
            return piece, itertools.chain((piece,), it)
    raise ValueError("no text to speak")


# Enough of a paragraph to tell its language by.
_PEEK_CHARS = 300


def _peek_paragraph(source: Iterator[str]) -> tuple[str, Iterator[str]]:
    """Read the first paragraph, which synthesis waits for anyway, and give it back to the stream."""
    pieces: list[str] = []
    seen = ""
    for piece in source:
        pieces.append(piece)
        seen += piece
        if "\n\n" in seen.lstrip() or len(seen) >= _PEEK_CHARS:
            break
    return seen, itertools.chain(pieces, source)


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
    credential_source: str | None = None


def _record_prep_receipts(
    results: list[prep.Preparation],
    *,
    run_id: str | None,
    ephemeral: bool,
    outcome: str,
    notices: list[str],
    prep_policies: dict[str, _PrepBackendPolicy] | None = None,
    keep_logs: bool = True,
) -> None:
    if not keep_logs:
        return
    policies = prep_policies or {}
    grouped: dict[tuple[str, str], dict[str, int]] = {}
    for item in results:
        if item.requested_backend in {"none", "deterministic"}:
            continue
        if item.cached:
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
            else (
                "free"
                if base_cost_basis == "free"
                else ("subscription" if base_cost_basis == "subscription" else "unknown")
            )
        )
        cost_basis = prep.backend_cost_basis(backend, declared_tier=tier)
        est_usd = round(
            prep.estimate_prep_usd(backend, units["input_chars"], declared_tier=tier, model=model),
            6,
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
        cred_source = (
            decision.credential_source
            if (decision is not None and cost_basis in {"metered", "free-tier"})
            else None
        )
        receipt = usage.Receipt(
            stage="prep",
            route=f"prep:{backend}",
            model=model or backend,
            key_fingerprint=fp,
            credential_source=cred_source,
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
        zdr=bool(routing.get("zdr", False)),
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
    *,
    model: str = "",
) -> _PrepBackendPolicy:
    spec = prep.backend_spec(backend)
    declared_tier = (
        "free"
        if spec.cost_basis == "free"
        else ("subscription" if spec.is_subscription_cli else "unknown")
    )
    key_fp: str | None = None
    cred_source: str | None = None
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
            cred_source = cred.source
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
    raw_claims = spec.privacy_claims(declared_tier, model=model)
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
        credential_source=cred_source,
    )


def _change_source(
    source: str,
    change: str,
    configuration: dict[str, Any],
    cost_guard: policy.CostGuard,
    prep_targets: tuple[prep.PrepTarget, prep.PrepTarget | None, str],
    prep_policies: dict[str, _PrepBackendPolicy],
    priv_policy: policy.PrivacyPolicy,
    *,
    cancel: CancelToken | None,
    billed: list[prep.Preparation],
) -> steer_mod.Change:
    """Change the whole text once, under the reading's own spend ceiling and privacy policy."""

    def _budget(backend: str, chars: int, model: str) -> Callable[[float], None]:
        tier = prep_policies[backend].declared_tier
        reserved = cost_guard.reserve_prep_chunk(
            prep.estimate_prep_usd(backend, chars, declared_tier=tier, model=model)
        )
        return lambda actual: cost_guard.settle_prep_chunk(reserved, actual)

    return steer_mod.change_text(
        source,
        change,
        steer_mod.change_targets(prep_targets, len(source)),
        timeout=float(configuration["prep"]["timeout"]),
        api_keys={name: item.api_key for name, item in prep_policies.items() if item.api_key is not None},
        declared_tiers={name: item.declared_tier for name, item in prep_policies.items()},
        budget_hook=_budget,
        cancel=cancel,
        zdr=priv_policy.zdr,
        allow_training=priv_policy.allow_training,
        billed=billed,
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
    if (not primary.backend or primary.backend == "none") and primary_unavail:
        return {}
    if not primary.backend or primary.backend == "none":
        raise ValueError(
            "preparation is enabled, but no prep.backend is configured; "
            "pass --prep-backend NAME or set [prep] backend"
        )
    policies: dict[str, _PrepBackendPolicy] = {}
    if not primary_unavail:
        policies[primary.backend] = _check_single_prep_backend(
            primary.backend,
            configuration,
            priv_policy,
            text_sample,
            today,
            model=primary.model,
        )
    if fallback is not None and fallback.backend not in policies:
        policies[fallback.backend] = _check_single_prep_backend(
            fallback.backend,
            configuration,
            priv_policy,
            text_sample,
            today,
            model=fallback.model,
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


def _cost_limit_status_fields(error: BaseException) -> dict[str, Any]:
    """Extract optional structured cost-limit fields for ``refused`` status events."""
    if not isinstance(error, policy.CostLimitError):
        return {}
    out: dict[str, Any] = {}
    for key in (
        "estimated_synth_usd",
        "estimated_prep_usd",
        "estimated_total_usd",
        "required_ceiling_usd",
        "max_cost_usd",
        "retry_headroom",
    ):
        val = getattr(error, key, None)
        if val is not None:
            out[key] = val
    return out


def _classify_error(
    error: BaseException,
    route: str | None = None,
) -> tuple[str, int, str, str]:
    """Return ``(outcome, exit_code, error_class, one_line_message)`` for telemetry & status."""
    err_class = type(error).__name__
    fari_err = errors.from_exception(error, route=route)
    if isinstance(error, KeyboardInterrupt):
        return "interrupted", fari_err.exit_code, err_class, "interrupted"
    if isinstance(error, (policy.PolicyError, policy.CostLimitError, policy.PrepayExhaustedError)):
        return "refused", fari_err.exit_code, err_class, fari_err.message
    if isinstance(error, (HttpRequestError, RateLimitError, QuotaExhaustedError)):
        return "failed", fari_err.exit_code, err_class, fari_err.message
    if isinstance(error, (protocol.SynthesisError, policy.PlausibilityError)):
        return "failed", fari_err.exit_code, err_class, fari_err.message
    if isinstance(error, (OSError, ValueError)):
        return "failed", fari_err.exit_code, err_class, fari_err.message
    return "failed", fari_err.exit_code, err_class, fari_err.message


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
    prep_cached: bool = False,
    speech_max_in_flight: int | None = None,
    speech_peak_in_flight: int | None = None,
    speech_rate_limit_shrinks: int | None = None,
    extra_secrets: tuple[str, ...] = (),
    keep_logs: bool = True,
) -> None:
    if not keep_logs:
        return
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
                prep_cached=prep_cached,
                speech_max_in_flight=speech_max_in_flight,
                speech_peak_in_flight=speech_peak_in_flight,
                speech_rate_limit_shrinks=speech_rate_limit_shrinks,
            ),
            extra_secrets=extra_secrets,
        )
    except OSError:
        pass


def _telemetry_prep_state(
    results: list[prep.Preparation],
    requested_prep: str,
) -> tuple[str, bool]:
    """Return ``(prep_backend_label, prep_cached_flag)`` for run telemetry."""
    if not results:
        return requested_prep, False
    any_cached = any(r.cached for r in results)
    all_cached = all(r.cached for r in results)
    if all_cached:
        return "cached", True
    return requested_prep, any_cached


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


def _availability_failure_reason(error: BaseException) -> str | None:
    """Return a short reason if ``error`` is a speech availability failure, else ``None``.

    Policy refusals (privacy, ZDR, training, cost preflight), cancellation,
    client request errors (HTTP 400), and plausibility failures never fall back.
    """
    if isinstance(error, (KeyboardInterrupt, InterruptedError)):
        return None
    if isinstance(
        error,
        (
            policy.PolicyError,
            policy.CostLimitError,
            policy.PrepayExhaustedError,
            policy.PlausibilityError,
        ),
    ):
        return None
    if isinstance(error, credentials.MissingCredentialError):
        return "no API key configured"
    if isinstance(error, QuotaExhaustedError):
        return "quota exhausted"
    if isinstance(error, RateLimitError):
        return "rate limited"
    if isinstance(error, MissingPermissionError):
        return f"missing key permission ({error.permission})"
    if isinstance(error, HttpRequestError):
        if error.status in (401, 403):
            return f"rejected API key (HTTP {error.status})"
        if error.status == 400:
            lower = (error.reason or str(error)).lower()
            if (
                "api key not valid" in lower
                or "api_key_invalid" in lower
                or "invalid api key" in lower
            ):
                return "rejected API key (HTTP 400)"
        if error.status in (404, 410):
            return f"provider route unavailable (HTTP {error.status})"
        if error.status == 408:
            return "request timed out (HTTP 408)"
        if 500 <= error.status < 600:
            return f"provider error (HTTP {error.status})"
        return None
    if isinstance(error, TimeoutError):
        return "request timed out"
    if isinstance(
        error,
        (
            ConnectionError,
            http.client.HTTPException,
            ssl.SSLError,
            socket.gaierror,
            socket.herror,
        ),
    ):
        return "network error"
    if isinstance(error, OSError) and not isinstance(
        error,
        (FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError),
    ):
        return "network error"
    return None


def _fallback_notice(to_route: str, reason: str) -> str:
    return f"Continuing on {to_route}: {reason}"


def _route_short_name(route_id: str, spec: catalog.RouteSpec | None = None) -> str:
    """Return a concise route name matching the playback notice formatter."""
    if route_id == adapters.LOCAL_ROUTE:
        return "Kokoro"
    display = ""
    if spec is not None:
        display_fn = getattr(playback_mod, "_route_display_name", None)
        if callable(display_fn):
            display = str(display_fn(spec) or "").strip()
    if not display:
        display = route_id.split(":", 1)[1] if ":" in route_id else route_id
    if display.startswith("Kokoro"):
        return "Kokoro"
    if ":" in display:
        tail = display.split(":", 1)[1]
        if tail:
            return tail
    if len(display) > 4 and display.endswith(" TTS"):
        return display[:-4]
    return display or route_id


def _notice_short_reason(reason: str) -> str:
    """Return a concise cause-first label for narrow playback pill notices."""
    cleaned = " ".join(str(reason or "").split())
    if not cleaned:
        return "Voice failed"
    low = cleaned.lower()
    if "cost ceiling" in low or "cost limit" in low:
        return "Cost limit"
    if "rejected api key" in low:
        return "Key rejected"
    if "missing api key" in low or "no api key" in low or "missing key permission" in low:
        return "Key missing"
    if "quota" in low:
        return "Quota hit"
    if "rate limit" in low:
        return "Rate limited"
    if "timed out" in low or "timeout" in low:
        return "Timed out"
    if "network error" in low:
        return "Network error"
    if "provider error" in low or "unavailable" in low:
        return "Voice failed"
    head = cleaned.split("(", 1)[0].strip()
    if not head:
        return "Voice failed"
    return head[0].upper() + head[1:]


def _midstream_fallback_notice(to_route: str, spec: catalog.RouteSpec | None = None) -> str:
    return f"Voice failed mid-sentence, repeating on {_route_short_name(to_route, spec)}"


def _midstream_fallback_short_notice(
    to_route: str,
    reason: str,
    spec: catalog.RouteSpec | None = None,
) -> str:
    return f"{_notice_short_reason(reason)}, repeating on {_route_short_name(to_route, spec)}"


def _safe_record_fallback_telemetry(
    *,
    surface: str,
    from_route: str,
    to_route: str,
    reason: str,
    chunk_index: int,
    prep_backend: str,
    run_id: str | None = None,
    extra_secrets: tuple[str, ...] = (),
    keep_logs: bool = True,
) -> None:
    if not keep_logs:
        return
    try:
        telemetry.record(
            telemetry.SpeechFallbackEvent(
                surface=surface,
                from_route=from_route,
                to_route=to_route,
                reason=reason,
                chunk_index=chunk_index,
                prep_backend=prep_backend,
                run_id=run_id,
            ),
            extra_secrets=extra_secrets,
        )
    except OSError:
        pass


@dataclass
class _RouteState:
    route: str
    adapter: Adapter
    spec: catalog.RouteSpec
    cost_guard: policy.CostGuard
    policy_label: str
    identity: dict[str, Any]
    model_id: str
    model_revision: str
    voice_name: str
    lang_code: str
    gen_speed: float
    render_params: dict[str, Any]
    # Variety may still replace the voice before the first segment is built.
    narrator_open: bool = False
    chunks_rendered: int = 0
    chars_rendered: int = 0
    audio_bytes_rendered: int = 0
    chunks_cached: int = 0
    chars_cached: int = 0


def _route_cfg(base_cfg: dict[str, Any], route_id: str) -> dict[str, Any]:
    copied = deepcopy(base_cfg)
    copied["speech"]["route"] = route_id
    return copied


def _is_local_route_id(
    route_id: str,
    route_catalog: dict[str, catalog.RouteSpec],
) -> bool:
    if route_id == adapters.LOCAL_ROUTE or route_id in adapters.FIXTURE_ROUTES:
        return True
    spec = route_catalog.get(route_id)
    return spec is not None and spec.is_local


def _build_fallback_candidates(
    primary_route: str,
    speech_cfg: dict[str, Any],
    route_catalog: dict[str, catalog.RouteSpec],
) -> list[str]:
    """Return ordered fallback route ids after ``primary_route``.

    Local primary routes never fall back to cloud routes.
    """
    if _is_local_route_id(primary_route, route_catalog):
        return []
    candidates: list[str] = []
    cloud_fb = str(speech_cfg.get("fallback_route", "") or "").strip()
    if cloud_fb and cloud_fb != primary_route:
        candidates.append(cloud_fb)
    if bool(speech_cfg.get("local_fallback", True)):
        if adapters.LOCAL_ROUTE != primary_route and adapters.LOCAL_ROUTE not in candidates:
            candidates.append(adapters.LOCAL_ROUTE)
    return candidates


def _close_adapter_quietly(adapter: Adapter | None) -> None:
    if adapter is None:
        return
    close_fn = getattr(adapter, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _prepare_route_state(
    route_id: str,
    configuration: dict[str, Any],
    *,
    priv_policy: policy.PrivacyPolicy,
    opening: str,
    now_date: date,
    max_cost_usd: float,
    est_chars: int,
    extra_usd: float,
    loaded_catalog: dict[str, catalog.RouteSpec],
    use_explicit_catalog: bool,
    clip: tuple[str, float] | None = None,
    verify_live_zdr: bool = False,
    existing_adapter: Adapter | None = None,
) -> tuple[_RouteState, list[str]]:
    """Resolve, privacy-check, and cost-preflight one synthesis route."""
    cand_cfg = _route_cfg(configuration, route_id)
    route_notices: list[str] = []
    narrator_open = False
    if route_id in loaded_catalog:
        narrator_open = casting.variety_mode(cand_cfg["speech"]) != "off" and not (
            casting.narrator_is_chosen(
                loaded_catalog[route_id], cand_cfg["speech"], cand_cfg.get("cast")
            )
        )
    text_language = language.foreign(cand_cfg["speech"])
    if text_language and route_id in loaded_catalog:
        target_spec = loaded_catalog[route_id]
        python = str(cand_cfg.get("daemon", {}).get("python", ""))
        if not casting.speaks(
            target_spec, text_language, casting.available_roster(target_spec, daemon_python=python)
        ):
            raise policy.PolicyError(
                casting.language_refusal(target_spec, text_language, routes=loaded_catalog)
            )
        if route_id != adapters.LOCAL_ROUTE:
            # Only the local synthesizer reads its own codes; elsewhere this one times the words.
            cand_cfg["speech"]["gen_lang"] = text_language
    if existing_adapter is None and route_id in loaded_catalog:
        cand_spec = loaded_catalog[route_id]
        cand_speech = cand_cfg["speech"]
        scene_accent = casting.scene_accent(cand_speech, cand_spec)
        voices_map = cand_speech.get("voices")
        chosen_voice, origin = catalog.saved_voice(cand_spec, cand_speech)
        family = casting.route_family(cand_spec)
        family_entry = str((voices_map or {}).get(family) or "").strip()
        if family_entry and not chosen_voice:
            route_notices.append(
                f"voice {family_entry} saved for {casting.family_label(family)} "
                f"is not available on {route_id}"
            )
        gender = str(cand_speech.get("voice_gender") or "")
        avoided = casting.avoided_voices(cand_speech, family)
        asked = catalog.asked_voice(cand_spec, cand_speech) if text_language else ""
        if (
            scene_accent
            or gender
            or avoided
            or text_language
            or casting.cast_entry_for(cand_cfg.get("cast"), "narrator")
        ):
            picked_voice, pick_notices = casting.select_narrator_voice(
                cand_spec,
                accent=scene_accent,
                gender=gender,
                avoided=avoided,
                explicit_voice=asked or (chosen_voice if origin == "route" else ""),
                family_voice=chosen_voice if origin == "family" else "",
                configured_voice=catalog.resolve_route_voice(cand_spec, cand_speech),
                cast_cfg=cand_cfg.get("cast"),
                daemon_python=str(cand_cfg.get("daemon", {}).get("python", "")),
                text_language=text_language,
            )
            if casting.variety_mode(cand_speech) != "any":
                route_notices.extend(pick_notices)
            if picked_voice:
                updated_voices = dict(voices_map) if isinstance(voices_map, dict) else {}
                updated_voices[route_id] = picked_voice
                cand_speech["voices"] = updated_voices
                cand_speech["gen_voice"] = picked_voice
                if cand_spec.route == adapters.LOCAL_ROUTE:
                    cand_speech["gen_lang"] = casting.kokoro_lang_for_voice(
                        picked_voice, str(cand_speech.get("gen_lang", "a"))
                    )
    if existing_adapter is not None:
        adapter = existing_adapter
    elif use_explicit_catalog:
        adapter = adapters.resolve(
            cand_cfg, kokoro_builder=synth.build, route_catalog=loaded_catalog
        )
    else:
        adapter = adapters.resolve(cand_cfg, kokoro_builder=synth.build)
    try:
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
        if verify_live_zdr:
            zdr_fn = getattr(adapter, "verify_live_zdr", None)
            if callable(zdr_fn):
                zdr_fn()

        route_est_chars = est_chars
        if clip is not None and clip[0] == "chars":
            route_est_chars = min(route_est_chars, int(clip[1]))
        elif clip is not None and clip[0] == "seconds":
            route_est_chars = min(
                route_est_chars, max(1, int(round(clip[1] * spec.chars_per_second)))
            )
        cost_guard = policy.CostGuard(
            route=spec,
            max_cost_usd=max_cost_usd,
            known_balance_usd=known_balance,
            today=now_date,
            free_tier=adapter.cost_basis() == "free-tier",
        )
        cost_guard.check_preflight(route_est_chars, extra_usd=extra_usd)

        identity = adapter.identity()
        speech_cfg = cand_cfg["speech"]
        model_id = str(identity.get("model", adapter.route))
        state = _RouteState(
            route=adapter.route,
            adapter=adapter,
            spec=spec,
            cost_guard=cost_guard,
            policy_label=synth_policy_label,
            identity=identity,
            model_id=model_id,
            model_revision=model_id.partition("@")[2],
            voice_name=str(identity.get("voice", speech_cfg["gen_voice"])),
            lang_code=str(identity.get("lang", speech_cfg["gen_lang"])),
            gen_speed=float(identity.get("gen_speed", speech_cfg["gen_speed"])),
            render_params=adapter.render_params(),
            narrator_open=narrator_open,
        )
        if text_language and not narrator_open:
            mismatch = casting.language_mismatch(spec, text_language, state.voice_name)
            if mismatch:
                route_notices.append(mismatch)
        if spec.promo_expired(now_date) and spec.promotion is not None:
            route_notices.append(
                f"promotion for {spec.route} ended {spec.promotion.last_day.isoformat()}; "
                "using standard pricing without changing route or voice"
            )
        if tier_warning and not spec.is_local:
            route_notices.append(tier_warning)
        return state, route_notices
    except BaseException:
        if existing_adapter is None:
            _close_adapter_quietly(adapter)
        raise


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
    root: Path | str | None = None,
    keep: str | None = None,
    kind: str = "speak",
    reading: library.Reading | None = None,
    existing_take: library.Take | None = None,
    caller: str | None = None,
    operation_key: str | None = None,
    tags: dict[str, str] | None = None,
    request_digest: str | None = None,
    no_pack: bool | None = None,
    lossless: bool | None = None,
    interactive: bool = False,
    steer: str | steer_mod.SteerPlan | None = None,
    plan: ScriptPlan | None = None,
    attach: Callable[[library.Reading], Sequence[str]] | None = None,
    notices: Sequence[str] = (),
) -> Result:
    """Speak ``source_text`` (string or stream), returning once synthesis completes.

    ``interactive`` marks a reading someone asked to hear, which draws a voice
    for the text unless the settings say otherwise.

    ``destination`` lets an embedding program own the output directory: files
    are written there and reported back, and no library record is created. Such
    a caller often already keeps the input under a name of its own, and clears
    ``retain_source`` rather than storing the same text twice.

    ``steer`` is one free-form instruction. Its delivery applies to this reading
    only, and a request to change the content runs once over the whole text first.

    ``attach`` adds files to a newly kept reading and returns what to tell the
    listener about it. ``notices`` are told with the reading's own.
    """
    timings = Timings(started=time.monotonic())
    resolved_surface = telemetry.infer_surface(source, surface)
    resolved_cfg = deepcopy(configuration)
    keep_logs = bool(resolved_cfg.get("logs", {}).get("keep", True))
    requested_route = str(resolved_cfg.get("speech", {}).get("route", "local:kokoro") or "local:kokoro")
    requested_prep = _requested_prep_label(resolved_cfg)
    pcm_fd_handed_off = False
    lib_root: Path | None = None
    project_lexicon: dict[str, str] = {}
    project_settings: dict[str, Any] = {}
    resolved_keep = str(resolved_cfg.get("library", {}).get("keep", "everything"))
    resolved_lossless = False
    resolved_no_pack = bool(no_pack) if no_pack is not None else False
    steer_plan: steer_mod.SteerPlan | None = None
    changed: steer_mod.Change | None = None
    change_calls: list[prep.Preparation] = []
    prep_policies: dict[str, _PrepBackendPolicy] = {}
    accepted = False

    def _accept(route: str, accept_notices: Sequence[str]) -> None:
        nonlocal accepted
        if status is None or accepted:
            return
        accepted = True
        paced = steer_plan is not None and steer_plan.pace is not None
        status.emit(
            "accepted",
            route=route,
            prep_backend=requested_prep,
            surface=resolved_surface,
            speed=float(resolved_cfg["speech"]["speed"]) if paced else None,
        )
        for message in accept_notices:
            status.emit("notice", route=route, prep_backend=requested_prep, message=message)

    try:
        setup_name = str(resolved_cfg.get("routing", {}).get("setup", "")).strip()
        if setup_name:
            configlib.apply_setup(resolved_cfg, setup_name)
        steer_plan = steer_mod.as_plan(steer)
        if steer_plan is not None:
            steer_mod.apply(resolved_cfg, steer_plan)
        requested_route = str(resolved_cfg.get("speech", {}).get("route", "local:kokoro") or "local:kokoro")
        requested_prep = _requested_prep_label(resolved_cfg)
        keep_logs = bool(resolved_cfg.get("logs", {}).get("keep", True))

        if destination is None:
            if reading is not None:
                lib_root = reading.root
            else:
                lib_root = library.resolve_root(root).path
            project_cast = library.load_project_cast(lib_root)
            if project_cast:
                resolved_cfg["cast"] = library.merge_cast_pins(
                    resolved_cfg.get("cast"), project_cast
                )
            project_lexicon = library.load_project_lexicon(lib_root)
            project_settings = library.load_project_settings(lib_root)
            resolved_keep = library.effective_keep(
                lib_root,
                str(resolved_cfg.get("library", {}).get("keep", "everything")),
                explicit_keep=keep,
            )
            resolved_lossless = library.effective_lossless(
                lib_root,
                explicit_lossless=lossless,
            )
            if no_pack is None and isinstance(project_settings.get("no_pack"), bool):
                resolved_no_pack = project_settings["no_pack"]
        elif keep is not None:
            norm_keep = str(keep).strip().lower()
            if norm_keep not in library.KEEP_LEVELS:
                allowed = ", ".join(library.KEEP_LEVELS)
                raise ValueError(f"keep must be one of {allowed}, not {keep!r}")
            resolved_keep = norm_keep
            resolved_lossless = bool(lossless) if lossless is not None else False

        clip = textlib.parse_clip(str(resolved_cfg["speech"].get("clip", "")))
        now_date = date.today() if today is None else today
        priv_policy = _privacy_policy(resolved_cfg)
        language_sample = ""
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
            language_sample, stream_source = _peek_paragraph(stream_source)

        prep_targets = prep.resolve_prep_targets(resolved_cfg)
        requested_prep = prep_targets[0].backend or "none"
        speech_choices = resolved_cfg["speech"]
        speech_choices["voice_variety"] = casting.variety_mode(speech_choices, interactive=interactive)
        prep_policies = _check_prep_policies(
            resolved_cfg, priv_policy, opening, now_date, prep_targets=prep_targets
        )
        if steer_plan is not None and steer_plan.change:
            if priv_policy.public_preview:
                raise policy.PolicyError("--public-preview cannot be combined with an instruction that changes the text")
            opening = stream_source = steer_mod.collect(stream_source, prep_targets)
        prep_preflight_notices: list[str] = list(notices)
        if steer_plan is not None and steer_plan.notice:
            prep_preflight_notices.append(steer_plan.notice)
        if bool(resolved_cfg.get("prep", {}).get("enabled", False)):
            if prep_targets[0].backend == "none" and prep_targets[2]:
                prep_preflight_notices.append(
                    f"{prep_targets[2]}; falling back to deterministic cleanup"
                )
            for err in prep.prep_config_errors(resolved_cfg):
                if prep_targets[2] and err == prep_targets[2]:
                    continue
                prep_preflight_notices.append(err)

        daemon = resolved_cfg["daemon"]
        use_explicit_catalog = route_catalog is not None
        loaded_catalog = catalog.load_catalog() if route_catalog is None else route_catalog
        max_cost_usd = float(resolved_cfg.get("routing", {}).get("max_cost_usd", 0.25))
        raw_est_chars = len(stream_source) if isinstance(stream_source, str) else len(opening)
        prep_est_chars = raw_est_chars
        if plan is not None:
            raw_est_chars = 0
        if clip is not None and clip[0] == "chars":
            prep_est_chars = min(prep_est_chars, int(clip[1]))
        primary_target, fallback_target, primary_unavail = prep_targets
        active_prep_target = (
            fallback_target
            if (primary_unavail and fallback_target is not None)
            else (None if primary_unavail else primary_target)
        )
        if (
            active_prep_target is not None
            and active_prep_target.backend not in {"", "none"}
            and active_prep_target.backend in prep_policies
        ):
            active_decision = prep_policies[active_prep_target.backend]
            prep_est_usd = prep.estimate_prep_usd(
                active_prep_target.backend,
                prep_est_chars,
                declared_tier=active_decision.declared_tier,
                model=active_prep_target.model,
            )
        else:
            prep_est_usd = 0.0
        if steer_plan is not None and steer_plan.change:
            change_target = steer_mod.change_targets(prep_targets, len(opening))[0]
            prep_est_usd += prep.estimate_prep_usd(
                change_target.backend,
                len(steer_mod.change_input(opening, steer_plan.change)),
                declared_tier=prep_policies[change_target.backend].declared_tier,
                model=change_target.model,
            )

        primary_route = requested_route
        changes_text = steer_plan is not None and bool(steer_plan.change)
        if not changes_text:
            prep_preflight_notices.extend(
                casting.settle_language(
                    resolved_cfg, language_sample or opening, loaded_catalog.get(primary_route)
                )
            )
        fallback_candidates = _build_fallback_candidates(
            primary_route, resolved_cfg["speech"], loaded_catalog
        )
        preflight_switches: list[tuple[str, str, str]] = []
        preflight_notices: list[str] = list(prep_preflight_notices)
        try:
            active_state, route_notices = _prepare_route_state(
                primary_route,
                resolved_cfg,
                priv_policy=priv_policy,
                opening=opening,
                now_date=now_date,
                max_cost_usd=max_cost_usd,
                est_chars=raw_est_chars,
                extra_usd=prep_est_usd,
                loaded_catalog=loaded_catalog,
                use_explicit_catalog=use_explicit_catalog,
                clip=clip,
            )
            preflight_notices.extend(route_notices)
        except BaseException as primary_err:
            avail_reason = _availability_failure_reason(primary_err)
            if avail_reason is None or not fallback_candidates:
                raise
            activated: _RouteState | None = None
            while fallback_candidates:
                cand_route = fallback_candidates.pop(0)
                is_local_cand = _is_local_route_id(cand_route, loaded_catalog)
                try:
                    cand_state, cand_notices = _prepare_route_state(
                        cand_route,
                        resolved_cfg,
                        priv_policy=priv_policy,
                        opening=opening,
                        now_date=now_date,
                        max_cost_usd=max_cost_usd,
                        est_chars=raw_est_chars,
                        extra_usd=prep_est_usd,
                        loaded_catalog=loaded_catalog,
                        use_explicit_catalog=use_explicit_catalog,
                        clip=clip,
                        verify_live_zdr=not is_local_cand,
                    )
                except BaseException:
                    continue
                activated = cand_state
                preflight_notices.extend(cand_notices)
                preflight_switches.append((primary_route, cand_state.route, avail_reason))
                break
            if activated is None:
                raise primary_err
            active_state = activated
        requested_route = active_state.route
        if (
            steer_plan is not None
            and steer_plan.direction
            and not dialects.dialect_for_route(active_state.route, active_state.spec).honors_delivery
        ):
            direction_notice = f'This voice does not follow tone directions, so "{steer_plan.direction}" has no effect.'
            prep_preflight_notices.append(direction_notice)
            preflight_notices.append(direction_notice)
        if steer_plan is not None and steer_plan.change:
            assert isinstance(stream_source, str)
            _accept(active_state.route, prep_preflight_notices)
            if status is not None:
                status.emit("prepping", route=active_state.route, prep_backend=requested_prep)
            try:
                changed = _change_source(
                    stream_source,
                    steer_plan.change,
                    resolved_cfg,
                    active_state.cost_guard,
                    prep_targets,
                    prep_policies,
                    priv_policy,
                    cancel=cancel,
                    billed=change_calls,
                )
                if clip is None and len(changed.text) > raw_est_chars:
                    active_state.cost_guard.check_preflight(
                        len(changed.text), extra_usd=prep_est_usd * len(changed.text) / raw_est_chars
                    )
            except BaseException:
                _close_adapter_quietly(active_state.adapter)
                raise
            if steer_mod.is_same_text(changed):
                changed = None
                preflight_notices.append("The instruction left the text as it was, so it is read unchanged.")
                if status is not None:
                    status.emit("notice", route=active_state.route, message=preflight_notices[-1])
            else:
                stream_source = changed.text
            # What is read decides the language, which the change may have been about.
            language_notices = casting.settle_language(resolved_cfg, stream_source, active_state.spec)
            if language.foreign(resolved_cfg["speech"]):
                previous = active_state
                try:
                    active_state, route_notices = _prepare_route_state(
                        previous.route,
                        resolved_cfg,
                        priv_policy=priv_policy,
                        opening=stream_source,
                        now_date=now_date,
                        max_cost_usd=max_cost_usd,
                        est_chars=0,
                        extra_usd=0.0,
                        loaded_catalog=loaded_catalog,
                        use_explicit_catalog=use_explicit_catalog,
                        clip=clip,
                    )
                finally:
                    _close_adapter_quietly(previous.adapter)
                # The change is already paid for out of this guard.
                active_state.cost_guard = previous.cost_guard
                for message in [*language_notices, *(n for n in route_notices if n not in preflight_notices)]:
                    preflight_notices.append(message)
                    if status is not None:
                        status.emit("notice", route=active_state.route, message=message)
    except BaseException as error:
        _record_prep_receipts(
            change_calls,
            run_id=str(existing_take.id) if existing_take is not None else None,
            ephemeral=existing_take is None,
            outcome="failed",
            notices=[],
            prep_policies=prep_policies,
            keep_logs=keep_logs,
        )
        if existing_take is not None and existing_take.manifest.get("phase") in library.LIVE_PHASES:
            if isinstance(error, KeyboardInterrupt):
                existing_take.phase("interrupted")
            else:
                existing_take.fail(error)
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
                **_cost_limit_status_fields(error),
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
            keep_logs=keep_logs,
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

    _accept(active_state.route, prep_preflight_notices)

    caller_cancel = cancel or CancelToken()
    preconnect_cancel = CancelToken()
    caller_cancel.register_closer(preconnect_cancel.cancel)
    preconnect_tasks = [] if plan is not None else _build_preconnect_tasks(
        active_state,
        prep_targets,
        prep_timeout=float(resolved_cfg["prep"]["timeout"]),
        cancel=preconnect_cancel,
    )

    # Start before chunking and file setup. Local daemon routes pre-warm the
    # resident synthesizer; cloud routes and HTTP prep backends pre-open their
    # host connections concurrently so the first requests reuse them.
    pcm_fd_handed_off = True
    preconnect_pool: ThreadPoolExecutor | None = None
    try:
        if preconnect_tasks:
            preconnect_pool = ThreadPoolExecutor(
                max_workers=len(preconnect_tasks),
                thread_name_prefix="fari-preconnect",
            )
            for task in preconnect_tasks:
                preconnect_pool.submit(task)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fari-prewarm") as pool:
            warming = None
            if active_state.adapter.use_daemon and daemon["enabled"] and float(daemon["idle_timeout"]) > 0:
                warming = pool.submit(active_state.adapter.ping)
            return _speak(
                stream_source,
                opening,
                resolved_cfg,
                source,
                play,
                destination,
                retain_source,
                active_state,
                prep_policies,
                preflight_notices,
                preflight_switches,
                fallback_candidates,
                primary_route,
                loaded_catalog,
                use_explicit_catalog,
                priv_policy,
                now_date,
                max_cost_usd,
                warming,
                timings,
                caller_cancel,
                clip,
                status=status,
                surface=resolved_surface,
                prep_backend=requested_prep,
                prep_targets=prep_targets,
                pcm_fd=pcm_fd,
                preconnect_cancel=preconnect_cancel,
                lib_root=lib_root,
                resolved_keep=resolved_keep,
                kind=kind,
                existing_reading=reading,
                existing_take=existing_take,
                caller=caller,
                operation_key=operation_key,
                tags=tags,
                request_digest=request_digest,
                project_lexicon=project_lexicon,
                keep_logs=keep_logs,
                no_pack=resolved_no_pack,
                lossless=resolved_lossless,
                steer_plan=steer_plan,
                changed=changed,
                change_calls=change_calls,
                plan=plan,
                attach=attach,
            )
    finally:
        preconnect_cancel.cancel()
        caller_cancel.unregister_closer(preconnect_cancel.cancel)
        if preconnect_pool is not None:
            preconnect_pool.shutdown(wait=False, cancel_futures=True)


@dataclass(frozen=True)
class _PrebuiltScript:
    """An existing or structured script passed directly to ``_speak`` without prep."""

    reading: library.Reading | None
    script_id: str | None
    segments: tuple[script.Segment, ...]
    brief: script.DocumentBrief | None
    persist_script: bool = False
    source_text: str | None = None
    change_summary: str | None = None


def _run_prebuilt_script(
    source_segments: Sequence[script.Segment],
    configuration: dict[str, Any],
    *,
    prebuilt: _PrebuiltScript,
    source: str,
    lib_root: Path | None,
    kind: str,
    retain_source: bool,
    play: bool | None = None,
    cancel: CancelToken | None = None,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    status: status_mod.StatusEmitter | None = None,
    surface: str | None = None,
    pcm_fd: int | None = None,
    keep: str | None = None,
    existing_reading: library.Reading | None = None,
    existing_take: library.Take | None = None,
    caller: str | None = None,
    operation_key: str | None = None,
    tags: dict[str, str] | None = None,
    request_digest: str | None = None,
    no_pack: bool | None = None,
    lossless: bool | None = None,
    steer: str | steer_mod.SteerPlan | None = None,
    uncached_chars: int | None = None,
    plan: ScriptPlan | None = None,
) -> Result:
    """Shared execution path for ``render_script`` and ``speak_script``."""
    timings = Timings(started=time.monotonic())
    resolved_surface = telemetry.infer_surface(source, surface)
    resolved_cfg = deepcopy(configuration)
    keep_logs = bool(resolved_cfg.get("logs", {}).get("keep", True))
    requested_route = str(resolved_cfg.get("speech", {}).get("route", "local:kokoro") or "local:kokoro")
    pcm_fd_handed_off = False
    project_lexicon: dict[str, str] = {}
    project_settings: dict[str, Any] = {}
    resolved_keep = str(resolved_cfg.get("library", {}).get("keep", "everything"))
    resolved_lossless = False
    resolved_no_pack = bool(no_pack) if no_pack is not None else False
    try:
        setup_name = str(resolved_cfg.get("routing", {}).get("setup", "")).strip()
        if setup_name:
            configlib.apply_setup(resolved_cfg, setup_name)
        steer_plan = steer_mod.as_plan(steer)
        if steer_plan is not None:
            if steer_plan.change:
                raise ValueError(
                    "a prepared script keeps its own words, so an instruction can only set tone, pace or accent; "
                    f'leave out "{steer_plan.change}" or edit the script'
                )
            steer_mod.apply(resolved_cfg, steer_plan)
        requested_route = str(resolved_cfg.get("speech", {}).get("route", "local:kokoro") or "local:kokoro")
        keep_logs = bool(resolved_cfg.get("logs", {}).get("keep", True))

        if lib_root is not None:
            project_cast = library.load_project_cast(lib_root)
            if project_cast:
                resolved_cfg["cast"] = library.merge_cast_pins(
                    resolved_cfg.get("cast"), project_cast
                )
            if plan is not None and plan.pins:
                resolved_cfg["cast"] = library.merge_cast_pins(resolved_cfg.get("cast"), plan.pins)
            project_lexicon = library.load_project_lexicon(lib_root)
            project_settings = library.load_project_settings(lib_root)
            resolved_keep = library.effective_keep(
                lib_root,
                str(resolved_cfg.get("library", {}).get("keep", "everything")),
                explicit_keep=keep,
            )
            resolved_lossless = library.effective_lossless(
                lib_root,
                explicit_lossless=lossless,
            )
            if no_pack is None and isinstance(project_settings.get("no_pack"), bool):
                resolved_no_pack = project_settings["no_pack"]
        elif keep is not None:
            norm_keep = str(keep).strip().lower()
            if norm_keep not in library.KEEP_LEVELS:
                allowed = ", ".join(library.KEEP_LEVELS)
                raise ValueError(f"keep must be one of {allowed}, not {keep!r}")
            resolved_keep = norm_keep
            resolved_lossless = bool(lossless) if lossless is not None else False

        if not source_segments:
            raise ValueError("script contains no segments")

        clip = textlib.parse_clip(str(resolved_cfg["speech"].get("clip", "")))
        now_date = date.today() if today is None else today
        priv_policy = _privacy_policy(resolved_cfg)
        resolved_cfg["speech"]["voice_variety"] = casting.variety_mode(resolved_cfg["speech"])
        opening = "\n\n".join(seg.text for seg in source_segments if seg.text)
        raw_est_chars = sum(len(seg.text) for seg in source_segments)
        if plan is not None:
            raw_est_chars = 0
        elif uncached_chars is not None:
            raw_est_chars = min(raw_est_chars, max(0, uncached_chars))

        daemon = resolved_cfg["daemon"]
        use_explicit_catalog = route_catalog is not None
        loaded_catalog = catalog.load_catalog() if route_catalog is None else route_catalog
        max_cost_usd = float(resolved_cfg.get("routing", {}).get("max_cost_usd", 0.25))

        primary_route = requested_route
        language_notices = casting.settle_language(
            resolved_cfg,
            opening,
            loaded_catalog.get(primary_route),
            known=prebuilt.brief.language if prebuilt.brief is not None else "",
        )
        fallback_candidates = _build_fallback_candidates(
            primary_route, resolved_cfg["speech"], loaded_catalog
        )
        preflight_switches: list[tuple[str, str, str]] = []
        preflight_notices: list[str] = [steer_plan.notice] if steer_plan is not None and steer_plan.notice else []
        preflight_notices.extend(language_notices)
        try:
            active_state, route_notices = _prepare_route_state(
                primary_route,
                resolved_cfg,
                priv_policy=priv_policy,
                opening=opening,
                now_date=now_date,
                max_cost_usd=max_cost_usd,
                est_chars=raw_est_chars,
                extra_usd=0.0,
                loaded_catalog=loaded_catalog,
                use_explicit_catalog=use_explicit_catalog,
                clip=clip,
            )
            preflight_notices.extend(route_notices)
        except BaseException as primary_err:
            avail_reason = _availability_failure_reason(primary_err)
            if avail_reason is None or not fallback_candidates:
                raise
            activated: _RouteState | None = None
            while fallback_candidates:
                cand_route = fallback_candidates.pop(0)
                is_local_cand = _is_local_route_id(cand_route, loaded_catalog)
                try:
                    cand_state, cand_notices = _prepare_route_state(
                        cand_route,
                        resolved_cfg,
                        priv_policy=priv_policy,
                        opening=opening,
                        now_date=now_date,
                        max_cost_usd=max_cost_usd,
                        est_chars=raw_est_chars,
                        extra_usd=0.0,
                        loaded_catalog=loaded_catalog,
                        use_explicit_catalog=use_explicit_catalog,
                        clip=clip,
                        verify_live_zdr=not is_local_cand,
                    )
                except BaseException:
                    continue
                activated = cand_state
                preflight_notices.extend(cand_notices)
                preflight_switches.append((primary_route, cand_state.route, avail_reason))
                break
            if activated is None:
                raise primary_err
            active_state = activated
        requested_route = active_state.route
    except BaseException as error:
        if existing_take is not None and existing_take.manifest.get("phase") in library.LIVE_PHASES:
            if isinstance(error, KeyboardInterrupt):
                existing_take.phase("interrupted")
            else:
                existing_take.fail(error)
        timings.completed = timings.mark()
        outcome, exit_code, err_cls, err_msg = _classify_error(error, requested_route)
        if status is not None:
            event_name = "refused" if outcome == "refused" else "failed"
            status.emit(
                event_name,
                route=requested_route,
                prep_backend="none",
                error_class=err_cls,
                reason=err_msg,
                message=err_msg,
                **_cost_limit_status_fields(error),
            )
        _safe_record_telemetry(
            surface=resolved_surface,
            route=requested_route,
            prep_backend="none",
            outcome=outcome,
            exit_code=exit_code,
            stage_timings=timings.report(),
            error_class=err_cls,
            error_message=err_msg,
            keep_logs=keep_logs,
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
            route=active_state.route,
            prep_backend="none",
            surface=resolved_surface,
        )

    none_prep_targets = (
        prep.PrepTarget(backend="none", model="", effort="", entry_id=""),
        None,
        "",
    )
    caller_cancel = cancel or CancelToken()
    preconnect_cancel = CancelToken()
    caller_cancel.register_closer(preconnect_cancel.cancel)
    preconnect_tasks = [] if plan is not None else _build_preconnect_tasks(
        active_state,
        none_prep_targets,
        prep_timeout=float(resolved_cfg["prep"]["timeout"]),
        cancel=preconnect_cancel,
    )

    pcm_fd_handed_off = True
    preconnect_pool: ThreadPoolExecutor | None = None
    try:
        if preconnect_tasks:
            preconnect_pool = ThreadPoolExecutor(
                max_workers=len(preconnect_tasks),
                thread_name_prefix="fari-preconnect",
            )
            for task in preconnect_tasks:
                preconnect_pool.submit(task)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fari-prewarm") as pool:
            warming = None
            if active_state.adapter.use_daemon and daemon["enabled"] and float(daemon["idle_timeout"]) > 0:
                warming = pool.submit(active_state.adapter.ping)
            return _speak(
                opening,
                opening,
                resolved_cfg,
                source,
                play,
                None,
                retain_source,
                active_state,
                {},
                preflight_notices,
                preflight_switches,
                fallback_candidates,
                primary_route,
                loaded_catalog,
                use_explicit_catalog,
                priv_policy,
                now_date,
                max_cost_usd,
                warming,
                timings,
                caller_cancel,
                clip,
                status=status,
                surface=resolved_surface,
                prep_backend="none",
                prep_targets=none_prep_targets,
                pcm_fd=pcm_fd,
                preconnect_cancel=preconnect_cancel,
                lib_root=lib_root,
                resolved_keep=resolved_keep,
                kind=kind,
                existing_reading=existing_reading,
                existing_take=existing_take,
                caller=caller,
                operation_key=operation_key,
                tags=tags,
                request_digest=request_digest,
                project_lexicon=project_lexicon,
                keep_logs=keep_logs,
                no_pack=resolved_no_pack,
                lossless=resolved_lossless,
                prebuilt_script=prebuilt,
                steer_plan=steer_plan,
                plan=plan,
            )
    finally:
        preconnect_cancel.cancel()
        caller_cancel.unregister_closer(preconnect_cancel.cancel)
        if preconnect_pool is not None:
            preconnect_pool.shutdown(wait=False, cancel_futures=True)


def render_script(
    reading: library.Reading,
    script_id: str,
    configuration: dict[str, Any],
    *,
    play: bool | None = None,
    cancel: CancelToken | None = None,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    status: status_mod.StatusEmitter | None = None,
    surface: str | None = None,
    pcm_fd: int | None = None,
    keep: str | None = None,
    no_pack: bool | None = None,
    lossless: bool | None = None,
    uncached_chars: int | None = None,
) -> Result:
    """Render an existing script version into a new take on ``reading`` without prep.

    ``uncached_chars`` limits the preflight cost estimate to text that has no
    reusable audio. Every request is still held to the cost ceiling.
    """
    sdir = reading.script_dir(script_id)
    script_file = sdir / "script.json"
    try:
        if not script_file.is_file():
            raise FileNotFoundError(f"script {script_id} not found in reading {reading.id}")
        source_segments = script.read_script(script_file)
        if not source_segments:
            raise ValueError(f"script {script_id} contains no segments")
        loaded_brief = script.read_brief(sdir / "brief.json")
    except BaseException as error:
        requested_route = str(configuration.get("speech", {}).get("route", "local:kokoro") or "local:kokoro")
        outcome, exit_code, err_cls, err_msg = _classify_error(error, requested_route)
        if status is not None:
            event_name = "refused" if outcome == "refused" else "failed"
            status.emit(
                event_name,
                route=requested_route,
                prep_backend="none",
                error_class=err_cls,
                reason=err_msg,
                message=err_msg,
                **_cost_limit_status_fields(error),
            )
        _safe_record_telemetry(
            surface=telemetry.infer_surface("script", surface),
            route=requested_route,
            prep_backend="none",
            outcome=outcome,
            exit_code=exit_code,
            error_class=err_cls,
            error_message=err_msg,
            keep_logs=bool(configuration.get("logs", {}).get("keep", True)),
        )
        try:
            setattr(error, "_fari_telemetry_recorded", True)
        except Exception:
            pass
        if pcm_fd is not None:
            try:
                import os as _os

                _os.close(pcm_fd)
            except OSError:
                pass
        raise

    return _run_prebuilt_script(
        source_segments,
        configuration,
        prebuilt=_PrebuiltScript(
            reading=reading,
            script_id=script_id,
            segments=tuple(source_segments),
            brief=loaded_brief,
            persist_script=False,
            change_summary=script.read_change_summary(script_file),
        ),
        source="script",
        lib_root=reading.root,
        kind=reading.kind,
        retain_source=False,
        play=play,
        cancel=cancel,
        today=today,
        route_catalog=route_catalog,
        status=status,
        surface=surface,
        pcm_fd=pcm_fd,
        keep=keep,
        existing_reading=reading,
        no_pack=no_pack,
        lossless=lossless,
        uncached_chars=uncached_chars,
    )


def speak_script(
    segments: Sequence[script.Segment],
    configuration: dict[str, Any],
    *,
    source: str = "request",
    source_text: str | None = None,
    brief: script.DocumentBrief | None = None,
    play: bool | None = None,
    cancel: CancelToken | None = None,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    status: status_mod.StatusEmitter | None = None,
    surface: str | None = None,
    pcm_fd: int | None = None,
    root: Path | str | None = None,
    keep: str | None = None,
    kind: str = "speak",
    reading: library.Reading | None = None,
    existing_take: library.Take | None = None,
    caller: str | None = None,
    operation_key: str | None = None,
    tags: dict[str, str] | None = None,
    request_digest: str | None = None,
    no_pack: bool | None = None,
    lossless: bool | None = None,
    steer: str | steer_mod.SteerPlan | None = None,
) -> Result:
    """Synthesize structured ``Segment`` records directly without LLM preparation."""
    lib_root: Path | None
    if reading is not None:
        lib_root = reading.root
    elif existing_take is not None:
        lib_root = existing_take.root
    else:
        lib_root = library.resolve_root(root).path
    return _run_prebuilt_script(
        segments,
        configuration,
        prebuilt=_PrebuiltScript(
            reading=reading,
            script_id=None,
            segments=tuple(segments),
            brief=brief,
            persist_script=True,
            source_text=source_text,
        ),
        source=source,
        lib_root=lib_root,
        kind=kind,
        retain_source=True,
        play=play,
        cancel=cancel,
        today=today,
        route_catalog=route_catalog,
        status=status,
        surface=surface,
        pcm_fd=pcm_fd,
        keep=keep,
        existing_reading=reading,
        existing_take=existing_take,
        caller=caller,
        operation_key=operation_key,
        tags=tags,
        request_digest=request_digest,
        no_pack=no_pack,
        lossless=lossless,
        steer=steer,
    )


def _effective_prep_backend_for_preconnect(
    prep_targets: tuple[prep.PrepTarget, prep.PrepTarget | None, str],
) -> str:
    primary, fallback, primary_unavail = prep_targets
    if primary_unavail:
        return fallback.backend if fallback is not None else ""
    return primary.backend or ""


def _build_preconnect_tasks(
    active_state: _RouteState,
    prep_targets: tuple[prep.PrepTarget, prep.PrepTarget | None, str],
    *,
    prep_timeout: float,
    cancel: CancelToken,
) -> list[Any]:
    """Return zero, one, or two silent pre-open callables for this reading.

    Skips pre-open for local and fixture speech routes, for prep ``none`` or CLI
    prep backends, and when the reading is already cancelled. When prep and
    speech target the same origin, shares the pool and opens at most one
    connection before the first real request.
    """
    if cancel.is_cancelled:
        return []

    def _safe_call(fn: Any, *, timeout: float) -> bool:
        if cancel.is_cancelled:
            return False
        try:
            return bool(fn(cancel=cancel, timeout=timeout))
        except Exception:
            return False

    tasks: list[Any] = []
    effective_prep = _effective_prep_backend_for_preconnect(prep_targets)
    prep_client = prep.http_client_for(effective_prep)
    if prep_client is not None:
        tasks.append(lambda c=prep_client: _safe_call(c.preconnect, timeout=prep_timeout))

    is_remote_speech = (
        not active_state.spec.is_local
        and active_state.route != adapters.LOCAL_ROUTE
        and active_state.route not in adapters.FIXTURE_ROUTES
    )
    if is_remote_speech:
        speech_client = getattr(active_state.adapter, "_client", None)
        if (
            prep_client is not None
            and isinstance(speech_client, PersistentHttpsClient)
            and speech_client.origin == prep_client.origin
        ):
            speech_client.share_pool_from(prep_client)
        else:
            preconnect_fn = getattr(active_state.adapter, "preconnect", None)
            if callable(preconnect_fn):
                tasks.append(lambda fn=preconnect_fn: _safe_call(fn, timeout=60.0))

    return tasks


@dataclass(frozen=True)
class PlannedRequest:
    """One speech request a render would make, and whether its audio already exists."""

    items: tuple[_PendingSegment, ...]
    segments: tuple[script.Segment, ...]
    request: SynthesisRequest
    cache_key: str
    cached: bool

    @property
    def chars(self) -> int:
        return sum(len(seg.text) for seg in self.segments)


@dataclass
class ScriptPlan:
    """Requests collected by a planning pass, in reading order."""

    known: script.DocumentBrief | None = None
    pins: Mapping[str, Any] = field(default_factory=dict)
    requests: list[PlannedRequest] = field(default_factory=list)
    brief: script.DocumentBrief = field(default_factory=script.DocumentBrief)
    spec: catalog.RouteSpec | None = None
    cast: dict[str, dict[str, Any]] = field(default_factory=dict)
    sample_rate: int = SAMPLE_RATE
    metered: bool = False
    # The configured baseline style. A request that sends another one says so itself.
    style: str = ""

    @property
    def segments(self) -> list[script.Segment]:
        return [seg for req in self.requests for seg in req.segments]

    @property
    def missing(self) -> list[PlannedRequest]:
        return [req for req in self.requests if not req.cached]


@dataclass
class _PendingSegment:
    """One synthesizable unit ready for casting and rendering, preserving chunk provenance."""

    seq_index: int
    chunk_index: int
    is_first_in_chunk: bool
    prepared: prep.Preparation | None
    prep_seg: prep.PreparedSegment | None
    speaker: str
    delivery: str
    kind: str
    text: str
    cues: tuple[script.PointCue, ...]
    previous_text: str
    next_text: str
    source_span: tuple[int, int] | None
    line_id: str = ""
    alias: str = ""
    group_title: str = ""
    target_seconds: float | None = None
    variant: int = 0
    variations: tuple[script.LineVariation, ...] = ()


@dataclass
class _WindowSlot:
    """One cloud synthesis request tracked by the bounded render window."""

    items: tuple[_PendingSegment, ...]
    segments: tuple[script.Segment, ...]
    request: SynthesisRequest
    state: _RouteState
    estimated_audio_s: float
    reserved_usd: float
    dispatched_limit: int
    future: Future[tuple[list[bytes], float | None]] | None = None
    frames: list[bytes] | None = None
    actual_audio_s: float = 0.0
    cost_usd: float | None = None
    cost_settled: bool = False
    error: BaseException | None = None
    retry_at: float | None = None
    rate_limit_attempts: int = 0
    frame_lock: threading.Lock = field(default_factory=threading.Lock)
    pending_frames: deque[bytes] = field(default_factory=deque)
    stream_started: bool = False
    start_sample: int = 0
    emitted_src_bytes: int = 0
    resampler: playback_mod.PcmResampler | None = None
    cached: bool = False
    cache_key: str = ""
    emitted_pcm: list[bytes] = field(default_factory=list)

    @property
    def first_seq_index(self) -> int:
        return self.items[0].seq_index

    @property
    def last_seq_index(self) -> int:
        return self.items[-1].seq_index

    @property
    def total_chars(self) -> int:
        return sum(len(seg.text) for seg in self.segments)


def _fetch_cloud_chunk(
    adapter: Adapter,
    request: SynthesisRequest,
    cancel: CancelToken,
    *,
    on_frame: Callable[[bytes], None] | None = None,
    on_cost: Callable[[float | None], None] | None = None,
) -> tuple[list[bytes], float | None]:
    """Fetch one cloud chunk's PCM frames for the bounded render window."""
    if cancel.is_cancelled:
        raise InterruptedError("cancelled before synthesis")
    frames: list[bytes] = []
    try:
        with adapter.frames(request, cancel) as stream:
            for frame in stream:
                if cancel.is_cancelled:
                    raise InterruptedError("cancelled during synthesis")
                if frame:
                    frames.append(frame)
                    if on_frame is not None:
                        on_frame(frame)
    finally:
        if on_cost is not None:
            on_cost(getattr(adapter, "last_cost_usd", None))
    return frames, getattr(adapter, "last_cost_usd", None)


def _speak(
    stream_source: str | Iterator[str],
    opening_text: str,
    configuration: dict[str, Any],
    source: str,
    play: bool | None,
    destination: Path | None,
    retain_source: bool,
    initial_state: _RouteState,
    prep_policies: dict[str, _PrepBackendPolicy],
    preflight_notices: list[str],
    preflight_switches: list[tuple[str, str, str]],
    fallback_candidates: list[str],
    primary_route: str,
    loaded_catalog: dict[str, catalog.RouteSpec],
    use_explicit_catalog: bool,
    priv_policy: policy.PrivacyPolicy,
    now_date: date,
    max_cost_usd: float,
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
    preconnect_cancel: CancelToken | None = None,
    lib_root: Path | None = None,
    resolved_keep: str = "everything",
    kind: str = "speak",
    existing_reading: library.Reading | None = None,
    existing_take: library.Take | None = None,
    caller: str | None = None,
    operation_key: str | None = None,
    tags: dict[str, str] | None = None,
    request_digest: str | None = None,
    project_lexicon: dict[str, str] | None = None,
    keep_logs: bool = True,
    no_pack: bool = False,
    lossless: bool = False,
    prebuilt_script: _PrebuiltScript | None = None,
    steer_plan: steer_mod.SteerPlan | None = None,
    changed: steer_mod.Change | None = None,
    change_calls: Sequence[prep.Preparation] = (),
    plan: ScriptPlan | None = None,
    attach: Callable[[library.Reading], Sequence[str]] | None = None,
) -> Result:
    change_summary = (
        changed.summary
        if changed is not None
        else (prebuilt_script.change_summary if prebuilt_script is not None else None)
    )
    prep_config = configuration["prep"]
    speech_config = configuration["speech"]
    # What the text is written in, where that is known, and only if it is not English.
    text_tag = language.known(speech_config)
    text_language = language.foreign(speech_config)
    library_config = configuration.get("library", configlib.DEFAULTS["library"])
    cache_config = configuration.get("cache", configlib.DEFAULTS["cache"])
    opus_bitrate = int(library_config.get("opus_bitrate", 24))
    cache_enabled = bool(cache_config.get("enabled", True))
    audio_cache_max_bytes = (
        int(cache_config.get("audio_max_mb", cache.DEFAULT_AUDIO_MAX_MB)) * cache.BYTES_PER_MB
    )
    prep_cache_max_bytes = (
        int(cache_config.get("prep_max_mb", cache.DEFAULT_PREP_MAX_MB)) * cache.BYTES_PER_MB
    )
    prep_cache_can_read = cache_enabled and (plan is not None or resolved_keep != "nothing")
    prep_cache_can_write = cache_enabled and (
        plan is not None or resolved_keep in {"everything", "text"}
    )
    audio_cache_dirty = False
    prep_cache_dirty = False
    prep_cache_dirty_lock = threading.Lock()
    midstream_fallback_occurred = False
    # Families whose narrator chance picked, and those left to their own accent.
    narrators_drawn: set[str] = set()
    narrators_own_accent: set[str] = set()
    draw_text = ""
    cached_segment_ids: set[str] = set()
    daemon_config = configuration["daemon"]
    proj_lexicon = dict(project_lexicon or {})
    should_play = speech_config["play"] if play is None else play
    local_fallback = bool(speech_config.get("local_fallback", True))
    is_prebuilt = prebuilt_script is not None
    is_streaming = (not is_prebuilt) and (not isinstance(stream_source, str))
    source_chars = [
        sum(len(seg.text) for seg in prebuilt_script.segments)
        if prebuilt_script is not None
        else (len(stream_source) if isinstance(stream_source, str) else 0)
    ]

    active = initial_state
    cost_guard = active.cost_guard
    used_routes: list[_RouteState] = [active]
    tried_routes: set[str] = {primary_route, active.route}
    remaining_candidates = list(fallback_candidates)
    speech_fallbacks: list[dict[str, Any]] = []

    expression = str(speech_config.get("expression", "directed") or "directed").strip().lower()
    active_prep_backend = (
        "none"
        if is_prebuilt
        else ((prep_targets[0].backend or "none") if prep_targets is not None else prep_backend)
    )
    prep_enabled = (
        (not is_prebuilt)
        and bool(prep_config.get("enabled", False))
        and active_prep_backend not in {"", "none"}
    )
    expressive_mode = (is_prebuilt or prep_enabled) and expression in {"speakers", "directed"}

    first_limit, chunk_limit = packing.resolve(
        active.spec, configuration, prepared=is_prebuilt or prep_enabled
    ).ramp

    spans: list[tuple[int, int] | None] = []
    parts_list: list[str] = []
    if is_prebuilt:
        assert prebuilt_script is not None
        parts_iter: Iterable[str] = ()
        initial_chunk_count: int | None = len(prebuilt_script.segments)
    elif not is_streaming:
        assert isinstance(stream_source, str)
        units = textlib.chunks(stream_source, chunk_limit)
        if clip is not None and clip[0] == "chars":
            units = list(textlib.clip_chars(units, int(clip[1])))
        parts_list = textlib.ramp(units, first_limit, chunk_limit)
        spans = textlib.source_spans(stream_source, parts_list)
        parts_iter = parts_list
        initial_chunk_count = len(parts_list)
    else:
        initial_chunk_count = None

    sample_rate = active.adapter.sample_rate
    max_audio_bytes: int | None = None
    if clip is not None and clip[0] == "seconds":
        max_samples = int(round(clip[1] * sample_rate))
        if max_samples < 1:
            raise ValueError(f"clip duration {clip[1]}s is shorter than one audio sample at {sample_rate} Hz")
        max_audio_bytes = max_samples * SAMPLE_WIDTH

    opening_excerpt = (
        stream_source[: prep.OPENING_EXCERPT_CHARS]
        if (expressive_mode and not is_streaming and isinstance(stream_source, str))
        else None
    )

    run_cancel = CancelToken()
    caller_cancel = cancel

    wants_audio_file = (
        (destination is not None and resolved_keep != "text")
        or (destination is None and resolved_keep == "everything")
    )
    if wants_audio_file:
        audio_format, downgrade = audio.retained_format("opus")
    else:
        audio_format, downgrade = None, None

    run: library.Take | library.NullTake
    active_reading: library.Reading | None = None
    active_script_id: str | None = None
    work_dir: Path | None = None
    identity = active.identity
    source_path: Path | None = None
    speech_path: Path | None = None
    script_path: Path | None = None
    brief_path: Path | None = None
    timeline_path: Path | None = None
    audio_path: Path | None = None

    if (
        prebuilt_script is not None
        and not prebuilt_script.persist_script
        and resolved_keep in {"everything", "text"}
    ):
        assert prebuilt_script.reading is not None
        assert prebuilt_script.script_id is not None
        active_reading = prebuilt_script.reading
        active_script_id = prebuilt_script.script_id
        audio_meta = _audio(audio_format, opus_bitrate) if audio_format is not None else None
        take = library.create_take(
            active_reading,
            script_id=active_script_id,
            keep=resolved_keep,
            settings=_settings(configuration, initial_chunk_count),
            synthesizer=identity,
            audio_meta=audio_meta,
            source=source,
            title_text=active_reading.title or library.title(opening_text),
            lexicon=proj_lexicon,
            caller=caller,
            tags=tags,
        )
        run = take
        directory = take.path
        if active_reading.source_path.is_file():
            take.artifact("source", "../../source.txt")
        take.artifact("script", f"../../scripts/{active_script_id}/script.json")
        if (active_reading.script_dir(active_script_id) / "brief.json").is_file():
            take.artifact("brief", f"../../scripts/{active_script_id}/brief.json")
        speech_path = take.path / "speech.txt"
        take.artifact("speech", "speech.txt")
        timeline_path = take.path / "timeline.jsonl"
        take.artifact("timeline", "timeline.jsonl")
        if audio_format is not None:
            audio_name = audio.audio_filename(audio_format)
            audio_path = take.path / audio_name
            take.artifact("audio", audio_name)
    elif destination is not None:
        # An embedding caller owns its output directory and records no library entries.
        destination.mkdir(parents=True, exist_ok=True)
        run = library.NullTake()
        directory: Path | None = destination
        if retain_source:
            source_path = destination / "source.txt"
        speech_path = destination / "speech.txt"
        script_path = destination / "script.json"
        brief_path = (destination / "brief.json") if expressive_mode else None
        timeline_path = destination / "timeline.jsonl"
        audio_path = (destination / audio.audio_filename(audio_format)) if audio_format is not None else None
    elif resolved_keep in {"everything", "text"}:
        assert lib_root is not None
        active_script_id = ids.new_id("script")
        initial_source_text = (
            prebuilt_script.source_text
            if (retain_source and prebuilt_script is not None and prebuilt_script.source_text is not None)
            else (
                (changed.original if changed is not None else stream_source)
                if (retain_source and not is_streaming and isinstance(stream_source, str))
                else None
            )
        )
        if existing_take is not None:
            active_reading = existing_take.reading
            if initial_source_text is not None and not active_reading.source_path.is_file():
                active_reading.source_path.write_text(initial_source_text, encoding="utf-8")
                active_reading.set_source_digest(library.text_digest(initial_source_text))
            script_dir = active_reading.add_script(active_script_id, parent=None)
            audio_meta = _audio(audio_format, opus_bitrate) if audio_format is not None else None
            lex_words = {str(k): str(v) for k, v in sorted(proj_lexicon.items())}
            existing_take.manifest["script_id"] = active_script_id
            existing_take.manifest["keep"] = resolved_keep
            existing_take.manifest["settings"] = _settings(configuration, initial_chunk_count)
            existing_take.manifest["synthesizer"] = identity
            existing_take.manifest["audio"] = audio_meta
            existing_take.manifest["lexicon"] = {
                "words": lex_words,
                "digest": library.lexicon_digest(lex_words),
            }
            existing_take.manifest["batches"] = []
            existing_take.write_manifest()
            take = existing_take
        else:
            if existing_reading is not None:
                active_reading = existing_reading
                if initial_source_text is not None:
                    active_reading.source_path.write_text(initial_source_text, encoding="utf-8")
                    active_reading.set_source_digest(library.text_digest(initial_source_text))
            else:
                active_reading = library.create_reading(
                    lib_root,
                    kind=kind,
                    source=source,
                    title_text=library.title(opening_text),
                    source_text=initial_source_text,
                    caller=caller,
                    tags=tags,
                )
                for message in attach(active_reading) if attach is not None else ():
                    preflight_notices.append(message)
                    if status is not None:
                        status.emit("notice", route=active.route, message=message)
            script_dir = active_reading.add_script(active_script_id, parent=None)
            audio_meta = _audio(audio_format, opus_bitrate) if audio_format is not None else None
            take = library.create_take(
                active_reading,
                script_id=active_script_id,
                keep=resolved_keep,
                settings=_settings(configuration, initial_chunk_count),
                synthesizer=identity,
                audio_meta=audio_meta,
                source=source,
                title_text=library.title(opening_text),
                lexicon=proj_lexicon,
                caller=caller,
                tags=tags,
            )
        run = take
        directory = take.path
        if retain_source:
            source_path = active_reading.source_path
            take.artifact("source", "../../source.txt")
        script_path = script_dir / "script.json"
        take.artifact("script", f"../../scripts/{active_script_id}/script.json")
        if expressive_mode:
            brief_path = script_dir / "brief.json"
            take.artifact("brief", f"../../scripts/{active_script_id}/brief.json")
        speech_path = take.path / "speech.txt"
        take.artifact("speech", "speech.txt")
        timeline_path = take.path / "timeline.jsonl"
        take.artifact("timeline", "timeline.jsonl")
        if audio_format is not None:
            audio_name = audio.audio_filename(audio_format)
            audio_path = take.path / audio_name
            take.artifact("audio", audio_name)
    else:
        if prebuilt_script is not None:
            if prebuilt_script.reading is not None:
                active_reading = prebuilt_script.reading
            if prebuilt_script.script_id is not None:
                active_script_id = prebuilt_script.script_id
        ephemeral_take_id = ids.new_id("take")
        work_dir = library.create_work_dir(ephemeral_take_id)
        run = library.NullTake()
        directory = None

    if changed is not None and script_path is not None:
        # The changed text belongs to this script; source.txt keeps the original.
        (script_path.parent / "changed.txt").write_text(changed.text, encoding="utf-8")
        run.artifact(
            "changed", "changed.txt" if destination is not None else f"../../scripts/{active_script_id}/changed.txt"
        )
    identity_of_run = {
        "reading_id": active_reading.id if active_reading is not None else None,
        "keep": resolved_keep,
        **script.altered_fields(change_summary),
        **({"language": text_tag} if text_tag else {}),
    }
    if status is not None:
        status.identify(**identity_of_run)

    notices = list(preflight_notices)
    if downgrade and audio_path is not None:
        notices.append(downgrade)
    if destination is not None and source_path is not None and not is_streaming:
        assert isinstance(stream_source, str)
        source_path.write_text(changed.original if changed is not None else stream_source, encoding="utf-8")

    if is_streaming:
        assert not isinstance(stream_source, str)
        teed = _tee_source(stream_source, source_path if retain_source else None, source_chars)
        unit_stream = textlib.iter_chunks(teed, chunk_limit)
        if clip is not None and clip[0] == "chars":
            unit_stream = textlib.clip_chars(unit_stream, int(clip[1]))
        parts_iter = textlib.iter_ramp(unit_stream, first_limit, chunk_limit)

    run_brief = (
        deepcopy(prebuilt_script.brief)
        if (prebuilt_script is not None and prebuilt_script.brief is not None)
        else script.DocumentBrief()
    )
    if plan is not None and plan.known is not None:
        run_brief.merge(plan.known)
    run_brief.language = text_tag
    prebuilt_active_speakers: set[str] = (
        {
            seg.speaker.strip().lower()
            for seg in prebuilt_script.segments
            if seg.speaker.strip()
        }
        if prebuilt_script is not None
        else set()
    )
    casters: dict[tuple[str, str, tuple[str, ...], str], casting.RunCaster] = {}
    narrator_voices: dict[str, str] = {}
    frozen_cast: dict[str, dict[str, Any]] = {}

    player = None
    spoken: list[str] = []
    results: list[prep.Preparation] = []
    segments: list[script.Segment] = []
    timeline_writer = script.TimelineWriter(timeline_path)
    frames_written = 0
    clip_hit = False
    gen_device = str(speech_config["gen_device"])
    style_text = str(speech_config.get("style", ""))
    outcome = "complete"
    telemetry_error: BaseException | None = None
    configured_max_in_flight = max(1, min(4, int(speech_config.get("max_in_flight", 3))))
    use_render_window = not active.spec.is_local and not is_streaming
    speech_max_in_flight = configured_max_in_flight if use_render_window else 1
    peak_in_flight = 0
    rate_limit_shrinks = 0
    prep_emitted = False
    synth_emitted = False
    first_audio_emitted = False
    playing_emitted = False
    prune_audio_days = int(configuration.get("library", {}).get("prune_audio_days", 0))
    auto_prune_eligible = (
        destination is None
        and lib_root is not None
        and library.is_default_root(lib_root)
    )
    auto_prune_started = False
    auto_prune_thread: threading.Thread | None = None

    def _start_auto_prune(route_name: str) -> None:
        nonlocal auto_prune_started, auto_prune_thread
        if auto_prune_started or not auto_prune_eligible:
            return
        auto_prune_started = True
        current_run_id = run.manifest.get("id") if isinstance(run, library.Take) else None

        def _worker() -> None:
            try:
                deletion.empty_trash(library.default_root())
                library.maybe_prune_default_library(
                    days=prune_audio_days,
                    keep_logs=keep_logs,
                    surface=surface,
                    route=route_name,
                    run_id=current_run_id,
                )
            except Exception:
                pass

        thread = threading.Thread(target=_worker, name="fari-auto-prune", daemon=True)
        auto_prune_thread = thread
        thread.start()
    extra_secrets: list[str] = []
    cred_obj = getattr(active.adapter, "credential", None)
    if cred_obj is not None and getattr(cred_obj, "secret", None):
        extra_secrets.append(str(cred_obj.secret))
    for decision in prep_policies.values():
        if decision.api_key:
            extra_secrets.append(str(decision.api_key))

    retry_warm_lock = threading.Lock()
    retry_warm_started = False
    retry_warm_pool: ThreadPoolExecutor | None = None
    retry_warm_adapter: Adapter | None = None
    retry_warm_future: Future[bool] | None = None
    local_daemon_warmed = warming is not None

    def _warm_local_daemon(_error: BaseException | None = None) -> None:
        nonlocal retry_warm_started, retry_warm_pool, retry_warm_adapter, retry_warm_future
        if not local_fallback or not daemon_config["enabled"] or float(daemon_config["idle_timeout"]) <= 0:
            return
        with retry_warm_lock:
            if retry_warm_started:
                return
            retry_warm_started = True
            try:
                local_cfg = _route_cfg(configuration, adapters.LOCAL_ROUTE)
                if use_explicit_catalog:
                    local_ad = adapters.resolve(
                        local_cfg, kokoro_builder=synth.build, route_catalog=loaded_catalog
                    )
                else:
                    local_ad = adapters.resolve(local_cfg, kokoro_builder=synth.build)
            except Exception:
                return
            retry_warm_adapter = local_ad
            if not getattr(local_ad, "use_daemon", False):
                return
            retry_warm_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fari-retry-warm")

            def _ping() -> bool:
                try:
                    return bool(local_ad.ping())
                except Exception:
                    return False

            retry_warm_future = retry_warm_pool.submit(_ping)

    def _attach_retry_warmup(state: _RouteState) -> None:
        if state.spec.is_local or not local_fallback:
            return
        if hasattr(state.adapter, "on_retry"):
            try:
                setattr(state.adapter, "on_retry", _warm_local_daemon)
            except Exception:
                pass

    _attach_retry_warmup(active)

    run_id_early = run.manifest.get("id") if isinstance(run, library.Take) else None

    def _record_switch(
        from_route: str,
        to_route: str,
        reason: str,
        chunk_index: int,
        *,
        to_spec: catalog.RouteSpec | None = None,
        mid_stream: bool = False,
    ) -> None:
        if mid_stream:
            notice = _midstream_fallback_notice(to_route, to_spec)
            short_notice = _midstream_fallback_short_notice(to_route, reason, to_spec)
        else:
            notice = _fallback_notice(to_route, reason)
            short_notice = None
        notices.append(notice)
        speech_fallbacks.append(
            {
                "from": from_route,
                "to": to_route,
                "reason": reason,
                "chunk_index": chunk_index,
            }
        )
        if status is not None:
            if mid_stream:
                status.emit(
                    "notice",
                    route=to_route,
                    from_route=from_route,
                    message=notice,
                    short=short_notice,
                    chunk_index=chunk_index,
                )
            else:
                status.emit(
                    "notice",
                    route=to_route,
                    from_route=from_route,
                    reason=reason,
                    message=notice,
                    chunk_index=chunk_index,
                )
        _safe_record_fallback_telemetry(
            surface=surface,
            from_route=from_route,
            to_route=to_route,
            reason=reason,
            chunk_index=chunk_index,
            prep_backend=prep_backend,
            run_id=run_id_early,
            extra_secrets=tuple(extra_secrets),
            keep_logs=keep_logs,
        )

    try:
        caller_cancel.register_closer(run_cancel.cancel)
        with ExitStack() as stack:
            stack.callback(caller_cancel.unregister_closer, run_cancel.cancel)
            if preconnect_cancel is not None:
                run_cancel.register_closer(preconnect_cancel.cancel)
                stack.callback(run_cancel.unregister_closer, preconnect_cancel.cancel)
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

            def _prep_budget_hook(backend_name: str, chars: int, model: str = ""):
                tier = prep_tiers.get(backend_name, "unknown")
                est = prep.estimate_prep_usd(backend_name, chars, declared_tier=tier, model=model)
                reserved = cost_guard.reserve_prep_chunk(est)
                return lambda actual: cost_guard.settle_prep_chunk(reserved, actual)

            notices_lock = threading.Lock()
            active_run_id = run.manifest.get("id") if isinstance(run, library.Take) else None

            def _on_pin_notice(message: str) -> None:
                with notices_lock:
                    notices.append(message)
                if status is not None:
                    status.emit(
                        "notice",
                        route=active.route,
                        prep_backend=prep_backend,
                        run_id=active_run_id,
                        message=message,
                    )
                try:
                    reloaded, _ = configlib.load()
                    playback_mod.refresh_ui_snapshot(reloaded)
                except Exception:
                    pass

            resolved_targets = (
                prep.resolve_prep_targets(configuration) if prep_targets is None else prep_targets
            )
            primary_target, fallback_target, _ = resolved_targets
            primary_pin_guard = (
                prep.PinGuard(
                    entry_id=primary_target.entry_id,
                    model=primary_target.model or prep.DEFAULT_MODELS["openrouter"],
                    pin=primary_target.pin,
                    surface=surface,
                    route=active.route,
                    run_id=active_run_id,
                    on_notice=_on_pin_notice,
                    extra_secrets=tuple(extra_secrets),
                    keep_logs=keep_logs,
                )
                if (
                    primary_target.backend == "openrouter"
                    and primary_target.pin is not None
                    and primary_target.pin.active
                )
                else None
            )
            fallback_pin_guard = (
                prep.PinGuard(
                    entry_id=fallback_target.entry_id,
                    model=fallback_target.model or prep.DEFAULT_MODELS["openrouter"],
                    pin=fallback_target.pin,
                    surface=surface,
                    route=active.route,
                    run_id=active_run_id,
                    on_notice=_on_pin_notice,
                    extra_secrets=tuple(extra_secrets),
                    keep_logs=keep_logs,
                )
                if (
                    fallback_target is not None
                    and fallback_target.backend == "openrouter"
                    and fallback_target.pin is not None
                    and fallback_target.pin.active
                )
                else None
            )

            def _mark_prep_cache_dirty() -> None:
                nonlocal prep_cache_dirty
                with prep_cache_dirty_lock:
                    prep_cache_dirty = True

            def _on_prep_cache_notice(message: str) -> None:
                with notices_lock:
                    notices.append(message)
                if status is not None:
                    status.emit(
                        "notice",
                        route=active.route,
                        prep_backend=prep_backend,
                        run_id=active_run_id,
                        message=message,
                    )

            background_pull: background.BackgroundPull[prep.Preparation] | None = None
            if is_prebuilt:
                prepared_stream = None
            else:
                prep_cancel = CancelToken()
                run_cancel.register_closer(prep_cancel.cancel)
                stack.callback(run_cancel.unregister_closer, prep_cancel.cancel)
                prepared_stream = _prepared(
                    configuration,
                    parts_iter,
                    api_keys=prep_api_keys or None,
                    declared_tiers=prep_tiers or None,
                    budget_hook=_prep_budget_hook,
                    prep_targets=resolved_targets,
                    pin=primary_pin_guard,
                    fallback_pin=fallback_pin_guard,
                    expression=expression if expressive_mode else "clean",
                    dialect=(
                        (lambda: dialects.capability_profile(active.route, active.spec))
                        if expressive_mode
                        else None
                    ),
                    opening_excerpt=opening_excerpt,
                    cancel=prep_cancel,
                    cache_read=prep_cache_can_read,
                    cache_write=prep_cache_can_write,
                    cache_max_bytes=prep_cache_max_bytes,
                    cache_evict=False,
                    on_cache_write=_mark_prep_cache_dirty,
                    on_cache_notice=_on_prep_cache_notice,
                    known_brief=plan.known if plan is not None else None,
                )
                if prep_enabled and use_render_window and plan is None:
                    # The window keeps audio moving while a chunk is prepared.
                    background_pull = background.BackgroundPull(
                        prepared_stream, prep_cancel, lambda: done_event.set()
                    )
                    prepared_stream = background_pull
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
                    route=active.route,
                    setup=str(configuration.get("routing", {}).get("setup", "")),
                    run_path=directory,
                    timeline_path=timeline_path,
                    catalog_json=catalog_json,
                    # The player keeps its own remembered speed unless this reading names one.
                    explicit_speed=steer_plan is not None and steer_plan.pace is not None,
                )
                player = audio.Player(**player_opts) if should_play else None
            if player is not None:
                stack.callback(player.close)
                player_status = getattr(player, "status_emitter", None)
                if player_status is not None:
                    player_status.identify(**identity_of_run)
                    status = (
                        status_mod.MultiStatusEmitter(status, player_status)
                        if status is not None
                        else player_status
                    )
            for pf_from, pf_to, pf_reason in preflight_switches:
                _record_switch(pf_from, pf_to, pf_reason, 0)
            primary_sink = (
                audio.open_sink(
                    audio_path,
                    audio_format,
                    opus_bitrate,
                    sample_rate,
                )
                if (audio_path is not None and audio_format is not None)
                else None
            )
            lossless_audio_path: Path | None = None
            sink: audio.Sink | None = primary_sink
            if (
                lossless
                and destination is None
                and resolved_keep == "everything"
                and isinstance(run, library.Take)
                and audio_path is not None
                and audio_format is not None
            ):
                if audio_format == "opus":
                    lossless_audio_path = run.path / audio.audio_filename("flac")
                    flac_sink = audio.FlacSink(lossless_audio_path, sample_rate=sample_rate)
                    sink = audio.MultiSink(primary_sink, flac_sink) if primary_sink is not None else flac_sink
                elif audio_format == "wav":
                    lossless_audio_path = audio_path
            if sink is not None:
                stack.callback(sink.close)

            horizon_seconds = float(speech_config.get("horizon_seconds", 90.0))

            def _wait_synthesis_horizon() -> None:
                if (
                    player is None
                    or active.spec.is_local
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

            prepared_iter: Iterator[prep.Preparation] = (
                iter(()) if prepared_stream is None else iter(prepared_stream)
            )
            render_pool = (
                ThreadPoolExecutor(
                    max_workers=configured_max_in_flight,
                    thread_name_prefix="fari-synth-win",
                )
                if use_render_window
                else None
            )
            completed_loop = False
            if render_pool is not None:
                # Register non-blocking pool shutdown first and conditional cancel
                # second so LIFO exit on errors cancels any in-flight HTTP socket
                # before releasing the pool without blocking on slow reads.
                stack.callback(render_pool.shutdown, wait=False, cancel_futures=True)
                stack.callback(lambda: None if completed_loop else run_cancel.cancel())

            def _remaining_chars_estimate(current_text: str) -> int:
                if not is_streaming:
                    rendered = sum(st.chars_rendered for st in used_routes)
                    return max(len(current_text), source_chars[0] - rendered)
                return len(current_text)

            def _spent_usd_total() -> float:
                synth_spent = sum(
                    st.cost_guard.actual_synth_usd + st.cost_guard.reserved_synth_usd
                    for st in used_routes
                )
                return synth_spent + cost_guard.actual_prep_usd + cost_guard.reserved_prep_usd

            def _switch_to_fallback(
                reason: str,
                chunk_index: int,
                current_text: str,
                *,
                local_only: bool = False,
                mid_stream: bool = False,
            ) -> bool:
                nonlocal active, use_render_window, retry_warm_adapter, retry_warm_future, local_daemon_warmed, midstream_fallback_occurred
                if active.spec.is_local:
                    return False
                from_route = active.route
                rem_chars = _remaining_chars_estimate(current_text)
                remaining_budget = max(0.0, max_cost_usd - _spent_usd_total())

                if local_only:
                    if not local_fallback or adapters.LOCAL_ROUTE in tried_routes:
                        return False
                    candidates_to_try = [adapters.LOCAL_ROUTE]
                    remaining_candidates[:] = [
                        r for r in remaining_candidates if r != adapters.LOCAL_ROUTE
                    ]
                else:
                    candidates_to_try = []
                    while remaining_candidates:
                        cand = remaining_candidates.pop(0)
                        if cand not in tried_routes:
                            candidates_to_try.append(cand)
                    if not candidates_to_try:
                        return False

                while candidates_to_try:
                    cand_route = candidates_to_try.pop(0)
                    if cand_route in tried_routes:
                        continue
                    is_local_cand = _is_local_route_id(cand_route, loaded_catalog)
                    reused_adapter: Adapter | None = None
                    warm_fut: Future[bool] | None = None
                    if cand_route == adapters.LOCAL_ROUTE:
                        with retry_warm_lock:
                            reused_adapter = retry_warm_adapter
                            warm_fut = retry_warm_future
                            retry_warm_adapter = None
                            retry_warm_future = None
                    if reused_adapter is not None and (
                        (cand_route in loaded_catalog and casting.scene_accent(speech_config, loaded_catalog[cand_route]))
                        or casting.cast_pin_for(configuration.get("cast"), "narrator", "kokoro")
                        or text_language
                    ):
                        # Warming the daemon does not select the narrator for this reading.
                        _close_adapter_quietly(reused_adapter)
                        reused_adapter = None
                    try:
                        new_state, route_notices = _prepare_route_state(
                            cand_route,
                            configuration,
                            priv_policy=priv_policy,
                            opening=opening_text,
                            now_date=now_date,
                            max_cost_usd=remaining_budget,
                            est_chars=rem_chars,
                            extra_usd=0.0,
                            loaded_catalog=loaded_catalog,
                            use_explicit_catalog=use_explicit_catalog,
                            clip=clip,
                            verify_live_zdr=not is_local_cand,
                            existing_adapter=reused_adapter,
                        )
                    except BaseException:
                        _close_adapter_quietly(reused_adapter)
                        tried_routes.add(cand_route)
                        continue
                    if new_state.route in tried_routes:
                        _close_adapter_quietly(new_state.adapter)
                        tried_routes.add(cand_route)
                        continue
                    if warm_fut is not None:
                        local_daemon_warmed = True
                        try:
                            if not warm_fut.result():
                                new_state.adapter.use_daemon = False
                        except Exception:
                            new_state.adapter.use_daemon = False
                    # Put any untried remaining candidates back so a cloud fallback
                    # can still fall back to Kokoro if it later fails.
                    if not local_only:
                        remaining_candidates[:0] = candidates_to_try
                    active = new_state
                    used_routes.append(new_state)
                    tried_routes.add(cand_route)
                    tried_routes.add(new_state.route)
                    new_cred = getattr(new_state.adapter, "credential", None)
                    if new_cred is not None and getattr(new_cred, "secret", None):
                        extra_secrets.append(str(new_cred.secret))
                    _attach_retry_warmup(new_state)
                    if new_state.spec.is_local:
                        use_render_window = False
                    if mid_stream:
                        midstream_fallback_occurred = True
                    if (prep_enabled or is_prebuilt) and new_state.spec.max_chars > 0:
                        _resplit_pending_for_limit(new_state.spec.max_chars)
                    notices.extend(route_notices)
                    if narrator_voices:
                        _settle_narrator(new_state)
                    _record_switch(
                        from_route,
                        new_state.route,
                        reason,
                        chunk_index,
                        to_spec=new_state.spec,
                        mid_stream=mid_stream,
                    )
                    return True
                return False

            def _drain_adapter_notices(adapter: Adapter) -> None:
                pending = getattr(adapter, "last_notices", None)
                if not isinstance(pending, list) or not pending:
                    return
                with notices_lock:
                    batch = list(pending)
                    pending.clear()
                    notices.extend(batch)
                if status is not None:
                    for msg in batch:
                        status.emit(
                            "notice",
                            route=active.route,
                            prep_backend=prep_backend,
                            run_id=active_run_id,
                            message=msg,
                        )

            def _emit_run_notice(message: str) -> None:
                with notices_lock:
                    notices.append(message)
                if status is not None:
                    status.emit(
                        "notice",
                        route=active.route,
                        prep_backend=prep_backend,
                        run_id=active_run_id,
                        message=message,
                    )

            def _caster_for_state(st: _RouteState) -> tuple[str, casting.RunCaster]:
                family = casting.route_family(st.spec)
                cache_key = (family, st.voice_name, st.spec.voices, st.spec.voice_library)
                caster = casters.get(cache_key)
                if caster is None:
                    roster = casting.available_roster(
                        st.spec,
                        daemon_python=str(daemon_config.get("python", "")),
                    )
                    effective_pins = configuration.get("cast", {})
                    pre_reserve_names: list[str] = []
                    drawn_before: list[str] = []
                    if run_brief.cast:
                        narr_lower = (run_brief.narrator or "narrator").strip().lower()
                        brief_pins: dict[str, dict[str, Any]] = {}
                        for member in run_brief.cast:
                            mname = member.name.strip()
                            mlow = mname.lower()
                            if not mname or member.is_narrator or mlow in {"narrator", narr_lower}:
                                continue
                            if is_prebuilt and mlow not in prebuilt_active_speakers:
                                continue
                            voice_for_fam = casting.usable_voice(
                                st.spec, member.voices.get(family, ""), roster
                            )
                            if voice_for_fam and voice_for_fam.lower() != st.voice_name.lower():
                                brief_pins[mname] = {
                                    "voices": {family: voice_for_fam},
                                    "accent": member.accent,
                                }
                                if member.varied and not casting.cast_pin_for(effective_pins, mname, family):
                                    drawn_before.append(mname)
                                pre_reserve_names.append(mname)
                        if brief_pins:
                            effective_pins = library.merge_cast_pins(brief_pins, effective_pins)
                    caster = casting.RunCaster(
                        family=family,
                        narrator_voice=st.voice_name,
                        narrator_lang=st.lang_code,
                        roster=roster,
                        pins=effective_pins,
                        spec=st.spec,
                        accent=casting.scene_accent(speech_config, st.spec),
                        routes=loaded_catalog,
                        avoided=casting.avoided_voices(speech_config, family),
                        everything=casting.variety_mode(speech_config) == "any",
                        # A script is also planned line by line, so its text cannot tell one reading apart.
                        seed="" if is_prebuilt or casting.variety_mode(speech_config) == "off"
                        else casting.text_seed(draw_text),
                        drawn=drawn_before,
                        text_language=text_language,
                    )
                    # Reserve prior voices for unchanged active speakers so a newly
                    # added speaker in an earlier group does not displace them.
                    for reserved_name in pre_reserve_names:
                        caster.assign(
                            reserved_name,
                            voice_hint=run_brief.voice_hint_for(reserved_name),
                            is_narrator=False,
                            brief=None,
                        )
                    casters[cache_key] = caster
                return family, caster

            def _set_narrator(st: _RouteState, voice: str) -> None:
                st.voice_name = voice
                st.identity["voice"] = voice
                if st.route == adapters.LOCAL_ROUTE:
                    st.lang_code = casting.kokoro_lang_for_voice(voice, st.lang_code)
                    st.identity["lang"] = st.lang_code

            def _settle_narrator(st: _RouteState, opening_text: str = "") -> None:
                """Fix the narrator for the rest of the reading, before its first segment.

                A route of a family already heard keeps that voice unless its
                own exact voice is configured.
                """
                nonlocal brief_path, draw_text
                draw_text = draw_text or opening_text
                family = casting.route_family(st.spec)
                roster = casting.available_roster(
                    st.spec, daemon_python=str(daemon_config.get("python", ""))
                )
                cast_cfg = configuration.get("cast")
                mode = casting.variety_mode(speech_config)
                exact = (speech_config.get("voices") or {}).get(st.spec.route)
                carried = "" if exact else narrator_voices.get(family, "")
                recalled = ""
                if not carried and not casting.narrator_is_chosen(
                    st.spec, speech_config, cast_cfg
                ):
                    # A stored script or an earlier chapter brings its varied narrator.
                    recalled = casting.varied_narrator(run_brief, family)
                kept = casting.usable_voice(st.spec, carried or recalled, roster)
                if kept:
                    _set_narrator(st, kept)
                    if recalled:
                        narrators_drawn.add(family)
                        if any(m.is_narrator and m.accent == casting.OWN_ACCENT for m in run_brief.cast):
                            narrators_own_accent.add(family)
                elif st.narrator_open and not is_prebuilt:
                    picked, pick_notices = casting.select_narrator_voice(
                        st.spec,
                        variety_mode=mode,
                        accent=casting.scene_accent(speech_config, st.spec),
                        gender=str(speech_config.get("voice_gender") or ""),
                        avoided=casting.avoided_voices(speech_config, family),
                        configured_voice=st.voice_name,
                        voice_hint=run_brief.voice_hint_for(run_brief.narrator or "narrator"),
                        cast_cfg=cast_cfg,
                        daemon_python=str(daemon_config.get("python", "")),
                        text=draw_text,
                        text_language=text_language,
                    )
                    for pick_notice in pick_notices:
                        if pick_notice not in notices:
                            _emit_run_notice(pick_notice)
                    if picked:
                        _set_narrator(st, picked)
                        narrators_drawn.add(family)
                        if mode == "any" and not casting.cast_accent_for(cast_cfg, "narrator"):
                            narrators_own_accent.add(family)
                st.narrator_open = False
                narrator_voices.setdefault(family, st.voice_name)
                if (family in narrators_drawn or text_language) and not expressive_mode:
                    if family in narrators_drawn:
                        run_brief.set_voice("narrator", family, st.voice_name, is_narrator=True)
                        _mark_drawn_narrator("narrator", family)
                    if brief_path is None and script_path is not None:
                        # Only the brief says later what the text is in, and that chance picked this voice.
                        brief_path = script_path.parent / "brief.json"
                        run.artifact(
                            "brief",
                            "brief.json"
                            if destination is not None
                            else f"../../scripts/{active_script_id}/brief.json",
                        )
                    if brief_path is not None:
                        script.write_brief(brief_path, run_brief)
                accent = _narrator_accent(st)
                substituted = (
                    bool(st.spec.voice_library)
                    and family not in narrators_drawn
                    and not casting.narrator_is_chosen(st.spec, speech_config, cast_cfg)
                    and st.voice_name not in st.spec.voices
                )
                notice = casting.accent_notice(
                    st.spec,
                    accent,
                    voice=st.voice_name,
                    substituted=substituted,
                    routes=loaded_catalog,
                )
                if notice and notice not in notices:
                    _emit_run_notice(notice)

            def _mark_drawn_narrator(name: str, family: str) -> None:
                member = run_brief.ensure_speaker(name)
                member.varied = True
                if family in narrators_own_accent:
                    member.accent = casting.OWN_ACCENT

            def _is_narrator(speaker: str) -> bool:
                return speaker.lower() in {"narrator", run_brief.narrator.lower()}

            def _accent_for(speaker: str, family: str, caster: casting.RunCaster) -> str:
                """Return the accent asked of a speaker who already has a voice."""
                if _is_narrator(speaker) and family in narrators_own_accent:
                    return ""
                return caster.accent_for(speaker)

            def _narrator_accent(st: _RouteState) -> str:
                if casting.route_family(st.spec) in narrators_own_accent:
                    return ""
                return casting.speaker_accent(
                    configuration.get("cast"), "narrator", casting.scene_accent(speech_config, st.spec)
                )

            def _render_params_for(accent: str, voice: str, st: _RouteState) -> dict[str, Any]:
                return casting.request_params(
                    st.render_params,
                    casting.language_code(st.spec, accent, voice),
                    style=casting.baseline_style(st.spec, style_text, accent, voice),
                )

            def _accent_needs(speaker: str, st: _RouteState) -> tuple[str, bool, str | None]:
                """Return a speaker's language code, whether the voice does without it, and its baseline style."""
                if not st.spec.voice_library:
                    return "", False, None
                family, caster = _caster_for_state(st)
                voice = caster.assign(
                    speaker,
                    voice_hint=run_brief.voice_hint_for(speaker),
                    is_narrator=_is_narrator(speaker),
                )
                accent = _accent_for(speaker, family, caster)
                # A voice asked for no accent has only its own.
                native = not accent or casting.accent_support(st.spec, accent, voice) == "native"
                return (
                    casting.language_code(st.spec, accent, voice),
                    native,
                    casting.baseline_style(st.spec, style_text, accent, voice),
                )

            def _audible_accent(accent: str, voice: str, st: _RouteState) -> str:
                support = casting.accent_support(st.spec, accent, voice)
                return "" if support == "unavailable" else accent

            used_line_aliases: set[str] = set()
            assigned_line_meta: dict[int, tuple[str, str]] = {}

            def _resolve_line_identity(item: _PendingSegment, speaker: str) -> tuple[str, str]:
                cached_meta = assigned_line_meta.get(item.seq_index)
                if cached_meta is not None:
                    return cached_meta
                lid = item.line_id or ids.new_id("line")
                alias = item.alias
                if not alias:
                    alias = script.derive_line_alias(speaker, item.seq_index, existing=used_line_aliases)
                elif alias in used_line_aliases:
                    counter = 2
                    base = alias[:58].rstrip("-")
                    while f"{base}-{counter}" in used_line_aliases:
                        counter += 1
                    alias = f"{base}-{counter}"
                    used_line_aliases.add(alias)
                else:
                    used_line_aliases.add(alias)
                assigned_line_meta[item.seq_index] = (lid, alias)
                return lid, alias

            def _seed_for_item(item: _PendingSegment) -> int | None:
                if item.variant <= 0:
                    return None
                for entry in item.variations:
                    if entry.variant == item.variant and entry.seed is not None:
                        return int(entry.seed)
                return None

            def _delivery_for(
                item: _PendingSegment, speaker: str, dialect: dialects.DialectProfile
            ) -> str:
                # A stored script already carries its accent, which is composed afresh.
                tone = direction.strip(item.delivery) or casting.cast_style_for(
                    configuration.get("cast"), speaker
                )
                delivery = validate.lint_delivery(tone, expression=expression, dialect=dialect)
                if not delivery and not is_prebuilt and dialect.delivery_channel == "inline_bracket":
                    # Inline directions have no request-level style to carry the reading's baseline.
                    delivery = style_text.strip()
                if delivery or not dialect.honors_delivery or style_text.strip() or is_prebuilt:
                    return delivery
                return validate.register_delivery(run_brief.register, expression=expression, dialect=dialect)

            def _build_segment_for_item(
                item: _PendingSegment,
                st: _RouteState,
                route_dialect: dialects.DialectProfile,
                *,
                lexicon: dict[str, str] | None = None,
            ) -> tuple[script.Segment, str, str]:
                seg_seed = _seed_for_item(item)
                if item.prep_seg is None:
                    line_id, line_alias = _resolve_line_identity(item, "narrator")
                    narr_accent = _narrator_accent(st)
                    narr_style = (
                        style_text.strip()
                        or casting.cast_style_for(configuration.get("cast"), "narrator")
                    )
                    seg_style = (
                        casting.directed_style(
                            st.spec, direction.strip(narr_style), narr_accent, st.voice_name
                        )
                        if route_dialect.honors_delivery
                        else narr_style
                    )
                    seg = script.Segment(
                        id=f"seg-{item.seq_index:04d}",
                        render_key=script.render_key(
                            route=st.route,
                            model=st.model_id,
                            model_revision=st.model_revision,
                            sample_rate=st.adapter.sample_rate,
                            lang=st.lang_code,
                            voice_spec=st.voice_name,
                            render_params=_render_params_for(narr_accent, st.voice_name, st),
                            style=seg_style,
                            cues=(),
                            text=item.text,
                            lexicon=lexicon,
                            variant=item.variant,
                            seed=seg_seed,
                        ),
                        text=item.text,
                        speaker="narrator",
                        lang=st.lang_code,
                        style=seg_style,
                        cues=(),
                        kind=script.DEFAULT_KIND,
                        source_span=item.source_span,
                        route=st.route,
                        group=item.chunk_index,
                        line_id=line_id,
                        alias=line_alias,
                        group_title=item.group_title,
                        target_seconds=item.target_seconds,
                        variant=item.variant,
                        variations=item.variations,
                    )
                    narr_entry: dict[str, Any] = {
                        "family": casting.route_family(st.spec),
                        "voice": st.voice_name,
                    }
                    if narr_entry["family"] in narrators_drawn:
                        narr_entry["drawn"] = True
                    if _audible_accent(narr_accent, st.voice_name, st):
                        narr_entry["accent"] = narr_accent
                    frozen_cast["narrator"] = narr_entry
                    if status is not None:
                        status.name_cast(casting.described_cast(frozen_cast))
                    return seg, st.voice_name, st.lang_code

                family, caster = _caster_for_state(st)
                prev_notice_count = len(caster.notices)
                canonical_speaker = run_brief.canonical_speaker(item.speaker)
                is_narr = _is_narrator(canonical_speaker)
                seg_voice = caster.assign(
                    canonical_speaker,
                    voice_hint=run_brief.voice_hint_for(canonical_speaker),
                    is_narrator=is_narr,
                    brief=run_brief,
                )
                drawn = family in narrators_drawn if is_narr else caster.was_drawn(canonical_speaker)
                if is_narr and drawn:
                    _mark_drawn_narrator(canonical_speaker, family)
                for cast_notice in caster.notices[prev_notice_count:]:
                    if cast_notice not in notices:
                        _emit_run_notice(cast_notice)
                seg_accent = _accent_for(canonical_speaker, family, caster)
                speaker_entry: dict[str, Any] = {
                    "family": family,
                    "voice": seg_voice,
                }
                if _audible_accent(seg_accent, seg_voice, st):
                    speaker_entry["accent"] = seg_accent
                if drawn:
                    speaker_entry["drawn"] = True
                frozen_cast[canonical_speaker] = speaker_entry
                if status is not None:
                    status.name_cast(casting.described_cast(frozen_cast))
                if brief_path is not None:
                    script.write_brief(brief_path, run_brief)
                seg_lang = (
                    casting.kokoro_lang_for_voice(seg_voice, st.lang_code)
                    if st.route == adapters.LOCAL_ROUTE
                    else st.lang_code
                )
                allowed_cues = route_dialect.allowed_cues(expression)
                effective_cues = tuple(
                    c for c in item.cues if c.cue in allowed_cues
                )
                seg_delivery = _delivery_for(item, canonical_speaker, route_dialect)
                line_id, line_alias = _resolve_line_identity(item, canonical_speaker)
                if route_dialect.honors_delivery:
                    seg_delivery = casting.directed_style(st.spec, seg_delivery, seg_accent, seg_voice)
                seg = script.Segment(
                    id=f"seg-{item.seq_index:04d}",
                    render_key=script.render_key(
                        route=st.route,
                        model=st.model_id,
                        model_revision=st.model_revision,
                        sample_rate=st.adapter.sample_rate,
                        lang=seg_lang,
                        voice_spec=seg_voice,
                        render_params=_render_params_for(seg_accent, seg_voice, st),
                        style=seg_delivery,
                        cues=effective_cues,
                        text=item.text,
                        lexicon=lexicon,
                        variant=item.variant,
                        seed=seg_seed,
                    ),
                    text=item.text,
                    speaker=canonical_speaker,
                    lang=seg_lang,
                    style=seg_delivery,
                    cues=effective_cues,
                    kind=script.effective_kind(item.kind),
                    source_span=item.source_span,
                    route=st.route,
                    group=item.chunk_index,
                    line_id=line_id,
                    alias=line_alias,
                    group_title=item.group_title,
                    target_seconds=item.target_seconds,
                    variant=item.variant,
                    variations=item.variations,
                )
                return seg, seg_voice, seg_lang

            def _make_batch(
                batch_items: Sequence[_PendingSegment],
                state: _RouteState | None = None,
            ) -> tuple[tuple[script.Segment, ...], SynthesisRequest]:
                st = active if state is None else state
                route_dialect = dialects.dialect_for_route(st.route, st.spec)
                merged_lex = library.merge_lexicon(
                    run_brief.lexicon if expressive_mode else {},
                    proj_lexicon,
                )
                built_segs: list[script.Segment] = []
                speaker_voices_map: dict[str, str] = {}
                first_voice = st.voice_name
                first_lang = st.lang_code
                for idx, item in enumerate(batch_items):
                    seg, seg_voice, seg_lang = _build_segment_for_item(
                        item, st, route_dialect, lexicon=merged_lex
                    )
                    built_segs.append(seg)
                    if idx == 0:
                        first_voice = seg_voice
                        first_lang = seg_lang
                    if seg.speaker and seg_voice and seg.speaker not in speaker_voices_map:
                        speaker_voices_map[seg.speaker] = seg_voice
                lexicon_pairs = tuple(merged_lex.items()) if merged_lex else ()
                codes = {
                    casting.language_code(
                        st.spec,
                        frozen_cast.get(seg.speaker, {}).get("accent", ""),
                        speaker_voices_map.get(seg.speaker, first_voice),
                    )
                    for seg in built_segs
                }
                batch_seed = _seed_for_item(batch_items[0]) if len(batch_items) == 1 else None
                held_style = casting.baseline_style(
                    st.spec,
                    style_text,
                    frozen_cast.get(built_segs[0].speaker, {}).get("accent", ""),
                    first_voice,
                )
                req = SynthesisRequest(
                    segments=tuple(built_segs),
                    voice=first_voice,
                    lang=first_lang,
                    speed=st.gen_speed,
                    device=gen_device,
                    style=style_text if held_style is None else held_style,
                    no_style=held_style == "",
                    previous_text=batch_items[0].previous_text,
                    next_text=batch_items[-1].next_text,
                    speaker_voices=tuple(speaker_voices_map.items()),
                    lexicon=lexicon_pairs,
                    seed=batch_seed,
                    lead=should_play and batch_items[0].seq_index == 1,
                    language_code=codes.pop() if len(codes) == 1 else "",
                )
                return tuple(built_segs), req

            def _rendered_item_len(
                item: _PendingSegment,
                route_dialect: dialects.DialectProfile,
                st: _RouteState,
            ) -> int:
                allowed_cues = route_dialect.allowed_cues(expression)
                effective_cues = tuple(c for c in item.cues if c.cue in allowed_cues)
                seg_speaker = run_brief.canonical_speaker(item.speaker)
                seg_delivery = _delivery_for(item, seg_speaker, route_dialect)
                item_accent = casting.speaker_accent(
                    configuration.get("cast"), seg_speaker, casting.scene_accent(speech_config, st.spec)
                )
                if item_accent and route_dialect.honors_delivery:
                    # The voice is not cast yet, so allow for the direction it may need.
                    seg_delivery = casting.compose_accent_style(
                        seg_delivery, item_accent, model=st.spec.model
                    )
                probe = script.Segment(
                    id="",
                    render_key="",
                    text=item.text,
                    speaker=item.speaker,
                    style=seg_delivery,
                    cues=effective_cues,
                )
                return len(dialects.render_segment_text(probe, route_dialect))

            def _packing_unit(
                item: _PendingSegment,
                route_dialect: dialects.DialectProfile,
                st: _RouteState,
            ) -> packing.Unit:
                speaker = run_brief.canonical_speaker(item.speaker)
                code, native, style = (
                    ("", False, None) if item.prep_seg is None else _accent_needs(speaker, st)
                )
                return packing.Unit(
                    speaker=speaker.lower(),
                    chars=_rendered_item_len(item, route_dialect, st),
                    group=item.chunk_index,
                    delivery=_delivery_for(item, speaker, route_dialect),
                    heading=item.kind == "heading",
                    question=packing.asks(item.text),
                    alone=item.prep_seg is None or item.variant > 0,
                    language_code=code,
                    native_accent=native,
                    style=style,
                )

            def _audio_cache_can_read(st: _RouteState) -> bool:
                return (
                    cache_enabled
                    and resolved_keep != "nothing"
                    and st.route != "fixture:silence"
                )

            def _audio_cache_can_write(st: _RouteState) -> bool:
                return (
                    cache_enabled
                    and resolved_keep == "everything"
                    and st.route != "fixture:silence"
                )

            def _iter_pcm_slices(pcm: bytes) -> Iterator[bytes]:
                raw_step = max(SAMPLE_WIDTH, (sample_rate * SAMPLE_WIDTH) // 10)
                step = raw_step - (raw_step % SAMPLE_WIDTH)
                for offset in range(0, len(pcm), step):
                    yield pcm[offset : offset + step]

            pauses = continuity.RequestPauses(sample_rate)
            previous_segment: script.Segment | None = None
            pending_text: list[dict[str, Any]] = []

            def _write_out_frame(
                out_frame: bytes,
                route_state: _RouteState,
                *,
                cached: bool = False,
                capture: list[bytes] | None = None,
            ) -> bool:
                gap, original = pauses.feed(out_frame)
                if not original:
                    return False
                if gap:
                    before = frames_written
                    if _write_pcm(bytes(gap * SAMPLE_WIDTH), route_state, cached=True):
                        pauses.inserted = (frames_written - before) // SAMPLE_WIDTH
                        return True
                _emit_pending_text()
                return _write_pcm(original, route_state, cached=cached, capture=capture)

            def _emit_pending_text() -> None:
                if status is not None:
                    for event in pending_text:
                        event["start_sample"] += pauses.inserted
                        status.emit("text", **event)
                pending_text.clear()

            def _write_pcm(
                out_frame: bytes,
                route_state: _RouteState,
                *,
                cached: bool = False,
                capture: list[bytes] | None = None,
            ) -> bool:
                nonlocal frames_written, clip_hit, first_audio_emitted, playing_emitted
                if not out_frame:
                    return False
                if max_audio_bytes is not None:
                    remaining_bytes = max_audio_bytes - frames_written
                    if remaining_bytes <= 0:
                        clip_hit = True
                        run_cancel.cancel()
                        return True
                    if len(out_frame) >= remaining_bytes:
                        out_frame = out_frame[
                            : remaining_bytes - (remaining_bytes % SAMPLE_WIDTH)
                        ]
                        clip_hit = True
                if out_frame:
                    is_first_audio = timings.first_audio is None
                    if is_first_audio:
                        timings.first_audio = timings.mark()
                        if status is not None and not first_audio_emitted:
                            first_audio_emitted = True
                            status.emit(
                                "first_audio",
                                route=route_state.route,
                                first_audio_seconds=round(timings.first_audio, 3),
                            )
                    frames_written += len(out_frame)
                    if not cached:
                        route_state.audio_bytes_rendered += len(out_frame)
                    if capture is not None:
                        capture.append(out_frame)
                    if player is not None:
                        player.write(out_frame)
                        if status is not None and not playing_emitted and not player.stopped:
                            playing_emitted = True
                            status.emit(
                                "playing",
                                route=route_state.route,
                                sample_rate=sample_rate,
                            )
                    if sink is not None:
                        sink.write(out_frame)
                    if is_first_audio and auto_prune_eligible and not auto_prune_started:
                        _start_auto_prune(route_state.route)
                if clip_hit or (player is not None and player.stopped) or run_cancel.is_cancelled:
                    run_cancel.cancel()
                    return True
                return False

            def _emit_frames(
                stream_frames: Iterable[bytes],
                *,
                src_rate: int,
                route_state: _RouteState,
                cached: bool = False,
                capture: list[bytes] | None = None,
            ) -> None:
                resampler = (
                    playback_mod.PcmResampler(src_rate, sample_rate)
                    if src_rate != sample_rate
                    else None
                )
                try:
                    for raw_frame in stream_frames:
                        out = resampler.process(raw_frame) if resampler is not None else raw_frame
                        if _write_out_frame(out, route_state, cached=cached, capture=capture):
                            return
                        if clip_hit or (player is not None and player.stopped) or run_cancel.is_cancelled:
                            return
                finally:
                    if (
                        resampler is not None
                        and not clip_hit
                        and not run_cancel.is_cancelled
                        and not (player is not None and player.stopped)
                    ):
                        _write_out_frame(
                            resampler.flush(),
                            route_state,
                            cached=cached,
                            capture=capture,
                        )

            def _estimated_segment_ranges(
                batch_segments: Sequence[script.Segment],
                start_sample: int,
                end_sample: int,
            ) -> list[tuple[int, int]]:
                total_samples = max(0, end_sample - start_sample)
                if len(batch_segments) <= 1 or total_samples == 0:
                    return [(start_sample, end_sample) for _ in batch_segments]
                weights = [max(1, len(seg.text.strip())) for seg in batch_segments]
                total_weight = sum(weights)
                ranges: list[tuple[int, int]] = []
                cursor = start_sample
                cum_weight = 0
                for idx, weight in enumerate(weights):
                    cum_weight += weight
                    if idx == len(batch_segments) - 1:
                        seg_end = end_sample
                    else:
                        seg_end = start_sample + int(round(total_samples * (cum_weight / total_weight)))
                        seg_end = max(cursor, min(end_sample, seg_end))
                    ranges.append((cursor, seg_end))
                    cursor = seg_end
                return ranges

            recorded_seq_indices: set[int] = set()
            recorded_chunk_indices: set[int] = set()
            segment_pos_by_id: dict[str, int] = {}

            def _replace_recorded_segments(batch_segments: Sequence[script.Segment]) -> None:
                changed = False
                for segment in batch_segments:
                    pos = segment_pos_by_id.get(segment.id)
                    if pos is not None:
                        segments[pos] = segment
                        changed = True
                if changed and script_path is not None:
                    script.write_script(script_path, segments, change_summary=change_summary)

            def _record_batch_start(
                batch_items: Sequence[_PendingSegment],
                batch_segments: Sequence[script.Segment],
                *,
                estimated_total_samples: int = 0,
            ) -> int:
                start_sample = frames_written // SAMPLE_WIDTH
                source = stream_source if isinstance(stream_source, str) and not is_prebuilt else ""
                pauses.begin(continuity.pause_ms(previous_segment, batch_segments[0], source))
                est_ranges = (
                    _estimated_segment_ranges(
                        batch_segments, start_sample, start_sample + estimated_total_samples
                    )
                    if estimated_total_samples > 0 and len(batch_segments) > 1
                    else [(start_sample, start_sample) for _ in batch_segments]
                )
                for item, segment, (seg_start, _) in zip(batch_items, batch_segments, est_ranges):
                    if (
                        item.prepared is not None
                        and item.is_first_in_chunk
                        and item.chunk_index not in recorded_chunk_indices
                    ):
                        results.append(item.prepared)
                        recorded_chunk_indices.add(item.chunk_index)
                    if item.seq_index in recorded_seq_indices:
                        pos = segment_pos_by_id.get(segment.id)
                        if pos is not None:
                            segments[pos] = segment
                        continue
                    recorded_seq_indices.add(item.seq_index)
                    text = segment.text.strip()
                    if text and speech_file is not None:
                        speech_file.write(("\n\n" if any(spoken) else "") + text)
                        speech_file.flush()
                    spoken.append(text)
                    segment_pos_by_id[segment.id] = len(segments)
                    segments.append(segment)
                    if status is not None and text:
                        # The player shows what is actually spoken (post-prep) and lights the
                        # passage under the playhead, so each segment carries its first sample.
                        pending_text.append({
                            "index": item.seq_index,
                            "start_sample": seg_start,
                            "sample_rate": sample_rate,
                            "text": text[:TEXT_EVENT_CHARS],
                            "title": item.prepared.title if item.seq_index == 1 and item.prepared else None,
                        })
                if not pauses.needed:
                    _emit_pending_text()
                if script_path is not None:
                    script.write_script(script_path, segments, change_summary=change_summary)
                return start_sample

            def _record_batch(
                batch_segments: Sequence[script.Segment],
                start_sample: int,
                end_sample: int,
                *,
                cache_key: str,
                cached: bool,
                complete: bool,
            ) -> None:
                if not batch_segments:
                    return
                run.record_batch(
                    {
                        "cache_key": cache_key,
                        "start_sample": int(start_sample),
                        "end_sample": int(end_sample),
                        "segment_ids": [seg.id for seg in batch_segments],
                        "cached": bool(cached),
                        "complete": bool(complete),
                    }
                )

            def _close_partial_batch(
                batch_segments: Sequence[script.Segment],
                start_sample: int,
                *,
                cache_key: str = "",
                cached: bool = False,
            ) -> None:
                start_sample += pauses.inserted
                end_sample = frames_written // SAMPLE_WIDTH
                if end_sample <= start_sample:
                    return
                if len(batch_segments) == 1:
                    seg = batch_segments[0]
                    timeline_writer.append(
                        script.TimelineEntry(
                            segment_id=seg.id,
                            render_key=seg.render_key,
                            sample_rate=sample_rate,
                            start_sample=start_sample,
                            end_sample=end_sample,
                            speaker=seg.speaker,
                            kind=seg.kind,
                            source_span=seg.source_span,
                            route=seg.route,
                            partial=True,
                            line_id=seg.line_id,
                            alias=seg.alias,
                            group=seg.group,
                            group_title=seg.group_title,
                        )
                    )
                else:
                    ranges = _estimated_segment_ranges(batch_segments, start_sample, end_sample)
                    for seg, (seg_start, seg_end) in zip(batch_segments, ranges):
                        timeline_writer.append(
                            script.TimelineEntry(
                                segment_id=seg.id,
                                render_key=seg.render_key,
                                sample_rate=sample_rate,
                                start_sample=seg_start,
                                end_sample=seg_end,
                                speaker=seg.speaker,
                                kind=seg.kind,
                                source_span=seg.source_span,
                                route=seg.route,
                                extent="estimated",
                                partial=True,
                                line_id=seg.line_id,
                                alias=seg.alias,
                                group=seg.group,
                                group_title=seg.group_title,
                            )
                        )
                _record_batch(
                    batch_segments,
                    start_sample,
                    end_sample,
                    cache_key=cache_key,
                    cached=cached,
                    complete=False,
                )

            def _finalize_batch(
                batch_segments: Sequence[script.Segment],
                seg_state: _RouteState,
                start_sample: int,
                *,
                chunk_cost: float | None,
                cost_already_settled: bool,
                cached: bool = False,
                cache_key: str = "",
                captured_pcm: list[bytes] | None = None,
                partial: bool = False,
            ) -> None:
                nonlocal audio_cache_dirty, previous_segment
                if pauses.pending and not run_cancel.is_cancelled:
                    _emit_pending_text()
                    _write_pcm(pauses.finish(), seg_state, cached=cached, capture=captured_pcm)
                previous_segment = batch_segments[-1]
                start_sample += pauses.inserted
                end_sample = frames_written // SAMPLE_WIDTH
                batch_seconds = (end_sample - start_sample) / sample_rate
                total_chars = sum(len(seg.text) for seg in batch_segments)
                is_complete = (
                    not partial
                    and not clip_hit
                    and not run_cancel.is_cancelled
                    and not (player is not None and player.stopped)
                    and end_sample > start_sample
                )
                if cached:
                    seg_state.chunks_cached += 1
                    seg_state.chars_cached += total_chars
                    for seg in batch_segments:
                        cached_segment_ids.add(seg.id)
                else:
                    seg_state.chunks_rendered += 1
                    seg_state.chars_rendered += total_chars
                    if not cost_already_settled:
                        if chunk_cost is not None:
                            seg_state.cost_guard.record_actual(float(chunk_cost))
                        elif seg_state.adapter.cost_basis() == "metered":
                            seg_state.cost_guard.record_actual(
                                seg_state.spec.actual_usd(
                                    chars=total_chars, audio_seconds=batch_seconds
                                )
                            )
                    if not seg_state.spec.is_local and not clip_hit and not run_cancel.is_cancelled:
                        joined_text = "\n\n".join(seg.text for seg in batch_segments if seg.text)
                        try:
                            policy.check_audio_plausibility(
                                joined_text,
                                batch_seconds,
                                seg_state.spec.chars_per_second,
                            )
                        except BaseException:
                            _record_batch(
                                batch_segments,
                                start_sample,
                                end_sample,
                                cache_key=cache_key,
                                cached=cached,
                                complete=False,
                            )
                            raise
                if end_sample > start_sample:
                    if len(batch_segments) == 1:
                        seg = batch_segments[0]
                        timeline_writer.append(
                            script.TimelineEntry(
                                segment_id=seg.id,
                                render_key=seg.render_key,
                                sample_rate=sample_rate,
                                start_sample=start_sample,
                                end_sample=end_sample,
                                speaker=seg.speaker,
                                kind=seg.kind,
                                source_span=seg.source_span,
                                route=seg.route,
                                partial=partial,
                                line_id=seg.line_id,
                                alias=seg.alias,
                                group=seg.group,
                                group_title=seg.group_title,
                            )
                        )
                    else:
                        ranges = _estimated_segment_ranges(batch_segments, start_sample, end_sample)
                        for seg, (seg_start, seg_end) in zip(batch_segments, ranges):
                            timeline_writer.append(
                                script.TimelineEntry(
                                    segment_id=seg.id,
                                    render_key=seg.render_key,
                                    sample_rate=sample_rate,
                                    start_sample=seg_start,
                                    end_sample=seg_end,
                                    speaker=seg.speaker,
                                    kind=seg.kind,
                                    source_span=seg.source_span,
                                    route=seg.route,
                                    extent="estimated",
                                    partial=partial,
                                    line_id=seg.line_id,
                                    alias=seg.alias,
                                    group=seg.group,
                                    group_title=seg.group_title,
                                )
                            )
                if (
                    not cached
                    and _audio_cache_can_write(seg_state)
                    and is_complete
                    and not midstream_fallback_occurred
                    and cache_key
                    and captured_pcm
                ):
                    pcm_bytes = b"".join(captured_pcm)
                    if pcm_bytes:
                        try:
                            cache.put_audio(
                                cache_key,
                                sample_rate,
                                pcm_bytes,
                                evict=False,
                            )
                            audio_cache_dirty = True
                        except OSError as cache_err:
                            _emit_run_notice(f"could not write audio cache: {cache_err}")
                if end_sample > start_sample or not is_complete:
                    _record_batch(
                        batch_segments,
                        start_sample,
                        end_sample,
                        cache_key=cache_key,
                        cached=cached,
                        complete=is_complete,
                    )

            pending_segments: deque[_PendingSegment] = deque()
            prepared_exhausted = is_prebuilt
            pulled_chunk_index = 0
            next_seq_index = 0
            recent_spoken_tail = ""

            if prebuilt_script is not None:
                _settle_narrator(active)
                if timings.first_prepared is None:
                    timings.first_prepared = timings.mark()
                    if warming is not None and not warming.result():
                        active.adapter.use_daemon = False
                route_max_chars = active.spec.max_chars if active.spec.max_chars > 0 else 0
                raw_prebuilt = list(prebuilt_script.segments)
                if clip is not None and clip[0] == "chars":
                    char_budget = max(1, int(clip[1]))
                    clipped_prebuilt: list[script.Segment] = []
                    consumed = 0
                    for seg in raw_prebuilt:
                        if consumed >= char_budget:
                            break
                        rem = char_budget - consumed
                        if len(seg.text) <= rem:
                            clipped_prebuilt.append(seg)
                            consumed += len(seg.text)
                        else:
                            clipped_text = seg.text[:rem].rstrip()
                            if clipped_text:
                                clipped_cues = tuple(
                                    c for c in seg.cues if c.at <= len(clipped_text)
                                )
                                clipped_prebuilt.append(
                                    script.Segment(
                                        id=seg.id,
                                        render_key=seg.render_key,
                                        text=clipped_text,
                                        speaker=seg.speaker,
                                        lang=seg.lang,
                                        style=seg.style,
                                        cues=clipped_cues,
                                        kind=seg.kind,
                                        source_span=seg.source_span,
                                        route=seg.route,
                                        group=seg.group,
                                        line_id=seg.line_id,
                                        alias=seg.alias,
                                        group_title=seg.group_title,
                                        target_seconds=seg.target_seconds,
                                        variant=seg.variant,
                                        variations=seg.variations,
                                    )
                                )
                            break
                    raw_prebuilt = clipped_prebuilt

                expanded_prebuilt: list[tuple[script.Segment, str, tuple[script.PointCue, ...], int]] = []
                for seg in raw_prebuilt:
                    if route_max_chars > 0 and len(seg.text) > route_max_chars:
                        for piece_idx, (p_text, p_cues) in enumerate(
                            script.split_text_with_cues(seg.text, seg.cues, route_max_chars)
                        ):
                            expanded_prebuilt.append((seg, p_text, p_cues, piece_idx))
                    else:
                        expanded_prebuilt.append((seg, seg.text, seg.cues, 0))

                prev_group_seen: int | None = None
                for pos, (seg, p_text, p_cues, piece_idx) in enumerate(expanded_prebuilt):
                    next_seq_index += 1
                    prev_text = recent_spoken_tail
                    upcoming_parts = [pt for _, pt, _, _ in expanded_prebuilt[pos + 1 :] if pt]
                    seg_next = " ".join(upcoming_parts)[:200] if upcoming_parts else ""
                    if p_text:
                        combined_prev = f"{recent_spoken_tail} {p_text}".strip()
                        recent_spoken_tail = combined_prev[-200:]
                    is_first_in_group = prev_group_seen != seg.group
                    prev_group_seen = seg.group
                    pseg = (
                        prep.PreparedSegment(
                            speaker=seg.speaker,
                            delivery=seg.style,
                            kind=seg.kind,
                            text=p_text,
                            cues=p_cues,
                        )
                        if expressive_mode
                        else None
                    )
                    piece_line_id = seg.line_id if piece_idx == 0 else ""
                    piece_alias = (
                        seg.alias
                        if piece_idx == 0
                        else (f"{seg.alias}-p{piece_idx + 1}" if seg.alias else "")
                    )
                    pending_segments.append(
                        _PendingSegment(
                            seq_index=next_seq_index,
                            chunk_index=seg.group,
                            is_first_in_chunk=is_first_in_group,
                            prepared=None,
                            prep_seg=pseg,
                            speaker=seg.speaker if expressive_mode else "narrator",
                            delivery=seg.style if expressive_mode else style_text,
                            kind=seg.kind if expressive_mode else script.DEFAULT_KIND,
                            text=p_text,
                            cues=p_cues if expressive_mode else (),
                            previous_text=prev_text,
                            next_text=seg_next,
                            source_span=seg.source_span,
                            line_id=piece_line_id,
                            alias=piece_alias,
                            group_title=seg.group_title,
                            target_seconds=seg.target_seconds if piece_idx == 0 else None,
                            variant=seg.variant if piece_idx == 0 else 0,
                            variations=seg.variations if piece_idx == 0 else (),
                        )
                    )

            def _resplit_pending_for_limit(limit: int) -> None:
                """Split already-prepared pending segments exceeding ``limit`` without re-prepping."""
                nonlocal next_seq_index
                if limit <= 0 or not pending_segments:
                    return
                if not any(len(it.text) > limit for it in pending_segments):
                    return
                old_items = list(pending_segments)
                pending_segments.clear()
                cursor_seq = min(it.seq_index for it in old_items)
                for it in old_items:
                    if len(it.text) <= limit:
                        pending_segments.append(
                            _PendingSegment(
                                seq_index=cursor_seq,
                                chunk_index=it.chunk_index,
                                is_first_in_chunk=it.is_first_in_chunk,
                                prepared=it.prepared,
                                prep_seg=it.prep_seg,
                                speaker=it.speaker,
                                delivery=it.delivery,
                                kind=it.kind,
                                text=it.text,
                                cues=it.cues,
                                previous_text=it.previous_text,
                                next_text=it.next_text,
                                source_span=it.source_span,
                                line_id=it.line_id,
                                alias=it.alias,
                                group_title=it.group_title,
                            )
                        )
                        cursor_seq += 1
                        continue
                    pieces = script.split_text_with_cues(it.text, it.cues, limit)
                    prev_ctx = it.previous_text
                    for p_idx, (p_text, p_cues) in enumerate(pieces):
                        upcoming = [pt for pt, _ in pieces[p_idx + 1 :] if pt]
                        if it.next_text:
                            upcoming.append(it.next_text)
                        next_ctx = " ".join(upcoming)[:200] if upcoming else ""
                        p_prep_seg = (
                            prep.PreparedSegment(
                                speaker=it.prep_seg.speaker,
                                delivery=it.prep_seg.delivery,
                                kind=it.prep_seg.kind,
                                text=p_text,
                                cues=p_cues,
                            )
                            if it.prep_seg is not None
                            else None
                        )
                        pending_segments.append(
                            _PendingSegment(
                                seq_index=cursor_seq,
                                chunk_index=it.chunk_index,
                                is_first_in_chunk=(it.is_first_in_chunk and p_idx == 0),
                                prepared=it.prepared,
                                prep_seg=p_prep_seg,
                                speaker=it.speaker,
                                delivery=it.delivery,
                                kind=it.kind,
                                text=p_text,
                                cues=p_cues,
                                previous_text=prev_ctx,
                                next_text=next_ctx,
                                source_span=it.source_span,
                                line_id=it.line_id if p_idx == 0 else "",
                                alias=(
                                    it.alias
                                    if p_idx == 0
                                    else (f"{it.alias}-p{p_idx + 1}" if it.alias else "")
                                ),
                                group_title=it.group_title,
                            )
                        )
                        if p_text:
                            prev_ctx = f"{prev_ctx} {p_text}".strip()[-200:]
                        cursor_seq += 1
                next_seq_index = max(next_seq_index, cursor_seq - 1)

            def _emit_prepping() -> None:
                nonlocal prep_emitted
                if status is not None and not prep_emitted and prep_backend != "none":
                    prep_emitted = True
                    status.emit("prepping", route=active.route, prep_backend=prep_backend)

            def _must_wait_for_preparation() -> bool:
                """Whether the window has nothing to send until the next chunk is prepared.

                A pending chunk is always whole, so no request is cut short by
                one that has yet to arrive. An error waits its turn too: what
                precedes it is spoken first.
                """
                if background_pull is None or pending_segments or prepared_exhausted:
                    return False
                if not background_pull.ready():
                    _emit_prepping()
                    return True
                return background_pull.failed and bool(in_flight_slots or ready_slots or retry_slots)

            def _ensure_pending_segments() -> bool:
                nonlocal prepared_exhausted, pulled_chunk_index, next_seq_index, recent_spoken_tail
                while not pending_segments:
                    if prepared_exhausted:
                        return False
                    _emit_prepping()
                    try:
                        prepared = next(prepared_iter)
                    except StopIteration:
                        prepared_exhausted = True
                        return False
                    except InterruptedError:
                        if run_cancel.is_cancelled:
                            prepared_exhausted = True
                            return False
                        raise
                    pulled_chunk_index += 1
                    if timings.first_prepared is None:
                        timings.first_prepared = timings.mark()
                        if warming is not None and not warming.result():
                            active.adapter.use_daemon = False
                    if prepared.validation_notice:
                        _emit_run_notice(prepared.validation_notice)
                    chunk_span = (
                        spans[pulled_chunk_index - 1]
                        if pulled_chunk_index - 1 < len(spans)
                        else None
                    )
                    chunk_next_text = (
                        parts_list[pulled_chunk_index]
                        if (not is_streaming and pulled_chunk_index < len(parts_list))
                        else ""
                    )

                    route_max_chars = active.spec.max_chars if prep_enabled else 0

                    if prepared.brief is not None and expressive_mode:
                        run_brief.merge(prepared.brief)
                    if not narrator_voices:
                        _settle_narrator(active, opening_excerpt or prepared.text)

                    if not expressive_mode:
                        pieces = (
                            script.split_text_with_cues(prepared.text, (), route_max_chars)
                            if (route_max_chars > 0 and len(prepared.text) > route_max_chars)
                            else [(prepared.text, ())]
                        )
                        for p_idx, (p_text, _) in enumerate(pieces):
                            next_seq_index += 1
                            prev_text = recent_spoken_tail
                            upcoming_parts = [pt for pt, _ in pieces[p_idx + 1 :] if pt]
                            if chunk_next_text:
                                upcoming_parts.append(chunk_next_text)
                            piece_next = " ".join(upcoming_parts)[:200] if upcoming_parts else ""
                            if p_text:
                                combined_prev = f"{recent_spoken_tail} {p_text}".strip()
                                recent_spoken_tail = combined_prev[-200:]
                            pending_segments.append(
                                _PendingSegment(
                                    seq_index=next_seq_index,
                                    chunk_index=pulled_chunk_index,
                                    is_first_in_chunk=(p_idx == 0),
                                    prepared=prepared,
                                    prep_seg=None,
                                    speaker="narrator",
                                    delivery=style_text,
                                    kind=script.DEFAULT_KIND,
                                    text=p_text,
                                    cues=(),
                                    previous_text=prev_text,
                                    next_text=piece_next,
                                    source_span=chunk_span,
                                )
                            )
                        return True

                    chunk_segs = list(prepared.segments)
                    if not chunk_segs:
                        cleaned_fallback = prepared.text.strip()
                        if cleaned_fallback:
                            chunk_segs = [
                                prep.PreparedSegment(
                                    speaker="narrator",
                                    delivery="",
                                    kind=script.DEFAULT_KIND,
                                    text=cleaned_fallback,
                                    cues=(),
                                )
                            ]
                    prep._ensure_brief_speakers(run_brief, chunk_segs)
                    if brief_path is not None:
                        script.write_brief(brief_path, run_brief)

                    expanded_segs: list[prep.PreparedSegment] = []
                    for pseg in chunk_segs:
                        if route_max_chars > 0 and len(pseg.text) > route_max_chars:
                            for p_text, p_cues in script.split_text_with_cues(
                                pseg.text, pseg.cues, route_max_chars
                            ):
                                expanded_segs.append(
                                    prep.PreparedSegment(
                                        speaker=pseg.speaker,
                                        delivery=pseg.delivery,
                                        kind=pseg.kind,
                                        text=p_text,
                                        cues=p_cues,
                                    )
                                )
                        else:
                            expanded_segs.append(pseg)

                    for pos, pseg in enumerate(expanded_segs):
                        next_seq_index += 1
                        prev_text = recent_spoken_tail
                        upcoming_parts = [s.text for s in expanded_segs[pos + 1 :] if s.text]
                        if chunk_next_text:
                            upcoming_parts.append(chunk_next_text)
                        seg_next = " ".join(upcoming_parts)[:200] if upcoming_parts else ""
                        if pseg.text:
                            combined_prev = f"{recent_spoken_tail} {pseg.text}".strip()
                            recent_spoken_tail = combined_prev[-200:]
                        pending_segments.append(
                            _PendingSegment(
                                seq_index=next_seq_index,
                                chunk_index=pulled_chunk_index,
                                is_first_in_chunk=(pos == 0),
                                prepared=prepared,
                                prep_seg=pseg,
                                speaker=pseg.speaker,
                                delivery=pseg.delivery,
                                kind=pseg.kind,
                                text=pseg.text,
                                cues=pseg.cues,
                                previous_text=prev_text,
                                next_text=seg_next,
                                source_span=chunk_span,
                            )
                        )
                return bool(pending_segments)

            def _pull_next_batch(state: _RouteState | None = None) -> list[_PendingSegment] | None:
                if not _ensure_pending_segments():
                    return None
                st = active if state is None else state
                policy_for_route = packing.resolve(st.spec, configuration, no_pack=no_pack)
                route_dialect = dialects.dialect_for_route(st.route, st.spec)
                units = (_packing_unit(item, route_dialect, st) for item in pending_segments)
                opening = pending_segments[0].seq_index == 1
                count = packing.take(policy_for_route, units, opening=opening)
                return [pending_segments.popleft() for _ in range(count)]

            def _estimate_chunk_audio_s(text: str, spec: catalog.RouteSpec) -> float:
                cleaned = text.strip()
                if not cleaned:
                    return 0.0
                return breaks.spoken_length(cleaned) / max(float(spec.chars_per_second), 1.0)

            def _settle_slot_cost(slot: _WindowSlot, frames: list[bytes], chunk_cost: float | None) -> float:
                rate = slot.state.adapter.sample_rate
                actual_s = (sum(len(f) for f in frames) // SAMPLE_WIDTH) / rate
                if not slot.cost_settled:
                    if chunk_cost is not None:
                        settled = float(chunk_cost)
                    elif slot.state.adapter.cost_basis() == "metered":
                        settled = slot.state.spec.actual_usd(
                            chars=slot.total_chars,
                            audio_seconds=actual_s,
                        )
                    else:
                        settled = 0.0
                    slot.state.cost_guard.settle_synth_chunk(slot.reserved_usd, settled)
                    slot.cost_settled = True
                return actual_s

            def _release_slot_cost(slot: _WindowSlot) -> None:
                if not slot.cost_settled:
                    slot.state.cost_guard.release_synth_chunk(slot.reserved_usd)
                    slot.cost_settled = True

            def _settle_partial_slot_cost(slot: _WindowSlot) -> None:
                """Settle a failed partial request's known cost, or retain its reservation."""
                if slot.cost_settled:
                    return
                if slot.cost_usd is not None:
                    slot.state.cost_guard.settle_synth_chunk(
                        slot.reserved_usd, float(slot.cost_usd)
                    )
                slot.cost_settled = True

            # Bounded render window state for non-local, non-streaming cloud routes.
            effective_limit = configured_max_in_flight
            consecutive_successes = 0
            in_flight_slots: dict[int, _WindowSlot] = {}
            ready_slots: dict[int, _WindowSlot] = {}
            retry_slots: dict[int, _WindowSlot] = {}
            next_emit_index = 1
            window_halted_by_error = False
            cost_blocked: tuple[tuple[_PendingSegment, ...], BaseException] | None = None
            done_event = threading.Event()
            window_cancel = CancelToken()
            run_cancel.register_closer(done_event.set)
            run_cancel.register_closer(window_cancel.cancel)

            def _reset_window_cancel() -> None:
                nonlocal window_cancel
                run_cancel.unregister_closer(window_cancel.cancel)
                window_cancel.cancel()
                window_cancel = CancelToken()
                run_cancel.register_closer(window_cancel.cancel)

            def _requeue_items(items_to_requeue: Iterable[_PendingSegment]) -> None:
                by_seq = {it.seq_index: it for it in items_to_requeue}
                for idx in sorted(by_seq, reverse=True):
                    pending_segments.appendleft(by_seq[idx])

            def _discard_window(*, requeue: bool) -> None:
                nonlocal window_halted_by_error, cost_blocked
                _reset_window_cancel()
                requeue_items: dict[int, _PendingSegment] = {}
                for slot in list(in_flight_slots.values()):
                    if slot.future is not None:
                        slot.future.cancel()
                        if (
                            slot.future.done()
                            and not slot.future.cancelled()
                            and slot.future.exception() is None
                        ):
                            p_frames, p_cost = slot.future.result()
                            _settle_slot_cost(slot, p_frames, p_cost)
                        elif slot.stream_started:
                            _settle_partial_slot_cost(slot)
                        else:
                            _release_slot_cost(slot)
                    elif slot.stream_started:
                        _settle_partial_slot_cost(slot)
                    else:
                        _release_slot_cost(slot)
                    if requeue:
                        for it in slot.items:
                            requeue_items[it.seq_index] = it
                in_flight_slots.clear()
                for slot in list(retry_slots.values()):
                    _release_slot_cost(slot)
                    if requeue:
                        for it in slot.items:
                            requeue_items[it.seq_index] = it
                retry_slots.clear()
                for slot in list(ready_slots.values()):
                    if slot.error is not None:
                        if slot.stream_started:
                            _settle_partial_slot_cost(slot)
                        else:
                            _release_slot_cost(slot)
                    if requeue:
                        for it in slot.items:
                            requeue_items[it.seq_index] = it
                ready_slots.clear()
                if cost_blocked is not None:
                    if requeue:
                        for it in cost_blocked[0]:
                            requeue_items[it.seq_index] = it
                    cost_blocked = None
                window_halted_by_error = False
                if requeue and requeue_items:
                    _requeue_items(requeue_items.values())

            def _can_issue_under_horizon(next_est_s: float) -> bool:
                if player is None or active.spec.is_local or horizon_seconds <= 0.0:
                    return True
                playhead_fn = getattr(player, "playhead_seconds", None)
                if not callable(playhead_fn):
                    return True
                playhead = playhead_fn()
                if playhead is None:
                    return True
                synthesized = _seconds(frames_written, sample_rate)
                buffered_s = sum(
                    s.actual_audio_s for s in ready_slots.values() if s.error is None
                )
                in_flight_est_s = sum(
                    max(
                        0.0,
                        s.estimated_audio_s
                        - (s.emitted_src_bytes / (s.state.adapter.sample_rate * SAMPLE_WIDTH)),
                    )
                    for s in in_flight_slots.values()
                ) + sum(s.estimated_audio_s for s in retry_slots.values())
                ahead = (synthesized + buffered_s + in_flight_est_s) - playhead
                if packing.within_horizon(ahead, next_est_s, horizon_seconds):
                    return True
                # Allow one chunk when nothing is in flight or buffered and playback
                # is caught up, so a chunk longer than horizon_seconds cannot deadlock.
                if (
                    not in_flight_slots
                    and not ready_slots
                    and not retry_slots
                    and (synthesized - playhead) <= horizon_seconds
                    and (synthesized <= playhead or frames_written == 0)
                ):
                    return True
                return False

            def _submit_slot(slot: _WindowSlot) -> None:
                nonlocal synth_emitted, peak_in_flight
                assert render_pool is not None
                if status is not None and not synth_emitted:
                    synth_emitted = True
                    status.emit("synthesizing", route=active.route, prep_backend=prep_backend)
                known_total = max(len(parts_list), len(pending_segments) + len(in_flight_slots) + 1)
                cap = min(effective_limit, known_total) if parts_list else effective_limit
                slot.dispatched_limit = max(1, cap)
                with slot.frame_lock:
                    slot.pending_frames.clear()

                def _on_frame(frame: bytes, s: _WindowSlot = slot) -> None:
                    with s.frame_lock:
                        s.pending_frames.append(frame)
                    done_event.set()

                def _on_cost(cost: float | None, s: _WindowSlot = slot) -> None:
                    s.cost_usd = cost

                fut = render_pool.submit(
                    _fetch_cloud_chunk,
                    slot.state.adapter,
                    slot.request,
                    window_cancel,
                    on_frame=_on_frame,
                    on_cost=_on_cost,
                )
                slot.future = fut
                in_flight_slots[slot.first_seq_index] = slot
                if len(in_flight_slots) > peak_in_flight:
                    peak_in_flight = len(in_flight_slots)
                fut.add_done_callback(lambda _f: done_event.set())

            def _drain_slot_frames(slot: _WindowSlot) -> bool:
                """Emit queued PCM frames from the head-of-line slot incrementally."""
                with slot.frame_lock:
                    if not slot.pending_frames:
                        return False
                    batch_frames = list(slot.pending_frames)
                    slot.pending_frames.clear()
                if not slot.stream_started:
                    est_samples = (
                        int(round(slot.estimated_audio_s * sample_rate))
                        if len(slot.segments) > 1
                        else 0
                    )
                    slot.start_sample = _record_batch_start(
                        slot.items,
                        slot.segments,
                        estimated_total_samples=est_samples,
                    )
                    src_rate = slot.state.adapter.sample_rate
                    if src_rate != sample_rate:
                        slot.resampler = playback_mod.PcmResampler(src_rate, sample_rate)
                    slot.stream_started = True
                capture_buf = (
                    slot.emitted_pcm
                    if (_audio_cache_can_write(slot.state) and not slot.cached)
                    else None
                )
                for raw_frame in batch_frames:
                    slot.emitted_src_bytes += len(raw_frame)
                    out = (
                        slot.resampler.process(raw_frame)
                        if slot.resampler is not None
                        else raw_frame
                    )
                    if _write_out_frame(out, slot.state, capture=capture_buf):
                        return True
                    if clip_hit or (player is not None and player.stopped) or run_cancel.is_cancelled:
                        return True
                return False

            def _fill_window() -> None:
                nonlocal cost_blocked
                if (
                    not use_render_window
                    or render_pool is None
                    or window_halted_by_error
                    or cost_blocked is not None
                    or clip_hit
                    or run_cancel.is_cancelled
                    or (player is not None and player.stopped)
                ):
                    return
                now = time.monotonic()
                for idx in sorted(list(retry_slots)):
                    if len(in_flight_slots) >= effective_limit:
                        break
                    slot = retry_slots[idx]
                    if slot.retry_at is not None and slot.retry_at > now:
                        continue
                    retry_slots.pop(idx)
                    slot.retry_at = None
                    _submit_slot(slot)

                while (
                    len(in_flight_slots) < effective_limit
                    and (len(in_flight_slots) + len(ready_slots) + len(retry_slots)) < effective_limit
                ):
                    if run_cancel.is_cancelled or (player is not None and player.stopped):
                        break
                    if _must_wait_for_preparation():
                        break
                    batch = _pull_next_batch(active)
                    if batch is None:
                        break
                    batch_text = "\n\n".join(it.text for it in batch if it.text)
                    est_s = _estimate_chunk_audio_s(batch_text, active.spec)
                    if not _can_issue_under_horizon(est_s):
                        _requeue_items(batch)
                        break
                    batch_segments, req = _make_batch(batch, state=active)
                    batch_cache_key = cache.audio_cache_key(
                        sample_rate, [seg.render_key for seg in batch_segments]
                    )
                    if _audio_cache_can_read(active):
                        cached_pcm = cache.get_audio(batch_cache_key, sample_rate)
                        if cached_pcm is not None:
                            cached_audio_s = (len(cached_pcm) // SAMPLE_WIDTH) / sample_rate
                            slot = _WindowSlot(
                                items=tuple(batch),
                                segments=batch_segments,
                                request=req,
                                state=active,
                                estimated_audio_s=cached_audio_s,
                                reserved_usd=0.0,
                                dispatched_limit=effective_limit,
                                frames=[cached_pcm],
                                actual_audio_s=cached_audio_s,
                                cost_usd=0.0,
                                cost_settled=True,
                                cached=True,
                                cache_key=batch_cache_key,
                            )
                            ready_slots[slot.first_seq_index] = slot
                            continue
                    batch_chars = sum(len(s.text) for s in batch_segments)
                    try:
                        reserved = active.cost_guard.reserve_synth_chunk(batch_chars)
                    except (policy.CostLimitError, policy.PrepayExhaustedError) as err:
                        cost_blocked = (tuple(batch), err)
                        break
                    slot = _WindowSlot(
                        items=tuple(batch),
                        segments=batch_segments,
                        request=req,
                        state=active,
                        estimated_audio_s=est_s,
                        reserved_usd=reserved,
                        dispatched_limit=effective_limit,
                        cache_key=batch_cache_key,
                    )
                    _submit_slot(slot)

            def _harvest_completed() -> None:
                nonlocal effective_limit, consecutive_successes, rate_limit_shrinks, window_halted_by_error
                for idx in sorted(list(in_flight_slots)):
                    slot = in_flight_slots[idx]
                    if slot.future is None or not slot.future.done():
                        continue
                    in_flight_slots.pop(idx)
                    try:
                        frames, chunk_cost = slot.future.result()
                    except InterruptedError as err:
                        if run_cancel.is_cancelled or window_cancel.is_cancelled:
                            if slot.stream_started:
                                _settle_partial_slot_cost(slot)
                            else:
                                _release_slot_cost(slot)
                            continue
                        if idx == next_emit_index and not slot.stream_started:
                            _drain_slot_frames(slot)
                        if not slot.stream_started:
                            _release_slot_cost(slot)
                        slot.error = err
                        ready_slots[idx] = slot
                        window_halted_by_error = True
                    except RateLimitError as err:
                        _drain_adapter_notices(slot.state.adapter)
                        if (
                            idx == next_emit_index
                            and not slot.stream_started
                            and not run_cancel.is_cancelled
                            and not window_cancel.is_cancelled
                        ):
                            _drain_slot_frames(slot)
                        if (
                            not slot.stream_started
                            and slot.dispatched_limit > 1
                            and not run_cancel.is_cancelled
                            and not window_cancel.is_cancelled
                        ):
                            new_limit = max(1, effective_limit // 2)
                            if new_limit < effective_limit:
                                effective_limit = new_limit
                                rate_limit_shrinks += 1
                            consecutive_successes = 0
                            _warm_local_daemon(err)
                            slot.rate_limit_attempts += 1
                            delay = (
                                max(0.0, float(err.retry_after))
                                if err.retry_after is not None
                                else 0.5 * slot.rate_limit_attempts
                            )
                            slot.retry_at = time.monotonic() + delay
                            slot.future = None
                            retry_slots[idx] = slot
                        else:
                            if not slot.stream_started:
                                _release_slot_cost(slot)
                            slot.error = err
                            ready_slots[idx] = slot
                            window_halted_by_error = True
                    except BaseException as err:
                        _drain_adapter_notices(slot.state.adapter)
                        if (
                            idx == next_emit_index
                            and not slot.stream_started
                            and not run_cancel.is_cancelled
                            and not window_cancel.is_cancelled
                        ):
                            _drain_slot_frames(slot)
                        if not slot.stream_started:
                            _release_slot_cost(slot)
                        slot.error = err
                        ready_slots[idx] = slot
                        window_halted_by_error = True
                    else:
                        slot.actual_audio_s = _settle_slot_cost(slot, frames, chunk_cost)
                        slot.frames = frames
                        slot.cost_usd = chunk_cost
                        ready_slots[idx] = slot
                        if effective_limit < configured_max_in_flight:
                            consecutive_successes += 1
                            if consecutive_successes >= 4:
                                effective_limit = min(configured_max_in_flight, effective_limit + 1)
                                consecutive_successes = 0
                        else:
                            consecutive_successes = 0

            try:
                if plan is not None:
                    while (batch := _pull_next_batch(active)) is not None:
                        batch_segments, request = _make_batch(batch)
                        batch_cache_key = cache.audio_cache_key(
                            sample_rate, [seg.render_key for seg in batch_segments]
                        )
                        results.extend(
                            it.prepared
                            for it in batch
                            if it.prepared is not None and it.is_first_in_chunk
                        )
                        plan.requests.append(
                            PlannedRequest(
                                items=tuple(batch),
                                segments=batch_segments,
                                request=request,
                                cache_key=batch_cache_key,
                                cached=(
                                    cache_enabled
                                    and active.route != "fixture:silence"
                                    and cache.audio_entry_path(batch_cache_key).is_file()
                                ),
                            )
                        )
                while plan is None:
                    if run_cancel.is_cancelled or (player is not None and player.stopped):
                        run_cancel.cancel()
                        break

                    if use_render_window and render_pool is not None:
                        _harvest_completed()
                        _fill_window()
                        _harvest_completed()

                        switched_route = False
                        while next_emit_index in ready_slots:
                            slot = ready_slots.pop(next_emit_index)
                            if slot.error is not None:
                                if slot.stream_started:
                                    _drain_slot_frames(slot)
                                    if (
                                        slot.resampler is not None
                                        and not clip_hit
                                        and not run_cancel.is_cancelled
                                        and not (player is not None and player.stopped)
                                    ):
                                        _write_out_frame(slot.resampler.flush(), slot.state)
                                    _close_partial_batch(
                                        slot.segments,
                                        slot.start_sample,
                                        cache_key=slot.cache_key,
                                        cached=slot.cached,
                                    )
                                    _settle_partial_slot_cost(slot)
                                    if (
                                        clip_hit
                                        or run_cancel.is_cancelled
                                        or (player is not None and player.stopped)
                                    ):
                                        _discard_window(requeue=False)
                                        run_cancel.cancel()
                                        break
                                avail_reason = _availability_failure_reason(slot.error)
                                if avail_reason is not None:
                                    _discard_window(requeue=True)
                                    _requeue_items(slot.items)
                                    if _switch_to_fallback(
                                        avail_reason,
                                        slot.items[0].chunk_index,
                                        slot.request.text,
                                        mid_stream=slot.stream_started,
                                    ):
                                        effective_limit = configured_max_in_flight
                                        consecutive_successes = 0
                                        switched_route = True
                                        break
                                    if not slot.stream_started:
                                        cur_sample = frames_written // SAMPLE_WIDTH
                                        _record_batch(
                                            slot.segments,
                                            cur_sample,
                                            cur_sample,
                                            cache_key=slot.cache_key,
                                            cached=slot.cached,
                                            complete=False,
                                        )
                                    raise slot.error
                                _discard_window(requeue=False)
                                if not slot.stream_started:
                                    cur_sample = frames_written // SAMPLE_WIDTH
                                    _record_batch(
                                        slot.segments,
                                        cur_sample,
                                        cur_sample,
                                        cache_key=slot.cache_key,
                                        cached=slot.cached,
                                        complete=False,
                                    )
                                raise slot.error

                            assert slot.frames is not None
                            slot_capture = (
                                slot.emitted_pcm
                                if (_audio_cache_can_write(slot.state) and not slot.cached)
                                else None
                            )
                            if slot.stream_started:
                                _drain_slot_frames(slot)
                                if (
                                    slot.resampler is not None
                                    and not clip_hit
                                    and not run_cancel.is_cancelled
                                    and not (player is not None and player.stopped)
                                ):
                                    _write_out_frame(
                                        slot.resampler.flush(),
                                        slot.state,
                                        capture=slot_capture,
                                    )
                                start_sample = slot.start_sample
                            else:
                                slot_samples = sum(len(f) for f in slot.frames) // SAMPLE_WIDTH
                                start_sample = _record_batch_start(
                                    slot.items,
                                    slot.segments,
                                    estimated_total_samples=slot_samples,
                                )
                                if slot.cached:
                                    _emit_frames(
                                        _iter_pcm_slices(slot.frames[0]),
                                        src_rate=sample_rate,
                                        route_state=slot.state,
                                        cached=True,
                                    )
                                else:
                                    _emit_frames(
                                        slot.frames,
                                        src_rate=slot.state.adapter.sample_rate,
                                        route_state=slot.state,
                                        capture=slot_capture,
                                    )
                            _finalize_batch(
                                slot.segments,
                                slot.state,
                                start_sample,
                                chunk_cost=slot.cost_usd,
                                cost_already_settled=slot.cost_settled,
                                cached=slot.cached,
                                cache_key=slot.cache_key,
                                captured_pcm=slot_capture,
                            )
                            next_emit_index = slot.last_seq_index + 1
                            if clip_hit or (player is not None and player.stopped) or run_cancel.is_cancelled:
                                run_cancel.cancel()
                                break
                            # Refill right after emitting so steady-state concurrency stays full.
                            _harvest_completed()
                            _fill_window()

                        if switched_route:
                            continue
                        if clip_hit or (player is not None and player.stopped) or run_cancel.is_cancelled:
                            break

                        head_slot = in_flight_slots.get(next_emit_index)
                        if head_slot is not None and _drain_slot_frames(head_slot):
                            if head_slot.stream_started:
                                if not head_slot.cost_settled:
                                    actual_s = (
                                        (frames_written // SAMPLE_WIDTH) - head_slot.start_sample - pauses.inserted
                                    ) / sample_rate
                                    settled = (
                                        head_slot.state.spec.actual_usd(
                                            chars=head_slot.total_chars,
                                            audio_seconds=actual_s,
                                        )
                                        if head_slot.state.adapter.cost_basis() == "metered"
                                        else 0.0
                                    )
                                    head_slot.state.cost_guard.settle_synth_chunk(
                                        head_slot.reserved_usd, settled
                                    )
                                    head_slot.cost_settled = True
                                _finalize_batch(
                                    head_slot.segments,
                                    head_slot.state,
                                    head_slot.start_sample,
                                    chunk_cost=None,
                                    cost_already_settled=True,
                                    cached=head_slot.cached,
                                    cache_key=head_slot.cache_key,
                                    partial=True,
                                )
                            run_cancel.cancel()
                            break

                        if cost_blocked is not None and next_emit_index == cost_blocked[0][0].seq_index:
                            blocked_items, cost_err = cost_blocked
                            cost_blocked = None
                            _requeue_items(blocked_items)
                            if isinstance(cost_err, policy.CostLimitError) and local_fallback:
                                if _switch_to_fallback(
                                    "cost ceiling reached",
                                    blocked_items[0].chunk_index,
                                    "\n\n".join(it.text for it in blocked_items if it.text),
                                    local_only=True,
                                ):
                                    continue
                            raise cost_err

                        if (
                            not in_flight_slots
                            and not ready_slots
                            and not retry_slots
                            and cost_blocked is None
                        ):
                            if not pending_segments and prepared_exhausted:
                                break
                            # Waiting for a prepared chunk, or for the playhead to come within horizon_seconds.
                            done_event.clear()
                            if run_cancel.is_cancelled or (player is not None and player.stopped):
                                run_cancel.cancel()
                                break
                            done_event.wait(timeout=0.05)
                            continue

                        timeout = 0.05
                        if retry_slots:
                            nearest = min(
                                s.retry_at for s in retry_slots.values() if s.retry_at is not None
                            )
                            timeout = min(timeout, max(0.0, nearest - time.monotonic()))
                        done_event.clear()
                        if any(
                            s.future is not None and s.future.done()
                            for s in in_flight_slots.values()
                        ):
                            continue
                        head_slot = in_flight_slots.get(next_emit_index)
                        if head_slot is not None:
                            with head_slot.frame_lock:
                                has_head_frames = bool(head_slot.pending_frames)
                            if has_head_frames:
                                continue
                        if run_cancel.is_cancelled or (player is not None and player.stopped):
                            run_cancel.cancel()
                            break
                        done_event.wait(timeout=timeout)
                        continue

                    # Sequential path: local Kokoro, fixtures, streaming inputs, and local fallback.
                    batch = _pull_next_batch(active)
                    if batch is None:
                        break
                    batch_segments, request = _make_batch(batch)
                    chunk_cost: float | None = None
                    chunk_cancelled = False
                    switched_seq = False
                    recorded = False
                    batch_was_cached = False
                    batch_cache_key = ""
                    batch_pcm_chunks: list[bytes] | None = None
                    start_sample = frames_written // SAMPLE_WIDTH
                    if len(batch) == 1:
                        start_sample = _record_batch_start(batch, batch_segments)
                        recorded = True

                    while True:
                        _wait_synthesis_horizon()
                        if run_cancel.is_cancelled or (player is not None and player.stopped):
                            chunk_cancelled = True
                            break
                        batch_cache_key = cache.audio_cache_key(
                            sample_rate, [seg.render_key for seg in batch_segments]
                        )
                        if _audio_cache_can_read(active):
                            cached_pcm = cache.get_audio(batch_cache_key, sample_rate)
                            if cached_pcm is not None:
                                if not recorded:
                                    start_sample = _record_batch_start(
                                        batch,
                                        batch_segments,
                                        estimated_total_samples=len(cached_pcm) // SAMPLE_WIDTH,
                                    )
                                    recorded = True
                                _emit_frames(
                                    _iter_pcm_slices(cached_pcm),
                                    src_rate=sample_rate,
                                    route_state=active,
                                    cached=True,
                                )
                                batch_was_cached = True
                                chunk_cost = 0.0
                                break
                        batch_chars = sum(len(s.text) for s in batch_segments)
                        try:
                            reserved_usd = active.cost_guard.reserve_synth_chunk(batch_chars)
                        except policy.CostLimitError:
                            if local_fallback and _switch_to_fallback(
                                "cost ceiling reached",
                                batch[0].chunk_index,
                                request.text,
                                local_only=True,
                            ):
                                if len(batch) == 1:
                                    batch_segments, request = _make_batch(batch)
                                    _replace_recorded_segments(batch_segments)
                                    continue
                                _requeue_items(batch)
                                switched_seq = True
                                break
                            raise
                        if status is not None and not synth_emitted:
                            synth_emitted = True
                            status.emit("synthesizing", route=active.route, prep_backend=prep_backend)
                        if peak_in_flight < 1:
                            peak_in_flight = 1
                        attempt_start_sample = frames_written // SAMPLE_WIDTH
                        batch_pcm_chunks = [] if _audio_cache_can_write(active) else None
                        try:
                            with active.adapter.frames(request, run_cancel) as stream:
                                def _recording_stream() -> Iterator[bytes]:
                                    nonlocal recorded, start_sample
                                    for raw_frame in stream:
                                        if not recorded:
                                            start_sample = _record_batch_start(batch, batch_segments)
                                            recorded = True
                                        yield raw_frame

                                _emit_frames(
                                    _recording_stream(),
                                    src_rate=active.adapter.sample_rate,
                                    route_state=active,
                                    capture=batch_pcm_chunks,
                                )
                        except KeyboardInterrupt:
                            if not recorded:
                                start_sample = _record_batch_start(batch, batch_segments)
                                recorded = True
                            partial_written = (frames_written // SAMPLE_WIDTH) > attempt_start_sample
                            if partial_written:
                                _close_partial_batch(
                                    batch_segments,
                                    attempt_start_sample,
                                    cache_key=batch_cache_key,
                                )
                                partial_cost = getattr(active.adapter, "last_cost_usd", None)
                                if partial_cost is not None:
                                    active.cost_guard.settle_synth_chunk(
                                        reserved_usd, float(partial_cost)
                                    )
                            else:
                                active.cost_guard.release_synth_chunk(reserved_usd)
                                _record_batch(
                                    batch_segments,
                                    attempt_start_sample,
                                    attempt_start_sample,
                                    cache_key=batch_cache_key,
                                    cached=False,
                                    complete=False,
                                )
                            raise
                        except InterruptedError:
                            partial_written = (frames_written // SAMPLE_WIDTH) > attempt_start_sample
                            if not run_cancel.is_cancelled:
                                if partial_written:
                                    _close_partial_batch(
                                        batch_segments,
                                        attempt_start_sample,
                                        cache_key=batch_cache_key,
                                    )
                                    partial_cost = getattr(active.adapter, "last_cost_usd", None)
                                    if partial_cost is not None:
                                        active.cost_guard.settle_synth_chunk(
                                            reserved_usd, float(partial_cost)
                                        )
                                else:
                                    active.cost_guard.release_synth_chunk(reserved_usd)
                                    _record_batch(
                                        batch_segments,
                                        attempt_start_sample,
                                        attempt_start_sample,
                                        cache_key=batch_cache_key,
                                        cached=False,
                                        complete=False,
                                    )
                                raise
                            if not partial_written:
                                active.cost_guard.release_synth_chunk(reserved_usd)
                                chunk_cancelled = True
                                break
                        except BaseException as err:
                            _drain_adapter_notices(active.adapter)
                            partial_written = (frames_written // SAMPLE_WIDTH) > attempt_start_sample
                            if partial_written:
                                _close_partial_batch(
                                    batch_segments,
                                    attempt_start_sample,
                                    cache_key=batch_cache_key,
                                )
                                partial_cost = getattr(active.adapter, "last_cost_usd", None)
                                if partial_cost is not None:
                                    active.cost_guard.settle_synth_chunk(
                                        reserved_usd, float(partial_cost)
                                    )
                            else:
                                active.cost_guard.release_synth_chunk(reserved_usd)
                            avail_reason = _availability_failure_reason(err)
                            if avail_reason is not None and _switch_to_fallback(
                                avail_reason,
                                batch[0].chunk_index,
                                request.text,
                                mid_stream=partial_written,
                            ):
                                if partial_written:
                                    _requeue_items(batch)
                                    switched_seq = True
                                    break
                                if len(batch) == 1:
                                    batch_segments, request = _make_batch(batch)
                                    _replace_recorded_segments(batch_segments)
                                    continue
                                if not recorded:
                                    _requeue_items(batch)
                                    switched_seq = True
                                    break
                            if not partial_written:
                                _record_batch(
                                    batch_segments,
                                    attempt_start_sample,
                                    attempt_start_sample,
                                    cache_key=batch_cache_key,
                                    cached=False,
                                    complete=False,
                                )
                            raise
                        if not recorded:
                            start_sample = _record_batch_start(batch, batch_segments)
                            recorded = True
                        chunk_cost = getattr(active.adapter, "last_cost_usd", None)
                        end_sample = frames_written // SAMPLE_WIDTH
                        batch_seconds = (end_sample - start_sample - pauses.inserted) / sample_rate
                        if chunk_cost is not None:
                            settled = float(chunk_cost)
                        elif active.adapter.cost_basis() == "metered":
                            settled = active.spec.actual_usd(
                                chars=batch_chars, audio_seconds=batch_seconds
                            )
                        else:
                            settled = 0.0
                        active.cost_guard.settle_synth_chunk(reserved_usd, settled)
                        break

                    if switched_seq:
                        continue
                    if chunk_cancelled:
                        break
                    _finalize_batch(
                        batch_segments,
                        active,
                        start_sample,
                        chunk_cost=chunk_cost,
                        cost_already_settled=True,
                        cached=batch_was_cached,
                        cache_key=batch_cache_key,
                        captured_pcm=None if batch_was_cached else batch_pcm_chunks,
                    )
                    next_emit_index = batch[-1].seq_index + 1
                    if clip_hit or (player is not None and player.stopped) or run_cancel.is_cancelled:
                        break
                completed_loop = True
            finally:
                _discard_window(requeue=False)
                run_cancel.unregister_closer(window_cancel.cancel)
                run_cancel.unregister_closer(done_event.set)
        if not clip_hit and ((player is not None and player.stopped) or run_cancel.is_cancelled):
            outcome = "stopped"
    except KeyboardInterrupt as error:
        outcome = "interrupted"
        telemetry_error = error
        run_cancel.cancel()
        merged_lex = library.merge_lexicon(run_brief.lexicon if expressive_mode else {}, proj_lexicon)
        run.phase(
            "interrupted",
            audio_seconds=_seconds(frames_written, sample_rate),
            segments=[
                {
                    "id": seg.id,
                    "route": seg.route,
                    **({"cached": True} if seg.id in cached_segment_ids else {}),
                }
                for seg in segments
            ],
            notices=list(notices),
            cast=dict(frozen_cast),
            lexicon={
                "words": dict(sorted(merged_lex.items())),
                "digest": library.lexicon_digest(merged_lex),
            },
            speech_fallbacks=speech_fallbacks,
        )
        raise
    except BaseException as error:
        outcome = "failed"
        telemetry_error = error
        if frames_written > 0:
            try:
                setattr(error, "_fari_partial_audio", True)
                if isinstance(run, library.Take):
                    setattr(error, "_fari_take_id", run.id)
            except Exception:
                pass
        run_cancel.cancel()
        merged_lex = library.merge_lexicon(run_brief.lexicon if expressive_mode else {}, proj_lexicon)
        run.phase(
            "failed",
            error=str(error),
            notices=list(notices),
            cast=dict(frozen_cast),
            lexicon={
                "words": dict(sorted(merged_lex.items())),
                "digest": library.lexicon_digest(merged_lex),
            },
            speech_fallbacks=speech_fallbacks,
        )
        raise
    finally:
        for st in used_routes:
            _close_adapter_quietly(st.adapter)
        with retry_warm_lock:
            unused_warm = retry_warm_adapter
            retry_warm_adapter = None
            warm_pool = retry_warm_pool
            retry_warm_pool = None
        _close_adapter_quietly(unused_warm)
        if warm_pool is not None:
            warm_pool.shutdown(wait=False, cancel_futures=True)
        if auto_prune_thread is not None:
            auto_prune_thread.join(timeout=5.0)
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)
        if audio_cache_dirty:
            try:
                cache.evict_audio(max_bytes=audio_cache_max_bytes)
            except OSError as evict_err:
                notices.append(f"could not evict audio cache: {evict_err}")
        with prep_cache_dirty_lock:
            needs_prep_evict = prep_cache_dirty
        if needs_prep_evict:
            try:
                cache.evict_prep(max_bytes=prep_cache_max_bytes)
            except OSError as evict_err:
                notices.append(f"could not evict prep cache: {evict_err}")
        run_id = run.manifest.get("id") if isinstance(run, library.Take) else None
        receipt_states = [
            st
            for st in used_routes
            if st.chunks_rendered > 0
            or st.audio_bytes_rendered > 0
            or st.cost_guard.actual_synth_usd > 0.0
            or st.cost_guard.reserved_synth_usd > 0.0
        ]
        if not receipt_states:
            receipt_states = [active]
        if keep_logs and plan is None:
            for st in receipt_states:
                st_seconds = _seconds(st.audio_bytes_rendered, sample_rate)
                st_actual_usd = (
                    st.cost_guard.actual_synth_usd + st.cost_guard.reserved_synth_usd
                )
                key_fp_fn = getattr(st.adapter, "key_fingerprint", None)
                cred_src_fn = getattr(st.adapter, "credential_source", None)
                cred_obj = getattr(st.adapter, "credential", None)
                key_fp = (
                    key_fp_fn()
                    if callable(key_fp_fn)
                    else getattr(cred_obj, "fingerprint", None)
                )
                cred_src = (
                    cred_src_fn()
                    if callable(cred_src_fn)
                    else getattr(cred_obj, "source", None)
                )
                if st.chunks_cached > 0:
                    est_chars_val = (
                        max(0, source_chars[0] - st.chars_cached)
                        if len(receipt_states) == 1
                        else st.chars_rendered
                    )
                    est_usd_val = (
                        0.0
                        if st.chunks_rendered == 0
                        else round(st.cost_guard.estimated_synth_usd, 6)
                    )
                else:
                    est_chars_val = (
                        source_chars[0] if len(receipt_states) == 1 else st.chars_rendered
                    )
                    est_usd_val = round(st.cost_guard.estimated_synth_usd, 6)
                receipt = usage.Receipt(
                    stage="synth",
                    route=st.route,
                    model=st.model_id,
                    key_fingerprint=key_fp,
                    credential_source=cred_src,
                    declared_tier=st.adapter.declared_tier(),
                    privacy_claims=st.adapter.privacy_claims(),
                    policy_satisfied=st.policy_label,
                    cost_basis=st.adapter.cost_basis(),
                    estimated_units={"chars": est_chars_val},
                    actual_units={
                        "chars": st.chars_rendered,
                        "audio_seconds": round(st_seconds, 3),
                    },
                    estimated_usd=est_usd_val,
                    actual_usd=round(st_actual_usd, 6),
                    run_id=run_id,
                    ephemeral=directory is None,
                    outcome=outcome,
                )
                try:
                    usage.record(receipt)
                except OSError as ledger_error:
                    if st.adapter.cost_basis() == "metered":
                        if outcome in {"complete", "stopped"}:
                            raise
                    else:
                        notices.append(f"could not record usage receipt: {ledger_error}")
        _record_prep_receipts(
            [*change_calls, *results],
            run_id=run_id,
            ephemeral=directory is None,
            outcome=outcome,
            notices=notices,
            prep_policies=prep_policies,
            keep_logs=keep_logs,
        )
        if telemetry_error is not None:
            timings.completed = timings.mark()
            t_outcome, t_exit, t_cls, t_msg = _classify_error(telemetry_error, active.route)
            if status is not None:
                event_name = "refused" if t_outcome == "refused" else "failed"
                status.emit(
                    event_name,
                    route=active.route,
                    prep_backend=prep_backend,
                    run_id=run_id,
                    error_class=t_cls,
                    reason=t_msg,
                    message=t_msg,
                    **_cost_limit_status_fields(telemetry_error),
                )
            err_prep_entry, err_prep_fb = _summarize_prep_outcome(results)
            if not err_prep_entry and prep_targets is not None:
                err_prep_entry = prep_targets[0].entry_id
            err_prep_label, err_prep_cached = _telemetry_prep_state(results, prep_backend)
            _safe_record_telemetry(
                surface=surface,
                route=active.route,
                prep_backend=err_prep_label,
                outcome=t_outcome,
                exit_code=t_exit,
                run_id=run_id,
                stage_timings=timings.report(),
                error_class=t_cls,
                error_message=t_msg,
                prep_entry=err_prep_entry,
                prep_fallback_used=err_prep_fb,
                prep_cached=err_prep_cached,
                speech_max_in_flight=speech_max_in_flight,
                speech_peak_in_flight=peak_in_flight,
                speech_rate_limit_shrinks=rate_limit_shrinks,
                extra_secrets=tuple(extra_secrets),
                keep_logs=keep_logs,
            )
            try:
                setattr(telemetry_error, "_fari_telemetry_recorded", True)
            except Exception:
                pass
    if plan is not None:
        plan.brief = run_brief
        plan.spec = active.spec
        plan.cast = dict(frozen_cast)
        plan.sample_rate = sample_rate
        plan.style = style_text
        plan.metered = active.adapter.cost_basis() == "metered"
        return Result(
            speech="",
            run_path=None,
            timings=timings,
            synth_source="",
            preparations=results,
            notices=notices,
            route=active.route,
        )
    if local_daemon_warmed and active.adapter.source == "oneshot":
        notices.append(
            "the synthesis daemon was unavailable. Using a fresh process can delay speech. "
            "Check `fari status` for the log location."
        )
    if is_streaming and active_reading is not None and source_path is not None and source_path.is_file():
        active_reading.set_source_digest(library.text_digest(source_path.read_text(encoding="utf-8")))
    speech = "\n\n".join(part for part in spoken if part) + "\n"
    stopped = outcome == "stopped"
    timings.completed = timings.mark()
    seconds = _seconds(frames_written, sample_rate)
    run_id = run.manifest.get("id") if isinstance(run, library.Take) else None
    if isinstance(run, library.Take) and run.manifest["settings"].get("chunks") is None:
        run.manifest["settings"]["chunks"] = len(segments)
    run_prep_entry, run_prep_fallback_used = _summarize_prep_outcome(results)
    merged_lex = library.merge_lexicon(run_brief.lexicon if expressive_mode else {}, proj_lexicon)
    if not frozen_cast:
        frozen_cast["narrator"] = {
            "family": casting.route_family(active.spec),
            "voice": active.voice_name,
        }
    synth_usd_total = round(
        sum(st.cost_guard.actual_synth_usd + st.cost_guard.reserved_synth_usd for st in used_routes),
        6,
    )
    prep_usd_total = round(cost_guard.actual_prep_usd + cost_guard.reserved_prep_usd, 6)
    usage_totals = {
        "synth_usd": synth_usd_total,
        "prep_usd": prep_usd_total,
        "total_usd": round(synth_usd_total + prep_usd_total, 6),
        "chars": sum(st.chars_rendered for st in used_routes),
    }
    manifest_extra: dict[str, Any] = {
        "segments": [
            {
                "id": seg.id,
                "route": seg.route,
                **({"cached": True} if seg.id in cached_segment_ids else {}),
            }
            for seg in segments
        ],
        "notices": list(notices),
        "speech_fallbacks": speech_fallbacks,
        "usage": usage_totals,
        **script.altered_fields(change_summary),
        **({"language": text_tag} if text_tag else {}),
        **({"steer": steer_plan.instruction} if steer_plan is not None else {}),
        "cast": dict(frozen_cast),
        "lexicon": {
            "words": dict(sorted(merged_lex.items())),
            "digest": library.lexicon_digest(merged_lex),
        },
    }
    actual_audio_path = (
        audio_path if (audio_path is not None and audio_path.is_file()) else None
    )
    if isinstance(run, library.Take) and lossless_audio_path is not None:
        if frames_written > 0 and lossless_audio_path.is_file() and lossless_audio_path.stat().st_size > 0:
            run.artifact("lossless_audio", lossless_audio_path.name)
        elif lossless_audio_path != audio_path and lossless_audio_path.exists():
            lossless_audio_path.unlink(missing_ok=True)
    if (
        isinstance(run, library.Take)
        and resolved_keep != "nothing"
        and actual_audio_path is not None
        and frames_written > 0
    ):
        try:
            from . import timing as timing_mod

            timing_mod.compute_take_timing(
                run,
                cache_enabled=cache_enabled,
            )
        except Exception as timing_err:
            notices.append(f"could not compute word timings: {timing_err}")
    speak_receipt = contract.build_speak_result(
        reading_id=active_reading.id if active_reading is not None else None,
        take_id=run_id,
        script_id=active_script_id,
        root=lib_root,
        take_path=directory,
        audio_path=actual_audio_path,
        audio_seconds=seconds,
        outcome="stopped" if stopped else "complete",
        route=active.route,
        speech_fallbacks=speech_fallbacks,
        prep_fallbacks=[p.error for p in results if p.error],
        notices=notices,
        usage_totals=usage_totals,
        cached_segments=len(cached_segment_ids),
        keep=resolved_keep,
        caller=caller,
        operation_key=operation_key,
        tags=tags,
        request_digest=request_digest,
        replayed=False,
        change_summary=change_summary,
        language=text_tag,
    )
    run.phase(
        "stopped" if stopped else "complete",
        completed_at=library.utc_iso(),
        timings=timings.report(),
        audio_seconds=round(seconds, 3),
        synthesis=active.adapter.source,
        preparation=preparation_report(results),
        prep_entry=run_prep_entry,
        prep_fallback_used=run_prep_fallback_used,
        receipt=speak_receipt,
        **manifest_extra,
    )
    if isinstance(run, library.Take) and resolved_keep != "nothing":
        try:
            from . import provenance as provenance_mod

            provenance_mod.write_take_provenance(run, route_catalog=loaded_catalog)
        except Exception as prov_err:
            notices.append(f"could not write provenance record: {prov_err}")
    result = Result(
        speech=speech,
        run_path=directory,
        timings=timings,
        synth_source=active.adapter.source,
        preparations=results,
        audio_seconds=seconds,
        notices=notices,
        stopped=stopped,
        segments=segments,
        timeline=list(timeline_writer.entries),
        brief=run_brief if expressive_mode else None,
        reading_id=active_reading.id if active_reading is not None else None,
        take_id=run_id,
        script_id=active_script_id,
        cached_segment_ids=frozenset(cached_segment_ids),
        route=active.route,
        root=lib_root,
        audio_path=actual_audio_path,
        keep=resolved_keep,
        usage_totals=usage_totals,
        speech_fallbacks=list(speech_fallbacks),
        caller=caller,
        operation_key=operation_key,
        tags=dict(tags or {}),
        request_digest=request_digest,
        replayed=False,
        change_summary=change_summary,
        language=text_tag,
    )
    # Synthesis outruns playback by roughly sevenfold, so the pipeline finishes
    # with most of the audio still unheard. Waiting keeps a foreground command
    # honest about when the speech is over; detaching returns to the caller.
    if player is not None and not stopped and speech_config["wait"]:
        player.wait()
    if status is not None:
        status.emit(
            "complete",
            route=active.route,
            prep_backend=prep_backend,
            run_id=run_id,
            audio_seconds=round(seconds, 3),
            stopped=stopped,
        )
    run_prep_label, run_prep_cached = _telemetry_prep_state(results, prep_backend)
    _safe_record_telemetry(
        surface=surface,
        route=active.route,
        prep_backend=run_prep_label,
        outcome="stopped" if stopped else "complete",
        exit_code=0,
        run_id=run_id,
        stage_timings=timings.report(),
        prep_entry=run_prep_entry,
        prep_fallback_used=run_prep_fallback_used,
        prep_cached=run_prep_cached,
        speech_max_in_flight=speech_max_in_flight,
        speech_peak_in_flight=peak_in_flight,
        speech_rate_limit_shrinks=rate_limit_shrinks,
        extra_secrets=tuple(extra_secrets),
        keep_logs=keep_logs,
    )
    return result


def _planning_config(configuration: Mapping[str, Any]) -> dict[str, Any]:
    """Configuration for a pass that makes no speech request and starts no player or daemon."""
    cfg = deepcopy(dict(configuration))
    cfg["daemon"] = {**cfg.get("daemon", {}), "enabled": False}
    cfg["speech"] = {**cfg["speech"], "local_fallback": False, "fallback_route": "", "clip": ""}
    return cfg


def prepare_script(
    source_text: str,
    configuration: Mapping[str, Any],
    *,
    root: Path | str,
    known: script.DocumentBrief | None = None,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
) -> tuple[ScriptPlan, Result]:
    """Prepare text into script lines without synthesizing or saving a reading.

    ``known`` carries the cast and pronunciations established by earlier text.
    """
    plan = ScriptPlan(known=known)
    result = speak(
        source_text,
        _planning_config(configuration),
        play=False,
        root=root,
        keep="nothing",
        no_pack=True,
        today=today,
        route_catalog=route_catalog,
        plan=plan,
    )
    return plan, result


def plan_script(
    segments: Sequence[script.Segment],
    brief: script.DocumentBrief | None,
    configuration: Mapping[str, Any],
    *,
    root: Path,
    pins: Mapping[str, Any] | None = None,
    no_pack: bool | None = None,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
) -> ScriptPlan:
    """Resolve the exact requests a render of ``segments`` would make, without making them.

    ``pins`` are trial cast entries that take precedence over the project cast.
    """
    plan = ScriptPlan(pins=pins or {})
    _run_prebuilt_script(
        segments,
        _planning_config(configuration),
        prebuilt=_PrebuiltScript(
            reading=None, script_id=None, segments=tuple(segments), brief=brief
        ),
        source="script",
        lib_root=root,
        kind="speak",
        retain_source=False,
        play=False,
        keep="nothing",
        no_pack=no_pack,
        today=today,
        route_catalog=route_catalog,
        plan=plan,
    )
    return plan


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
        "library": dict(configuration.get("library", configlib.DEFAULTS["library"])),
        "logs": dict(configuration.get("logs", configlib.DEFAULTS["logs"])),
    }
