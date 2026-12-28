"""Dry-run cost, duration, budget, and policy estimator (``fari.estimate/1``)."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from datetime import date
import json
from pathlib import Path
from typing import Any

from . import catalog, config as configlib, credentials, errors, library, policy, prep, steer as steer_mod, text as textlib

ESTIMATE_SCHEMA = "fari.estimate/1"

LOCAL_WALL_FACTOR = 0.25
CLOUD_WALL_FACTOR = 0.35
LOCAL_CHUNK_OVERHEAD_S = 0.05
CLOUD_CHUNK_OVERHEAD_S = 0.30
PREP_CHUNK_SECONDS = 1.5


def _privacy_policy(configuration: Mapping[str, Any]) -> policy.PrivacyPolicy:
    routing = configuration.get("routing", {})
    return policy.PrivacyPolicy(
        zdr=bool(routing.get("zdr", False)),
        allow_training=str(routing.get("training", "forbid")).strip().lower() == "allow",
        allow_batch_retention=str(routing.get("batch_retention", "forbid")).strip().lower() == "allow",
        allow_subscription_cli=bool(routing.get("allow_subscription_cli", False)),
        public_preview=bool(routing.get("public_preview", False)),
    )


def _split_chunks(raw_text: str, first_chars: int, chunk_chars: int) -> list[str]:
    cleaned = raw_text.strip()
    if not cleaned:
        return []
    first_limit = max(1, int(first_chars))
    later_limit = max(1, int(chunk_chars))
    if len(cleaned) <= first_limit:
        return [cleaned]
    head_parts = textlib.chunks(cleaned, first_limit)
    if not head_parts:
        return []
    first = head_parts[0]
    remainder = cleaned[len(first) :].lstrip()
    if not remainder:
        return [first]
    return [first, *textlib.chunks(remainder, later_limit)]


def _safe_resolve_tier(
    provider: str,
    *,
    auth_host: str,
    env_vars: tuple[str, ...],
    keys_config: Mapping[str, Any],
) -> tuple[str, float | None, str | None, str | None]:
    """Return ``(declared_tier, known_balance_usd, tier_warning, cred_error)`` without network."""
    try:
        cred = credentials.resolve_credential(
            provider,
            auth_host=auth_host,
            env_vars=env_vars,
            keys_config=dict(keys_config),
        )
    except ValueError as err:
        return "unknown", None, None, str(err)
    known = (
        cred.known_balance_usd
        if (cred.known_balance_usd is not None and cred.known_balance_usd >= 0.0)
        else None
    )
    return cred.declared_tier, known, cred.tier_warning, None


def _resolve_cost_basis(
    spec: catalog.RouteSpec,
    *,
    synth_tier: str,
    prep_enabled: bool,
    prep_backend: str,
    prep_tier: str,
    prep_model: str = "",
) -> str:
    """Summarize dominant cost basis as ``local``, ``free``, ``metered``, or ``subscription``."""
    prep_spec = prep.BACKEND_SPECS.get(prep_backend) if prep_enabled else None
    prep_is_or_free = (
        prep_spec is not None
        and prep_spec.name == "openrouter"
        and prep.is_openrouter_free_model(prep_model)
    )
    if spec.is_metered:
        if synth_tier == "free":
            if (
                prep_spec is not None
                and prep_spec.cost_basis == "metered"
                and prep_tier != "free"
                and not prep_is_or_free
            ):
                return "metered"
            return "free"
        return "metered"
    if prep_spec is not None:
        if prep_spec.cost_basis == "free" or prep_is_or_free:
            return "free"
        if prep_spec.is_subscription_cli:
            return "subscription"
        if prep_spec.cost_basis == "metered":
            return "free" if prep_tier == "free" else "metered"
    return "local"


def _estimate_wall_seconds(
    spec: catalog.RouteSpec,
    *,
    audio_seconds: float,
    chunk_count: int,
    synth_concurrency: int,
    prep_enabled: bool,
    prep_chunk_count: int,
    prep_concurrency: int,
) -> float:
    if audio_seconds <= 0.0 and chunk_count <= 0:
        return 0.0
    eff_conc = max(1, min(synth_concurrency, max(1, chunk_count)))
    if spec.is_local:
        synth_wall = audio_seconds * LOCAL_WALL_FACTOR + chunk_count * LOCAL_CHUNK_OVERHEAD_S
    else:
        synth_wall = (
            (audio_seconds * CLOUD_WALL_FACTOR) / eff_conc
            + (chunk_count * CLOUD_CHUNK_OVERHEAD_S) / eff_conc
        )
    prep_wall = 0.0
    if prep_enabled and prep_chunk_count > 0:
        eff_prep_conc = max(1, min(prep_concurrency, prep_chunk_count))
        prep_wall = (prep_chunk_count * PREP_CHUNK_SECONDS) / eff_prep_conc
    return round(synth_wall + prep_wall, 3)


def estimate_text(
    text: str,
    configuration: Mapping[str, Any],
    *,
    route: str | None = None,
    prep_override: str | None = None,
    segment_count: int | None = None,
    batch: bool = False,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    declared_tier: str | None = None,
    known_balance_usd: float | None = None,
    steer: steer_mod.SteerPlan | None = None,
) -> dict[str, Any]:
    """Estimate duration, wall time, cost, budget fit, and policy warnings without rendering."""
    cfg = deepcopy(dict(configuration))
    setup_name = str(cfg.get("routing", {}).get("setup", "")).strip()
    if setup_name:
        configlib.apply_setup(cfg, setup_name)
    if route is not None and str(route).strip():
        cfg["speech"]["route"] = str(route).strip()
    if prep_override is not None:
        canonical_override = prep.resolve_backend(str(prep_override))
        cfg["prep"]["entry"] = ""
        if not canonical_override or canonical_override == "none":
            cfg["prep"]["enabled"] = False
            cfg["prep"]["backend"] = "none"
        else:
            cfg["prep"]["enabled"] = True
            cfg["prep"]["backend"] = canonical_override

    loaded_catalog = catalog.load_catalog() if route_catalog is None else route_catalog
    route_id = str(cfg.get("speech", {}).get("route", "local:kokoro") or "local:kokoro").strip()
    spec = catalog.get_route(route_id, catalog=loaded_catalog)
    now_date = date.today() if today is None else today
    priv_policy = _privacy_policy(cfg)
    warnings: list[str] = []

    prep_cfg = cfg.get("prep", {})
    prep_enabled = bool(prep_cfg.get("enabled", False))
    prep_backend = "none"
    if prep_enabled:
        resolved_backend = prep.resolve_backend(str(prep_cfg.get("backend", "")))
        if not resolved_backend or resolved_backend == "none":
            prep_enabled = False
            prep_backend = "none"
            warnings.append("preparation is enabled with no backend selected; estimating without prep")
        elif resolved_backend not in prep.BACKEND_SPECS:
            prep_enabled = False
            prep_backend = resolved_backend
            warnings.append(f"unknown preparation backend {resolved_backend!r}; estimating without prep")
        else:
            prep_backend = resolved_backend

    keys_cfg = cfg.get("keys", {})
    tier_warning: str | None = None
    synth_balance = known_balance_usd
    if declared_tier is not None:
        synth_tier = declared_tier
    elif spec.is_local:
        synth_tier = "local"
    else:
        synth_tier, resolved_bal, tier_warning, cred_err = _safe_resolve_tier(
            spec.provider,
            auth_host=spec.auth_host,
            env_vars=spec.env_vars,
            keys_config=keys_cfg,
        )
        if synth_balance is None:
            synth_balance = resolved_bal
        if cred_err:
            warnings.append(f"credential check: {cred_err}")
    if tier_warning and not spec.is_local:
        warnings.append(tier_warning)

    prep_tier = "unknown"
    if prep_enabled and prep_backend in prep.BACKEND_SPECS:
        p_spec = prep.BACKEND_SPECS[prep_backend]
        if p_spec.is_subscription_cli:
            prep_tier = "free" if p_spec.cost_basis == "free" else "subscription"
        else:
            prep_tier, _, p_tier_warn, p_cred_err = _safe_resolve_tier(
                p_spec.name,
                auth_host=p_spec.auth_host,
                env_vars=p_spec.env_vars,
                keys_config=keys_cfg,
            )
            if p_tier_warn:
                warnings.append(f"prep: {p_tier_warn}")
            if p_cred_err:
                warnings.append(f"prep credential check: {p_cred_err}")

    if spec.promo_expired(now_date) and spec.promotion is not None:
        warnings.append(
            f"promotion for {spec.route} ended {spec.promotion.last_day.isoformat()}; "
            "estimate uses standard pricing"
        )

    # Privacy preflight preview (records refusal messages as warnings instead of raising).
    synth_claims = spec.privacy_for_tier(synth_tier, today=now_date)
    try:
        policy.check_privacy(
            stage="synth",
            route_name=spec.route,
            claims=synth_claims,
            policy=priv_policy,
            is_local=spec.is_local,
            is_batch=batch,
            text_sample=text,
            today=now_date,
            tier_warning=tier_warning,
        )
    except policy.PolicyError as err:
        warnings.append(str(err))

    prep_model = str(prep_cfg.get("model", "")).strip()
    if prep_enabled and not prep_model:
        entry_id = str(prep_cfg.get("entry", "")).strip()
        if entry_id:
            for cand in prep.list_entries(cfg):
                if cand.id == entry_id:
                    prep_model = cand.model
                    break
    if prep_enabled and prep_backend in prep.BACKEND_SPECS:
        p_spec = prep.BACKEND_SPECS[prep_backend]
        p_claims_raw = p_spec.privacy_claims(prep_tier, model=prep_model)
        p_claims = catalog.PrivacyClaims(
            training_claim=str(p_claims_raw.get("training", "unknown")),
            retention_claim=str(p_claims_raw.get("retention", "unknown")),
            observed_on=now_date if p_spec.kind == "http" else None,
        )
        try:
            policy.check_privacy(
                stage="prep",
                route_name=prep_backend,
                claims=p_claims,
                policy=priv_policy,
                is_local=False,
                is_subscription_cli=p_spec.is_subscription_cli,
                text_sample=text,
                today=now_date,
            )
        except policy.PolicyError as err:
            warnings.append(str(err))

    chars = len(text)
    words = len(text.split())

    speech_cfg = cfg.get("speech", {})
    default_chunk = int(configlib.DEFAULTS["prep"]["chunk_chars"])
    default_first = int(configlib.DEFAULTS["prep"]["first_chunk_chars"])
    cfg_chunk = int(prep_cfg.get("chunk_chars", default_chunk))
    cfg_first = int(prep_cfg.get("first_chunk_chars", default_first))
    synth_chunk_limit = min(spec.chunk_chars if cfg_chunk == default_chunk else cfg_chunk, spec.max_chars)
    synth_first_limit = min(spec.first_chunk_chars if cfg_first == default_first else cfg_first, spec.max_chars)
    synth_chunks = _split_chunks(text, synth_first_limit, synth_chunk_limit)
    chunk_count = len(synth_chunks)

    prep_chunks = _split_chunks(text, cfg_first, cfg_chunk) if prep_enabled else []
    segments = int(segment_count) if (segment_count is not None and segment_count >= 0) else chunk_count

    audio_seconds = round(chars / max(spec.chars_per_second, 1.0), 3) if chars > 0 else 0.0
    synth_concurrency = (
        1
        if (spec.is_local or batch)
        else max(1, min(4, int(speech_cfg.get("max_in_flight", 3))))
    )
    prep_concurrency = max(1, int(prep_cfg.get("concurrency", 3)))
    wall_seconds = _estimate_wall_seconds(
        spec,
        audio_seconds=audio_seconds,
        chunk_count=chunk_count,
        synth_concurrency=synth_concurrency,
        prep_enabled=prep_enabled,
        prep_chunk_count=len(prep_chunks),
        prep_concurrency=prep_concurrency,
    )

    prep_usd = (
        prep.estimate_prep_usd(prep_backend, chars, declared_tier=prep_tier, model=prep_model)
        if prep_enabled and prep_backend in prep.BACKEND_SPECS
        else 0.0
    )
    change_usd: float | None = None
    if steer is not None and steer.notice:
        warnings.append(steer.notice)
    if steer is not None and steer.change:
        change_usd = 0.0
        try:
            target = steer_mod.change_targets(prep.resolve_prep_targets(cfg), chars)[0]
        except (errors.FariError, ValueError) as err:
            warnings.append(str(err))
        else:
            change_usd = prep.estimate_prep_usd(
                target.backend,
                len(steer_mod.change_input(text, steer.change)),
                declared_tier=prep_tier,
                model=target.model,
            )
            prep_usd += change_usd
            wall_seconds = round(wall_seconds + PREP_CHUNK_SECONDS * max(1, len(prep_chunks)), 3)
            warnings.append("the changed text may be shorter or longer; everything else is estimated on the original")
    max_cost_usd = float(cfg.get("routing", {}).get("max_cost_usd", 0.25))
    guard = policy.CostGuard(
        route=spec,
        max_cost_usd=max_cost_usd,
        known_balance_usd=synth_balance,
        today=now_date,
        batch=batch,
        free_tier=(synth_tier == "free"),
    )
    within_budget = True
    try:
        guard.check_preflight(chars, extra_usd=prep_usd)
        synth_usd = guard.estimated_synth_usd
    except (policy.CostLimitError, policy.PrepayExhaustedError) as err:
        within_budget = False
        synth_usd = (
            spec.estimate_usd(chars, today=now_date, batch=batch)
            if (spec.is_metered and synth_tier != "free")
            else 0.0
        )
        warnings.append(str(err))

    total_usd = round(synth_usd + prep_usd, 6)
    cost_basis = _resolve_cost_basis(
        spec,
        synth_tier=synth_tier,
        prep_enabled=prep_enabled,
        prep_backend=prep_backend,
        prep_tier=prep_tier,
        prep_model=prep_model,
    )
    if batch and "batch" not in spec.capabilities:
        warnings.append(f"route {spec.route!r} does not support batch synthesis")

    fallback_route = str(speech_cfg.get("fallback_route", "") or "").strip()
    if fallback_route and fallback_route not in loaded_catalog:
        warnings.append(f"configured fallback_route {fallback_route!r} is not in the route catalog")

    return {
        "schema": ESTIMATE_SCHEMA,
        "route": spec.route,
        "prep_backend": prep_backend,
        "prep_enabled": prep_enabled,
        "chars": chars,
        "words": words,
        "segments": segments,
        "chunks": chunk_count,
        "estimated_audio_seconds": audio_seconds,
        "estimated_wall_seconds": wall_seconds,
        "estimated_synth_usd": round(synth_usd, 6),
        "estimated_prep_usd": round(prep_usd, 6),
        **({"estimated_change_usd": round(change_usd, 6)} if change_usd is not None else {}),
        "estimated_total_usd": total_usd,
        "cost_basis": cost_basis,
        "max_cost_usd": round(max_cost_usd, 6),
        "within_budget": within_budget,
        "warnings": warnings,
    }


def load_ref_text(take: library.Take) -> tuple[str, int | None]:
    """Extract text and segment count for ``take`` from script, timeline, or source."""
    segment_count: int | None = None
    script_path = take.script_path
    if script_path is not None and script_path.is_file():
        try:
            doc = json.loads(script_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            doc = None
        if isinstance(doc, Mapping) and isinstance(doc.get("segments"), list):
            segs = [s for s in doc["segments"] if isinstance(s, Mapping)]
            segment_count = len(segs)
            texts = [str(s.get("text", "")).strip() for s in segs if str(s.get("text", "")).strip()]
            if texts:
                return "\n\n".join(texts), segment_count
    timeline_path = take.timeline_path
    if segment_count is None and timeline_path is not None and timeline_path.is_file():
        try:
            lines = [ln for ln in timeline_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            segment_count = len(lines)
        except OSError:
            pass
    source_path = take.reading.source_path
    if source_path.is_file():
        return source_path.read_text(encoding="utf-8"), segment_count
    speech_path = take.speech_path
    if speech_path is not None and speech_path.is_file():
        return speech_path.read_text(encoding="utf-8").rstrip("\r\n"), segment_count
    return "", segment_count


def estimate_ref(
    root: Path,
    ref: str,
    configuration: Mapping[str, Any],
    *,
    route: str | None = None,
    prep_override: str | None = None,
    batch: bool = False,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    declared_tier: str | None = None,
    known_balance_usd: float | None = None,
    steer: steer_mod.SteerPlan | None = None,
) -> dict[str, Any]:
    """Estimate cost and duration for an existing take, reading, or script reference."""
    take = library.find_take_for_ref(root, ref)
    text, seg_count = load_ref_text(take)
    effective_route = route if route is not None else (take.route or None)
    result = estimate_text(
        text,
        configuration,
        route=effective_route,
        prep_override=prep_override,
        segment_count=seg_count,
        batch=batch,
        today=today,
        route_catalog=route_catalog,
        declared_tier=declared_tier,
        known_balance_usd=known_balance_usd,
        steer=steer,
    )
    return result
