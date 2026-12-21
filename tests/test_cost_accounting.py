"""Unit tests for metered cost accounting, structured CostLimitError, and UI catalog pricing."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from fari import catalog, cli, config, estimate, pipeline, playback, policy, prep, region, status as status_mod


def _make_paid_route(route_id: str = "gemini:gemini-3.8-flash-lite-tts") -> catalog.RouteSpec:
    return catalog.RouteSpec(
        route=route_id,
        provider="gemini",
        adapter="gemini_tts",
        model="gemini-3.8-flash-lite-tts",
        auth_host="generativelanguage.googleapis.com",
        env_vars=("GEMINI_API_KEY",),
        chars_per_second=16.0,
        chunk_chars=800,
        first_chunk_chars=400,
        max_chars=2000,
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="limited",
            observed_on=date(2026, 12, 18),
        ),
        price_unit="per_char",
        standard_price=0.00025,
        price_observed_on=date(2026, 12, 18),
    )


def _make_promo_route() -> catalog.RouteSpec:
    return catalog.RouteSpec(
        route="gemini:promo-tts",
        provider="gemini",
        adapter="gemini_tts",
        model="promo-tts",
        auth_host="generativelanguage.googleapis.com",
        env_vars=("GEMINI_API_KEY",),
        chars_per_second=16.0,
        chunk_chars=800,
        first_chunk_chars=400,
        max_chars=2000,
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="limited",
            observed_on=date(2026, 12, 18),
        ),
        price_unit="per_char",
        standard_price=0.00020,
        promotion=catalog.Promotion(
            price=0.00005,
            last_day=date(2026, 12, 31),
            observed_on=date(2026, 12, 18),
        ),
        price_observed_on=date(2026, 12, 18),
    )


def _make_fixture_route() -> catalog.RouteSpec:
    return catalog.RouteSpec(
        route="fixture:tone",
        provider="local",
        adapter="fixture",
        model="tone",
        auth_host="",
        env_vars=(),
        chars_per_second=16.0,
        chunk_chars=800,
        first_chunk_chars=400,
        max_chars=2000,
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="zero",
            observed_on=date(2026, 12, 18),
        ),
        price_unit="none",
        standard_price=0.0,
        price_observed_on=date(2026, 12, 18),
    )


@pytest.mark.parametrize("backend", ["antigravity", "agy", "codex", "luna", "claude", "pi", "opencode"])
@pytest.mark.parametrize("tier", ["unknown", "free", "paid", "zdr_enterprise"])
def test_estimate_prep_usd_zero_for_subscriptions_and_opencode(backend: str, tier: str) -> None:
    assert prep.estimate_prep_usd(backend, 10_000, declared_tier=tier) == 0.0
    assert prep.estimate_prep_usd(backend, 10_000, declared_tier=tier, model="some-model") == 0.0


@pytest.mark.parametrize("tier", ["unknown", "free", "paid", "zdr_enterprise"])
@pytest.mark.parametrize("model", ["deepseek/deepseek-r1:free", "meta-llama/llama-4:FREE", "openrouter/free"])
def test_estimate_prep_usd_zero_for_openrouter_free_models_even_on_paid_key(tier: str, model: str) -> None:
    assert prep.estimate_prep_usd("openrouter", 50_000, declared_tier=tier, model=model) == 0.0


def test_estimate_prep_usd_metered_for_paid_openrouter_and_gemini() -> None:
    assert prep.estimate_prep_usd(
        "openrouter",
        10_000,
        declared_tier="paid",
        model="deepseek/deepseek-v4.1-flash-1214",
    ) == pytest.approx(0.0005)
    assert prep.estimate_prep_usd("gemini", 10_000, declared_tier="paid") == pytest.approx(0.005)
    assert prep.estimate_prep_usd("gemini", 10_000, declared_tier="free") == 0.0


def test_estimate_text_respects_openrouter_free_model_and_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _make_fixture_route()
    cat = {"fixture:tone": fixture}

    monkeypatch.setattr(
        estimate,
        "_safe_resolve_tier",
        lambda *_a, **_k: ("paid", None, None, None),
    )

    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = "fixture:tone"
    cfg["prep"]["enabled"] = True
    cfg["prep"]["backend"] = "openrouter"
    cfg["prep"]["model"] = "deepseek/deepseek-r1:free"
    cfg["prep"]["entry"] = ""
    cfg["routing"]["max_cost_usd"] = 0.0001

    res = estimate.estimate_text("hello world " * 500, cfg, today=date(2026, 12, 21), route_catalog=cat)
    assert res["estimated_prep_usd"] == 0.0
    assert res["estimated_total_usd"] == 0.0
    assert res["cost_basis"] == "free"
    assert res["within_budget"] is True

    # Also verify entry-only resolution when prep.model is blank.
    cfg_entry = deepcopy(config.DEFAULTS)
    cfg_entry["speech"]["route"] = "fixture:tone"
    cfg_entry["prep"]["enabled"] = True
    cfg_entry["prep"]["entry"] = "openrouter:google/gemma-4:free"
    cfg_entry["prep"]["backend"] = "openrouter"
    cfg_entry["prep"]["model"] = ""
    cfg_entry["prep_entries"] = {
        "openrouter:google/gemma-4:free": {
            "backend": "openrouter",
            "model": "google/gemma-4:free",
            "label": "Gemma Free",
            "enabled": True,
        }
    }
    res_entry = estimate.estimate_text("hello world " * 500, cfg_entry, today=date(2026, 12, 21), route_catalog=cat)
    assert res_entry["estimated_prep_usd"] == 0.0
    assert res_entry["cost_basis"] == "free"

    # Paid OpenRouter model on the same paid key stays metered.
    cfg["prep"]["model"] = "deepseek/deepseek-v4.1-flash-1214"
    res_paid = estimate.estimate_text("hello world " * 500, cfg, today=date(2026, 12, 21), route_catalog=cat)
    assert res_paid["estimated_prep_usd"] > 0.0
    assert res_paid["cost_basis"] == "metered"
    assert res_paid["within_budget"] is False


def test_cost_limit_error_structured_fields_and_breakdown() -> None:
    plain = policy.CostLimitError("exceeds ceiling")
    assert plain.estimated_synth_usd is None
    assert plain.estimated_prep_usd is None
    assert plain.required_ceiling_usd is None

    spec = _make_paid_route()
    guard = policy.CostGuard(route=spec, max_cost_usd=0.25, today=date(2026, 12, 21))

    # No metered prep: keep clean legacy message format while populating structured attributes.
    with pytest.raises(policy.CostLimitError) as exc_no_prep:
        guard.check_preflight(1000, extra_usd=0.0)
    err0 = exc_no_prep.value
    assert "TTS $" not in str(err0)
    assert "with 1.5x retry headroom: $0.3750" in str(err0)
    assert err0.estimated_synth_usd == pytest.approx(0.25)
    assert err0.estimated_prep_usd == pytest.approx(0.0)
    assert err0.estimated_total_usd == pytest.approx(0.25)
    assert err0.required_ceiling_usd == pytest.approx(0.375)
    assert err0.max_cost_usd == pytest.approx(0.25)
    assert err0.retry_headroom == pytest.approx(1.5)
    assert err0.route == spec.route

    # Metered prep > 0 and synth > 0: include TTS vs prep breakdown.
    with pytest.raises(policy.CostLimitError) as exc_with_prep:
        guard.check_preflight(1000, extra_usd=0.02)
    err1 = exc_with_prep.value
    assert "TTS $0.2500, prep $0.0200; with 1.5x retry headroom: $0.4050" in str(err1)
    assert err1.estimated_synth_usd == pytest.approx(0.25)
    assert err1.estimated_prep_usd == pytest.approx(0.02)
    assert err1.estimated_total_usd == pytest.approx(0.27)
    assert err1.required_ceiling_usd == pytest.approx(0.405)


def test_pipeline_preflight_does_not_bill_unused_metered_fallback_prep(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fixture = _make_fixture_route()
    cat = {"fixture:tone": fixture}

    primary_target = prep.PrepTarget(
        entry_id="antigravity:gemini-4-flash",
        backend="antigravity",
        model="gemini-4-flash",
        effort="lowest",
    )
    fallback_target = prep.PrepTarget(
        entry_id="gemini:gemini-3.5-flash-lite",
        backend="gemini",
        model="gemini-3.5-flash-lite",
        effort="lowest",
    )

    monkeypatch.setattr(
        pipeline,
        "_check_prep_policies",
        lambda *_a, **_k: {
            "antigravity": pipeline._PrepBackendPolicy(
                backend="antigravity",
                api_key=None,
                declared_tier="subscription",
                key_fingerprint=None,
                credential_source="cli:agy",
                privacy_claims={"training": "unknown", "retention": "unknown"},
                policy_label="subscription-cli-opted-in",
            ),
            "gemini": pipeline._PrepBackendPolicy(
                backend="gemini",
                api_key="dummy-key",
                declared_tier="paid",
                key_fingerprint="fp-gemini",
                credential_source="env:GEMINI_API_KEY",
                privacy_claims={"training": "none", "retention": "limited"},
                policy_label="no-train",
            ),
        },
    )
    monkeypatch.setattr(
        prep,
        "resolve_prep_targets",
        lambda _cfg, **_k: (primary_target, fallback_target, ""),
    )
    def _fake_prepare_stream(*_a: Any, **_k: Any):
        yield prep.Preparation(
            text="Short test sentence.",
            requested_backend="antigravity",
            applied_backend="antigravity",
            accepted=True,
            model="gemini-4-flash",
            usage_units={"input_chars": 20},
            prep_entry="antigravity:gemini-4-flash",
        )

    monkeypatch.setattr(prep, "prepare_stream", _fake_prepare_stream)

    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = "fixture:tone"
    cfg["prep"]["enabled"] = True
    cfg["prep"]["entry"] = "antigravity:gemini-4-flash"
    cfg["prep"]["fallback_entry"] = "gemini:gemini-3.5-flash-lite"
    cfg["routing"]["allow_subscription_cli"] = True
    cfg["routing"]["max_cost_usd"] = 0.0001
    cfg["logs"]["keep"] = False

    out_wav = tmp_path / "out.wav"
    # Text length 2000 chars * gemini $0.0000005 * 1.5 = $0.0015 > $0.0001, so billing the unused fallback would refuse.
    long_text = "word " * 400
    res = pipeline.speak(
        long_text,
        cfg,
        play=False,
        destination=out_wav,
        route_catalog=cat,
        today=date(2026, 12, 21),
    )
    assert res.audio_path is not None and res.audio_path.is_file()

    # When primary is unavailable and metered fallback takes over as active primary, preflight MUST refuse.
    monkeypatch.setattr(
        prep,
        "resolve_prep_targets",
        lambda _cfg, **_k: (primary_target, fallback_target, "agy is not installed"),
    )
    events: list[dict[str, Any]] = []
    emitter = status_mod.StatusEmitter(sink=events.append)
    with pytest.raises(policy.CostLimitError) as exc_info:
        pipeline.speak(
            long_text,
            cfg,
            play=False,
            destination=tmp_path / "out2.wav",
            route_catalog=cat,
            today=date(2026, 12, 21),
            status=emitter,
        )
    assert exc_info.value.estimated_prep_usd is not None and exc_info.value.estimated_prep_usd > 0.0
    refused = [ev for ev in events if ev["event"] == "refused"]
    assert len(refused) == 1
    assert refused[0]["error_class"] == "CostLimitError"
    assert refused[0]["estimated_synth_usd"] == 0.0
    assert refused[0]["estimated_prep_usd"] == exc_info.value.estimated_prep_usd
    assert refused[0]["required_ceiling_usd"] == exc_info.value.required_ceiling_usd
    assert refused[0]["max_cost_usd"] == pytest.approx(0.0001)
    assert refused[0]["retry_headroom"] == pytest.approx(1.5)


def test_pipeline_and_cli_emit_structured_cost_fields_on_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    paid = _make_paid_route()
    cat = {paid.route: paid}

    class _FakeAdapter:
        route = paid.route
        spec = paid
        use_daemon = False
        credential = None

        def cost_basis(self) -> str:
            return "metered"

        def declared_tier(self) -> str:
            return "paid"

        def privacy_claims(self) -> dict[str, str]:
            return {"training": "none", "retention": "limited"}

        def identity(self) -> dict[str, str]:
            return {"model": paid.model}

        def close(self) -> None:
            pass

    monkeypatch.setattr(pipeline.adapters, "resolve", lambda *_a, **_k: _FakeAdapter())

    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = paid.route
    cfg["prep"]["enabled"] = False
    cfg["routing"]["max_cost_usd"] = 0.25
    cfg["routing"]["zdr"] = False
    cfg["logs"]["keep"] = False

    events: list[dict[str, Any]] = []
    emitter = status_mod.StatusEmitter(sink=events.append)
    with pytest.raises(policy.CostLimitError):
        pipeline.speak(
            "a" * 1040,
            cfg,
            play=False,
            destination=tmp_path / "refused.wav",
            route_catalog=cat,
            today=date(2026, 12, 21),
            status=emitter,
        )
    refused = [ev for ev in events if ev["event"] == "refused"]
    assert len(refused) == 1
    ev = refused[0]
    assert ev["error_class"] == "CostLimitError"
    assert ev["estimated_synth_usd"] == pytest.approx(0.26)
    assert ev["estimated_prep_usd"] == 0.0
    assert ev["estimated_total_usd"] == pytest.approx(0.26)
    assert ev["required_ceiling_usd"] == pytest.approx(0.39)
    assert ev["max_cost_usd"] == pytest.approx(0.25)
    assert ev["retry_headroom"] == pytest.approx(1.5)

    cli_events: list[dict[str, Any]] = []
    cli_emitter = status_mod.StatusEmitter(sink=cli_events.append)
    err = policy.CostLimitError(
        "exceeds ceiling",
        estimated_synth_usd=0.26,
        estimated_prep_usd=0.0,
        estimated_total_usd=0.26,
        required_ceiling_usd=0.39,
        max_cost_usd=0.25,
        retry_headroom=1.5,
        route=paid.route,
    )
    args = argparse.Namespace(command="speak", route=paid.route, prep="none", source="text", surface="overlay")
    cli._emit_cli_failure(err, args, cfg, cli_emitter)
    assert len(cli_events) == 1
    assert cli_events[0]["event"] == "refused"
    assert cli_events[0]["required_ceiling_usd"] == pytest.approx(0.39)


def test_region_cli_accepts_max_cost_override(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float] = []

    def _fake_single(cfg: dict[str, Any], **_k: Any) -> Path:
        seen.append(float(cfg["routing"]["max_cost_usd"]))
        return Path("/tmp/fake-run")

    monkeypatch.setattr(region, "cmd_single", _fake_single)
    monkeypatch.setattr("sys.argv", ["fari", "region", "single", "--max-cost", "0.42"])
    # Load default config cleanly without reading operator files.
    monkeypatch.setattr(config, "load", lambda *_a, **_k: (deepcopy(config.DEFAULTS), Path("/tmp/cfg.toml")))
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert seen == [pytest.approx(0.42)]


def test_playback_ui_snapshot_exports_effective_pricing_and_retry_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paid = _make_paid_route("gemini:paid-tts")
    promo = _make_promo_route()
    local = _make_fixture_route()
    cat = {local.route: local, paid.route: paid, promo.route: promo}

    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = paid.route
    cfg["routing"]["max_cost_usd"] = 0.25
    cfg["keys"] = {
        "openrouter": {"tier": "paid"},
        "gemini": {"tier": "paid"},
    }
    cfg["prep_entries"] = {
        "openrouter:deepseek/deepseek-r1:free": {
            "backend": "openrouter",
            "model": "deepseek/deepseek-r1:free",
            "label": "DeepSeek R1 Free",
            "enabled": True,
        }
    }

    monkeypatch.setattr(
        playback.credentials,
        "read_keys_state",
        lambda **_k: {"openrouter": {"tier": "paid"}, "gemini": {"tier": "paid"}},
    )
    monkeypatch.setattr(playback.credentials, "snapshot_keys", lambda *_a, **_k: [])
    monkeypatch.setattr(
        playback.credentials,
        "has_credential_configured",
        lambda *_a, **_k: True,
    )
    monkeypatch.setattr(playback.shutil, "which", lambda _cmd: "/usr/bin/fake")

    snap = playback.build_ui_snapshot(
        cfg,
        today=date(2026, 12, 21),
        route_catalog=cat,
        explained={"values": {}},
    )
    assert snap["retry_headroom"] == pytest.approx(1.5)
    assert snap["settings"]["routing.max_cost_usd"]["value"] == pytest.approx(0.25)

    by_route = {item["route"]: item for item in snap["items"]}
    assert by_route["fixture:tone"]["effective_usd_per_1k"] == 0.0
    assert by_route["fixture:tone"]["is_local"] is True
    assert by_route["fixture:tone"]["cost_basis"] == "local"
    assert by_route["gemini:paid-tts"]["effective_usd_per_1k"] == pytest.approx(0.25)
    assert by_route["gemini:paid-tts"]["is_local"] is False
    assert by_route["gemini:paid-tts"]["cost_basis"] == "metered"
    # Active promo rate matches CostGuard.
    assert by_route["gemini:promo-tts"]["price_per_1k"] == pytest.approx(0.20)
    assert by_route["gemini:promo-tts"]["effective_usd_per_1k"] == pytest.approx(0.05)

    entries_by_id = {row["id"]: row for row in snap["prep_entries"]}
    assert entries_by_id["openrouter:deepseek/deepseek-r1:free"]["usd_per_1k"] == 0.0
    assert any(
        r["backend"] == "antigravity" and r["usd_per_1k"] == 0.0
        for r in snap["prep_entries"]
    )
    assert any(
        r["backend"] == "opencode" and r["usd_per_1k"] == 0.0
        for r in snap["prep_entries"]
    )
    assert any(
        r["backend"] == "gemini" and r["usd_per_1k"] == pytest.approx(0.0005)
        for r in snap["prep_entries"]
    )

    items_by_be = {row["backend"]: row for row in snap["prep_items"]}
    assert items_by_be["antigravity"]["usd_per_1k"] == 0.0
    assert items_by_be["opencode"]["usd_per_1k"] == 0.0
    assert items_by_be["gemini"]["usd_per_1k"] == pytest.approx(0.0005)
    for m in items_by_be["opencode"]["models"]:
        assert m["usd_per_1k"] == 0.0
    for m in items_by_be["openrouter"]["models"]:
        if m["id"].endswith(":free") or m["id"] == "openrouter/free":
            assert m["usd_per_1k"] == 0.0
        else:
            assert m["usd_per_1k"] > 0.0

    # Free-tier Gemini key sets effective_usd_per_1k to 0.0 on routes and prep.
    monkeypatch.setattr(
        playback.credentials,
        "read_keys_state",
        lambda **_k: {"gemini": {"tier": "free"}},
    )
    cfg["keys"] = {"gemini": {"tier": "free"}}
    snap_free = playback.build_ui_snapshot(
        cfg,
        today=date(2026, 12, 21),
        route_catalog=cat,
        explained={"values": {}},
    )
    by_route_free = {item["route"]: item for item in snap_free["items"]}
    assert by_route_free["gemini:paid-tts"]["effective_usd_per_1k"] == 0.0
    assert by_route_free["gemini:paid-tts"]["cost_basis"] == "free"
    items_free = {row["backend"]: row for row in snap_free["prep_items"]}
    assert items_free["gemini"]["usd_per_1k"] == 0.0
