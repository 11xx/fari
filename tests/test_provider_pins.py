"""Tests for OpenRouter provider pins, ZDR endpoint listing, caching, and promotion guard."""

from __future__ import annotations

import copy
import json
import sys
import tomllib
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from fari import cli, config, pipeline, playback, prep, status, synth, telemetry

MODEL_ID = "deepseek/deepseek-v4.1-flash-1214"
ENTRY_ID = f"openrouter:{MODEL_ID}"

RECORDED_ENDPOINTS_PAYLOAD: dict[str, Any] = {
    "data": {
        "id": MODEL_ID,
        "name": "DeepSeek V4.1 Flash",
        "endpoints": [
            {
                "model_id": MODEL_ID,
                "provider_name": "NonZdrFast",
                "tag": "nonzdr/fast",
                "pricing": {"prompt": "0.00000001", "completion": "0.00000005", "discount": 0.5},
                "latency_last_30m": {"p50": 90},
                "throughput_last_30m": {"p50": 500},
                "uptime_last_30m": 100.0,
            },
            {
                "model_id": MODEL_ID,
                "provider_name": "Relace",
                "tag": "relace/prime",
                "pricing": {"prompt": "0.00000002", "completion": "0.0000001", "discount": 0},
                "latency_last_30m": {"p50": 304},
                "throughput_last_30m": {"p50": 117},
                "uptime_last_30m": 99.8,
            },
            {
                "model_id": MODEL_ID,
                "provider_name": "Modal",
                "tag": "modal/fast",
                "pricing": {
                    "prompt": "0.000000015",
                    "completion": "0.000000075",
                    "discount": 0.5,
                    "overrides": [{"days": ["Mon", "Tue"], "hours": [0, 12]}],
                },
                "latency_last_30m": {"p50": 180},
                "throughput_last_30m": {"p50": 220},
                "uptime_last_30m": 99.9,
            },
            {
                "model_id": MODEL_ID,
                "provider_name": "NoStatsZdr",
                "tag": "nostats/zdr",
                "pricing": {"prompt": "0.00000003", "completion": "0.00000012", "discount": 0},
                "latency_last_30m": None,
                "throughput_last_30m": None,
                "uptime_last_30m": 100.0,
            },
        ],
    }
}

RECORDED_ZDR_PAYLOAD: dict[str, Any] = {
    "data": [
        {"model_id": MODEL_ID, "tag": "relace/prime", "provider_name": "Relace"},
        {"model_id": MODEL_ID, "tag": "modal/fast", "provider_name": "Modal"},
        {"model_id": MODEL_ID, "tag": "nostats/zdr", "provider_name": "NoStatsZdr"},
        {"model_id": "other/model", "tag": "nonzdr/fast", "provider_name": "NonZdrFast"},
    ]
}


def _make_fetcher(
    endpoints_payload: dict[str, Any] = RECORDED_ENDPOINTS_PAYLOAD,
    zdr_payload: dict[str, Any] = RECORDED_ZDR_PAYLOAD,
    calls: list[tuple[str, dict[str, str]]] | None = None,
):
    def _fetch(url: str, headers: dict[str, str], timeout: float) -> dict[str, Any]:
        if calls is not None:
            calls.append((url, dict(headers)))
        if url.endswith("/endpoints/zdr"):
            return zdr_payload
        if url.endswith("/endpoints"):
            return endpoints_payload
        raise AssertionError(f"unexpected URL: {url}")

    return _fetch


class _FakeSynth:
    def __init__(self) -> None:
        self.source = "fake"
        self.voice = synth.Voice(voice="af_heart", speed=1.0, lang="a", device="cpu")

    def ping(self) -> bool:
        return True

    @contextmanager
    def frames(self, text: str, on_closer=None):
        yield iter([b"\x00\x01" * 12_000])


def test_prep_providers_filters_zdr_sorts_by_estimated_time_and_caches(
    tmp_path, monkeypatch, capsys
):
    secret = "sk-or-v1-supersecret-provider-test-key"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    calls: list[tuple[str, dict[str, str]]] = []
    monkeypatch.setattr(prep, "_get_json", _make_fetcher(calls=calls))

    cfg, cfg_path = config.load(tmp_path / "config.toml")
    parser = cli.build_parser(cfg_path, cfg)

    # Default model resolves to the selected entry's OpenRouter model.
    args = parser.parse_args(["prep", "providers", "--json"])
    assert args.handler(args, cfg) == 0
    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err

    rows = json.loads(captured.out)["result"]
    assert [r["tag"] for r in rows] == ["modal/fast", "relace/prime", "nostats/zdr"]
    assert all(r["zdr"] is True for r in rows)
    assert all(r["tag"] != "nonzdr/fast" for r in rows)

    modal = rows[0]
    assert modal["model"] == MODEL_ID
    assert modal["prompt_usd_per_mtok"] == pytest.approx(0.015)
    assert modal["completion_usd_per_mtok"] == pytest.approx(0.075)
    assert modal["discount"] == pytest.approx(0.5)
    assert modal["overrides"] == [{"days": ["Mon", "Tue"], "hours": [0, 12]}]
    assert modal["p50_latency_ms"] == 180.0
    assert modal["throughput_tps"] == 220.0
    assert modal["uptime_pct"] == 99.9
    # 180ms + 550 / 220s = 0.18 + 2.5 = 2.68s
    assert modal["estimated_seconds"] == pytest.approx(2.68, abs=1e-3)
    # (600 * 0.015 + 550 * 0.075) / 1e6 = 0.00005025
    assert modal["estimated_cost_usd"] == pytest.approx(0.00005025, abs=1e-9)

    assert rows[1]["estimated_seconds"] > modal["estimated_seconds"]
    assert rows[2]["estimated_seconds"] is None

    # Authorization header sent the key to OpenRouter endpoints.
    assert len(calls) == 2
    assert calls[0][0].endswith(f"/models/{MODEL_ID}/endpoints")
    assert calls[0][1]["Authorization"] == f"Bearer {secret}"
    assert calls[1][0].endswith("/endpoints/zdr")

    # Response cached under $XDG_CACHE_HOME/fari/openrouter-endpoints/.
    cache_file = prep.endpoints_cache_path(MODEL_ID)
    assert cache_file.is_file()
    assert cache_file.parent == tmp_path / "xdg-cache" / "fari" / "openrouter-endpoints"
    cached = prep.read_cached_endpoints(MODEL_ID)
    assert cached is not None
    fetched_at, cached_eps = cached
    assert fetched_at is not None
    assert [ep.tag for ep in cached_eps] == ["modal/fast", "relace/prime", "nostats/zdr"]

    # Human-readable table output renders promo, schedule, and never prints key.
    args_plain = parser.parse_args(["prep", "providers"])
    assert args_plain.handler(args_plain, cfg) == 0
    plain = capsys.readouterr().out
    assert secret not in plain
    assert "modal/fast" in plain
    assert "50% off" in plain
    assert "scheduled" in plain
    assert "relace/prime" in plain


def test_pin_and_unpin_roundtrip_settings_snapshot_and_validation(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    monkeypatch.setattr(prep, "_get_json", _make_fetcher())

    cfg_path = tmp_path / "xdg-config" / "fari" / "config.toml"
    cfg_path.parent.mkdir(parents=True)
    cfg_bytes = b'[prep]\nenabled = true\nbackend = "openrouter"\n'
    cfg_path.write_bytes(cfg_bytes)
    cfg_mtime = cfg_path.stat().st_mtime_ns
    settings_file = tmp_path / "xdg-state" / "fari" / "settings.toml"

    # Set a curated flag first to verify pin/unpin preserves it.
    config.set_setting(f"prep_entries.{ENTRY_ID}.hidden", "true", config_path=cfg_path)

    cfg, _ = config.load(cfg_path)
    parser = cli.build_parser(cfg_path, cfg)

    # Invalid / non-ZDR tag is refused.
    bad_tag = parser.parse_args(["prep", "pin", ENTRY_ID, "nonzdr/fast"])
    with pytest.raises(ValueError, match="not an available ZDR endpoint"):
        bad_tag.handler(bad_tag, cfg)

    # Non-OpenRouter entry is refused.
    bad_backend = parser.parse_args(["prep", "pin", "groq:qwen/qwen3.8-27b", "modal/fast"])
    with pytest.raises(ValueError, match="only supported for openrouter"):
        bad_backend.handler(bad_backend, cfg)

    # Valid pin writes through settings.toml and never touches config.toml.
    pin_args = parser.parse_args(["prep", "pin", ENTRY_ID, "modal/fast", "--json"])
    assert pin_args.handler(pin_args, cfg) == 0
    pin_out = json.loads(capsys.readouterr().out)["result"]
    assert pin_out["entry"] == ENTRY_ID
    assert pin_out["pin"]["tag"] == "modal/fast"
    assert pin_out["pin"]["prompt_usd_per_mtok"] == pytest.approx(0.015)
    assert pin_out["pin"]["completion_usd_per_mtok"] == pytest.approx(0.075)
    assert pin_out["pin"]["discount"] == pytest.approx(0.5)
    assert pin_out["pin"]["state"] == "active"

    assert cfg_path.read_bytes() == cfg_bytes
    assert cfg_path.stat().st_mtime_ns == cfg_mtime

    raw = tomllib.loads(settings_file.read_text(encoding="utf-8"))
    entry_raw = raw["prep_entries"][ENTRY_ID]
    assert entry_raw["hidden"] is True
    assert entry_raw["pin_tag"] == "modal/fast"
    assert entry_raw["pin_prompt_usd_per_mtok"] == pytest.approx(0.015)
    assert entry_raw["pin_completion_usd_per_mtok"] == pytest.approx(0.075)
    assert entry_raw["pin_discount"] == pytest.approx(0.5)
    assert entry_raw["pin_state"] == "active"
    assert entry_raw["pin_set_at"]

    # Snapshot and `fari prep entries` expose pin and state.
    reloaded, _ = config.load(cfg_path)
    snap = playback.build_ui_snapshot(reloaded)
    snap_entry = next(e for e in snap["prep_entries"] if e["id"] == ENTRY_ID)
    assert snap_entry["pin"]["tag"] == "modal/fast"
    assert snap_entry["pin"]["state"] == "active"
    assert snap_entry["pin"]["discount"] == pytest.approx(0.5)

    entries_plain = parser.parse_args(["prep", "entries"])
    assert entries_plain.handler(entries_plain, reloaded) == 0
    out_plain = capsys.readouterr().out
    assert "pin=modal/fast (active)" in out_plain

    entries_json = parser.parse_args(["prep", "entries", "--json"])
    assert entries_json.handler(entries_json, reloaded) == 0
    rows = {r["id"]: r for r in json.loads(capsys.readouterr().out)["result"]}
    assert rows[ENTRY_ID]["pin"]["tag"] == "modal/fast"
    assert rows["groq:qwen/qwen3.8-27b"]["pin"] is None

    # Unpin removes pin fields while preserving hidden=true, still never touching config.toml.
    unpin_args = parser.parse_args(["prep", "unpin", ENTRY_ID, "--json"])
    assert unpin_args.handler(unpin_args, reloaded) == 0
    unpin_out = json.loads(capsys.readouterr().out)["result"]
    assert unpin_out == {"entry": ENTRY_ID, "unpinned": True}

    raw_after = tomllib.loads(settings_file.read_text(encoding="utf-8"))
    assert raw_after["prep_entries"][ENTRY_ID] == {"hidden": True}
    assert cfg_path.read_bytes() == cfg_bytes


def test_openrouter_request_body_for_active_vs_ended_pin():
    active_pin = prep.PrepPin(
        tag="modal/fast",
        prompt_usd_per_mtok=0.015,
        completion_usd_per_mtok=0.075,
        discount=0.5,
        set_at="2026-12-19",
        state="active",
    )
    pinned_body = prep.build_openrouter_body("Hello.", MODEL_ID, pin=active_pin)
    assert pinned_body["provider"] == {
        "zdr": True,
        "data_collection": "deny",
        "sort": "latency",
        "order": ["modal/fast"],
        "allow_fallbacks": True,
    }
    assert "max_price" not in pinned_body["provider"]
    assert pinned_body["usage"] == {"include": True}

    ended_pin = prep.PrepPin(
        tag="modal/fast",
        prompt_usd_per_mtok=0.015,
        completion_usd_per_mtok=0.075,
        discount=0.5,
        set_at="2026-12-19",
        state="ended",
    )
    ended_body = prep.build_openrouter_body("Hello.", MODEL_ID, pin=ended_pin)
    assert ended_body["provider"] == {
        "zdr": True,
        "data_collection": "deny",
        "sort": "latency",
    }
    assert "order" not in ended_body["provider"]
    assert "max_price" not in ended_body["provider"]
    assert "usage" not in ended_body


def test_different_provider_marks_pin_ended_once_warns_emits_telemetry_and_drops_order(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-secret-123456")
    fake_synth = _FakeSynth()
    monkeypatch.setattr(synth, "build", lambda speech, daemon: fake_synth)
    monkeypatch.setattr(pipeline.synth, "build", lambda speech, daemon: fake_synth)

    # Seed fresh cache so daily refresh does not trigger.
    fresh_eps = prep.parse_openrouter_endpoints(
        MODEL_ID, RECORDED_ENDPOINTS_PAYLOAD, RECORDED_ZDR_PAYLOAD
    )
    prep.write_cached_endpoints(MODEL_ID, fresh_eps)

    pin = prep.PrepPin(
        tag="modal/fast",
        prompt_usd_per_mtok=0.015,
        completion_usd_per_mtok=0.075,
        discount=0.5,
        set_at="2026-12-19",
        state="active",
    )
    config.set_prep_pin(ENTRY_ID, pin)

    sent_bodies: list[dict[str, Any]] = []

    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict:
        sent_bodies.append(copy.deepcopy(body))
        return {
            "provider": "Relace",
            "usage": {"prompt_tokens": 200, "completion_tokens": 100, "cost": 0.000014},
            "choices": [{"message": {"content": json.dumps({"text": "Clean chunk.\n"})}}],
        }

    monkeypatch.setattr(prep, "_post", fake_post)

    cfg, _ = config.load(tmp_path / "config.toml")
    cfg["prep"].update(
        enabled=True,
        backend="openrouter",
        entry=ENTRY_ID,
        concurrency=1,
        max_in_flight=1,
        first_chunk_chars=30,
        chunk_chars=30,
    )
    cfg["speech"]["play"] = False
    cfg["library"]["keep"] = "nothing"

    status_events: list[dict[str, Any]] = []
    emitter = status.StatusEmitter(sink=status_events.append)

    # Two chunks in one run: chunk 1 detects fallback to Relace, chunk 2 already drops order.
    res = pipeline.speak(
        "First paragraph here.\n\nSecond paragraph here.",
        cfg,
        status=emitter,
        surface="cli",
    )
    assert len(sent_bodies) == 2
    assert sent_bodies[0]["provider"]["order"] == ["modal/fast"]
    assert "order" not in sent_bodies[1]["provider"]
    assert "max_price" not in sent_bodies[0]["provider"]
    assert "max_price" not in sent_bodies[1]["provider"]

    # Exactly one run notice and one status notice.
    pin_notices = [n for n in res.notices if "modal/fast" in n]
    assert pin_notices == ["Promotion for modal/fast ended; using the fastest available"]
    status_notices = [ev for ev in status_events if ev["event"] == "notice"]
    assert len(status_notices) == 1
    assert "modal/fast" in status_notices[0]["message"]

    # Exactly one prep_pin_ended telemetry event, with no leaked secret.
    events = telemetry.read_events()
    pin_events = [ev for ev in events if ev.get("event") == "prep_pin_ended"]
    assert len(pin_events) == 1
    assert pin_events[0]["outcome"] == "prep_pin_ended"
    assert pin_events[0]["prep_entry"] == ENTRY_ID
    assert pin_events[0]["details"]["pin_tag"] == "modal/fast"
    assert "test-or-secret-123456" not in telemetry.telemetry_path().read_text(encoding="utf-8")

    # settings.toml keeps all pin fields with pin_state = "ended".
    raw = config.read_settings_raw(config.settings_path())
    assert raw["prep_entries"][ENTRY_ID]["pin_tag"] == "modal/fast"
    assert raw["prep_entries"][ENTRY_ID]["pin_state"] == "ended"
    assert raw["prep_entries"][ENTRY_ID]["pin_discount"] == pytest.approx(0.5)

    # Next run loads pin_state = "ended", sends no order, and emits no second warning or telemetry.
    sent_bodies.clear()
    cfg2, _ = config.load(tmp_path / "config.toml")
    cfg2["prep"].update(enabled=True, backend="openrouter", entry=ENTRY_ID)
    cfg2["speech"]["play"] = False
    cfg2["library"]["keep"] = "nothing"
    res2 = pipeline.speak("Next reading.", cfg2)
    assert len(sent_bodies) == 1
    assert "order" not in sent_bodies[0]["provider"]
    assert res2.notices == []
    pin_events_after = [ev for ev in telemetry.read_events() if ev.get("event") == "prep_pin_ended"]
    assert len(pin_events_after) == 1


def test_higher_effective_cost_from_same_provider_marks_pin_ended_once(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    fresh_eps = prep.parse_openrouter_endpoints(
        MODEL_ID, RECORDED_ENDPOINTS_PAYLOAD, RECORDED_ZDR_PAYLOAD
    )
    prep.write_cached_endpoints(MODEL_ID, fresh_eps)

    pin = prep.PrepPin(
        tag="modal/fast",
        prompt_usd_per_mtok=0.015,
        completion_usd_per_mtok=0.075,
        discount=0.5,
        set_at="2026-12-19",
        state="active",
    )
    config.set_prep_pin(ENTRY_ID, pin)

    sent: list[dict[str, Any]] = []

    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict:
        sent.append(copy.deepcopy(body))
        # Expected for 600 in / 550 out at $0.015/$0.075 is $0.00005025.
        # Double price ($0.0001005) means promo ended even though provider is still Modal.
        return {
            "provider": "Modal",
            "usage": {"prompt_tokens": 600, "completion_tokens": 550, "cost": 0.0001005},
            "choices": [{"message": {"content": json.dumps({"text": "Clean.\n"})}}],
        }

    monkeypatch.setattr(prep, "_post", fake_post)

    # Stream 3 chunks sequentially through a shared PinGuard (concurrency=1).
    guard = prep.PinGuard(entry_id=ENTRY_ID, model=MODEL_ID, pin=pin)
    results = list(
        prep.prepare_stream(
            ["chunk 1", "chunk 2"],
            "openrouter",
            MODEL_ID,
            concurrency=1,
            max_in_flight=1,
            entry_id=ENTRY_ID,
            pin=guard,
        )
    )
    assert len(results) == 2
    assert sent[0]["provider"]["order"] == ["modal/fast"]
    assert "order" not in sent[1]["provider"]

    err_lines = [ln for ln in capsys.readouterr().err.splitlines() if "modal/fast" in ln]
    assert len(err_lines) == 1
    assert "Promotion for modal/fast ended; using the fastest available" in err_lines[0]

    pin_events = [ev for ev in telemetry.read_events() if ev.get("event") == "prep_pin_ended"]
    assert len(pin_events) == 1
    raw = config.read_settings_raw(config.settings_path())
    assert raw["prep_entries"][ENTRY_ID]["pin_state"] == "ended"


def test_matching_provider_at_pinned_price_keeps_pin_active(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    fresh_eps = prep.parse_openrouter_endpoints(
        MODEL_ID, RECORDED_ENDPOINTS_PAYLOAD, RECORDED_ZDR_PAYLOAD
    )
    prep.write_cached_endpoints(MODEL_ID, fresh_eps)

    pin = prep.PrepPin(
        tag="modal/fast",
        prompt_usd_per_mtok=0.015,
        completion_usd_per_mtok=0.075,
        discount=0.5,
        set_at="2026-12-19",
        state="active",
    )
    config.set_prep_pin(ENTRY_ID, pin)

    get_calls: list[tuple[str, dict[str, str]]] = []
    monkeypatch.setattr(prep, "_get_json", _make_fetcher(calls=get_calls))

    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict:
        return {
            "provider": "Modal",
            "usage": {"prompt_tokens": 600, "completion_tokens": 550, "cost": 0.000051},
            "choices": [{"message": {"content": json.dumps({"text": "Clean.\n"})}}],
        }

    monkeypatch.setattr(prep, "_post", fake_post)
    notices: list[str] = []
    guard = prep.PinGuard(entry_id=ENTRY_ID, model=MODEL_ID, pin=pin, on_notice=notices.append)
    res = prep.prepare("Raw text.", "openrouter", MODEL_ID, entry_id=ENTRY_ID, pin=guard)
    assert res.accepted is True
    assert not guard.ended
    assert notices == []
    # Fresh cache caused zero extra endpoint polling calls.
    assert get_calls == []
    assert config.read_settings_raw(config.settings_path())["prep_entries"][ENTRY_ID]["pin_state"] == "active"


def test_daily_refresh_on_stale_cache_without_discount_marks_pin_ended(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)
    stale_time = now - timedelta(hours=25)

    # Write a stale cache (> 24h old) where modal/fast still had the 50% promo.
    old_eps = prep.parse_openrouter_endpoints(
        MODEL_ID, RECORDED_ENDPOINTS_PAYLOAD, RECORDED_ZDR_PAYLOAD
    )
    prep.write_cached_endpoints(MODEL_ID, old_eps, fetched_at=stale_time)

    pin = prep.PrepPin(
        tag="modal/fast",
        prompt_usd_per_mtok=0.015,
        completion_usd_per_mtok=0.075,
        discount=0.5,
        set_at="2026-12-19",
        state="active",
    )
    config.set_prep_pin(ENTRY_ID, pin)

    # Refreshed fixture has modal/fast discount dropped to 0 and price doubled.
    no_promo_payload = copy.deepcopy(RECORDED_ENDPOINTS_PAYLOAD)
    for ep in no_promo_payload["data"]["endpoints"]:
        if ep["tag"] == "modal/fast":
            ep["pricing"]["discount"] = 0
            ep["pricing"]["prompt"] = "0.00000003"
            ep["pricing"]["completion"] = "0.00000015"

    fetch_calls: list[tuple[str, dict[str, str]]] = []
    sent_bodies: list[dict[str, Any]] = []

    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict:
        sent_bodies.append(copy.deepcopy(body))
        return {
            "provider": "Relace",
            "choices": [{"message": {"content": json.dumps({"text": "Clean.\n"})}}],
        }

    monkeypatch.setattr(prep, "_post", fake_post)
    notices: list[str] = []
    guard = prep.PinGuard(
        entry_id=ENTRY_ID,
        model=MODEL_ID,
        pin=pin,
        on_notice=notices.append,
        endpoints_fetcher=_make_fetcher(endpoints_payload=no_promo_payload, calls=fetch_calls),
        now_fn=lambda: now,
    )

    res = prep.prepare("Raw text.", "openrouter", MODEL_ID, entry_id=ENTRY_ID, pin=guard)
    assert res.accepted is True
    assert len(fetch_calls) == 2  # endpoints + zdr refreshed once
    assert guard.ended is True
    # Because refresh detected promo end before the call, request already dropped `order`.
    assert len(sent_bodies) == 1
    assert "order" not in sent_bodies[0]["provider"]
    assert notices == ["Promotion for modal/fast ended; using the fastest available"]

    raw = config.read_settings_raw(config.settings_path())
    assert raw["prep_entries"][ENTRY_ID]["pin_state"] == "ended"
    pin_events = [ev for ev in telemetry.read_events() if ev.get("event") == "prep_pin_ended"]
    assert len(pin_events) == 1

    # Cache file was updated to the fresh timestamp.
    cached_after = prep.read_cached_endpoints(MODEL_ID)
    assert cached_after is not None
    assert cached_after[0] == now


def test_evaluate_pin_against_endpoints_detects_vanished_and_price_rise():
    pin = prep.PrepPin(
        tag="modal/fast",
        prompt_usd_per_mtok=0.015,
        completion_usd_per_mtok=0.075,
        discount=0.0,
        set_at="2026-12-19",
        state="active",
    )
    relace_only = [
        prep.OpenRouterEndpoint(
            model=MODEL_ID,
            tag="relace/prime",
            provider_name="Relace",
            prompt_usd_per_mtok=0.02,
            completion_usd_per_mtok=0.10,
        )
    ]
    assert "no longer listed" in (prep.evaluate_pin_against_endpoints(pin, relace_only) or "")

    price_rose = [
        prep.OpenRouterEndpoint(
            model=MODEL_ID,
            tag="modal/fast",
            provider_name="Modal",
            prompt_usd_per_mtok=0.02,
            completion_usd_per_mtok=0.10,
        )
    ]
    assert "price" in (prep.evaluate_pin_against_endpoints(pin, price_rose) or "")


def test_provider_tag_matching_variants():
    assert prep._provider_matches_pin("Modal", "modal/fast") is True
    assert prep._provider_matches_pin("modal/fast", "modal/fast") is True
    assert prep._provider_matches_pin("modal/fp8", "modal/fast") is False
    assert prep._provider_matches_pin("Relace", "modal/fast") is False
    assert prep._provider_matches_pin("Inferact vLLM", "inferact-vllm/openrouter") is True
    assert prep._provider_matches_pin("Perplexity", "perplexity") is True
    assert prep._provider_matches_pin("Together", "perplexity") is False


def test_custom_openrouter_entry_pin_unpin_and_cli_stderr_notice(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    monkeypatch.setattr(prep, "_get_json", _make_fetcher())
    fake_synth = _FakeSynth()
    monkeypatch.setattr(synth, "build", lambda speech, daemon: fake_synth)
    monkeypatch.setattr(pipeline.synth, "build", lambda speech, daemon: fake_synth)

    custom_id = f"openrouter:{MODEL_ID}#low"
    cfg_path = tmp_path / "xdg-config" / "fari" / "config.toml"
    config.set_setting(f"prep_entries.{custom_id}.effort", "low", config_path=cfg_path)
    config.set_setting("prep.entry", custom_id, config_path=cfg_path)
    config.set_setting("prep.enabled", "true", config_path=cfg_path)

    cfg, _ = config.load(cfg_path)
    parser = cli.build_parser(cfg_path, cfg)

    # Pin custom entry; preserves all 7 custom entry fields plus 6 pin fields.
    pin_args = parser.parse_args(["prep", "pin", custom_id, "modal/fast"])
    assert pin_args.handler(pin_args, cfg) == 0
    capsys.readouterr()

    raw = config.read_settings_raw(config.settings_path())
    assert raw["prep_entries"][custom_id]["effort"] == "low"
    assert raw["prep_entries"][custom_id]["pin_tag"] == "modal/fast"
    assert raw["prep_entries"][custom_id]["pin_state"] == "active"

    # CLI speak with fallback provider prints exactly one warning on stderr.
    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict:
        return {
            "provider": "Relace",
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.000007},
            "choices": [{"message": {"content": json.dumps({"text": "Hello.\n"})}}],
        }

    monkeypatch.setattr(prep, "_post", fake_post)
    reloaded, _ = config.load(cfg_path)
    speak_parser = cli.build_parser(cfg_path, reloaded)
    speak_args = speak_parser.parse_args(["speak", "--no-play", "--keep", "nothing", "Hello world."])
    cli.apply_overrides(reloaded, speak_args)
    assert speak_args.handler(speak_args, reloaded) == 0
    captured = capsys.readouterr()
    assert "fari: Promotion for modal/fast ended; using the fastest available" in captured.err

    # Unpin custom entry keeps custom entry fields intact.
    reloaded2, _ = config.load(cfg_path)
    unpin_args = parser.parse_args(["prep", "unpin", custom_id])
    assert unpin_args.handler(unpin_args, reloaded2) == 0
    capsys.readouterr()
    raw_after = config.read_settings_raw(config.settings_path())
    assert raw_after["prep_entries"][custom_id]["effort"] == "low"
    assert "pin_tag" not in raw_after["prep_entries"][custom_id]


def test_concurrent_chunks_emit_pin_ended_only_once(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    fresh_eps = prep.parse_openrouter_endpoints(
        MODEL_ID, RECORDED_ENDPOINTS_PAYLOAD, RECORDED_ZDR_PAYLOAD
    )
    prep.write_cached_endpoints(MODEL_ID, fresh_eps)
    pin = prep.PrepPin(
        tag="modal/fast",
        prompt_usd_per_mtok=0.015,
        completion_usd_per_mtok=0.075,
        discount=0.5,
        set_at="2026-12-19",
        state="active",
    )
    config.set_prep_pin(ENTRY_ID, pin)

    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict:
        return {
            "provider": "Relace",
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.00001},
            "choices": [{"message": {"content": json.dumps({"text": "Clean.\n"})}}],
        }

    monkeypatch.setattr(prep, "_post", fake_post)
    notices: list[str] = []
    guard = prep.PinGuard(entry_id=ENTRY_ID, model=MODEL_ID, pin=pin, on_notice=notices.append)
    results = list(
        prep.prepare_stream(
            [f"chunk {i}" for i in range(6)],
            "openrouter",
            MODEL_ID,
            concurrency=3,
            max_in_flight=3,
            entry_id=ENTRY_ID,
            pin=guard,
        )
    )
    assert len(results) == 6
    assert notices == ["Promotion for modal/fast ended; using the fastest available"]
    pin_events = [ev for ev in telemetry.read_events() if ev.get("event") == "prep_pin_ended"]
    assert len(pin_events) == 1

