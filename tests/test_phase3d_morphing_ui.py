"""Tests for single-command CLI (`fari`, `fari settings`), region `--prep`, and IPC mode routing."""

from __future__ import annotations

import json
import os
import socket
import threading
from pathlib import Path

import pytest

from fari import api, audio, cli, credentials, playback, prep, region


def _start_mock_fari_ui_ipc(sock_path: Path):
    received: list[dict[str, object]] = []
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(8)
    srv.settimeout(0.1)
    stop_ev = threading.Event()

    def loop():
        while not stop_ev.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                raw = conn.recv(4096).decode("utf-8").strip()
                if not raw:
                    continue
                req = json.loads(raw)
                received.append(req)
                verb = req.get("verb", "")
                mode = "compose" if verb == "open" else ("settings" if verb == "settings" else "playback")
                conn.sendall((json.dumps({"ok": True, "mode": mode, "echo": req}) + "\n").encode("utf-8"))

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return received, stop_ev, srv, t


def test_bare_fari_and_settings_cli_reject_removed_subcommands(tmp_path):
    cfg = api.default_config()
    p = cli.build_parser(tmp_path / "config.toml", cfg)

    a_bare = p.parse_args([])
    assert a_bare.handler is cli.show_cmd
    assert a_bare.command is None

    a_settings = p.parse_args(["settings"])
    assert a_settings.handler is cli.settings_cmd
    assert a_settings.settings_action is None

    for removed in (["open"], ["open", "--route", "local:kokoro"], ["customize"], ["daemon", "status"]):
        with pytest.raises(SystemExit):
            p.parse_args(removed)


def test_settings_snapshot_emits_real_setups_routes_badges_and_prices(tmp_path, capsys):
    cfg = api.default_config()
    cfg.setdefault("setups", {})["story"] = {
        "route": "openrouter:kokoro-82m",
        "voice": "af_heart",
        "prep_backend": "gemini",
    }
    p = cli.build_parser(tmp_path / "config.toml", cfg)
    args = p.parse_args(["settings", "snapshot"])
    assert args.handler(args, cfg) == 0

    snap = json.loads(capsys.readouterr().out)
    assert snap["schema"] == "fari/ui-catalog-1"
    assert snap["default_route"] == "local:kokoro"
    assert snap["default_prep"] == "none"
    items = snap["items"]
    assert items[0]["kind"] == "setup"
    assert items[0]["id"] == "story"
    assert items[0]["badge"] == "ZDR"
    assert items[0]["price_per_1k"] > 0.0

    route_ids = [it["id"] for it in items if it["kind"] == "route"]
    assert "local:kokoro" in route_ids
    assert "openrouter:kokoro-82m" in route_ids
    local_item = next(it for it in items if it["kind"] == "route" and it["id"] == "local:kokoro")
    assert local_item["badge"] == "local"
    assert local_item["price_per_1k"] == 0.0
    assert snap["prep_on_backend"] == "openrouter"


def test_open_snapshot_prep_backend_uses_configured_value_without_gemini_fallback():
    cfg = api.default_config()
    snap_default = playback.build_ui_snapshot(cfg)
    assert snap_default["default_prep"] == "none"
    assert snap_default["prep_on_backend"] == "openrouter"

    cfg_groq = api.default_config()
    cfg_groq["prep"]["enabled"] = True
    cfg_groq["prep"]["backend"] = "groq"
    snap_groq = playback.build_ui_snapshot(cfg_groq)
    assert snap_groq["default_prep"] == "groq"
    assert snap_groq["prep_on_backend"] == "groq"

    cfg_off_with_backend = api.default_config()
    cfg_off_with_backend["prep"]["enabled"] = False
    cfg_off_with_backend["prep"]["backend"] = "antigravity"
    snap_off = playback.build_ui_snapshot(cfg_off_with_backend)
    assert snap_off["default_prep"] == "none"
    assert snap_off["prep_on_backend"] == "antigravity"


def test_open_and_customize_route_over_ipc_to_active_fari_ui_instead_of_stacking(runtime, monkeypatch):
    sock = runtime / "active-fari-ui.sock"
    received, stop_ev, srv, t = _start_mock_fari_ui_ipc(sock)
    try:
        playback.write_session(
            {
                "pid": os.getpid(),
                "player_kind": "fari-ui",
                "route": "local:kokoro",
                "setup": "",
                "run_path": None,
                "sample_rate": 24000,
                "control_socket": str(sock),
                "timeline_path": None,
                "linger_seconds": 600.0,
            }
        )
        monkeypatch.setattr(
            playback.subprocess,
            "Popen",
            lambda *a, **k: pytest.fail("must morph active fari-ui via IPC instead of spawning a second overlay"),
        )
        cfg = api.default_config()
        res_open = playback.launch_ui("open", cfg)
        assert res_open["action"] == "ipc"
        assert res_open["response"]["mode"] == "compose"

        res_settings = playback.launch_ui("settings", cfg)
        assert res_settings["action"] == "ipc"
        assert res_settings["response"]["mode"] == "settings"

        assert received[0] == {"verb": "open"}
        assert received[1] == {"verb": "settings"}
    finally:
        stop_ev.set()
        srv.close()
        t.join(timeout=1.0)
        playback.clear_session()


def test_open_and_settings_spawn_fari_ui_with_catalog_snapshot_when_no_active_session(runtime, monkeypatch):
    playback.clear_session()
    spawned: list[list[str]] = []

    class DummyProc:
        pid = os.getpid()

        def wait(self):
            return 0

    monkeypatch.setattr(playback, "fari_ui_binary", lambda: "/usr/local/libexec/fari/fari-ui")
    monkeypatch.setattr(playback.subprocess, "Popen", lambda cmd, **kw: spawned.append(cmd) or DummyProc())

    cfg = api.default_config()
    res = playback.launch_ui("open", cfg)
    assert res["action"] == "spawn"
    assert "--mode" in spawned[0] and spawned[0][spawned[0].index("--mode") + 1] == "open"
    assert "--catalog-json" in spawned[0]
    snap_path = Path(spawned[0][spawned[0].index("--catalog-json") + 1])
    assert snap_path.is_file()
    assert json.loads(snap_path.read_text(encoding="utf-8"))["schema"] == "fari/ui-catalog-1"

    # Clear session and test settings spawn
    playback.clear_session()
    res2 = playback.launch_ui("settings", cfg)
    assert res2["action"] == "spawn"
    assert spawned[1][spawned[1].index("--mode") + 1] == "settings"
    playback.clear_session()


def test_region_single_and_scroll_accept_prep_override_and_playback_uses_playback_mode(tmp_path, monkeypatch):
    cfg = api.default_config()
    cfg["prep"]["backend"] = "gemini"
    p = cli.build_parser(tmp_path / "config.toml", cfg)

    # One-shot --prep none overrides configured prep backend for region single
    args_single = p.parse_args(["region", "single", "--prep", "none", "--window"])
    assert args_single.region_prep == "none"
    assert args_single.window is True
    captured: list[dict[str, object]] = []
    monkeypatch.setattr(
        cli.region,
        "cmd_single",
        lambda c, geometry=None: captured.append(region.build_region_speech_config(c)) or tmp_path,
    )
    assert cli.region_cmd(args_single, cfg) == 0
    assert captured[0]["prep"]["backend"] == "none"
    assert captured[0]["speech"]["window"] is True

    # One-shot --prep agy aliases antigravity for region scroll
    args_scroll = p.parse_args(["region", "scroll", "--prep", "agy"])
    assert args_scroll.region_prep == "antigravity"
    monkeypatch.setattr(
        cli.region,
        "cmd_scroll_toggle",
        lambda c, geometry=None: captured.append(region.build_region_speech_config(c)) or 0,
    )
    assert cli.region_cmd(args_scroll, cfg) == 0
    assert captured[1]["prep"]["backend"] == "antigravity"

    # Playback runs open fari-ui directly in playback pill mode (no launcher chrome)
    monkeypatch.setattr(playback, "fari_ui_binary", lambda: "/usr/local/bin/fari-ui")
    cmd = audio.fari_ui_command(
        window=True,
        speed=1.0,
        explicit_speed=False,
        control_socket=tmp_path / "p.sock",
        route="local:kokoro",
        setup="",
        linger=600.0,
        catalog_json=tmp_path / "cat.json",
    )
    assert cmd[cmd.index("--mode") + 1] == "playback"
    assert "--overlay" in cmd
    assert "--catalog-json" in cmd


def test_catalog_cache_written_to_xdg_cache_without_cli_override_leak(tmp_path, monkeypatch, capsys):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[speech]\nroute = "local:kokoro"\n[prep]\nenabled = false\nbackend = "antigravity"\n',
        encoding="utf-8",
    )
    cache_home = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))

    # fari settings snapshot writes the cache file under $XDG_CACHE_HOME/fari/ui-catalog.json.
    monkeypatch.setattr(cli.sys, "argv", ["fari", "--config", str(cfg_path), "settings", "snapshot"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    _ = capsys.readouterr()

    cache_file = playback.catalog_cache_path()
    assert cache_file == cache_home / "fari" / "ui-catalog.json"
    assert cache_file.is_file()
    cached = json.loads(cache_file.read_text(encoding="utf-8"))
    assert cached["schema"] == "fari/ui-catalog-1"
    assert cached["default_route"] == "local:kokoro"
    assert cached["default_prep"] == "none"
    assert cached["prep_on_backend"] == "antigravity"

    # A one-shot CLI override on `fari speak` refreshes cache from config.toml without leaking flags.
    cache_file.unlink()
    monkeypatch.setattr(cli, "speak", lambda args, configured: 0)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["fari", "--config", str(cfg_path), "speak", "--route", "openrouter:kokoro-82m", "--prep", "groq", "hi"],
    )
    with pytest.raises(SystemExit) as exc2:
        cli.main()
    assert exc2.value.code == 0
    assert cache_file.is_file()
    cached2 = json.loads(cache_file.read_text(encoding="utf-8"))
    assert cached2["default_route"] == "local:kokoro"
    assert cached2["default_prep"] == "none"
    assert cached2["prep_on_backend"] == "antigravity"


def test_resident_ui_socket_discovery_and_non_killing_preempt(runtime):
    playback.clear_session()
    sock = playback.ui_socket_path()
    received, stop_ev, srv, t = _start_mock_fari_ui_ipc(sock)
    try:
        resp_open = playback.send_ui_verb("open", route="openrouter:kokoro-82m")
        assert resp_open is not None
        assert resp_open["ok"] is True
        assert resp_open["mode"] == "compose"

        resp_status = playback.control_active_session("status")
        assert resp_status["ok"] is True

        assert playback.preempt_active_player() is True

        assert received[0] == {"verb": "open", "route": "openrouter:kokoro-82m"}
        assert received[1] == {"verb": "status"}
        assert received[2] == {"verb": "stop_playback"}
    finally:
        stop_ev.set()
        srv.close()
        t.join(timeout=1.0)
        sock.unlink(missing_ok=True)


def test_open_snapshot_groups_providers_with_names_subtitles_tiers_and_telemetry_medians(tmp_path, monkeypatch):
    from fari import telemetry

    state_home = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))

    for secs in (0.6, 0.8, 1.2):
        telemetry.record(
            telemetry.TelemetryEvent(
                surface="overlay",
                route="local:kokoro",
                prep_backend="none",
                outcome="ok",
                exit_code=0,
                stage_timings={"first_audio_seconds": secs, "total_seconds": secs + 0.5},
            )
        )
    telemetry.record(
        telemetry.TelemetryEvent(
            surface="overlay",
            route="gemini:gemini-3.8-flash-lite-tts",
            prep_backend="none",
            outcome="ok",
            exit_code=0,
            stage_timings={"first_audio_seconds": 2.5},
        )
    )

    cfg = api.default_config()
    cfg.setdefault("keys", {})["gemini"] = {"tier": "free"}
    snap = playback.build_ui_snapshot(cfg)
    routes = [it for it in snap["items"] if it["kind"] == "route"]
    groups_in_order: list[str] = []
    for it in routes:
        if not groups_in_order or groups_in_order[-1] != it["group"]:
            groups_in_order.append(it["group"])
    assert groups_in_order[:5] == [
        "On this computer",
        "Google",
        "OpenAI",
        "ElevenLabs",
        "OpenRouter",
    ]

    kokoro = next(it for it in routes if it["id"] == "local:kokoro")
    assert kokoro["name"] == "Kokoro"
    assert "voices" in kokoro["subtitle"]
    assert kokoro["tier"] == "free"
    assert kokoro["group_note"] == "private"
    assert kokoro["first_audio_ms"] == 800

    gem = next(it for it in routes if it["id"] == "gemini:gemini-3.8-flash-lite-tts")
    assert gem["group"] == "Google"
    assert gem["group_note"] == "no key set"
    assert gem["tier"] == "free tier"
    assert gem["first_audio_ms"] == 2500

    or_gem = next(it for it in routes if it["id"] == "openrouter:gemini-3.8-flash-lite-tts")
    assert or_gem["group"] == "OpenRouter"
    assert "via OpenRouter" in or_gem["subtitle"]

    unmeasured = next(it for it in routes if it["id"] == "openai:gpt-4o-mini-tts")
    assert unmeasured["group"] == "OpenAI"
    assert unmeasured["tier"] == "paid"
    assert "first_audio_ms" not in unmeasured


def test_snapshot_provider_group_notes_show_passive_key_source(monkeypatch):
    cfg = api.default_config()
    cfg.setdefault("keys", {})["gemini"] = {"tier": "free"}
    env = {
        "GEMINI_API_KEY": "test-gem-key",
        "OPENROUTER_API_KEY": "test-or-key",
        "OPENAI_API_KEY": "test-oa-key",
    }
    monkeypatch.setattr(
        credentials,
        "pass_credential",
        lambda entry: (_ for _ in ()).throw(AssertionError("must not decrypt pass")),
    )
    snap = playback.build_ui_snapshot(cfg, environ=env)
    routes = [it for it in snap["items"] if it["kind"] == "route"]
    gem = next(it for it in routes if it["id"] == "gemini:gemini-3.8-flash-lite-tts")
    assert gem["group"] == "Google"
    assert gem["group_note"] == "env, free tier"
    or_item = next(it for it in routes if it["id"] == "openrouter:gemini-3.8-flash-lite-tts")
    assert or_item["group"] == "OpenRouter"
    assert or_item["group_note"] == "env"
    assert "via OpenRouter" in or_item["subtitle"]
    oai = next(it for it in routes if it["id"] == "openai:gpt-4o-mini-tts")
    assert oai["group"] == "OpenAI"
    assert oai["group_note"] == "env"
    el = next(it for it in routes if it["id"] == "elevenlabs:eleven-v4-turbo")
    assert el["group"] == "ElevenLabs"
    assert el["group_note"] == "no key set"


def test_snapshot_items_emit_zdr_blocked_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("FARI_KEYS_STATE", str(tmp_path / "keys.json"))
    cfg = api.default_config()
    cfg["setups"] = {
        "el-saved": {"route": "elevenlabs:eleven-v4-turbo"},
        "or-saved": {"route": "openrouter:gemini-3.8-flash-lite-tts"},
    }
    # Default routing.zdr is False: nothing is zdr_blocked.
    snap_default = playback.build_ui_snapshot(cfg, environ={})
    assert all(it["zdr_blocked"] is False for it in snap_default["items"])

    # Strict routing.zdr=True blocks direct Google, OpenAI, and ElevenLabs routes,
    # while leaving local and OpenRouter routes unblocked.
    cfg_zdr = api.default_config()
    cfg_zdr["routing"]["zdr"] = True
    cfg_zdr["setups"] = cfg["setups"]
    snap_zdr = playback.build_ui_snapshot(cfg_zdr, environ={})
    by_id = {(it["kind"], it["id"]): it for it in snap_zdr["items"]}
    assert by_id[("route", "local:kokoro")]["zdr_blocked"] is False
    assert by_id[("route", "openrouter:gemini-3.8-flash-lite-tts")]["zdr_blocked"] is False
    assert by_id[("route", "gemini:gemini-3.8-flash-lite-tts")]["zdr_blocked"] is True
    assert by_id[("route", "openai:gpt-4o-mini-tts")]["zdr_blocked"] is True
    assert by_id[("route", "elevenlabs:eleven-v4-turbo")]["zdr_blocked"] is True
    assert by_id[("setup", "el-saved")]["zdr_blocked"] is True
    assert by_id[("setup", "or-saved")]["zdr_blocked"] is False

    # A provider declared zdr_enterprise is not blocked under strict ZDR.
    cfg_ent = api.default_config()
    cfg_ent["routing"]["zdr"] = True
    cfg_ent["keys"] = {
        "elevenlabs": {
            "secret": "pass:api/elevenlabs",
            "tier": "zdr_enterprise",
            "key_fingerprint": credentials.fingerprint("xi-ent-key"),
        }
    }
    snap_ent = playback.build_ui_snapshot(cfg_ent, environ={})
    el_ent = next(
        it for it in snap_ent["items"] if it["kind"] == "route" and it["id"] == "elevenlabs:eleven-v4-turbo"
    )
    assert el_ent["zdr_blocked"] is False


def test_region_speech_opens_the_overlay_player_by_default():
    cfg = api.default_config()
    assert region.build_region_speech_config(cfg)["speech"]["window"] is True
    cfg["region"]["window"] = False
    assert region.build_region_speech_config(cfg)["speech"]["window"] is False


def test_snapshot_lists_curated_prep_backends_default_first(monkeypatch):
    monkeypatch.setattr(prep, "available", lambda backend: backend != "gemini")
    snap = playback.build_ui_snapshot(api.default_config())
    assert snap["prep_default_backend"] == "openrouter"
    assert snap["prep_default_model"] == "deepseek/deepseek-v4.1-flash-1214"
    items = snap["prep_items"]
    assert [it["backend"] for it in items][0] == "openrouter"
    groups = [it["group"] for it in items]
    assert groups.index("Subscription CLI") > max(i for i, g in enumerate(groups) if g == "API")
    first = items[0]
    assert first["badge"] == "ZDR"
    assert first["model"] == first["models"][0]["id"]
    assert first["name"] == "DeepSeek V4.1 Flash" and len(first["short"]) <= 16
    gem = next(it for it in items if it["backend"] == "gemini")
    assert gem["available"] is False and gem["reason"] == "needs a Gemini API key"
    assert {it["backend"] for it in items} == set(prep.BACKENDS) - {"none"}


def test_snapshot_prep_default_follows_configured_backend_and_model():
    cfg = api.default_config()
    cfg["prep"]["backend"] = "groq"
    cfg["prep"]["model"] = "qwen/qwen3.8-27b"
    snap = playback.build_ui_snapshot(cfg)
    assert snap["prep_default_backend"] == "groq"
    assert snap["prep_default_model"] == "qwen/qwen3.8-27b"
    assert snap["prep_items"][0]["backend"] == "groq"


def test_curated_prep_catalog_matches_backend_defaults():
    for entry in prep.PREP_CATALOG:
        assert entry.backend in prep.BACKENDS
        assert entry.models, entry.backend
        assert entry.models[0].id == prep.DEFAULT_MODELS[entry.backend]
        ids = [m.id for m in entry.models]
        assert len(ids) == len(set(ids))
        assert all(len(m.short) <= 16 and len(m.name) <= 63 for m in entry.models)


def test_region_prep_model_flag_reaches_speech_config(tmp_path, monkeypatch):
    cfg = api.default_config()
    p = cli.build_parser(tmp_path / "config.toml", cfg)
    args = p.parse_args(["region", "single", "--prep", "openrouter", "--prep-model", "anthropic/claude-haiku-5.5"])
    captured: list[dict[str, object]] = []
    monkeypatch.setattr(
        cli.region,
        "cmd_single",
        lambda c, geometry=None: captured.append(region.build_region_speech_config(c)) or tmp_path,
    )
    assert cli.region_cmd(args, cfg) == 0
    assert captured[0]["prep"]["backend"] == "openrouter"
    assert captured[0]["prep"]["model"] == "anthropic/claude-haiku-5.5"
    assert captured[0]["prep"]["enabled"] is True


def test_openrouter_reasoning_is_off_where_allowed_and_low_where_required():
    assert prep.openrouter_reasoning("deepseek/deepseek-v4.1-flash-1214") == {"enabled": False}
    assert prep.openrouter_reasoning("~deepseek/deepseek-flash-latest") == {"enabled": False}
    assert prep.openrouter_reasoning("anthropic/claude-haiku-5.5") == {"enabled": False}
    assert prep.openrouter_reasoning("google/gemini-3.5-flash-lite") is None
    assert prep.openrouter_reasoning("some/uncurated-model") is None
