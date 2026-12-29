"""Tests for the settings.toml layer, CLI verbs, explain output, and ui-state migration."""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from fari import cli, config, playback


def _run_fari(
    argv: list[str],
    *,
    env: dict[str, str],
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "fari", *argv],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _isolated_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path / "home"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_RUNTIME_DIR": str(tmp_path / "runtime"),
        "AUTHINFO": str(tmp_path / "authinfo-missing"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
    }
    env.update(extra)
    return env


def test_precedence_defaults_config_settings_env_cli(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[prep]\nenabled = false\nbackend = "gemini"\nmodel = "gemini-3.5-flash-lite"\n'
        '[speech]\nspeed = 1.2\ngen_voice = "bf_emma"\n',
        encoding="utf-8",
    )
    settings_file = tmp_path / "state" / "fari" / "settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(
        '[prep]\nenabled = true\nbackend = "groq"\n'
        '[speech]\nspeed = 1.5\n',
        encoding="utf-8",
    )

    # settings.toml overrides config.toml while preserving untouched config keys.
    loaded, selected = config.load(
        cfg_path,
        {"XDG_STATE_HOME": str(tmp_path / "state")},
    )
    assert selected == cfg_path
    assert loaded["prep"]["enabled"] is True
    assert loaded["prep"]["backend"] == "groq"
    assert loaded["prep"]["model"] == "gemini-3.5-flash-lite"
    assert loaded["speech"]["speed"] == 1.5
    assert loaded["speech"]["gen_voice"] == "bf_emma"

    # Environment overrides settings.toml.
    loaded_env, _ = config.load(
        cfg_path,
        {
            "XDG_STATE_HOME": str(tmp_path / "state"),
            "FARI_SPEECH_SPEED": "1.75",
            "FARI_PREP_BACKEND": "claude",
        },
    )
    assert loaded_env["speech"]["speed"] == 1.75
    assert loaded_env["prep"]["backend"] == "claude"

    # CLI flag overrides env, settings.toml, config.toml, and defaults.
    parser = cli.build_parser(cfg_path, loaded_env)
    args = parser.parse_args(["speak", "--speed", "2.1", "--prep-backend", "openai", "hello"])
    cli.apply_overrides(loaded_env, args)
    assert loaded_env["speech"]["speed"] == 2.1
    assert loaded_env["prep"]["backend"] == "openai"


def test_fari_settings_env_var_overrides_path(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[speech]\nspeed = 1.1\n', encoding="utf-8")
    custom_settings = tmp_path / "custom-settings.toml"
    custom_settings.write_text('[speech]\nspeed = 1.8\n', encoding="utf-8")

    loaded, _ = config.load(cfg_path, {"FARI_SETTINGS": str(custom_settings)})
    assert loaded["speech"]["speed"] == 1.8


def test_named_setup_keeps_position_relative_to_file_layers(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[speech]\nspeed = 1.1\n'
        '[routing]\nsetup = "fast"\n'
        '[setups.fast]\nroute = "local:kokoro"\nspeed = 1.4\nprep_backend = "gemini"\n',
        encoding="utf-8",
    )
    # Config-only user gets identical setup expansion.
    cfg_only, _ = config.load(cfg_path, {})
    cli.apply_overrides(cfg_only, cli.build_parser(cfg_path, cfg_only).parse_args(["speak", "hi"]))
    assert cfg_only["speech"]["speed"] == 1.4
    assert cfg_only["prep"]["backend"] == "gemini"
    assert cfg_only["prep"]["enabled"] is True

    # settings.toml can select or clear routing.setup before apply_setup runs.
    settings_file = tmp_path / "override.toml"
    settings_file.write_text('[routing]\nsetup = ""\n[speech]\nspeed = 1.6\n', encoding="utf-8")
    with_settings, _ = config.load(cfg_path, {"FARI_SETTINGS": str(settings_file)})
    cli.apply_overrides(
        with_settings,
        cli.build_parser(cfg_path, with_settings).parse_args(["speak", "hi"]),
    )
    assert with_settings["speech"]["speed"] == 1.6
    assert with_settings["prep"]["enabled"] is False


def test_unknown_keys_in_settings_toml_warn_and_are_ignored(tmp_path):
    cfg_path = tmp_path / "absent.toml"
    settings_file = tmp_path / "settings.toml"
    settings_file.write_text(
        '[prep]\nbackend = "groq"\nfuture_flag = true\n\n'
        '[unknown_section]\nfoo = "bar"\n\n'
        '[meta]\nmigrated_ui_state = true\n',
        encoding="utf-8",
    )
    with pytest.warns(UserWarning) as record:
        loaded, _ = config.load(cfg_path, {"FARI_SETTINGS": str(settings_file)})
    messages = [str(w.message) for w in record]
    assert any("prep.future_flag" in m for m in messages)
    assert any("unknown_section" in m for m in messages)
    assert not any("meta" in m for m in messages)
    assert loaded["prep"]["backend"] == "groq"


def test_config_explain_json_reports_all_layers_and_config_value(tmp_path):
    cfg_path = tmp_path / "config" / "fari" / "config.toml"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(
        '[prep]\nbackend = "gemini"\nchunk_chars = 1800\n'
        '[speech]\nspeed = 1.25\ngen_voice = "bf_emma"\n',
        encoding="utf-8",
    )
    settings_file = tmp_path / "state" / "fari" / "settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(
        '[prep]\nbackend = "groq"\nenabled = true\n'
        '[speech]\nspeed = 1.6\n',
        encoding="utf-8",
    )

    env = _isolated_env(
        tmp_path,
        FARI_PREP_CHUNK_CHARS="900",
        FARI_SPEECH_SPEED="1.8",
    )
    proc = _run_fari(
        ["config", "explain", "--json", "--speed", "2.2", "--gen-voice", "am_adam"],
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)["result"]

    assert data["paths"]["config"] == str(cfg_path)
    assert data["paths"]["settings"] == str(settings_file)
    vals = data["values"]

    # default layer
    assert vals["prep.unwrap"] == {"value": True, "origin": "default", "config_value": True}
    # config layer
    assert vals["speech.gen_voice"] == {
        "value": "am_adam",
        "origin": "cli",
        "config_value": "bf_emma",
    }
    assert vals["prep.model"] == {"value": "", "origin": "default", "config_value": ""}

    # settings layer overriding config.toml: config_value ignores settings.toml
    assert vals["prep.backend"] == {
        "value": "groq",
        "origin": "settings",
        "config_value": "gemini",
    }
    # settings layer overriding default: config_value is the default
    assert vals["prep.enabled"] == {
        "value": True,
        "origin": "settings",
        "config_value": False,
    }
    # env layer overriding config.toml
    assert vals["prep.chunk_chars"] == {
        "value": 900,
        "origin": "env",
        "config_value": 1800,
    }
    # cli layer overriding env, settings, and config
    assert vals["speech.speed"] == {
        "value": 2.2,
        "origin": "cli",
        "config_value": 1.25,
    }

    # Without CLI flags, verify pure config origin too.
    proc2 = _run_fari(["config", "explain", "--json"], env=env)
    assert proc2.returncode == 0, proc2.stderr
    vals2 = json.loads(proc2.stdout)["result"]["values"]
    assert vals2["speech.gen_voice"] == {
        "value": "bf_emma",
        "origin": "config",
        "config_value": "bf_emma",
    }
    assert vals2["speech.speed"] == {
        "value": 1.8,
        "origin": "env",
        "config_value": 1.25,
    }


def test_settings_set_unset_show_roundtrip_and_validation(tmp_path):
    cfg_path = tmp_path / "config" / "fari" / "config.toml"
    cfg_path.parent.mkdir(parents=True)
    cfg_bytes = b'[prep]\nbackend = "gemini"\n[speech]\nspeed = 1.2\n'
    cfg_path.write_bytes(cfg_bytes)
    cfg_mtime = cfg_path.stat().st_mtime_ns
    settings_file = tmp_path / "state" / "fari" / "settings.toml"
    env = _isolated_env(tmp_path)

    # Empty show before any writes.
    show0 = _run_fari(["settings", "show", "--json"], env=env)
    assert show0.returncode == 0
    assert json.loads(show0.stdout)["result"] == {}
    assert not settings_file.exists()

    # Invalid key or value before file exists fails non-zero and creates nothing.
    for bad in (
        ["settings", "set", "badkey", "1"],
        ["settings", "set", "unknown.key", "1"],
        ["settings", "set", "prep.unknown", "1"],
        ["settings", "set", "meta.migrated_ui_state", "false"],
        ["settings", "set", "speech.speed", "not-a-number"],
        ["settings", "set", "prep.enabled", "maybe"],
        ["settings", "set", "prep.chunk_chars", "3.5"],
        ["settings", "set", "speech.voices", "not-a-table"],
        ["settings", "unset", "prep.unknown"],
    ):
        res = _run_fari(bad, env=env)
        assert res.returncode != 0, f"expected failure for {bad}"
        assert not settings_file.exists()

    # Valid set round-trips with coercion and refreshes the UI snapshot cache.
    r1 = _run_fari(["settings", "set", "prep.backend", "groq"], env=env)
    assert r1.returncode == 0, r1.stderr
    r2 = _run_fari(["settings", "set", "prep.enabled", "true"], env=env)
    assert r2.returncode == 0, r2.stderr
    r3 = _run_fari(["settings", "set", "speech.speed", "1.75"], env=env)
    assert r3.returncode == 0, r3.stderr
    r4 = _run_fari(["settings", "set", "speech.voices.local:kokoro", "bf_emma"], env=env)
    assert r4.returncode == 0, r4.stderr

    show1 = _run_fari(["settings", "show", "--json"], env=env)
    assert show1.returncode == 0
    assert json.loads(show1.stdout)["result"] == {
        "prep": {"enabled": True, "backend": "groq"},
        "speech": {"speed": 1.75, "voices": {"local:kokoro": "bf_emma"}},
    }
    show_toml = _run_fari(["settings", "show"], env=env)
    assert show_toml.returncode == 0
    assert tomllib.loads(show_toml.stdout) == json.loads(show1.stdout)["result"]

    # Cached UI snapshot reflects the new settings immediately.
    snap_path = tmp_path / "cache" / "fari" / "ui-catalog.json"
    assert snap_path.exists()
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    assert snap["default_prep"] == "groq"
    assert snap["prep_on_backend"] == "groq"

    # Invalid write after file exists leaves settings.toml byte-identical and mtime untouched.
    before_bytes = settings_file.read_bytes()
    before_mtime = settings_file.stat().st_mtime_ns
    bad_after = _run_fari(["settings", "set", "speech.speed", "fast"], env=env)
    assert bad_after.returncode != 0
    assert settings_file.read_bytes() == before_bytes
    assert settings_file.stat().st_mtime_ns == before_mtime

    # Unset removes the key so config.toml shows through again.
    u1 = _run_fari(["settings", "unset", "prep.backend"], env=env)
    assert u1.returncode == 0, u1.stderr
    u2 = _run_fari(["settings", "unset", "speech.voices.local:kokoro"], env=env)
    assert u2.returncode == 0, u2.stderr
    exp = _run_fari(["config", "explain", "--json"], env=env)
    assert exp.returncode == 0, exp.stderr
    vals = json.loads(exp.stdout)["result"]["values"]
    assert vals["prep.backend"] == {
        "value": "gemini",
        "origin": "config",
        "config_value": "gemini",
    }
    assert vals["speech.voices"] == {
        "value": {},
        "origin": "default",
        "config_value": {},
    }

    # config.toml was never touched by any fari settings or config explain path.
    assert cfg_path.read_bytes() == cfg_bytes
    assert cfg_path.stat().st_mtime_ns == cfg_mtime
    # No leftover temp files in state dir.
    assert [p.name for p in settings_file.parent.glob("*.tmp")] == []


def test_atomic_write_and_concurrent_writers_serialize(tmp_path, monkeypatch):
    settings_file = tmp_path / "settings.toml"
    config.set_setting("speech.speed", "1.3", path=settings_file, environ={})
    original = settings_file.read_bytes()

    # Simulated failure during os.replace leaves existing file intact and cleans temp file.
    def boom(src, dst):
        raise OSError("disk full")

    real_replace = config.os.replace
    monkeypatch.setattr(config.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        config.set_setting("speech.speed", "2.0", path=settings_file, environ={})
    assert settings_file.read_bytes() == original
    assert list(tmp_path.glob("*.tmp")) == []
    monkeypatch.setattr(config.os, "replace", real_replace)

    # Concurrent writers updating distinct keys serialize via flock and lose no keys.
    updates = [
        ("prep.enabled", "true"),
        ("prep.backend", "groq"),
        ("prep.model", "qwen/qwen3.8-27b"),
        ("prep.chunk_chars", "1500"),
        ("prep.first_chunk_chars", "450"),
        ("speech.speed", "1.6"),
        ("speech.gen_voice", "bf_emma"),
        ("routing.max_cost_usd", "0.5"),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(updates)) as pool:
        futs = [
            pool.submit(config.set_setting, k, v, path=settings_file, environ={})
            for k, v in updates
        ]
        for fut in futs:
            fut.result()

    raw = config.read_settings_raw(settings_file)
    assert raw["prep"] == {
        "enabled": True,
        "backend": "groq",
        "model": "qwen/qwen3.8-27b",
        "chunk_chars": 1500,
        "first_chunk_chars": 450,
    }
    assert raw["speech"] == {"speed": 1.6, "gen_voice": "bf_emma"}
    assert raw["routing"] == {"max_cost_usd": 0.5}


def test_migration_from_ui_state_runs_once_and_preserves_ui_state(tmp_path):
    cfg_path = tmp_path / "config" / "fari" / "config.toml"
    cfg_path.parent.mkdir(parents=True)
    cfg_bytes = b'[prep]\nbackend = "openrouter"\n'
    cfg_path.write_bytes(cfg_bytes)
    cfg_mtime = cfg_path.stat().st_mtime_ns

    state_fari = tmp_path / "state" / "fari"
    state_fari.mkdir(parents=True)
    ui_state_file = state_fari / "ui-state.json"
    ui_state_bytes = (
        '{\n'
        '  "choice_route": "local:kokoro",\n'
        '  "choice_prep_enabled": true,\n'
        '  "choice_prep_backend": "groq",\n'
        '  "choice_prep_model": "qwen/qwen3.8-27b",\n'
        '  "outputs": []\n'
        '}\n'
    ).encode("utf-8")
    ui_state_file.write_bytes(ui_state_bytes)
    ui_state_mtime = ui_state_file.stat().st_mtime_ns

    settings_file = state_fari / "settings.toml"
    env = {"XDG_STATE_HOME": str(tmp_path / "state")}

    # First load migrates ui-state prep choices and writes the marker.
    loaded, _ = config.load(cfg_path, env)
    assert loaded["prep"]["enabled"] is True
    assert loaded["prep"]["backend"] == "groq"
    assert loaded["prep"]["model"] == "qwen/qwen3.8-27b"
    assert settings_file.exists()

    raw = tomllib.loads(settings_file.read_text(encoding="utf-8"))
    assert raw["prep"] == {
        "enabled": True,
        "backend": "groq",
        "model": "qwen/qwen3.8-27b",
    }
    assert raw["meta"] == {"migrated_ui_state": True}

    # ui-state.json and config.toml are byte-identical and untouched.
    assert ui_state_file.read_bytes() == ui_state_bytes
    assert ui_state_file.stat().st_mtime_ns == ui_state_mtime
    assert cfg_path.read_bytes() == cfg_bytes
    assert cfg_path.stat().st_mtime_ns == cfg_mtime

    # Second run changes nothing (same bytes and mtime).
    first_bytes = settings_file.read_bytes()
    first_mtime = settings_file.stat().st_mtime_ns
    loaded2, _ = config.load(cfg_path, env)
    assert loaded2["prep"]["backend"] == "groq"
    assert settings_file.read_bytes() == first_bytes
    assert settings_file.stat().st_mtime_ns == first_mtime

    # Unsetting a migrated key stays unset across future loads because the marker persists.
    config.unset_setting("prep.backend", environ=env)
    loaded3, _ = config.load(cfg_path, env)
    assert loaded3["prep"]["backend"] == "openrouter"
    assert ui_state_file.read_bytes() == ui_state_bytes


def test_snapshot_reflects_settings_toml_non_default_model(tmp_path):
    cfg_path = tmp_path / "config.toml"
    settings_file = tmp_path / "settings.toml"
    config.set_setting("prep.enabled", "true", path=settings_file, environ={})
    config.set_setting("prep.backend", "openrouter", path=settings_file, environ={})
    config.set_setting("prep.model", "anthropic/claude-haiku-5.5", path=settings_file, environ={})

    loaded, _ = config.load(cfg_path, {"FARI_SETTINGS": str(settings_file)})
    snap = playback.build_ui_snapshot(loaded)
    assert snap["default_prep"] == "openrouter"
    assert snap["prep_on_backend"] == "openrouter"
    assert snap["prep_default_backend"] == "openrouter"
    assert snap["prep_default_model"] == "anthropic/claude-haiku-5.5"


def test_prep_entries_roundtrip_cli_verbs_and_fari_prep_entries_json(tmp_path):
    cfg_path = tmp_path / "config" / "fari" / "config.toml"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(
        '[prep_entries."claude:claude-sonnet-5-5"]\n'
        'backend = "claude"\n'
        'model = "claude-sonnet-5-5"\n'
        'effort = "medium"\n'
        'label = "Claude Sonnet 5.5"\n'
        'short = "Sonnet 5.5"\n',
        encoding="utf-8",
    )
    settings_file = tmp_path / "state" / "fari" / "settings.toml"
    env = _isolated_env(tmp_path, OPENROUTER_API_KEY="test-or-key", GROQ_API_KEY="test-groq-key")

    curated_id = "openrouter:deepseek/deepseek-v4.1-flash-1214"
    custom_id = "claude:claude-opus-5-5"

    # Curated entries reject changing non-flag fields (like effort).
    bad_cur = _run_fari(["settings", "set", f"prep_entries.{curated_id}.effort", "high"], env=env)
    assert bad_cur.returncode != 0
    bad_eff = _run_fari(["settings", "set", f"prep_entries.{custom_id}.effort", "turbo"], env=env)
    assert bad_eff.returncode != 0
    bad_entry = _run_fari(["settings", "set", "prep.entry", "not-an-entry"], env=env)
    assert bad_entry.returncode != 0

    # Curated entry only stores the flags that differ (enabled=false, hidden=true).
    r1 = _run_fari(["settings", "set", f"prep_entries.{curated_id}.hidden", "true"], env=env)
    assert r1.returncode == 0, r1.stderr
    r2 = _run_fari(["settings", "set", f"prep_entries.{curated_id}.enabled", "false"], env=env)
    assert r2.returncode == 0, r2.stderr
    r3 = _run_fari(["settings", "set", "prep_entries.pi:.hidden", "true"], env=env)
    assert r3.returncode == 0, r3.stderr

    raw = tomllib.loads(settings_file.read_text(encoding="utf-8"))
    assert raw["prep_entries"][curated_id] == {"enabled": False, "hidden": True}
    assert raw["prep_entries"]["pi:"] == {"hidden": True}

    # Custom entry stores all 7 fields.
    r4 = _run_fari(["settings", "set", f"prep_entries.{custom_id}.effort", "low"], env=env)
    assert r4.returncode == 0, r4.stderr
    r5 = _run_fari(["settings", "set", f"prep_entries.{custom_id}.label", "Claude Opus 5.5"], env=env)
    assert r5.returncode == 0, r5.stderr
    r6 = _run_fari(["settings", "set", f"prep_entries.{custom_id}.short", "Opus 5.5"], env=env)
    assert r6.returncode == 0, r6.stderr
    r7 = _run_fari(["settings", "set", "prep.entry", "groq:qwen/qwen3.8-27b"], env=env)
    assert r7.returncode == 0, r7.stderr
    r8 = _run_fari(["settings", "set", "prep.fallback_entry", "openrouter:anthropic/claude-haiku-5.5"], env=env)
    assert r8.returncode == 0, r8.stderr

    raw2 = tomllib.loads(settings_file.read_text(encoding="utf-8"))
    assert raw2["prep_entries"][custom_id] == {
        "backend": "claude",
        "model": "claude-opus-5-5",
        "effort": "low",
        "label": "Claude Opus 5.5",
        "short": "Opus 5.5",
        "enabled": True,
        "hidden": False,
    }

    # `fari prep entries --json` reflects merged curated + config custom + settings custom and flags.
    listed = _run_fari(["prep", "entries", "--json"], env=env)
    assert listed.returncode == 0, listed.stderr
    rows = {row["id"]: row for row in json.loads(listed.stdout)["result"]}
    assert rows[curated_id]["origin"] == "curated"
    assert rows[curated_id]["hidden"] is True
    assert rows[curated_id]["enabled"] is False
    assert rows[curated_id]["effort"] == "lowest"
    assert rows["pi:"]["hidden"] is True
    assert rows[custom_id]["origin"] == "custom"
    assert rows[custom_id]["effort"] == "low"
    assert rows[custom_id]["label"] == "Claude Opus 5.5"
    assert rows["claude:claude-sonnet-5-5"]["origin"] == "custom"
    assert rows["claude:claude-sonnet-5-5"]["effort"] == "medium"
    assert rows["groq:qwen/qwen3.8-27b"]["selected"] is True
    assert rows["openrouter:anthropic/claude-haiku-5.5"]["fallback"] is True
    assert rows["openai:gpt-6-luna"]["effort_supported"] is True
    assert rows["groq:qwen/qwen3.8-27b"]["effort_supported"] is True

    # Snapshot publishes prep_entries, prep_entry, prep_fallback_entry and compatible prep_items.
    snap_path = tmp_path / "cache" / "fari" / "ui-catalog.json"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    assert snap["prep_entry"] == "groq:qwen/qwen3.8-27b"
    assert snap["prep_fallback_entry"] == "openrouter:anthropic/claude-haiku-5.5"
    assert snap["prep_default_backend"] == "groq"
    assert snap["prep_default_model"] == "qwen/qwen3.8-27b"
    assert snap["prep"]["error"] == ""
    assert any(e["id"] == custom_id and e["origin"] == "custom" for e in snap["prep_entries"])
    assert any(e["id"] == curated_id and e["hidden"] is True for e in snap["prep_entries"])
    assert len(snap["prep_items"]) > 0

    # Unset a single field on a curated entry with dots in id, then unset whole custom entry.
    u1 = _run_fari(["settings", "unset", f"prep_entries.{curated_id}.hidden"], env=env)
    assert u1.returncode == 0, u1.stderr
    raw3 = tomllib.loads(settings_file.read_text(encoding="utf-8"))
    assert raw3["prep_entries"][curated_id] == {"enabled": False}

    u2 = _run_fari(["settings", "unset", f"prep_entries.{curated_id}"], env=env)
    assert u2.returncode == 0, u2.stderr
    u3 = _run_fari(["settings", "unset", f"prep_entries.{custom_id}"], env=env)
    assert u3.returncode == 0, u3.stderr
    raw4 = tomllib.loads(settings_file.read_text(encoding="utf-8"))
    assert curated_id not in raw4.get("prep_entries", {})
    assert custom_id not in raw4.get("prep_entries", {})

    # Plain-text `fari prep entries` succeeds and prints rows.
    plain = _run_fari(["prep", "entries"], env=env)
    assert plain.returncode == 0, plain.stderr
    assert "groq:qwen/qwen3.8-27b" in plain.stdout


def test_snapshot_falls_back_to_backend_model_when_prep_entry_disabled_or_unavailable(tmp_path):
    cfg_path = tmp_path / "config.toml"
    settings_file = tmp_path / "settings.toml"
    cfg_path.write_text(
        '[prep]\nenabled = true\nbackend = "openrouter"\nmodel = "anthropic/claude-haiku-5.5"\n',
        encoding="utf-8",
    )
    env = _isolated_env(tmp_path, FARI_SETTINGS=str(settings_file), OPENROUTER_API_KEY="or-key")
    # groq has no key -> unavailable; prep.entry must fall back to prep.backend/prep.model.
    config.set_setting("prep.entry", "groq:qwen/qwen3.8-27b", path=settings_file, environ=env)
    loaded, _ = config.load(cfg_path, env)
    snap = playback.build_ui_snapshot(loaded)
    assert snap["prep_default_backend"] == "openrouter"
    assert snap["prep_default_model"] == "anthropic/claude-haiku-5.5"
    assert snap["prep_entry"] == "openrouter:anthropic/claude-haiku-5.5"

    # Disabled entry also falls back even when its backend is available.
    config.set_setting("prep.entry", "openrouter:deepseek/deepseek-v4.1-flash-1214", path=settings_file, environ=env)
    config.set_setting(
        "prep_entries.openrouter:deepseek/deepseek-v4.1-flash-1214.enabled",
        "false",
        path=settings_file,
        environ=env,
    )
    loaded2, _ = config.load(cfg_path, env)
    snap2 = playback.build_ui_snapshot(loaded2)
    assert snap2["prep_default_backend"] == "openrouter"
    assert snap2["prep_default_model"] == "anthropic/claude-haiku-5.5"


def test_snapshot_settings_object_reports_values_origins_and_config_values(tmp_path):
    cfg_path = tmp_path / "config" / "fari" / "config.toml"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(
        '[prep]\n'
        'enabled = false\n'
        'entry = "groq:qwen/qwen3.8-27b"\n'
        '[speech]\n'
        'fallback_route = "gemini:gemini-3.8-flash-lite-tts"\n'
        'local_fallback = true\n'
        '[routing]\n'
        'zdr = true\n'
        'training = "forbid"\n'
        'max_cost_usd = 0.25\n',
        encoding="utf-8",
    )
    settings_file = tmp_path / "state" / "fari" / "settings.toml"
    env = _isolated_env(
        tmp_path,
        FARI_CONFIG=str(cfg_path),
        FARI_SETTINGS=str(settings_file),
        FARI_ROUTING_ZDR="0",
    )
    config.set_setting("prep.enabled", "true", path=settings_file, environ=env, config_path=cfg_path)
    config.set_setting("speech.local_fallback", "false", path=settings_file, environ=env, config_path=cfg_path)
    config.set_setting("routing.max_cost_usd", "0.05", path=settings_file, environ=env, config_path=cfg_path)

    loaded, _ = config.load(cfg_path, env)
    snap = playback.build_ui_snapshot(
        loaded,
        config_path=cfg_path,
        settings_path=settings_file,
        environ=env,
        cli_overrides={"routing": {"training": "allow"}},
    )
    settings = snap["settings"]
    expected_keys = {
        "prep.enabled",
        "prep.entry",
        "prep.fallback_entry",
        "speech.fallback_route",
        "speech.local_fallback",
        "speech.expression",
        "speech.accent",
        "speech.accents",
        "speech.language",
        "speech.voices",
        "speech.voice_variety",
        "speech.voice_gender",
        "speech.voices_avoided",
        "speech.sound_effects",
        "speech.horizon_seconds",
        "speech.max_in_flight",
        "routing.zdr",
        "routing.training",
        "routing.max_cost_usd",
        "library.keep",
        "logs.keep",
        "library.prune_audio_days",
        "region.then",
        "region.next",
    }
    assert set(settings) == expected_keys

    # Settings override over config.toml
    assert settings["prep.enabled"] == {"value": True, "origin": "settings", "config_value": False}
    assert settings["speech.local_fallback"] == {"value": False, "origin": "settings", "config_value": True}
    assert settings["speech.sound_effects"] == {"value": False, "origin": "default", "config_value": False}
    assert settings["speech.horizon_seconds"] == {"value": 90.0, "origin": "default", "config_value": 90.0}
    assert settings["speech.max_in_flight"] == {"value": 3, "origin": "default", "config_value": 3}
    assert settings["routing.max_cost_usd"] == {"value": 0.05, "origin": "settings", "config_value": 0.25}

    # Direct config.toml values
    assert settings["prep.entry"] == {
        "value": "groq:qwen/qwen3.8-27b",
        "origin": "config",
        "config_value": "groq:qwen/qwen3.8-27b",
    }
    assert settings["speech.fallback_route"] == {
        "value": "gemini:gemini-3.8-flash-lite-tts",
        "origin": "config",
        "config_value": "gemini:gemini-3.8-flash-lite-tts",
    }

    # Built-in default
    assert settings["prep.fallback_entry"] == {"value": "", "origin": "default", "config_value": ""}

    # Environment and CLI overrides
    assert settings["routing.zdr"] == {"value": False, "origin": "env", "config_value": True}
    assert settings["routing.training"] == {"value": "allow", "origin": "cli", "config_value": "forbid"}

    # CLI `fari settings snapshot` includes the same settings block
    res = _run_fari(["settings", "snapshot"], env=env)
    assert res.returncode == 0, res.stderr
    cli_snap = json.loads(res.stdout)
    assert cli_snap["settings"]["speech.fallback_route"]["origin"] == "config"
    assert cli_snap["settings"]["speech.local_fallback"] == {
        "value": False,
        "origin": "settings",
        "config_value": True,
    }
    assert cli_snap["settings"]["routing.zdr"]["origin"] == "env"


def test_speech_parallel_rendering_settings_validation_and_snapshot(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[speech]\nhorizon_seconds = 120.0\nmax_in_flight = 4\n", encoding="utf-8")
    settings_file = tmp_path / "state" / "fari" / "settings.toml"
    env = _isolated_env(
        tmp_path,
        FARI_CONFIG=str(cfg_path),
        FARI_SETTINGS=str(settings_file),
    )

    loaded, _ = config.load(cfg_path, env)
    assert loaded["speech"]["horizon_seconds"] == 120.0
    assert loaded["speech"]["max_in_flight"] == 4

    for valid in ("1", "2", "3", "4"):
        key, val, _ = config.set_setting(
            "speech.max_in_flight", valid, path=settings_file, environ=env, config_path=cfg_path
        )
        assert key == "speech.max_in_flight"
        assert val == int(valid)

    for bad in ("0", "5", "-1", "true", "two"):
        with pytest.raises(ValueError):
            config.set_setting(
                "speech.max_in_flight", bad, path=settings_file, environ=env, config_path=cfg_path
            )

    with pytest.raises(ValueError, match="non-negative"):
        config.set_setting(
            "speech.horizon_seconds", "-10", path=settings_file, environ=env, config_path=cfg_path
        )

    config.set_setting(
        "speech.horizon_seconds", "60", path=settings_file, environ=env, config_path=cfg_path
    )
    config.set_setting(
        "speech.max_in_flight", "2", path=settings_file, environ=env, config_path=cfg_path
    )
    loaded2, _ = config.load(cfg_path, env)
    snap = playback.build_ui_snapshot(
        loaded2, config_path=cfg_path, settings_path=settings_file, environ=env
    )
    assert snap["settings"]["speech.horizon_seconds"] == {
        "value": 60.0,
        "origin": "settings",
        "config_value": 120.0,
    }
    assert snap["settings"]["speech.max_in_flight"] == {
        "value": 2,
        "origin": "settings",
        "config_value": 4,
    }


def test_speech_expression_setting_and_validation(tmp_path):
    cfg_path = tmp_path / "config.toml"
    settings_file = tmp_path / "state" / "fari" / "settings.toml"
    env = _isolated_env(tmp_path)

    loaded, _ = config.load(cfg_path, env)
    assert loaded["speech"]["expression"] == "directed"

    for valid in ("clean", "speakers", "directed"):
        key, val, _ = config.set_setting(
            "speech.expression", valid, path=settings_file, environ=env, config_path=cfg_path
        )
        assert key == "speech.expression"
        assert val == valid

    with pytest.raises(ValueError, match="speech.expression"):
        config.set_setting(
            "speech.expression", "theatrical", path=settings_file, environ=env, config_path=cfg_path
        )

    parser = cli.build_parser(cfg_path, loaded)
    args = parser.parse_args(["speak", "--expression", "speakers", "hello"])
    cli.apply_overrides(loaded, args)
    assert loaded["speech"]["expression"] == "speakers"


def test_cast_pins_set_unset_quoted_and_unquoted_spaced_and_non_ascii(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[cast."Dr. Elena Vance".voices]\nkokoro = "bf_emma"\n',
        encoding="utf-8",
    )
    env = _isolated_env(tmp_path)

    # CLI with quoted segment (e.g. direct execvp from UI) and spaced name.
    res1 = _run_fari(
        ["--config", str(cfg_path), "settings", "set", 'cast."Dr. Elena Vance".voices.gemini', "Kore"],
        env=env,
    )
    assert res1.returncode == 0, res1.stderr

    # CLI with shell-unquoted segment containing spaces, dots, and non-ASCII characters.
    res2 = _run_fari(
        ["--config", str(cfg_path), "settings", "set", "cast.José Álvarez.voices.kokoro", "am_adam"],
        env=env,
    )
    assert res2.returncode == 0, res2.stderr

    # Config + settings merge per family without clobbering.
    loaded, _ = config.load(cfg_path, env)
    assert loaded["cast"]["Dr. Elena Vance"]["voices"] == {
        "kokoro": "bf_emma",
        "gemini": "Kore",
    }
    assert loaded["cast"]["José Álvarez"]["voices"] == {"kokoro": "am_adam"}

    # Unset one family pin using quoted segment.
    res3 = _run_fari(
        ["--config", str(cfg_path), "settings", "unset", 'cast."Dr. Elena Vance".voices.gemini'],
        env=env,
    )
    assert res3.returncode == 0, res3.stderr
    loaded2, _ = config.load(cfg_path, env)
    assert loaded2["cast"]["Dr. Elena Vance"]["voices"] == {"kokoro": "bf_emma"}
    assert loaded2["cast"]["José Álvarez"]["voices"] == {"kokoro": "am_adam"}

    # Unset the non-ASCII speaker pin unquoted; empty tables are pruned cleanly.
    res4 = _run_fari(
        ["--config", str(cfg_path), "settings", "unset", "cast.José Álvarez.voices.kokoro"],
        env=env,
    )
    assert res4.returncode == 0, res4.stderr
    settings_file = tmp_path / "state" / "fari" / "settings.toml"
    assert tomllib.loads(settings_file.read_text(encoding="utf-8")) == {}


def test_old_single_route_cast_shape_is_rejected(tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[cast.alice]\nroute = "local:kokoro"\nvoice = "bf_emma"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown cast.alice"):
        config.load(cfg_path, environ={})


def test_unknown_prep_entry_errors_in_doctor_and_snapshot(tmp_path, monkeypatch, capsys):
    from fari import cli, prep

    # The removed Groq reasoning special case is no longer active.
    assert prep.effort_supported("groq", "openai/gpt-oss-20b") is False

    cfg_path = tmp_path / "config" / "fari" / "config.toml"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text("", encoding="utf-8")

    settings_file = tmp_path / "state" / "fari" / "settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(
        '[prep]\n'
        'enabled = true\n'
        'entry = "groq:openai/gpt-oss-20b"\n'
        'fallback_entry = "openrouter:mistralai/mistral-small-3.2-24b-instruct"\n'
        '\n'
        '[prep_entries."openrouter:openai/gpt-oss-120b"]\n'
        'pin_tag = "modal/fast"\n'
        'pin_state = "active"\n'
        '\n'
        '[prep_entries."gemini:gemini-3.1-flash-lite"]\n'
        'hidden = true\n',
        encoding="utf-8",
    )

    env = _isolated_env(
        tmp_path,
        FARI_CONFIG=str(cfg_path),
        FARI_SETTINGS=str(settings_file),
        OPENROUTER_API_KEY="or-key",
    )
    loaded, _ = config.load(cfg_path, env)

    # Orphaned overrides and pins are never promoted to fake custom entries.
    entry_ids = {e.id for e in prep.list_entries(loaded)}
    assert "groq:openai/gpt-oss-20b" not in entry_ids
    assert "openrouter:openai/gpt-oss-120b" not in entry_ids
    assert "gemini:gemini-3.1-flash-lite" not in entry_ids

    errors = prep.prep_config_errors(loaded)
    assert len(errors) == 4
    assert any("prep.entry" in e and "groq:openai/gpt-oss-20b" in e for e in errors)
    assert any(
        "prep.fallback_entry" in e and "openrouter:mistralai/mistral-small-3.2-24b-instruct" in e
        for e in errors
    )
    assert any("provider pin" in e and "openrouter:openai/gpt-oss-120b" in e for e in errors)
    assert any("prep_entries override" in e and "gemini:gemini-3.1-flash-lite" in e for e in errors)

    # Snapshot exposes the error on the Prep tab data with no silent remapping.
    snap = playback.build_ui_snapshot(loaded, config_path=cfg_path, settings_path=settings_file, environ=env)
    assert snap["default_prep"] == "none"
    assert snap["prep_entry"] == ""
    assert "groq:openai/gpt-oss-20b" in snap["prep"]["error"]
    assert len(snap["prep"]["errors"]) == 4

    # Doctor prints every unknown entry error and exits non-zero.
    monkeypatch.setattr(cli.synth, "interpreter", lambda _py: "/usr/bin/python3")
    monkeypatch.setattr(cli.runtime, "inspect", lambda _interp, _speech: {"runtime": "ok"})
    monkeypatch.setattr(cli.playback_mod, "active_player_status", lambda _p: ("mpv", True, "ok"))
    monkeypatch.setattr(cli, "_cover", lambda _c: tmp_path / "cover.png")
    monkeypatch.setattr(cli.credentials, "inspect_configured_keys", lambda *_a, **_kw: ([], [], []))

    parser = cli.build_parser(cfg_path, loaded)
    args = parser.parse_args(["doctor"])
    rc = cli.doctor(args, loaded)
    out = capsys.readouterr().out
    assert rc == 1
    assert "error: prep.entry references unknown prep entry 'groq:openai/gpt-oss-20b'" in out
    assert "error: prep.fallback_entry references unknown prep entry 'openrouter:mistralai/mistral-small-3.2-24b-instruct'" in out
    assert "error: provider pin references unknown prep entry 'openrouter:openai/gpt-oss-120b'" in out
    assert "error: prep_entries override references unknown prep entry 'gemini:gemini-3.1-flash-lite'" in out
    assert "missing  prep entries valid" in out


def test_default_enabled_false_curated_entries_toggle_reset_and_skip_default_selection(
    tmp_path, monkeypatch
):
    from fari import prep

    cfg_path = tmp_path / "config" / "fari" / "config.toml"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text("", encoding="utf-8")
    settings_file = tmp_path / "state" / "fari" / "settings.toml"
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-key")
    env = _isolated_env(
        tmp_path,
        FARI_CONFIG=str(cfg_path),
        FARI_SETTINGS=str(settings_file),
        OPENROUTER_API_KEY="or-key",
        GEMINI_API_KEY="gm-key",
    )

    loaded, _ = config.load(cfg_path, env)
    rows, effective_id, _ = prep.describe_entries(loaded)
    by_id = {row["id"]: row for row in rows}
    assert by_id["gemini:gemini-helium"]["enabled"] is False
    assert by_id["gemini:gemini-helium"]["default_enabled"] is False
    assert by_id["gemini:gemini-helium"]["note"]
    assert by_id["gemini:gemini-4-neon"]["enabled"] is False
    assert by_id["gemini:gemini-4-neon"]["default_enabled"] is False
    assert by_id["opencode:opencode/deepseek-v4.1-flash-free"]["enabled"] is True
    assert by_id["opencode:opencode/deepseek-v4.1-flash-free"]["default_enabled"] is True
    assert by_id["opencode:opencode/deepseek-v4.1-flash-free"]["badge"] == "ZDR"
    assert effective_id == "openrouter:deepseek/deepseek-v4.1-flash-1214"

    # When prep.entry points to a disabled-by-default entry, selection falls back to openrouter.
    config.set_setting(
        "prep.entry", "gemini:gemini-helium", path=settings_file, environ=env, config_path=cfg_path
    )
    loaded_disabled, _ = config.load(cfg_path, env)
    _, eff_disabled, _ = prep.describe_entries(loaded_disabled)
    assert eff_disabled == "openrouter:deepseek/deepseek-v4.1-flash-1214"
    loaded_disabled["prep"]["enabled"] = True
    primary, _, _ = prep.resolve_prep_targets(loaded_disabled)
    assert primary.entry_id == "openrouter:deepseek/deepseek-v4.1-flash-1214"

    # When prep.backend=gemini and no Gemini model is enabled, describe_entries selects nothing.
    gem_only = {
        "prep": {"enabled": True, "backend": "gemini", "model": "", "entry": ""},
        "prep_entries": {},
    }
    _, eff_gem_none, _ = prep.describe_entries(gem_only, reason_fn=lambda _b: "")
    assert eff_gem_none == ""

    # Enabling gemini:gemini-helium persists enabled = true in settings.toml.
    r_on = _run_fari(
        ["settings", "set", "prep_entries.gemini:gemini-helium.enabled", "true"], env=env
    )
    assert r_on.returncode == 0, r_on.stderr
    raw_on = tomllib.loads(settings_file.read_text(encoding="utf-8"))
    assert raw_on["prep_entries"]["gemini:gemini-helium"] == {"enabled": True}

    loaded_on, _ = config.load(cfg_path, env)
    _, eff_on, _ = prep.describe_entries(loaded_on)
    assert eff_on == "gemini:gemini-helium"

    # Resetting/unsetting returns gemini:gemini-helium to default_enabled (False).
    r_unset = _run_fari(
        ["settings", "unset", "prep_entries.gemini:gemini-helium.enabled"], env=env
    )
    assert r_unset.returncode == 0, r_unset.stderr
    loaded_reset, _ = config.load(cfg_path, env)
    reset_by_id = {e.id: e for e in prep.list_entries(loaded_reset)}
    assert reset_by_id["gemini:gemini-helium"].enabled is False
    assert reset_by_id["gemini:gemini-helium"].default_enabled is False

    # Setting enabled = false with no config override drops the redundant settings override.
    r_off = _run_fari(
        ["settings", "set", "prep_entries.gemini:gemini-helium.enabled", "false"], env=env
    )
    assert r_off.returncode == 0, r_off.stderr
    raw_off = tomllib.loads(settings_file.read_text(encoding="utf-8"))
    assert "gemini:gemini-helium" not in raw_off.get("prep_entries", {})

    # If config.toml enables gemini:gemini-helium, settings.toml persists enabled = false.
    cfg_path.write_text(
        '[prep_entries."gemini:gemini-helium"]\nenabled = true\n', encoding="utf-8"
    )
    r_off_override = _run_fari(
        ["settings", "set", "prep_entries.gemini:gemini-helium.enabled", "false"], env=env
    )
    assert r_off_override.returncode == 0, r_off_override.stderr
    raw_ov = tomllib.loads(settings_file.read_text(encoding="utf-8"))
    assert raw_ov["prep_entries"]["gemini:gemini-helium"] == {"enabled": False}

    # Enabling only gemini-4-neon selects it as the active Gemini default.
    cfg_path.write_text("", encoding="utf-8")
    gem_neon = {
        "prep": {"enabled": True, "backend": "gemini", "model": "", "entry": ""},
        "prep_entries": {"gemini:gemini-4-neon": {"enabled": True}},
    }
    _, eff_neon, _ = prep.describe_entries(gem_neon, reason_fn=lambda _b: "")
    assert eff_neon == "gemini:gemini-4-neon"
    primary_neon, _, _ = prep.resolve_prep_targets(gem_neon, reason_fn=lambda _b: "")
    assert primary_neon.entry_id == "gemini:gemini-4-neon"

    # Snapshot exposes default_enabled and note on prep_entries.
    snap = playback.build_ui_snapshot(loaded_reset, config_path=cfg_path, settings_path=settings_file, environ=env)
    snap_by_id = {row["id"]: row for row in snap["prep_entries"]}
    assert snap_by_id["gemini:gemini-helium"]["default_enabled"] is False
    assert snap_by_id["gemini:gemini-helium"]["enabled"] is False
    assert snap_by_id["gemini:gemini-helium"]["note"]
    assert snap_by_id["opencode:opencode/deepseek-v4.1-flash-free"]["default_enabled"] is True
    assert snap_by_id["opencode:opencode/deepseek-v4.1-flash-free"]["badge"] == "ZDR"


def test_custom_openrouter_free_entries_roundtrip_via_settings_cli(tmp_path):
    cfg_path = tmp_path / "config" / "fari" / "config.toml"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text("", encoding="utf-8")
    settings_file = tmp_path / "state" / "fari" / "settings.toml"
    env = _isolated_env(
        tmp_path,
        FARI_CONFIG=str(cfg_path),
        FARI_SETTINGS=str(settings_file),
        OPENROUTER_API_KEY="or-key",
    )

    glm_id = "openrouter:z-ai/glm-5.3:free"
    router_free_id = "openrouter:openrouter/free"

    r1 = _run_fari(["settings", "set", f"prep_entries.{glm_id}.label", "GLM 5.3 Free"], env=env)
    assert r1.returncode == 0, r1.stderr
    r2 = _run_fari(["settings", "set", f"prep_entries.{router_free_id}.label", "OpenRouter Free"], env=env)
    assert r2.returncode == 0, r2.stderr

    raw = tomllib.loads(settings_file.read_text(encoding="utf-8"))
    assert raw["prep_entries"][glm_id]["model"] == "z-ai/glm-5.3:free"
    assert raw["prep_entries"][glm_id]["label"] == "GLM 5.3 Free"
    assert raw["prep_entries"][router_free_id]["model"] == "openrouter/free"

    listed = _run_fari(["prep", "entries", "--json"], env=env)
    assert listed.returncode == 0, listed.stderr
    rows = {row["id"]: row for row in json.loads(listed.stdout)["result"]}
    assert rows[glm_id]["origin"] == "custom"
    assert rows[glm_id]["model"] == "z-ai/glm-5.3:free"
    assert rows[glm_id]["default_enabled"] is True
    assert rows[router_free_id]["origin"] == "custom"
    assert rows[router_free_id]["model"] == "openrouter/free"

    u1 = _run_fari(["settings", "unset", f"prep_entries.{glm_id}"], env=env)
    assert u1.returncode == 0, u1.stderr
    raw_after = tomllib.loads(settings_file.read_text(encoding="utf-8"))
    assert glm_id not in raw_after.get("prep_entries", {})
    assert router_free_id in raw_after.get("prep_entries", {})




