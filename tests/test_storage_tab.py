"""Tests for fari storage, library audio pruning, auto-prune throttling, and settings validation."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import threading
import time
import wave
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from fari import (
    adapters,
    audio,
    cache,
    config,
    contract,
    library,
    pipeline,
    playback,
    telemetry,
)


def _run_cli(
    argv: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    return subprocess.run(
        [sys.executable, "-m", "fari", *argv],
        capture_output=True,
        text=True,
        env=merged_env,
        cwd=str(cwd) if cwd is not None else None,
        check=False,
    )


def _make_take(
    root: Path,
    *,
    created_at: datetime,
    title: str = "Sample reading",
    audio_bytes: bytes = b"OggS" + b"\x00" * 4096,
    audio_name: str = "audio.opus",
    keep: str = "everything",
    operation: dict[str, str] | None = None,
    receipt: dict[str, Any] | None = None,
) -> library.Take:
    reading = library.create_reading(
        root,
        kind="speak",
        source="text",
        title_text=title,
        source_text="Source text for " + title,
        created_at=created_at,
    )
    script_id = "scr_01" + reading.id[-24:]
    script_dir = reading.add_script(script_id, parent=None)
    (script_dir / "script.json").write_text('{"segments":[]}\n', encoding="utf-8")
    take = library.create_take(
        reading,
        script_id=script_id,
        keep=keep,
        settings={"speech": {"route": "local:kokoro"}},
        synthesizer={"route": "local:kokoro"},
        audio_meta={"format": "opus", "bitrate_kbps": 24} if keep == "everything" else None,
        source="text",
        title_text=title,
        created_at=created_at,
        operation=operation,
    )
    (take.path / "speech.txt").write_text("Spoken text for " + title + "\n", encoding="utf-8")
    take.artifact("speech", "speech.txt")
    take.artifact("script", f"../../scripts/{script_id}/script.json")
    if keep == "everything":
        (take.path / audio_name).write_bytes(audio_bytes)
        take.artifact("audio", audio_name)
    if receipt is not None:
        take.manifest["receipt"] = copy.deepcopy(receipt)
    take.phase("complete", audio_seconds=2.5)
    return take


# ---------------------------------------------------------------------------
# fari storage --json
# ---------------------------------------------------------------------------


def test_storage_json_shape_and_values(tmp_path):
    default_lib = library.default_root()
    now = datetime.now(UTC)
    _make_take(default_lib, created_at=now, title="Reading One", audio_bytes=b"A" * 5000)
    _make_take(default_lib, created_at=now, title="Reading Two", audio_bytes=b"B" * 3000)

    cache.put_audio("11" * 32, 24_000, b"\x01\x02" * 1200, evict=False)
    cache.put_prep("22" * 32, {"text": "Prepared line."}, evict=False)

    config.set_setting("library.keep", "text")
    config.set_setting("logs.keep", "false")
    config.set_setting("library.prune_audio_days", "45")

    proc = _run_cli(["storage", "--json"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    envelope = json.loads(proc.stdout.strip())
    assert envelope["schema"] == "fari.result/1"
    assert envelope["ok"] is True

    res = envelope["result"]
    assert set(res.keys()) == {
        "root",
        "root_source",
        "library",
        "audio_cache",
        "prep_cache",
        "total_bytes",
        "keep",
        "logs_keep",
        "prune_audio_days",
    }
    assert res["root"] == str(default_lib)
    assert res["root_source"] == "default"

    assert set(res["library"].keys()) == {"bytes", "readings", "takes"}
    assert res["library"]["readings"] == 2
    assert res["library"]["takes"] == 2
    assert res["library"]["bytes"] > 8000

    assert set(res["audio_cache"].keys()) == {"bytes", "entries", "max_bytes"}
    assert res["audio_cache"]["entries"] == 1
    assert res["audio_cache"]["bytes"] > 0
    assert res["audio_cache"]["max_bytes"] == 2048 * 1024 * 1024

    assert set(res["prep_cache"].keys()) == {"bytes", "entries", "max_bytes"}
    assert res["prep_cache"]["entries"] == 1
    assert res["prep_cache"]["bytes"] > 0
    assert res["prep_cache"]["max_bytes"] == 256 * 1024 * 1024

    assert res["total_bytes"] == (
        res["library"]["bytes"] + res["audio_cache"]["bytes"] + res["prep_cache"]["bytes"]
    )
    assert res["keep"] == "text"
    assert res["logs_keep"] is False
    assert res["prune_audio_days"] == 45


def test_storage_human_output_empty(tmp_path):
    proc = _run_cli(["storage"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "library: 0 B (0 readings, 0 takes)" in proc.stdout
    assert "audio cache: 0 B (0 entries, cap 2 GB)" in proc.stdout
    assert "prep cache: 0 B (0 entries, cap 256 MB)" in proc.stdout
    assert "total: 0 B" in proc.stdout
    assert "keep: everything" in proc.stdout
    assert "logs_keep: true" in proc.stdout
    assert "prune_audio_days: 0" in proc.stdout


def test_storage_human_sizes_format_and_cli(tmp_path):
    from fari import cli

    assert cli._format_bytes(0) == "0 B"
    assert cli._format_bytes(512) == "512 B"
    assert cli._format_bytes(1024) == "1 KB"
    assert cli._format_bytes(1536) == "1.5 KB"
    assert cli._format_bytes(10 * 1024) == "10 KB"
    assert cli._format_bytes(6 * 1024 * 1024) == "6 MB"
    assert cli._format_bytes(6710886) == "6.4 MB"
    assert cli._format_bytes(44 * 1024 * 1024) == "44 MB"
    assert cli._format_bytes(1610612736) == "1.5 GB"
    assert cli._format_bytes(2 * 1024 * 1024 * 1024) == "2 GB"

    default_lib = library.default_root()
    now = datetime.now(UTC)
    _make_take(default_lib, created_at=now, title="Size test", audio_bytes=b"Z" * 150_000)

    proc_human = _run_cli(["storage"], cwd=tmp_path)
    assert proc_human.returncode == 0, proc_human.stderr
    assert "KB (" in proc_human.stdout
    assert " bytes" not in proc_human.stdout

    proc_json = _run_cli(["storage", "--json"], cwd=tmp_path)
    assert proc_json.returncode == 0, proc_json.stderr
    res = json.loads(proc_json.stdout.strip())["result"]
    assert isinstance(res["library"]["bytes"], int)
    assert res["library"]["bytes"] > 150_000
    assert isinstance(res["total_bytes"], int)


# ---------------------------------------------------------------------------
# fari library prune
# ---------------------------------------------------------------------------


def test_library_prune_dry_run_and_real_run_updates_manifest_index_and_keeps_receipt(tmp_path):
    default_lib = library.default_root()
    now = datetime.now(UTC)
    old_time = now - timedelta(days=45)
    fresh_time = now - timedelta(days=5)

    op = {"caller": "tester", "key": "op-prune-1", "request_digest": "sha256:abc123"}
    stored_receipt = {
        "schema": "fari.speak.receipt/1",
        "status": "complete",
        "replayed": False,
        "operation": op,
    }
    old_take = _make_take(
        default_lib,
        created_at=old_time,
        title="Old reading",
        audio_bytes=b"X" * 8192,
        operation=op,
        receipt=stored_receipt,
    )
    fresh_take = _make_take(
        default_lib,
        created_at=fresh_time,
        title="Fresh reading",
        audio_bytes=b"Y" * 4096,
    )

    # Dry run reports what would be pruned without changing disk or index.
    dry_proc = _run_cli(["library", "prune", "--days", "30", "--dry-run", "--json"], cwd=tmp_path)
    assert dry_proc.returncode == 0, dry_proc.stderr
    dry_env = json.loads(dry_proc.stdout.strip())
    assert dry_env["ok"] is True
    dry_res = dry_env["result"]
    assert dry_res["dry_run"] is True
    assert dry_res["days"] == 30
    assert dry_res["pruned_takes"] == 1
    assert dry_res["reclaimed_bytes"] == 8192
    assert dry_res["takes"][0]["take_id"] == old_take.id
    assert (old_take.path / "audio.opus").is_file()

    # Real run removes audio.*, sets keep=text, removes artifacts.audio, sets pruned_at,
    # preserves operation receipt, and updates SQLite index.
    real_proc = _run_cli(["library", "prune", "--days", "30", "--json"], cwd=tmp_path)
    assert real_proc.returncode == 0, real_proc.stderr
    real_env = json.loads(real_proc.stdout.strip())
    assert real_env["ok"] is True
    real_res = real_env["result"]
    assert real_res["dry_run"] is False
    assert real_res["pruned_takes"] == 1
    assert real_res["reclaimed_bytes"] == 8192

    assert not (old_take.path / "audio.opus").exists()
    assert (old_take.path / "speech.txt").is_file()
    assert (fresh_take.path / "audio.opus").is_file()

    reloaded_old = library.Take.open_path(old_take.path, root=default_lib)
    assert reloaded_old.keep == "text"
    assert "audio" not in (reloaded_old.manifest.get("artifacts") or {})
    assert isinstance(reloaded_old.manifest.get("pruned_at"), str)
    assert reloaded_old.manifest["pruned_at"].endswith("Z")
    assert reloaded_old.operation == op
    assert reloaded_old.manifest.get("receipt") == stored_receipt

    # Operation lookup still resolves to the pruned take with its receipt intact.
    found_op = library.find_operation_take(default_lib, "tester", "op-prune-1")
    assert found_op is not None
    assert found_op.id == old_take.id
    assert found_op.manifest.get("receipt") == stored_receipt

    # Index reflects keep='text' and reduced bytes for old take, keep='everything' for fresh take.
    conn = library.open_index(default_lib)
    try:
        rows = {
            row["id"]: (row["keep"], int(row["bytes"]))
            for row in conn.execute("SELECT id, keep, bytes FROM takes").fetchall()
        }
    finally:
        conn.close()
    assert rows[old_take.id][0] == "text"
    assert rows[old_take.id][1] < 8192
    assert rows[fresh_take.id][0] == "everything"
    assert rows[fresh_take.id][1] >= 4096

    # Second run finds nothing left to prune.
    second_proc = _run_cli(["library", "prune", "--days", "30", "--json"], cwd=tmp_path)
    assert second_proc.returncode == 0
    assert json.loads(second_proc.stdout.strip())["result"]["pruned_takes"] == 0


def test_library_prune_refuses_project_root_and_allows_explicit_default_root(tmp_path):
    project_root = tmp_path / "my-project"
    library.init_root(project_root)
    old_time = datetime.now(UTC) - timedelta(days=60)
    proj_take = _make_take(project_root, created_at=old_time, title="Project reading")

    # Discovered project root is refused.
    disc_proc = _run_cli(["library", "prune", "--days", "30", "--json"], cwd=project_root)
    assert disc_proc.returncode != 0
    disc_env = json.loads(disc_proc.stdout.strip())
    assert disc_env["ok"] is False
    assert "default library" in disc_env["error"]["message"]
    assert (proj_take.path / "audio.opus").is_file()

    # Explicit --root pointing at project root is refused.
    flag_proc = _run_cli(
        ["--root", str(project_root), "library", "prune", "--days", "30", "--json"],
        cwd=tmp_path,
    )
    assert flag_proc.returncode != 0
    assert (proj_take.path / "audio.opus").is_file()

    # Explicit --root naming the default library succeeds even from inside a project directory.
    default_lib = library.default_root()
    def_take = _make_take(default_lib, created_at=old_time, title="Default reading")
    ok_proc = _run_cli(
        ["--root", str(default_lib), "library", "prune", "--days", "30", "--json"],
        cwd=project_root,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert json.loads(ok_proc.stdout.strip())["result"]["pruned_takes"] == 1
    assert not (def_take.path / "audio.opus").exists()
    assert (proj_take.path / "audio.opus").is_file()


def test_library_prune_days_default_and_zero_error(tmp_path):
    # Both --days omitted and setting == 0 -> error.
    proc = _run_cli(["library", "prune", "--json"], cwd=tmp_path)
    assert proc.returncode != 0
    env = json.loads(proc.stdout.strip())
    assert env["ok"] is False

    # --days 0 -> error.
    proc_zero = _run_cli(["library", "prune", "--days", "0", "--json"], cwd=tmp_path)
    assert proc_zero.returncode != 0

    # Setting library.prune_audio_days enables default when --days is omitted.
    default_lib = library.default_root()
    old_take = _make_take(
        default_lib,
        created_at=datetime.now(UTC) - timedelta(days=20),
        title="Twenty days old",
    )
    config.set_setting("library.prune_audio_days", "14")
    proc_cfg = _run_cli(["library", "prune", "--json"], cwd=tmp_path)
    assert proc_cfg.returncode == 0, proc_cfg.stderr
    res = json.loads(proc_cfg.stdout.strip())["result"]
    assert res["days"] == 14
    assert res["pruned_takes"] == 1
    assert not (old_take.path / "audio.opus").exists()


# ---------------------------------------------------------------------------
# Automatic pruning: ordering (never before first audio) and 1-hour throttle
# ---------------------------------------------------------------------------


def test_auto_prune_runs_after_first_audio_and_is_throttled(tmp_path, monkeypatch):
    default_lib = library.default_root()
    old_take_1 = _make_take(
        default_lib,
        created_at=datetime.now(UTC) - timedelta(days=40),
        title="Old take 1",
    )

    events_order: list[str] = []
    order_lock = threading.Lock()
    real_maybe_prune = library.maybe_prune_default_library

    def _traced_maybe_prune(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
        with order_lock:
            events_order.append(f"prune_start:{threading.current_thread().name}")
        return real_maybe_prune(*args, **kwargs)

    class _TracingPlayer:
        def __init__(self, **_opts: Any) -> None:
            self.stopped = False
            self.writes = 0

        def write(self, chunk: bytes) -> None:
            self.writes += 1
            if self.writes == 1:
                with order_lock:
                    events_order.append("first_audio_player_write")

        def close(self) -> None:
            pass

        def wait(self) -> None:
            pass

    monkeypatch.setattr(library, "maybe_prune_default_library", _traced_maybe_prune)
    monkeypatch.setattr(audio, "Player", _TracingPlayer)
    monkeypatch.setattr(adapters, "resolve", lambda *_a, **_kw: adapters.FixtureAdapter())

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["library"]["prune_audio_days"] = 30
    cfg["speech"]["play"] = True
    cfg["speech"]["wait"] = True
    cfg["speech"]["window"] = False
    cfg["daemon"]["enabled"] = False
    cfg["prep"]["enabled"] = False

    # 1. First speak runs auto-prune in a background thread strictly after first audio.
    pipeline.speak("Hello world.", cfg)
    assert events_order[0] == "first_audio_player_write"
    assert len(events_order) == 2
    assert events_order[1].startswith("prune_start:")
    assert events_order[1] != f"prune_start:{threading.current_thread().name}"
    assert not (old_take_1.path / "audio.opus").exists()

    # Telemetry logged the prune event.
    telem = telemetry.read_events()
    prune_events = [ev for ev in telem if ev.get("event") == "library_prune"]
    assert len(prune_events) == 1
    assert prune_events[0]["details"]["days"] == 30
    assert prune_events[0]["details"]["pruned_takes"] == 1

    # 2. Second speak within 1 hour is throttled by the stamp file.
    old_take_2 = _make_take(
        default_lib,
        created_at=datetime.now(UTC) - timedelta(days=40),
        title="Old take 2",
    )
    pipeline.speak("Second reading.", cfg)
    assert (old_take_2.path / "audio.opus").is_file()
    prune_events = [ev for ev in telemetry.read_events() if ev.get("event") == "library_prune"]
    assert len(prune_events) == 1

    # 3. Backdating the stamp past 1 hour allows the next speak to prune again.
    stamp = library.prune_stamp_path()
    assert stamp.is_file()
    past = time.time() - 3700.0
    os.utime(stamp, (past, past))

    pipeline.speak("Third reading.", cfg)
    assert not (old_take_2.path / "audio.opus").exists()
    prune_events = [ev for ev in telemetry.read_events() if ev.get("event") == "library_prune"]
    assert len(prune_events) == 2
    assert prune_events[1]["details"]["pruned_takes"] == 1


def test_auto_prune_never_runs_for_project_root(tmp_path, monkeypatch):
    project_root = tmp_path / "proj-auto"
    library.init_root(project_root)
    old_proj = _make_take(
        project_root,
        created_at=datetime.now(UTC) - timedelta(days=40),
        title="Old project take",
    )
    called = False

    def _fail_if_called(*_a: Any, **_kw: Any) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(library, "maybe_prune_default_library", _fail_if_called)
    monkeypatch.setattr(adapters, "resolve", lambda *_a, **_kw: adapters.FixtureAdapter())

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["library"]["prune_audio_days"] = 30
    cfg["speech"]["play"] = False
    cfg["daemon"]["enabled"] = False
    cfg["prep"]["enabled"] = False

    pipeline.speak("Project reading.", cfg, root=project_root)
    assert not called
    assert (old_proj.path / "audio.opus").is_file()


# ---------------------------------------------------------------------------
# Settings key validation and UI snapshot plumbing
# ---------------------------------------------------------------------------


def test_settings_validation_and_ui_snapshot():
    assert "library.keep" in playback.UI_SETTINGS_KEYS
    assert "logs.keep" in playback.UI_SETTINGS_KEYS
    assert "library.prune_audio_days" in playback.UI_SETTINGS_KEYS

    # library.keep validation
    for valid in ("everything", "text", "nothing"):
        key, val, _ = config.set_setting("library.keep", valid)
        assert key == "library.keep"
        assert val == valid
    with pytest.raises(ValueError, match="library.keep"):
        config.set_setting("library.keep", "partial")

    # logs.keep validation
    for raw, expected in (("false", False), ("true", True)):
        key, val, _ = config.set_setting("logs.keep", raw)
        assert key == "logs.keep"
        assert val is expected
    with pytest.raises(ValueError, match="logs.keep"):
        config.set_setting("logs.keep", "maybe")

    # library.prune_audio_days validation (0..365)
    for raw, expected in (("0", 0), ("1", 1), ("30", 30), ("365", 365)):
        key, val, _ = config.set_setting("library.prune_audio_days", raw)
        assert key == "library.prune_audio_days"
        assert val == expected
    for bad in ("-1", "366", "abc", True):
        with pytest.raises(ValueError, match="library.prune_audio_days"):
            config.set_setting("library.prune_audio_days", bad)

    config.set_setting("library.keep", "text")
    config.set_setting("logs.keep", "false")
    config.set_setting("library.prune_audio_days", "30")
    loaded, cfg_path = config.load()
    snap = playback.build_ui_snapshot(loaded, config_path=cfg_path)
    settings_map = snap["settings"]
    assert settings_map["library.keep"]["value"] == "text"
    assert settings_map["library.keep"]["origin"] == "settings"
    assert settings_map["logs.keep"]["value"] is False
    assert settings_map["logs.keep"]["origin"] == "settings"
    assert settings_map["library.prune_audio_days"]["value"] == 30
    assert settings_map["library.prune_audio_days"]["origin"] == "settings"
