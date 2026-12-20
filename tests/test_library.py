"""Comprehensive tests for fari library roots, init, retention, cast/lexicon, logs, index, and CLI."""

from __future__ import annotations

import concurrent.futures
import copy
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import wave
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from fari import adapters, cli, config, ids, library, pipeline, prep, script, synth, telemetry, usage


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_cli(argv: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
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


def _write_wav(path: Path, frames: bytes = b"\x01\x02" * 1200) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24_000)
        wf.writeframes(frames)


class _RecordingPlayer:
    def __init__(self, **options: Any) -> None:
        self.options = options
        self.received = b""
        self.stopped = False
        self.waited = False

    def write(self, chunk: bytes) -> None:
        self.received += chunk

    def close(self) -> None:
        pass

    def wait(self) -> None:
        self.waited = True


# ---------------------------------------------------------------------------
# Root resolution and discovery
# ---------------------------------------------------------------------------


def test_root_precedence_flag_beats_env_beats_discovery_beats_default(tmp_path):
    flag_root = tmp_path / "flag-proj"
    env_root = tmp_path / "env-proj"
    disc_root = tmp_path / "disc-proj"
    nested = disc_root / "chapters" / "part1"
    nested.mkdir(parents=True)
    library.init_root(flag_root)
    library.init_root(env_root)
    library.init_root(disc_root)

    env = {"XDG_DATA_HOME": str(tmp_path / "xdg-data"), "FARI_ROOT": str(env_root)}

    r_flag = library.resolve_root(flag_root, environ=env, cwd=nested)
    assert r_flag == library.ResolvedRoot(flag_root.resolve(), "flag")

    r_env = library.resolve_root(None, environ=env, cwd=nested)
    assert r_env == library.ResolvedRoot(env_root.resolve(), "env")

    env_no_root = {"XDG_DATA_HOME": str(tmp_path / "xdg-data")}
    r_disc = library.resolve_root(None, environ=env_no_root, cwd=nested)
    assert r_disc == library.ResolvedRoot(disc_root.resolve(), "discovered")

    outside = tmp_path / "plain-dir"
    outside.mkdir()
    r_default = library.resolve_root(None, environ=env_no_root, cwd=outside)
    assert r_default == library.ResolvedRoot(library.default_root(env_no_root), "default")


@pytest.mark.parametrize(
    "marker_name,marker_content",
    [
        ("archive.json", json.dumps({"schema": "mediahold.archive/2", "archive_id": "00000000-0000-4000-8000-000000000001"})),
        ("archive.json", json.dumps({"schema": "gramvault-archive/1", "id": "00000000-0000-4000-8000-000000000002"})),
        ("ytev.toml", "store = true\n"),
    ],
)
def test_discovery_stops_at_foreign_boundary_and_uses_default_library(tmp_path, marker_name, marker_content):
    outer = tmp_path / "outer-fari"
    library.init_root(outer)
    foreign = outer / "foreign-child"
    nested = foreign / "deep" / "sub"
    nested.mkdir(parents=True)
    (foreign / marker_name).write_text(marker_content, encoding="utf-8")

    env = {"XDG_DATA_HOME": str(tmp_path / "xdg-data")}
    resolved = library.resolve_root(None, environ=env, cwd=nested)
    assert resolved == library.ResolvedRoot(library.default_root(env), "default")


def test_mixed_marker_dir_and_empty_roots_error(tmp_path):
    mixed_archive = tmp_path / "mixed-archive"
    library.init_root(mixed_archive)
    (mixed_archive / "archive.json").write_text('{"schema": "mediahold.archive/2"}\n', encoding="utf-8")
    with pytest.raises(library.LibraryError, match="fari.json.*archive.json"):
        library.resolve_root(None, environ={}, cwd=mixed_archive)

    mixed_ytev = tmp_path / "mixed-ytev"
    library.init_root(mixed_ytev)
    (mixed_ytev / "ytev.toml").write_text("store = true\n", encoding="utf-8")
    with pytest.raises(library.LibraryError, match="fari.json.*ytev.toml"):
        library.resolve_root(None, environ={}, cwd=mixed_ytev)

    with pytest.raises(library.LibraryError, match="--root must not be empty"):
        library.resolve_root("", environ={})
    with pytest.raises(library.LibraryError, match="FARI_ROOT must not be empty"):
        library.resolve_root(None, environ={"FARI_ROOT": ""})

    uninit = tmp_path / "not-initialized"
    uninit.mkdir()
    with pytest.raises(library.LibraryError, match="no initialized fari root"):
        library.resolve_root(uninit, environ={"XDG_DATA_HOME": str(tmp_path / "xdg-data")})


# ---------------------------------------------------------------------------
# fari init
# ---------------------------------------------------------------------------


def test_init_creates_marker_is_idempotent_allows_non_empty_and_json_shape(tmp_path, monkeypatch, capsys):
    project_dir = tmp_path / "novel"
    project_dir.mkdir()
    existing_file = project_dir / "chapter1.md"
    existing_file.write_text("# Chapter 1\n", encoding="utf-8")

    parser = cli.build_parser(tmp_path / "config.toml")
    args = parser.parse_args(["init", str(project_dir), "--json"])
    assert args.handler(args, copy.deepcopy(config.DEFAULTS)) == 0
    first = json.loads(capsys.readouterr().out)["result"]
    assert first["created"] is True
    assert first["root"] == str(project_dir)
    ids.parse_id(first["project_id"], prefix="project")
    assert first["created_at"].endswith("Z")
    assert existing_file.read_text(encoding="utf-8") == "# Chapter 1\n"

    marker = json.loads((project_dir / "fari.json").read_text(encoding="utf-8"))
    assert marker == {
        "schema": "fari.project/1",
        "project_id": first["project_id"],
        "created_at": first["created_at"],
        "settings": {"lossless": True},
    }

    # Idempotent second call via --root.
    args2 = parser.parse_args(["--root", str(project_dir), "init", "--json"])
    assert args2.handler(args2, copy.deepcopy(config.DEFAULTS)) == 0
    second = json.loads(capsys.readouterr().out)["result"]
    assert second["created"] is False
    assert second["project_id"] == first["project_id"]

    # Conflicting positional and --root refuses.
    other_dir = tmp_path / "other"
    args_conflict = parser.parse_args(["--root", str(other_dir), "init", str(project_dir)])
    with pytest.raises(library.LibraryError, match="conflicts with --root"):
        args_conflict.handler(args_conflict, copy.deepcopy(config.DEFAULTS))


def test_init_concurrent_threads_and_processes_produce_single_project_id(tmp_path):
    # Threads
    thread_target = tmp_path / "concurrent-threads"
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: library.init_root(thread_target), range(6)))
    project_ids = {m["project_id"] for m, _ in results}
    created_flags = [created for _, created in results]
    assert len(project_ids) == 1
    assert created_flags.count(True) == 1
    assert created_flags.count(False) == 5

    # Processes via CLI
    proc_target = tmp_path / "concurrent-procs"
    env = {"XDG_DATA_HOME": str(tmp_path / "xdg-data"), "XDG_STATE_HOME": str(tmp_path / "xdg-state")}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_cli, ["init", str(proc_target), "--json"], env=env) for _ in range(2)]
        procs = [f.result() for f in futs]
    assert all(p.returncode == 0 for p in procs)
    parsed = [json.loads(p.stdout)["result"] for p in procs]
    assert len({item["project_id"] for item in parsed}) == 1
    assert sorted(item["created"] for item in parsed) == [False, True]


def test_init_refuses_symlinks_files_and_fari_or_foreign_ancestors(tmp_path):
    env = {"XDG_DATA_HOME": str(tmp_path / "xdg-data"), "XDG_STATE_HOME": str(tmp_path / "xdg-state")}

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link = tmp_path / "link-dir"
    link.symlink_to(real_dir)
    proc_sym = _run_cli(["init", str(link)], env=env)
    assert proc_sym.returncode == 2
    assert "symlink" in proc_sym.stderr.lower()

    regular = tmp_path / "not-a-dir"
    regular.write_text("file", encoding="utf-8")
    proc_file = _run_cli(["init", str(regular)], env=env)
    assert proc_file.returncode == 2

    # Ancestor checks: fari, mediahold, gramvault, ytev.
    fari_parent = tmp_path / "fari-parent"
    library.init_root(fari_parent)
    proc_fari = _run_cli(["init", str(fari_parent / "child")], env=env)
    assert proc_fari.returncode == 2
    assert "nest" in proc_fari.stderr.lower()

    mh_parent = tmp_path / "mh-parent"
    mh_parent.mkdir()
    (mh_parent / "archive.json").write_text('{"schema": "mediahold.archive/2"}\n', encoding="utf-8")
    proc_mh = _run_cli(["init", str(mh_parent / "child")], env=env)
    assert proc_mh.returncode == 2
    assert "mediahold" in proc_mh.stderr.lower() and "archive.json" in proc_mh.stderr

    gv_parent = tmp_path / "gv-parent"
    gv_parent.mkdir()
    (gv_parent / "archive.json").write_text('{"schema": "gramvault-archive/1"}\n', encoding="utf-8")
    proc_gv = _run_cli(["init", str(gv_parent / "child")], env=env)
    assert proc_gv.returncode == 2
    assert "gramvault" in proc_gv.stderr.lower() and "archive.json" in proc_gv.stderr

    ytev_parent = tmp_path / "ytev-parent"
    ytev_parent.mkdir()
    (ytev_parent / "ytev.toml").write_text("store = true\n", encoding="utf-8")
    proc_ytev = _run_cli(["init", str(ytev_parent / "child")], env=env)
    assert proc_ytev.returncode == 2
    assert "ytev" in proc_ytev.stderr.lower() and "ytev.toml" in proc_ytev.stderr


# ---------------------------------------------------------------------------
# Retention levels (everything, text, nothing) + project keep precedence
# ---------------------------------------------------------------------------


def test_speak_keep_everything_text_and_nothing(tmp_path, monkeypatch):
    rt_dir = tmp_path / "rt"
    rt_dir.mkdir()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(rt_dir))
    proj = tmp_path / "proj"
    library.init_root(proj)

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False

    # 1. keep = everything
    res_all = pipeline.speak("Everything kept here.", cfg, root=proj, keep="everything")
    assert res_all.run_path is not None
    take_all = library.Take.open_path(res_all.run_path, root=proj)
    assert take_all.keep == "everything"
    assert take_all.reading.source_path.read_text(encoding="utf-8") == "Everything kept here."
    assert take_all.script_path is not None and take_all.script_path.is_file()
    assert take_all.speech_path is not None and take_all.speech_path.is_file()
    assert take_all.timeline_path is not None and take_all.timeline_path.is_file()
    assert take_all.audio is not None and take_all.audio.is_file()
    if shutil.which("ffmpeg"):
        assert take_all.audio.name == "audio.opus"
    assert not (proj / "latest").readlink().is_absolute()
    assert library.latest_take(proj).id == take_all.id

    # 2. keep = text (no audio file, but PCM still streams to the player!)
    players: list[_RecordingPlayer] = []
    monkeypatch.setattr(pipeline.audio, "Player", lambda **kw: players.append(_RecordingPlayer(**kw)) or players[-1])
    cfg_play = copy.deepcopy(cfg)
    cfg_play["speech"]["play"] = True
    cfg_play["speech"]["window"] = False
    res_text = pipeline.speak("Only text kept here.", cfg_play, root=proj, keep="text")
    assert res_text.run_path is not None
    take_text = library.Take.open_path(res_text.run_path, root=proj)
    assert take_text.keep == "text"
    assert take_text.reading.source_path.read_text(encoding="utf-8") == "Only text kept here."
    assert take_text.script_path is not None and take_text.script_path.is_file()
    assert take_text.speech_path is not None and take_text.speech_path.is_file()
    assert take_text.timeline_path is not None and take_text.timeline_path.is_file()
    assert take_text.audio is None
    assert not list(take_text.path.glob("audio.*"))
    assert len(players) == 1 and len(players[0].received) > 0

    # 3. keep = nothing: nothing in root, work dir mode 0700 created and cleaned on success, failure, cancel.
    before_readings = {r["id"] for r in library.list_readings(proj)}
    before_latest = (proj / "latest").readlink()

    observed_work_modes: list[int] = []
    orig_create_work = library.create_work_dir

    def spy_work_dir(take_id: str, environ=None) -> Path:
        wd = orig_create_work(take_id, environ=environ)
        observed_work_modes.append(stat.S_IMODE(wd.stat().st_mode))
        return wd

    monkeypatch.setattr(library, "create_work_dir", spy_work_dir)

    res_none = pipeline.speak("Nothing survives.", cfg, root=proj, keep="nothing")
    assert res_none.run_path is None
    assert observed_work_modes == [0o700]
    assert not any((rt_dir / "fari" / "work").iterdir())
    assert {r["id"] for r in library.list_readings(proj)} == before_readings
    assert (proj / "latest").readlink() == before_latest

    # Failure cleans up work dir too.
    class BoomAdapter(adapters.FixtureAdapter):
        @contextmanager
        def frames(self, request, cancel=None):
            def _gen():
                raise RuntimeError("boom")
                yield b""
            yield _gen()

    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: BoomAdapter())
    with pytest.raises(RuntimeError, match="boom"):
        pipeline.speak("Fail ephemeral.", cfg, root=proj, keep="nothing")
    assert not any((rt_dir / "fari" / "work").iterdir())
    assert {r["id"] for r in library.list_readings(proj)} == before_readings

    # Cancelled run cleans up work dir too.
    token = adapters.CancelToken()
    token.cancel()
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: adapters.FixtureAdapter())
    res_cancel = pipeline.speak("Cancel ephemeral.", cfg, root=proj, keep="nothing", cancel=token)
    assert res_cancel.stopped is True
    assert res_cancel.run_path is None
    assert not any((rt_dir / "fari" / "work").iterdir())

    # Uninitialized default library is never touched by keep = nothing.
    fresh_data = tmp_path / "fresh-data"
    monkeypatch.setenv("XDG_DATA_HOME", str(fresh_data))
    res_def = pipeline.speak("Leave default uninitialized.", cfg, keep="nothing")
    assert res_def.run_path is None
    assert not (fresh_data / "fari" / "library").exists()


def test_project_manifest_keep_overrides_settings_but_not_flag(tmp_path):
    proj = tmp_path / "keep-proj"
    manifest, _ = library.init_root(proj)
    manifest["keep"] = "text"
    library.write_json_atomic(proj / "fari.json", manifest)

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["library"]["keep"] = "everything"

    # Without explicit flag, project fari.json keep="text" overrides settings keep="everything".
    res_proj = pipeline.speak("Project keep wins.", cfg, root=proj)
    assert res_proj.run_path is not None
    take_proj = library.Take.open_path(res_proj.run_path, root=proj)
    assert take_proj.keep == "text"
    assert take_proj.audio is None

    # Explicit flag overrides project fari.json.
    res_flag = pipeline.speak("Flag keep wins.", cfg, root=proj, keep="everything")
    assert res_flag.run_path is not None
    take_flag = library.Take.open_path(res_flag.run_path, root=proj)
    assert take_flag.keep == "everything"
    assert take_flag.audio is not None


# ---------------------------------------------------------------------------
# Frozen cast and lexicon + project cast.toml / lexicon.toml precedence
# ---------------------------------------------------------------------------


def test_take_freezes_cast_and_lexicon_with_project_precedence(tmp_path, monkeypatch):
    proj = tmp_path / "story-proj"
    library.init_root(proj)
    (proj / "cast.toml").write_text(
        '[cast."Mara".voices]\nkokoro = "bf_isabella"\n',
        encoding="utf-8",
    )
    (proj / "lexicon.toml").write_text(
        '[words]\nOakhaven = "OHK-hay-vuhn"\nFari = "FAH-ree"\n',
        encoding="utf-8",
    )

    seen_requests: list[adapters.SynthesisRequest] = []

    class CapturingKokoroAdapter(adapters.FixtureAdapter):
        def __init__(self) -> None:
            super().__init__("fixture:silence")
            self.route = "local:kokoro"

        @contextmanager
        def frames(self, request, cancel=None):
            seen_requests.append(request)
            yield iter([b"\x01\x00" * 2400])

    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: CapturingKokoroAdapter())
    monkeypatch.setattr(
        pipeline.casting,
        "available_roster",
        lambda spec, **kw: ["af_heart", "bf_emma", "bf_isabella", "am_adam"],
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")

    def fake_openrouter(text, model, timeout, **kwargs):
        return prep.PrepOutput(
            text=json.dumps(
                {
                    "brief": {
                        "kind": "fiction",
                        "register": "calm",
                        "narrator": "narrator",
                        "cast": [
                            {"name": "narrator", "voice_hint": ""},
                            {"name": "Mara", "voice_hint": "female"},
                            {"name": "Torin", "voice_hint": "male"},
                        ],
                        "lexicon": {
                            "Oakhaven": "OAK-wrong-prep",
                            "Torin": "TOR-in",
                        },
                    },
                    "segments": [
                        {"speaker": "Mara", "delivery": "", "kind": "dialogue", "text": "Oakhaven calls.", "cues": []},
                        {"speaker": "Torin", "delivery": "", "kind": "dialogue", "text": "Fari answers.", "cues": []},
                    ],
                }
            )
        )

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_openrouter)

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = "local:kokoro"
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "directed"
    cfg["prep"].update(enabled=True, backend="openrouter")
    # User settings pin both Mara and Torin; project cast.toml overrides Mara only.
    cfg["cast"] = {
        "Mara": {"voices": {"kokoro": "bf_emma"}},
        "Torin": {"voices": {"kokoro": "am_adam"}},
    }

    res = pipeline.speak("Oakhaven calls. Fari answers.", cfg, root=proj)
    assert res.run_path is not None
    take_doc = json.loads((res.run_path / "take.json").read_text(encoding="utf-8"))

    # Frozen cast: Mara used project pin (bf_isabella), Torin kept user pin (am_adam).
    assert take_doc["cast"]["Mara"] == {"family": "kokoro", "voice": "bf_isabella"}
    assert take_doc["cast"]["Torin"] == {"family": "kokoro", "voice": "am_adam"}

    # Frozen lexicon: project lexicon overrode Oakhaven, added Fari, kept Torin from brief.
    expected_words = {
        "Fari": "FAH-ree",
        "Oakhaven": "OHK-hay-vuhn",
        "Torin": "TOR-in",
    }
    assert take_doc["lexicon"]["words"] == expected_words
    assert take_doc["lexicon"]["digest"] == library.lexicon_digest(expected_words)
    assert take_doc["lexicon"]["digest"].startswith("sha256:")
    assert any(dict(req.lexicon) == expected_words for req in seen_requests)


# ---------------------------------------------------------------------------
# logs.keep = false
# ---------------------------------------------------------------------------


def test_logs_keep_false_suppresses_usage_and_telemetry(tmp_path):
    proj = tmp_path / "quiet-logs"
    library.init_root(proj)

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["library"]["keep"] = "everything"
    cfg["logs"]["keep"] = False

    res = pipeline.speak("No logs appended here.", cfg, root=proj)
    assert res.run_path is not None
    assert not usage.ledger_path().exists()
    assert not telemetry.telemetry_path().exists()

    # Even on preflight failure, logs.keep = false writes nothing.
    with pytest.raises(ValueError, match="no text to speak"):
        pipeline.speak("   ", cfg, root=proj)
    assert not usage.ledger_path().exists()
    assert not telemetry.telemetry_path().exists()


# ---------------------------------------------------------------------------
# SQLite index rebuild + CLI commands (readings, replay, library, doctor)
# ---------------------------------------------------------------------------


def test_index_rebuilds_after_deletion_bad_schema_and_corruption_and_cli_matches(tmp_path, monkeypatch, capsys):
    proj = tmp_path / "indexed-proj"
    library.init_root(proj)
    db_path = proj / "library.sqlite3"

    # Build two readings: first with 2 takes (older has audio, newer is text-only), second newer with audio.
    t1 = datetime(2026, 12, 19, 10, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 19, 10, 5, 0, tzinfo=UTC)
    t3 = datetime(2026, 12, 20, 10, 0, 0, tzinfo=UTC)

    r1 = library.create_reading(proj, kind="speak", source="text", title_text="First reading", source_text="First reading", created_at=t1)
    tk1a = library.create_take(
        r1,
        script_id=None,
        keep="everything",
        settings={},
        synthesizer={"route": "local:kokoro"},
        audio_meta={"format": "wav"},
        source="text",
        title_text="First reading",
        created_at=t1,
    )
    _write_wav(tk1a.artifact("audio", "audio.wav"), frames=b"\x05\x06" * 800)
    tk1a.phase("complete", audio_seconds=1.5)

    tk1b = library.create_take(
        r1,
        script_id=None,
        keep="text",
        settings={},
        synthesizer={"route": "local:kokoro"},
        audio_meta=None,
        source="text",
        title_text="First reading",
        created_at=t2,
    )
    tk1b.phase("complete", audio_seconds=1.5)

    r2 = library.create_reading(proj, kind="speak", source="text", title_text="Second reading", source_text="Second reading", created_at=t3)
    tk2 = library.create_take(
        r2,
        script_id=None,
        keep="everything",
        settings={},
        synthesizer={"route": "local:kokoro"},
        audio_meta={"format": "wav"},
        source="text",
        title_text="Second reading",
        created_at=t3,
    )
    _write_wav(tk2.artifact("audio", "audio.wav"), frames=b"\x07\x08" * 800)
    tk2.phase("complete", audio_seconds=2.5)

    # Confirm WAL mode.
    conn = sqlite3.connect(str(db_path))
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
    finally:
        conn.close()

    # 1. Delete library.sqlite3 -> auto-rebuilds transparently on next read.
    db_path.unlink()
    for suffix in ("-wal", "-shm"):
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)
    listed = library.list_readings(proj)
    assert [r["id"] for r in listed] == [r2.id, r1.id]
    assert listed[0]["take_count"] == 1
    assert listed[1]["take_count"] == 2
    assert db_path.is_file()

    # 2. Bad schema_version -> auto-rebuilds transparently.
    conn = sqlite3.connect(str(db_path))
    try:
        with conn:
            conn.execute("UPDATE meta SET schema_version = 999")
            conn.execute("DELETE FROM readings")
    finally:
        conn.close()
    listed_after_bad = library.list_readings(proj)
    assert [r["id"] for r in listed_after_bad] == [r2.id, r1.id]

    # 3. Corrupt database bytes -> auto-rebuilds transparently.
    db_path.write_bytes(b"NOT A SQLITE DATABASE AT ALL")
    info_after_corrupt = library.library_info(library.ResolvedRoot(proj, "flag"))
    assert info_after_corrupt["readings"] == 2
    assert info_after_corrupt["takes"] == 3
    assert info_after_corrupt["bytes"] > 0

    # 4. CLI: readings, library info, library reindex, replay (reading ID picks newest take with audio,
    #    random prefix resolves uniquely), and doctor reports resolved root + source.
    parser = cli.build_parser(tmp_path / "config.toml")
    cfg = copy.deepcopy(config.DEFAULTS)

    args_readings = parser.parse_args(["--root", str(proj), "readings", "--json", "--limit", "1"])
    assert args_readings.handler(args_readings, cfg) == 0
    r_json = json.loads(capsys.readouterr().out)["result"]
    assert len(r_json) == 1 and r_json[0]["id"] == r2.id

    args_info = parser.parse_args(["--root", str(proj), "library", "info", "--json"])
    assert args_info.handler(args_info, cfg) == 0
    info_json = json.loads(capsys.readouterr().out)["result"]
    assert info_json["readings"] == 2 and info_json["takes"] == 3 and info_json["source"] == "flag"

    args_reindex = parser.parse_args(["--root", str(proj), "library", "reindex", "--json"])
    assert args_reindex.handler(args_reindex, cfg) == 0
    reindex_json = json.loads(capsys.readouterr().out)["result"]
    assert reindex_json["readings"] == 2 and reindex_json["takes"] == 3

    # Replay by reading ID plays tk1a (the newest take of r1 that actually kept audio, skipping text-only tk1b).
    players: list[_RecordingPlayer] = []
    monkeypatch.setattr(cli.audio, "Player", lambda **kw: players.append(_RecordingPlayer(**kw)) or players[-1])
    cfg_replay = copy.deepcopy(cfg)
    cfg_replay["speech"]["window"] = False
    args_rep_r1 = parser.parse_args(["--root", str(proj), "replay", r1.id])
    assert args_rep_r1.handler(args_rep_r1, cfg_replay) == 0
    assert players[-1].received == b"\x05\x06" * 800

    # Replay by unique prefix of the random part (chars 10..18 of tk2's 26-char suffix).
    random_prefix = tk2.id.rsplit("_", 1)[1][10:18]
    args_rep_rand = parser.parse_args(["--root", str(proj), "replay", random_prefix])
    assert args_rep_rand.handler(args_rep_rand, cfg_replay) == 0
    assert players[-1].received == b"\x07\x08" * 800

    # Replay by path to reading directory also plays newest audio take.
    args_rep_path = parser.parse_args(["--root", str(proj), "replay", str(r1.path)])
    assert args_rep_path.handler(args_rep_path, cfg_replay) == 0
    assert players[-1].received == b"\x05\x06" * 800

    # Doctor prints resolved library root and how it was chosen.
    monkeypatch.setattr(cli.credentials, "inspect_configured_keys", lambda *a, **k: ([], [], []))
    args_doc = parser.parse_args(["--root", str(proj), "doctor"])
    args_doc.handler(args_doc, cfg)
    doc_out = capsys.readouterr().out
    assert f"library: {proj} (flag)" in doc_out


# ---------------------------------------------------------------------------
# Removed legacy commands and settings keys
# ---------------------------------------------------------------------------


def test_old_subcommands_and_settings_keys_are_rejected(tmp_path):
    parser = cli.build_parser(tmp_path / "config.toml")
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["runs"])
    assert exc.value.code == 2

    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text("[artifacts]\nretain = false\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown configuration section: artifacts"):
        config.load(bad_cfg)

    with pytest.raises(ValueError, match="unknown configuration section: artifacts"):
        config.set_setting("artifacts.retain", "false", path=tmp_path / "settings.toml")


# ---------------------------------------------------------------------------
# L10: readings JSON fields (has_audio, voice, speakers, timeline fallback) & overlay replay
# ---------------------------------------------------------------------------


def test_readings_json_recent_fields_and_timeline_fallback(tmp_path, capsys):
    proj = tmp_path / "recent-lib"
    library.init_root(proj)

    t1 = datetime(2026, 12, 18, 9, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 19, 10, 0, 0, tzinfo=UTC)
    t3 = datetime(2026, 12, 19, 14, 0, 0, tzinfo=UTC)
    t4 = datetime(2026, 12, 20, 3, 56, 0, tzinfo=UTC)

    # 1. Text-only reading (no audio file on any take) using OpenAI route, default 1 speaker.
    r_text = library.create_reading(
        proj,
        kind="speak",
        source="text",
        title_text="Workshop summary",
        source_text="Workshop summary body",
        created_at=t1,
    )
    tk_text = library.create_take(
        r_text,
        script_id=None,
        keep="text",
        settings={"speech": {"route": "openai:gpt-4o-mini-tts"}},
        synthesizer={"route": "openai:gpt-4o-mini-tts"},
        audio_meta=None,
        source="text",
        title_text="Workshop summary",
        created_at=t1,
    )
    tk_text.phase("complete")

    # 2. Migrated-style region reading: audio_seconds missing in manifest, timeline.jsonl present, no route.
    r_region = library.create_reading(
        proj,
        kind="region",
        source="region",
        title_text="Field checklist",
        source_text="Field checklist body",
        created_at=t2,
    )
    tk_region = library.create_take(
        r_region,
        script_id=None,
        keep="everything",
        settings={},
        synthesizer={"sample_rate": 24000},
        audio_meta={"format": "wav"},
        source="region",
        title_text="Field checklist",
        created_at=t2,
    )
    _write_wav(tk_region.artifact("audio", "audio.wav"), frames=b"\x01\x02" * 400)
    (tk_region.path / "timeline.jsonl").write_text(
        json.dumps({"start_sample": 0, "end_sample": 240000, "text": "Part one"}) + "\n"
        + json.dumps({"start_sample": 240000, "end_sample": 1152000, "text": "Part two"}) + "\n",
        encoding="utf-8",
    )
    tk_region.phase("complete")  # intentionally no audio_seconds in manifest

    # 3. Reading with older audio take + newer text-only take: has_audio is True, voice from newest take.
    r_mixed = library.create_reading(
        proj,
        kind="speak",
        source="text",
        title_text="Ferry schedule notes",
        source_text="Ferry schedule notes",
        created_at=t3,
    )
    tk_old = library.create_take(
        r_mixed,
        script_id=None,
        keep="everything",
        settings={"speech": {"route": "local:kokoro"}},
        synthesizer={"route": "local:kokoro"},
        audio_meta={"format": "wav"},
        source="text",
        title_text="Ferry schedule notes",
        created_at=t3,
    )
    _write_wav(tk_old.artifact("audio", "audio.wav"), frames=b"\x03\x04" * 400)
    tk_old.phase("complete", audio_seconds=12.5)
    tk_new = library.create_take(
        r_mixed,
        script_id=None,
        keep="text",
        settings={"speech": {"route": "openrouter:gemini-3.8-flash-lite-tts"}},
        synthesizer={"route": "openrouter:gemini-3.8-flash-lite-tts"},
        audio_meta=None,
        source="text",
        title_text="Ferry schedule notes",
        created_at=t3.replace(minute=5),
    )
    tk_new.phase("complete", audio_seconds=14.0)

    # 4. Multi-speaker Gemini Flash reading with frozen cast of 3 speakers and audio file.
    r_multi = library.create_reading(
        proj,
        kind="speak",
        source="text",
        title_text="Harbour weather bulletin",
        source_text="Harbour weather bulletin",
        created_at=t4,
    )
    tk_multi = library.create_take(
        r_multi,
        script_id=None,
        keep="everything",
        settings={"speech": {"route": "gemini:gemini-3.8-flash-tts"}},
        synthesizer={"route": "gemini:gemini-3.8-flash-tts", "sample_rate": 24000},
        audio_meta={"format": "wav"},
        source="text",
        title_text="Harbour weather bulletin",
        cast={
            "Narrator": {"family": "gemini", "voice": "Kore"},
            "Mara": {"family": "gemini", "voice": "Aoede"},
            "Torin": {"family": "gemini", "voice": "Puck"},
        },
        created_at=t4,
    )
    _write_wav(tk_multi.artifact("audio", "audio.wav"), frames=b"\x05\x06" * 400)
    tk_multi.phase("complete", audio_seconds=339.0)

    parser = cli.build_parser(tmp_path / "config.toml")
    cfg = copy.deepcopy(config.DEFAULTS)
    args = parser.parse_args(["--root", str(proj), "readings", "--json", "--limit", "5"])
    assert args.handler(args, cfg) == 0
    rows = json.loads(capsys.readouterr().out)["result"]
    assert [r["id"] for r in rows] == [r_multi.id, r_mixed.id, r_region.id, r_text.id]

    assert rows[0]["has_audio"] is True
    assert rows[0]["voice"] == "Gemini Flash"
    assert rows[0]["speakers"] == 3
    assert rows[0]["audio_seconds"] == pytest.approx(339.0)

    assert rows[1]["has_audio"] is True
    assert rows[1]["voice"] == "Gemini Flash Lite"
    assert rows[1]["speakers"] == 1
    assert rows[1]["audio_seconds"] == pytest.approx(14.0)

    assert rows[2]["has_audio"] is True
    assert rows[2]["kind"] == "region"
    assert rows[2]["voice"] == ""
    assert rows[2]["speakers"] == 1
    assert rows[2]["audio_seconds"] == pytest.approx(48.0)  # 1152000 / 24000 from timeline.jsonl

    assert rows[3]["has_audio"] is False
    assert rows[3]["voice"] == "OpenAI"
    assert rows[3]["speakers"] == 1
    assert rows[3]["audio_seconds"] is None


def test_replay_overlay_fd_plumbing_streams_pcm_and_status(tmp_path):
    proj = tmp_path / "replay-fd-lib"
    library.init_root(proj)
    t1 = datetime(2026, 12, 20, 8, 0, 0, tzinfo=UTC)
    r1 = library.create_reading(
        proj,
        kind="speak",
        source="text",
        title_text="Harbour bulletin",
        source_text="Harbour bulletin text.",
        created_at=t1,
    )
    tk = library.create_take(
        r1,
        script_id=None,
        keep="everything",
        settings={"speech": {"route": "local:kokoro"}},
        synthesizer={"route": "local:kokoro", "sample_rate": 24000},
        audio_meta={"format": "wav"},
        source="text",
        title_text="Harbour bulletin",
        created_at=t1,
    )
    pcm_payload = b"\x01\x02" * 600
    _write_wav(tk.artifact("audio", "audio.wav"), frames=pcm_payload)
    (tk.path / "speech.txt").write_text("Harbour bulletin text.\n", encoding="utf-8")
    tk.phase("complete", audio_seconds=0.025)

    st_r, st_w = os.pipe()
    pcm_r, pcm_w = os.pipe()
    try:
        parser = cli.build_parser(tmp_path / "config.toml")
        cfg = copy.deepcopy(config.DEFAULTS)
        args = parser.parse_args(
            ["--root", str(proj), "replay", r1.id, "--status-fd", str(st_w), "--pcm-fd", str(pcm_w)]
        )
        emitter = cli.status_mod.StatusEmitter.from_fd(st_w)
        args._status_emitter = emitter
        try:
            rc = args.handler(args, cfg)
        finally:
            emitter.close()
        assert rc == 0

        status_raw = os.read(st_r, 65536).decode("utf-8")
        events = [json.loads(line) for line in status_raw.splitlines() if line.strip()]
        kinds = [ev["event"] for ev in events]
        assert "accepted" in kinds
        assert "text" in kinds
        assert "first_audio" in kinds
        assert "playing" in kinds
        assert "complete" in kinds
        text_ev = next(ev for ev in events if ev["event"] == "text")
        assert text_ev["title"] == "Harbour bulletin"
        assert "Harbour bulletin text." in text_ev["text"]

        pcm_bytes = b""
        while True:
            chunk = os.read(pcm_r, 65536)
            if not chunk:
                break
            pcm_bytes += chunk
        assert pcm_bytes.startswith(b"FARIPCM1")
        assert pcm_payload in pcm_bytes
    finally:
        for fd in (st_r, pcm_r):
            try:
                os.close(fd)
            except OSError:
                pass
