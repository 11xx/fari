"""Tests for S1: status channel, telemetry redaction & rotation, fari logs, HTTP errors, and supervised overlay."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from fari import api, cli, pipeline, playback, policy, status, telemetry
from fari.adapters.http_transport import HttpRequestError, classify_error, format_http_error


def _read_ndjson_from_fd(fd: int) -> list[dict[str, Any]]:
    chunks: list[bytes] = []
    while True:
        data = os.read(fd, 4096)
        if not data:
            break
        chunks.append(data)
    text = b"".join(chunks).decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _ipc_send(sock_path: Path, payload: dict[str, Any], timeout: float = 1.5) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(str(sock_path))
        conn.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf.decode("utf-8").splitlines()[0])


def test_status_channel_and_pcm_fd_on_fixture_tone(tmp_path):
    status_r, status_w = os.pipe()
    pcm_r, pcm_w = os.pipe()
    os.set_inheritable(status_w, True)
    os.set_inheritable(pcm_w, True)

    env = {
        **os.environ,
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "fari",
            "speak",
            "--route",
            "fixture:tone",
            "--prep",
            "none",
            "--surface",
            "overlay",
            "--status-fd",
            str(status_w),
            "--pcm-fd",
            str(pcm_w),
            "hello fixture tone",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(status_w, pcm_w),
        env=env,
    )
    os.close(status_w)
    os.close(pcm_w)

    pcm_chunks: list[bytes] = []
    while True:
        chunk = os.read(pcm_r, 8192)
        if not chunk:
            break
        pcm_chunks.append(chunk)
    os.close(pcm_r)

    events = _read_ndjson_from_fd(status_r)
    os.close(status_r)
    stdout, stderr = proc.communicate(timeout=15)

    assert proc.returncode == 0, stderr.decode("utf-8", errors="replace")
    assert stdout.strip()  # run path printed normally

    names = [ev["event"] for ev in events if ev["event"] != "text"]
    assert names == ["accepted", "synthesizing", "first_audio", "playing", "complete"]
    texts = [ev for ev in events if ev["event"] == "text"]
    assert [ev["text"] for ev in texts] == ["hello fixture tone"]
    assert texts[0]["index"] == 1 and texts[0]["start_sample"] == 0
    assert texts[0]["sample_rate"] > 0
    assert texts[0].get("title") is None
    assert all(ev["schema"] == status.STATUS_SCHEMA for ev in events)
    assert events[0]["route"] == "fixture:tone"
    assert events[0]["surface"] == "overlay"
    assert events[-1]["audio_seconds"] > 0

    raw_pcm = b"".join(pcm_chunks)
    rate, ch, width, flags = playback.decode_pcm_header(raw_pcm[:20])
    assert rate == 24000 and ch == 1 and width == 2 and flags == 0
    assert raw_pcm.endswith(playback.encode_pcm_eof())

    # Telemetry recorded cleanly with zero user text.
    tfile = tmp_path / "state" / "fari" / "telemetry.jsonl"
    raw_telemetry = tfile.read_text(encoding="utf-8")
    assert "hello fixture tone" not in raw_telemetry
    records = telemetry.read_events(path=tfile)
    assert len(records) == 1
    rec = records[0]
    assert rec["surface"] == "overlay"
    assert rec["route"] == "fixture:tone"
    assert rec["prep_backend"] == "none"
    assert rec["outcome"] == "complete"
    assert rec["exit_code"] == 0
    assert rec["run_id"] is not None
    assert rec["stage_timings"]["first_audio_seconds"] is not None
    assert rec["stage_timings"]["total_seconds"] is not None


def test_cli_output_unchanged_without_status_channel(tmp_path):
    env = {
        **os.environ,
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "fari",
            "speak",
            "--route",
            "fixture:silence",
            "--no-play",
            "quiet check",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stderr == ""
    run_path = Path(proc.stdout.strip())
    assert run_path.is_dir()
    assert (run_path / "take.json").is_file()


def test_preflight_policy_refusal_emits_status_and_telemetry(tmp_path):
    status_r, status_w = os.pipe()
    pcm_r, pcm_w = os.pipe()
    os.set_inheritable(status_w, True)
    os.set_inheritable(pcm_w, True)

    env = {
        **os.environ,
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
    }
    secret_phrase = "CONFIDENTIAL_REFUSAL_SAMPLE_42"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "fari",
            "speak",
            "--prep",
            "antigravity",
            "--route",
            "fixture:silence",
            "--surface",
            "overlay",
            "--status-fd",
            str(status_w),
            "--pcm-fd",
            str(pcm_w),
            secret_phrase,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(status_w, pcm_w),
        env=env,
    )
    os.close(status_w)
    os.close(pcm_w)

    pcm_data = os.read(pcm_r, 4096)
    os.close(pcm_r)
    events = _read_ndjson_from_fd(status_r)
    os.close(status_r)
    stdout, stderr = proc.communicate(timeout=15)

    assert proc.returncode == 2
    assert stdout == b""
    assert pcm_data == b""
    assert "subscription CLI" in stderr.decode("utf-8")

    assert len(events) == 1
    assert events[0]["event"] == "refused"
    assert events[0]["error_class"] == "PolicyError"
    assert "--allow-subscription-prep" in events[0]["reason"]
    assert secret_phrase not in json.dumps(events)

    # Preflight refusal is recorded in telemetry.jsonl and shown in `fari logs --failures`.
    tfile = tmp_path / "state" / "fari" / "telemetry.jsonl"
    raw = tfile.read_text(encoding="utf-8")
    assert secret_phrase not in raw
    entries = telemetry.read_events(path=tfile)
    assert len(entries) == 1
    assert entries[0]["outcome"] == "refused"
    assert entries[0]["surface"] == "overlay"
    assert entries[0]["prep_backend"] == "antigravity"
    assert entries[0]["error_class"] == "PolicyError"
    assert entries[0]["exit_code"] == 2
    assert "--allow-subscription-prep" in entries[0]["error_message"]

    logs_proc = subprocess.run(
        [sys.executable, "-m", "fari", "logs", "--failures"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert logs_proc.returncode == 0
    assert "refused" in logs_proc.stdout
    assert "PolicyError" in logs_proc.stdout
    assert "--allow-subscription-prep" in logs_proc.stdout


def test_status_channel_emits_prepping_event(monkeypatch):
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["library"]["keep"] = "nothing"
    cfg["prep"]["enabled"] = True
    cfg["prep"]["backend"] = "groq"
    cfg["routing"]["zdr"] = False

    monkeypatch.setattr(
        pipeline,
        "_check_prep_policies",
        lambda *_a, **_k: {},
    )

    from fari import prep as prep_mod

    class _FakePrepared:
        def __iter__(self):
            yield prep_mod.Preparation(
                text="cleaned text",
                requested_backend="groq",
                applied_backend="groq",
                model="test-model",
                accepted=True,
                title="A tidy title",
            )

        def close(self):
            return None

    monkeypatch.setattr(pipeline, "_prepared", lambda *_a, **_k: _FakePrepared())

    captured: list[dict[str, Any]] = []
    emitter = status.StatusEmitter(sink=captured.append)
    pipeline.speak("raw text", cfg, status=emitter, surface="cli")

    names = [ev["event"] for ev in captured if ev["event"] != "text"]
    assert names == ["accepted", "prepping", "synthesizing", "first_audio", "complete"]
    assert captured[1]["prep_backend"] == "groq"
    texts = [ev for ev in captured if ev["event"] == "text"]
    assert len(texts) == 1
    assert texts[0]["text"] == "cleaned text"
    assert texts[0]["title"] == "A tidy title"


def test_http_error_one_line_and_debug_traceback(monkeypatch, capsys, tmp_path):
    err = classify_error(
        400,
        json.dumps(
            {
                "error": {
                    "message": "Provider returned error\nwith extra line",
                    "metadata": {"raw": '{"error":{"message":"voice bf_emma is not supported"}}'},
                }
            }
        ).encode("utf-8"),
        {},
    )
    assert isinstance(err, HttpRequestError)
    err.route = "openrouter:gemini-3.8-flash-lite-tts"
    formatted = format_http_error(err)
    assert "\n" not in formatted
    assert "openrouter:gemini-3.8-flash-lite-tts" in formatted
    assert "HTTP 400" in formatted
    assert "voice bf_emma is not supported" in formatted

    def _boom(*_a, **_k):
        http_err = HttpRequestError(
            400,
            "HTTP 400: invalid voice bf_emma\nfor route",
            route="openrouter:qwen3-tts",
        )
        pipeline._safe_record_telemetry(
            surface="cli",
            route="openrouter:qwen3-tts",
            prep_backend="none",
            outcome="failed",
            exit_code=1,
            error_class="HttpRequestError",
            error_message=format_http_error(http_err),
        )
        setattr(http_err, "_fari_telemetry_recorded", True)
        raise http_err

    monkeypatch.setattr(pipeline, "speak", _boom)

    # Without --debug: single line naming route and provider reason, no traceback.
    monkeypatch.setattr(
        sys,
        "argv",
        ["fari", "speak", "--route", "openrouter:qwen3-tts", "--no-play", "hello"],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 4
    out_err = capsys.readouterr()
    assert out_err.out == ""
    lines = [ln for ln in out_err.err.splitlines() if ln.strip()]
    assert len(lines) == 1
    assert "openrouter:qwen3-tts" in lines[0]
    assert "HTTP 400" in lines[0]
    assert "invalid voice bf_emma" in lines[0]
    assert "Traceback" not in out_err.err

    # With --debug (after subcommand or before): traceback is printed.
    monkeypatch.setattr(
        sys,
        "argv",
        ["fari", "--debug", "speak", "--route", "openrouter:qwen3-tts", "--no-play", "hello"],
    )
    with pytest.raises(SystemExit) as exc_dbg:
        cli.main()
    assert exc_dbg.value.code == 4
    dbg_err = capsys.readouterr().err
    assert "Traceback (most recent call last):" in dbg_err
    assert "HttpRequestError" in dbg_err


def test_telemetry_redaction_strips_secrets_and_never_logs_user_text(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-env-secret-token-987654321")
    secret_msg = (
        "auth failed with Bearer sk-or-v1-supersecret99999 and "
        "x-goog-api-key: AIzaSySecretKey123456789012345 and "
        "api_key=rawsecret12345 and gsk_groqsecret987654321 and "
        "or-env-secret-token-987654321"
    )
    tpath = tmp_path / "telemetry.jsonl"
    telemetry.record(
        telemetry.TelemetryEvent(
            surface="cli",
            route="openrouter:kokoro-82m",
            prep_backend="groq",
            outcome="failed",
            exit_code=1,
            error_class="HttpRequestError",
            error_message=secret_msg,
        ),
        path=tpath,
        extra_secrets=("custom-token-xyz789",),
    )
    raw = tpath.read_text(encoding="utf-8")
    for leaked in (
        "sk-or-v1-supersecret99999",
        "AIzaSySecretKey123456789012345",
        "rawsecret12345",
        "gsk_groqsecret987654321",
        "or-env-secret-token-987654321",
    ):
        assert leaked not in raw
    assert "[REDACTED]" in raw

    # Status emitter applies the exact same redaction.
    seen: list[dict[str, Any]] = []
    emitter = status.StatusEmitter(sink=seen.append)
    emitter.emit("failed", error_class="HttpRequestError", message=secret_msg)
    dumped = json.dumps(seen)
    assert "sk-or-v1-supersecret99999" not in dumped
    assert "AIzaSySecretKey123456789012345" not in dumped
    assert "[REDACTED]" in dumped


def test_telemetry_size_bounded_rotation_and_chronological_read(tmp_path):
    tpath = tmp_path / "telemetry.jsonl"
    base = datetime(2026, 12, 18, 12, 0, 0, tzinfo=UTC)
    for i in range(12):
        telemetry.record(
            telemetry.TelemetryEvent(
                surface="cli",
                route=f"fixture:route-{i}",
                prep_backend="none",
                outcome="complete" if i % 2 == 0 else "failed",
                exit_code=0 if i % 2 == 0 else 1,
                run_id=f"run-{i:02d}",
                error_class=None if i % 2 == 0 else "HttpRequestError",
                error_message=None if i % 2 == 0 else f"HTTP 500 error #{i}",
                timestamp=(base + timedelta(minutes=i)).isoformat(),
            ),
            path=tpath,
            max_bytes=450,
            max_backups=2,
        )

    assert tpath.is_file()
    assert tpath.with_name("telemetry.jsonl.1").is_file()
    assert tpath.with_name("telemetry.jsonl.2").is_file()
    assert not tpath.with_name("telemetry.jsonl.3").exists()

    events = telemetry.read_events(path=tpath, max_backups=2)
    assert len(events) >= 3
    run_ids = [ev["run_id"] for ev in events]
    assert run_ids == sorted(run_ids)
    assert run_ids[-1] == "run-11"


def test_fari_logs_since_failures_and_json_cli(tmp_path, capsys):
    now = datetime.now(UTC)
    old_ts = (now - timedelta(hours=3)).isoformat()
    mid_ts = (now - timedelta(minutes=15)).isoformat()
    new_ts = (now - timedelta(seconds=30)).isoformat()

    for ev in (
        telemetry.TelemetryEvent(
            surface="cli",
            route="fixture:silence",
            prep_backend="none",
            outcome="complete",
            exit_code=0,
            run_id="old-ok",
            stage_timings={"first_audio_seconds": 0.1, "total_seconds": 0.3},
            timestamp=old_ts,
        ),
        telemetry.TelemetryEvent(
            surface="overlay",
            route="local:kokoro",
            prep_backend="antigravity",
            outcome="refused",
            exit_code=2,
            error_class="PolicyError",
            error_message="subscription CLI requires --allow-subscription-prep",
            timestamp=mid_ts,
        ),
        telemetry.TelemetryEvent(
            surface="region",
            route="openrouter:qwen3-tts",
            prep_backend="none",
            outcome="failed",
            exit_code=1,
            error_class="HttpRequestError",
            error_message="openrouter:qwen3-tts: HTTP 400: bad voice",
            timestamp=new_ts,
        ),
    ):
        telemetry.record(ev)

    assert telemetry.parse_duration("1h30m") == 5400.0
    assert telemetry.parse_duration("45s") == 45.0
    with pytest.raises(ValueError):
        telemetry.parse_duration("bogus")

    cfg = api.default_config()
    parser = cli.build_parser(tmp_path / "config.toml", cfg)

    args_json = parser.parse_args(["logs", "--since", "1h", "--failures", "--json"])
    assert args_json.handler(args_json, cfg) == 0
    parsed = json.loads(capsys.readouterr().out)["result"]
    assert [row["outcome"] for row in parsed] == ["refused", "failed"]
    assert [row["surface"] for row in parsed] == ["overlay", "region"]

    args_human = parser.parse_args(["logs", "--since", "5m"])
    assert args_human.handler(args_human, cfg) == 0
    out = capsys.readouterr().out
    assert "openrouter:qwen3-tts" in out
    assert "HttpRequestError" in out
    assert "old-ok" not in out


def test_supervised_fari_ui_fixture_and_refusal_roundtrip(runtime, tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    fari_ui = repo_root / "gui" / "build" / "fari-ui"
    if not (fari_ui.is_file() and os.access(fari_ui, os.X_OK)):
        pytest.skip("gui/build/fari-ui not built")

    # Small wrapper binary so fari-ui spawns this worktree's fari module.
    wrapper = tmp_path / "fari-wrapper"
    wrapper.write_text(
        f"#!/bin/sh\nexec {sys.executable} -m fari \"$@\"\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)

    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(
        json.dumps(
            {
                "default_route": "fixture:tone",
                "default_prep": "none",
                "prep_on_backend": "antigravity",
                "items": [
                    {
                        "kind": "route",
                        "id": "fixture:tone",
                        "label": "fixture:tone",
                        "route": "fixture:tone",
                        "badge": "local",
                        "price_per_1k": 0.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    sock_path = runtime / "s1-ui.sock"
    env = {
        **os.environ,
        "FARI_BIN": str(wrapper),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "PYTHONPATH": str(repo_root / "src"),
    }
    proc = subprocess.Popen(
        [
            str(fari_ui),
            "--mode",
            "open",
            "--no-window",
            "--audio-device",
            "null",
            "--linger",
            "30",
            "--control-socket",
            str(sock_path),
            "--catalog-json",
            str(cat_path),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        deadline = time.monotonic() + 5.0
        st: dict[str, Any] = {}
        while time.monotonic() < deadline:
            try:
                st = _ipc_send(sock_path, {"verb": "status"})
                break
            except OSError:
                time.sleep(0.05)
        assert st.get("mode") == "compose"

        # 1. Speak on fixture:tone -> morphs to playback pill, plays in same process.
        resp = _ipc_send(sock_path, {"verb": "speak", "text": "hello supervised pill"})
        assert resp["mode"] == "playback"
        assert resp["job_state"] in {"loading", "playing"}

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st = _ipc_send(sock_path, {"verb": "status"})
            if st.get("job_state") == "playing" and st.get("has_audio") is True and st.get("job_running") is False:
                break
            time.sleep(0.05)
        assert st["job_state"] == "playing"
        assert st["job_running"] is False
        assert st["has_audio"] is True
        assert st["buffered_seconds"] > 0.0

        # 2. Switch prep to antigravity without opt-in -> inline refusal with Back restoring compose text.
        _ipc_send(sock_path, {"verb": "open", "prep": "antigravity"})
        refuse_text = "refuse me cleanly"
        resp2 = _ipc_send(sock_path, {"verb": "speak", "text": refuse_text})
        assert resp2["mode"] == "playback"

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st = _ipc_send(sock_path, {"verb": "status"})
            if st.get("job_state") == "refused":
                break
            time.sleep(0.05)
        assert st["job_state"] == "refused"
        assert st["job_error_class"] == "PolicyError"
        assert "--allow-subscription-prep" in st["job_error"]
        assert st["compose_len"] == len(refuse_text)

        # Back restores Compose with exact original compose text still intact.
        back_resp = _ipc_send(sock_path, {"verb": "back"})
        assert back_resp["mode"] == "compose"
        assert back_resp["compose_len"] == len(refuse_text)

        # Telemetry contains both the complete fixture run and the refused overlay run.
        entries = telemetry.read_events(path=tmp_path / "state" / "fari" / "telemetry.jsonl")
        assert [e["outcome"] for e in entries] == ["complete", "refused"]
        assert all(e["surface"] == "overlay" for e in entries)
        assert refuse_text not in (tmp_path / "state" / "fari" / "telemetry.jsonl").read_text(encoding="utf-8")

        _ipc_send(sock_path, {"verb": "stop"})
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=3)


def test_standalone_fari_ui_player_receives_spoken_text_and_title(runtime, tmp_path, monkeypatch):
    import threading
    from fari import config as configlib
    from fari import playback as playback_mod

    repo_root = Path(__file__).resolve().parents[1]
    fari_ui = repo_root / "gui" / "build" / "fari-ui"
    if not (fari_ui.is_file() and os.access(fari_ui, os.X_OK)):
        pytest.skip("gui/build/fari-ui not built")

    monkeypatch.setenv("FARI_UI_BIN", str(fari_ui))
    monkeypatch.setenv("FARI_UI_AUDIO_DEVICE", "null")
    monkeypatch.setenv("FARI_DAEMON_ENABLED", "0")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    cfg, _ = configlib.load(tmp_path / "config.toml")
    configlib.merge(cfg, "prep", {"enabled": False, "backend": "none"})
    configlib.merge(cfg, "speech", {"route": "fixture:tone", "player": "fari-ui", "window": False, "linger": 30})
    configlib.merge(cfg, "library", {"keep": "nothing"})
    sample_text = "Standalone player receives spoken text and title over status pipe."
    errors: list[BaseException] = []

    def _run() -> None:
        try:
            pipeline.speak(sample_text, cfg, source="region-single", surface="region")
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    sock_path: Path | None = None
    st: dict[str, Any] = {}
    deadline = time.monotonic() + 10.0
    try:
        while time.monotonic() < deadline:
            session = playback_mod.read_session()
            if session and session.get("control_socket"):
                sock_path = Path(str(session["control_socket"]))
                try:
                    st = _ipc_send(sock_path, {"verb": "status"})
                    if st.get("spoken_chars", 0) >= len(sample_text) and st.get("has_audio") is True:
                        break
                except OSError:
                    pass
            time.sleep(0.05)
        assert not errors, f"pipeline.speak raised: {errors!r}"
        assert st.get("ok") is True
        assert st.get("spoken_chars") == len(sample_text)
        assert st.get("title") != "Reading aloud"
        assert st.get("title", "").startswith("Standalone player receives")
    finally:
        if sock_path is not None:
            try:
                _ipc_send(sock_path, {"verb": "stop"})
            except OSError:
                pass
        thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert not errors
