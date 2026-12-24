"""Phase 1d published playback contracts and IPC lifecycle tests."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import pytest

from fari import adapters, api, audio, catalog, cli, config, pipeline, playback


def test_framed_pcm_header_and_44100_opus_resampling():
    hdr = playback.encode_pcm_header(sample_rate=44100, channels=1, sample_width=2, flags=0)
    rate, ch, width, flags = playback.decode_pcm_header(hdr)
    assert (rate, ch, width, flags) == (44100, 1, 2, 0)
    assert playback.opus_safe_rate(44100) == 48000
    assert playback.opus_safe_rate(24000) == 24000

    # 0.1s at 44100 Hz -> 0.1s at 48000 Hz (4800 samples = 9600 bytes).
    src_pcm = b"\x10\x01" * 4410
    resampled = playback.resample_s16le_mono(src_pcm, 44100, 48000)
    assert len(resampled) == 9600


def test_mpv_fallback_args_include_isolated_config_cache_keep_open_and_ipc(monkeypatch, tmp_path):
    monkeypatch.setattr(audio.shutil, "which", lambda name: "/usr/bin/mpv" if name == "mpv" else None)
    sock = tmp_path / "mpv.sock"
    cmd_gui = audio.default_player(True, None, 1.25, sample_rate=24000, linger=600.0, ipc_socket=sock)
    assert any(a.startswith("--config-dir=") and a.endswith("/fari/mpv") for a in cmd_gui)
    assert "--cache=yes" in cmd_gui
    assert "--demuxer-max-bytes=256MiB" in cmd_gui
    assert "--demuxer-max-back-bytes=256MiB" in cmd_gui
    assert "--keep-open=yes" in cmd_gui
    assert f"--input-ipc-server={sock}" in cmd_gui

    cmd_headless = audio.default_player(False, None, 1.0, sample_rate=24000, linger=600.0, ipc_socket=sock)
    assert "--keep-open=no" in cmd_headless

    cmd_nolinger = audio.default_player(True, None, 1.0, sample_rate=24000, linger=0.0, ipc_socket=sock)
    assert "--keep-open=no" in cmd_nolinger


def _start_mock_mpv_ipc(sock_path: Path):
    """Run a tiny Unix-socket JSON-IPC server mimicking mpv properties and commands."""
    state = {
        "pause": False,
        "speed": 1.0,
        "time-pos": 12.5,
        "eof-reached": False,
        "seekable-ranges": [{"start": 0.0, "end": 30.0}],
        "quit": False,
    }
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
                cmd = req.get("command", [])
                resp: dict[str, object] = {"error": "success"}
                if cmd[0] == "get_property":
                    resp["data"] = state.get(cmd[1])
                elif cmd[0] == "set_property":
                    state[cmd[1]] = cmd[2]
                elif cmd[0] == "cycle" and cmd[1] == "pause":
                    state["pause"] = not bool(state["pause"])
                elif cmd[0] == "seek":
                    state["time-pos"] = max(0.0, min(30.0, float(cmd[1])))
                elif cmd[0] == "quit":
                    state["quit"] = True
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return state, stop_ev, srv, t


def test_mpv_ipc_eight_verbs_seek_clamping_and_session_preemption(runtime):
    sock = runtime / "mock-mpv.sock"
    state, stop_ev, srv, t = _start_mock_mpv_ipc(sock)
    try:
        playback.write_session(
            {
                "pid": os.getpid(),
                "player_kind": "mpv",
                "route": "local:kokoro",
                "setup": "",
                "run_path": None,
                "sample_rate": 24000,
                "control_socket": str(sock),
                "timeline_path": None,
                "linger_seconds": 600.0,
            }
        )
        assert playback.control_active_session("pause")["paused"] is True
        assert playback.control_active_session("resume")["paused"] is False
        assert playback.control_active_session("toggle")["paused"] is True
        assert playback.control_active_session("speed", "1.4")["speed"] == pytest.approx(1.4)

        # Seeking past seekable-ranges clamps cleanly and returns post-seek time-pos.
        s_over = playback.control_active_session("seek", "999")
        assert s_over["time_pos"] == pytest.approx(30.0)
        s_rel = playback.control_active_session("seek", "-10")
        assert s_rel["time_pos"] == pytest.approx(20.0)

        rep = playback.control_active_session("replay")
        assert rep["time_pos"] == pytest.approx(0.0)
        assert rep["paused"] is False

        st = playback.control_active_session("status")
        assert st["speed"] == pytest.approx(1.4)
        assert st["eof_reached"] is False

        # Preemption sends stop over IPC and clears session.json.
        assert playback.control_active_session("stop")["stopped"] is True
        assert state["quit"] is True
    finally:
        stop_ev.set()
        srv.close()
        t.join(timeout=1.0)
        playback.clear_session()


def test_wait_returns_on_ipc_eof_while_lingering_window_stays_open(runtime, monkeypatch):
    sock = runtime / "linger-mpv.sock"
    state, stop_ev, srv, t = _start_mock_mpv_ipc(sock)
    watchdogs: list[tuple[int, float]] = []
    monkeypatch.setattr(playback, "spawn_linger_watchdog", lambda pid, secs, s: watchdogs.append((pid, secs)))

    # Spawn a long-lived dummy process representing a lingering --keep-open=yes mpv window.
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdin=subprocess.PIPE)
    try:
        player = object.__new__(audio.Player)
        player.process = proc
        player.player_kind = "mpv"
        player.should_linger = True
        player.linger = 600.0
        player.control_socket = sock
        player.stopped = False

        def set_eof_soon():
            time.sleep(0.15)
            state["eof-reached"] = True

        threading.Thread(target=set_eof_soon, daemon=True).start()
        t0 = time.monotonic()
        rc = player.wait()
        elapsed = time.monotonic() - t0
        assert rc == 0
        assert elapsed < 2.0
        # The window process is still alive (lingering) and a 600s watchdog was armed.
        assert proc.poll() is None
        assert watchdogs == [(proc.pid, 600.0)]
    finally:
        proc.terminate()
        proc.wait(timeout=2.0)
        stop_ev.set()
        srv.close()
        t.join(timeout=1.0)


def test_playhead_horizon_pauses_cloud_synthesis_until_playhead_advances(monkeypatch):
    spec = catalog.RouteSpec(
        route="openrouter:horizon-test",
        adapter="openai_speech",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="horizon/test",
        price_unit="per_char",
        standard_price=0.00001,
        price_observed_on=date(2026, 12, 18),
        chunk_chars=60,
        first_chunk_chars=60,
        chars_per_second=15.0,
        privacy=catalog.PrivacyClaims("none", "zero", date(2026, 12, 18)),
    )
    chunk_times: list[float] = []

    class HorizonAdapter:
        route = spec.route
        sample_rate = 24000
        source = "cloud:openrouter"
        use_daemon = False
        last_cost_usd = 0.0005

        def __init__(self):
            self.spec = spec

        def identity(self):
            return {"engine": "openai_speech", "model": spec.model, "voice": "alloy", "sample_rate": 24000}

        def privacy_claims(self):
            return {"training": "none", "retention": "zero"}

        def declared_tier(self):
            return "paid"

        def cost_basis(self):
            return "metered"

        def render_params(self):
            return {}

        def ping(self):
            return True

        @contextmanager
        def frames(self, req, cancel=None):
            chunk_times.append(time.monotonic())
            if len(chunk_times) == 1:
                threading.Thread(target=advance_playhead, daemon=True).start()
            # 2.0s of audio per chunk
            yield iter([b"\x01\x00" * (24000 * 2)])

    playhead = {"pos": 0.0}

    class FakeHorizonPlayer:
        stopped = False

        def write(self, chunk):
            pass

        def close(self):
            pass

        def wait(self):
            return 0

        def playhead_seconds(self):
            return playhead["pos"]

    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: HorizonAdapter())
    monkeypatch.setattr(pipeline.audio, "Player", lambda **kw: FakeHorizonPlayer())

    def advance_playhead():
        time.sleep(0.25)
        playhead["pos"] = 10.0

    cfg = api.default_config()
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = True
    cfg["speech"]["horizon_seconds"] = 1.0  # pauses after chunk 1 (2.0s > 1.0s ahead of playhead=0)
    text = "\n\n".join(
        f"Paragraph {i} contains enough words to produce a separate cloud chunk cleanly." for i in range(2)
    )
    pipeline.speak(text, cfg, today=date(2026, 12, 18), route_catalog={spec.route: spec})
    assert len(chunk_times) == 2
    assert (chunk_times[1] - chunk_times[0]) >= 0.18


def test_cli_control_and_linger_options_parse_and_default_linger_is_600(tmp_path):
    assert config.DEFAULTS["speech"]["linger"] == "600"
    cfg = api.default_config()
    p = cli.build_parser(tmp_path / "config.toml", cfg)
    assert p.parse_args(["control", "pause"]).verb == "pause"
    assert p.parse_args(["control", "seek", "+10"]).arg == "+10"
    a = p.parse_args(["speak", "--linger", "never", "--player", "mpv", "hi"])
    assert a.linger == "never"
    assert a.player == "mpv"
