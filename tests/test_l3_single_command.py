"""Acceptance tests for L3: single command, lifecycle, and internal fari-ui."""

from __future__ import annotations

import json
import os
import pty
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import pytest

from fari import api, cli, playback, protocol

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_stub_overlay(directory: Path) -> tuple[Path, Path, Path]:
    """Create an executable stub fari-ui script that logs argv/IPC and serves a control socket."""
    script = directory / "stub-fari-ui"
    argv_log = directory / "argv.jsonl"
    ipc_log = directory / "ipc.jsonl"
    script.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json
            import os
            import signal
            import socket
            import sys
            from pathlib import Path

            argv_log = Path({str(argv_log)!r})
            ipc_log = Path({str(ipc_log)!r})
            args = sys.argv[1:]
            with argv_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(args) + "\\n")

            sock_path = None
            mode = "compose"
            i = 0
            while i < len(args):
                if args[i] == "--control-socket" and i + 1 < len(args):
                    sock_path = Path(args[i + 1])
                    i += 2
                    continue
                if args[i] == "--mode" and i + 1 < len(args):
                    m = args[i + 1]
                    if m in ("open", "compose", "resident"):
                        mode = "compose"
                    elif m in ("settings", "customize"):
                        mode = "settings"
                    else:
                        mode = m
                    i += 2
                    continue
                i += 1

            if sock_path is None:
                rt = os.environ.get("XDG_RUNTIME_DIR", "")
                sock_path = Path(rt) / "fari" / "ui.sock"
            sock_path.parent.mkdir(parents=True, exist_ok=True)
            if sock_path.exists():
                sock_path.unlink()

            state = {{
                "mode": mode,
                "job_state": "idle",
                "job_running": False,
                "has_audio": False,
                "paused": False,
                "eof_reached": False,
            }}

            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
            srv.listen(16)
            srv.settimeout(0.2)

            running = True

            def _stop_sig(_sig, _frame):
                global running
                running = False

            signal.signal(signal.SIGTERM, _stop_sig)
            signal.signal(signal.SIGINT, _stop_sig)

            try:
                while running:
                    try:
                        conn, _ = srv.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    with conn:
                        buf = b""
                        while b"\\n" not in buf:
                            chunk = conn.recv(4096)
                            if not chunk:
                                break
                            buf += chunk
                        line = buf.split(b"\\n", 1)[0].decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        req = json.loads(line)
                        with ipc_log.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(req) + "\\n")
                        verb = req.get("verb", "")
                        if verb == "open":
                            state["mode"] = "compose"
                        elif verb == "settings":
                            state["mode"] = "settings"
                        elif verb == "set_state":
                            for k in ("mode", "job_state", "job_running", "has_audio", "paused", "eof_reached"):
                                if k in req:
                                    state[k] = req[k]
                        elif verb == "stop":
                            running = False
                        resp = {{"ok": True, **state}}
                        conn.sendall((json.dumps(resp) + "\\n").encode("utf-8"))
            finally:
                srv.close()
                try:
                    sock_path.unlink(missing_ok=True)
                except OSError:
                    pass
            """
        ),
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script, argv_log, ipc_log


def _make_fake_synth_python(directory: Path) -> tuple[Path, Path]:
    """Create a fake synthesis interpreter implementing synthd ping/stop over the framed socket."""
    script = directory / "fake-synth-python"
    log_path = directory / "synth.jsonl"
    script.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json
            import signal
            import socket
            import struct
            import sys
            from pathlib import Path

            log_path = Path({str(log_path)!r})
            args = sys.argv[1:]

            # Handle runtime.inspect probe (`python -I -c ...`)
            if "-c" in args:
                print(json.dumps({{
                    "prefix": str(Path(sys.executable).resolve().parents[1]),
                    "python": "3.12.0",
                    "onnxruntime": "1.0",
                    "providers": ["CPUExecutionProvider"],
                    "selected": ["CPUExecutionProvider"],
                }}))
                raise SystemExit(0)

            sock_path = None
            for idx, tok in enumerate(args):
                if tok == "--socket" and idx + 1 < len(args):
                    sock_path = Path(args[idx + 1])
                    break
            if sock_path is None:
                raise SystemExit(2)

            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({{"event": "spawn", "socket": str(sock_path)}}) + "\\n")

            sock_path.parent.mkdir(parents=True, exist_ok=True)
            if sock_path.exists():
                sock_path.unlink()

            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
            srv.listen(8)
            srv.settimeout(0.2)
            running = True

            def _sig(_s, _f):
                global running
                running = False

            signal.signal(signal.SIGTERM, _sig)
            signal.signal(signal.SIGINT, _sig)

            try:
                while running:
                    try:
                        conn, _ = srv.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    with conn:
                        buf = b""
                        while b"\\n" not in buf:
                            c = conn.recv(4096)
                            if not c:
                                break
                            buf += c
                        line = buf.split(b"\\n", 1)[0].decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        req = json.loads(line)
                        cmd = req.get("command", "")
                        with log_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps({{"event": "cmd", "command": cmd}}) + "\\n")
                        conn.sendall(struct.pack("<I", 0) + b'{{"ok": true}}\\n')
                        if cmd == "stop":
                            running = False
            finally:
                srv.close()
                try:
                    sock_path.unlink(missing_ok=True)
                except OSError:
                    pass
            """
        ),
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script, log_path


def _isolated_cli_env(
    root: Path,
    runtime_dir: Path,
    *,
    stub_ui: Path | None = None,
    wayland: str | None = "wayland-test-0",
    daemon_enabled: bool = False,
    synth_python: Path | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["XDG_RUNTIME_DIR"] = str(runtime_dir)
    env["XDG_CONFIG_HOME"] = str(root / "config")
    env["XDG_STATE_HOME"] = str(root / "state")
    env["XDG_CACHE_HOME"] = str(root / "cache")
    env["XDG_DATA_HOME"] = str(root / "data")
    env["FARI_CONFIG"] = str(root / "config" / "fari" / "config.toml")
    env["FARI_SETTINGS"] = str(root / "state" / "fari" / "settings.toml")
    env["FARI_DAEMON_ENABLED"] = "1" if daemon_enabled else "0"
    env.pop("FARI_SYNTH_PYTHON", None)
    if synth_python is not None:
        env["FARI_SYNTH_PYTHON"] = str(synth_python)
    if stub_ui is not None:
        env["FARI_UI_BIN"] = str(stub_ui)
    else:
        env.pop("FARI_UI_BIN", None)
    if wayland is None:
        env.pop("WAYLAND_DISPLAY", None)
    else:
        env["WAYLAND_DISPLAY"] = wayland
    return env


def _run_fari(args: list[str], env: dict[str, str], *, stdin=subprocess.DEVNULL) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "fari", *args],
        env=env,
        stdin=stdin,
        capture_output=True,
        text=True,
        timeout=15,
    )


def _read_jsonl(path: Path) -> list[object]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _wait_socket_ready(sock_path: Path, timeout: float = 3.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if sock_path.exists():
            try:
                return playback._ipc_exchange(sock_path, {"verb": "status"}, timeout=0.3)
            except OSError:
                pass
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for socket {sock_path}")


def _cleanup_runtime_sockets(runtime_dir: Path) -> None:
    ui_sock = runtime_dir / "fari" / "ui.sock"
    if ui_sock.exists():
        try:
            playback._ipc_exchange(ui_sock, {"verb": "stop"}, timeout=0.5)
        except OSError:
            pass
    synth_sock = runtime_dir / "fari" / "synth.sock"
    if synth_sock.exists():
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(0.5)
                conn.connect(str(synth_sock))
                protocol.send_request(conn, {"command": "stop"})
                conn.recv(256)
        except OSError:
            pass
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline and (ui_sock.exists() or synth_sock.exists()):
        time.sleep(0.02)


@pytest.fixture
def isolated_runtime():
    rt = Path(tempfile.mkdtemp(prefix="fari-l3-", dir="/tmp"))
    rt.chmod(0o700)
    try:
        yield rt
    finally:
        _cleanup_runtime_sockets(rt)
        shutil.rmtree(rt, ignore_errors=True)


def test_bare_fari_launches_then_wakes_resident_without_tty_branch(tmp_path, isolated_runtime):
    stub, argv_log, ipc_log = _make_stub_overlay(tmp_path)
    env = _isolated_cli_env(tmp_path, isolated_runtime, stub_ui=stub)
    ui_sock = isolated_runtime / "fari" / "ui.sock"

    # 1. Non-TTY stdin (like a compositor keybind), nothing running: launches overlay shown.
    r1 = _run_fari([], env, stdin=subprocess.DEVNULL)
    assert r1.returncode == 0, r1.stderr
    _wait_socket_ready(ui_sock)
    argv_entries = _read_jsonl(argv_log)
    assert len(argv_entries) == 1
    assert "--mode" in argv_entries[0] and argv_entries[0][argv_entries[0].index("--mode") + 1] == "open"
    assert "--hidden" not in argv_entries[0]

    # 2. Resident is now up: bare `fari` wakes it over IPC instead of spawning a second overlay.
    r2 = _run_fari([], env, stdin=subprocess.DEVNULL)
    assert r2.returncode == 0, r2.stderr
    assert len(_read_jsonl(argv_log)) == 1
    ipc_entries = _read_jsonl(ipc_log)
    assert {"verb": "open"} in ipc_entries

    # 3. With a real PTY on stdin, bare `fari` behaves identically (no TTY branch).
    master_fd, slave_fd = pty.openpty()
    try:
        r3 = subprocess.run(
            [sys.executable, "-m", "fari"],
            env=env,
            stdin=slave_fd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )
    finally:
        os.close(slave_fd)
        os.close(master_fd)
    assert r3.returncode == 0, r3.stderr
    assert len(_read_jsonl(argv_log)) == 1
    open_verbs = [entry for entry in _read_jsonl(ipc_log) if entry == {"verb": "open"}]
    assert len(open_verbs) == 2


def test_gui_subcommand_launches_and_wakes_resident_identically_to_bare_fari(tmp_path, isolated_runtime):
    stub, argv_log, ipc_log = _make_stub_overlay(tmp_path)
    env = _isolated_cli_env(tmp_path, isolated_runtime, stub_ui=stub)
    ui_sock = isolated_runtime / "fari" / "ui.sock"

    # 1. Nothing running: `fari gui` launches the overlay in open mode (not hidden).
    r1 = _run_fari(["gui"], env, stdin=subprocess.DEVNULL)
    assert r1.returncode == 0, r1.stderr
    _wait_socket_ready(ui_sock)
    argv_entries = _read_jsonl(argv_log)
    assert len(argv_entries) == 1
    assert "--mode" in argv_entries[0] and argv_entries[0][argv_entries[0].index("--mode") + 1] == "open"
    assert "--hidden" not in argv_entries[0]

    # 2. Resident running: `fari gui` wakes it over IPC instead of spawning a second overlay.
    r2 = _run_fari(["gui"], env, stdin=subprocess.DEVNULL)
    assert r2.returncode == 0, r2.stderr
    assert len(_read_jsonl(argv_log)) == 1
    assert {"verb": "open"} in _read_jsonl(ipc_log)

    # 3. Without WAYLAND_DISPLAY, `fari gui` exits 2 with the same guidance as bare `fari`.
    env_no_display = _isolated_cli_env(tmp_path, isolated_runtime, stub_ui=stub, wayland=None)
    r3 = _run_fari(["gui"], env_no_display)
    assert r3.returncode == 2
    assert "WAYLAND_DISPLAY" in r3.stderr
    assert "fari speak" in r3.stderr
    assert "fari --help" in r3.stderr


def test_bare_fari_and_settings_without_display_exit_2(tmp_path, isolated_runtime):
    stub, argv_log, _ = _make_stub_overlay(tmp_path)
    env_missing = _isolated_cli_env(tmp_path, isolated_runtime, stub_ui=stub, wayland=None)
    env_blank = _isolated_cli_env(tmp_path, isolated_runtime, stub_ui=stub, wayland="")

    for env in (env_missing, env_blank):
        res = _run_fari([], env)
        assert res.returncode == 2
        assert "WAYLAND_DISPLAY" in res.stderr
        assert "fari speak" in res.stderr
        assert "fari --help" in res.stderr

        res_settings = _run_fari(["settings"], env)
        assert res_settings.returncode == 2
        assert "WAYLAND_DISPLAY" in res_settings.stderr
        assert "fari --help" in res_settings.stderr

    assert _read_jsonl(argv_log) == []


def test_start_is_idempotent_and_warms_synth_when_enabled(tmp_path, isolated_runtime):
    stub, argv_log, _ = _make_stub_overlay(tmp_path)
    fake_synth, synth_log = _make_fake_synth_python(tmp_path)
    env = _isolated_cli_env(
        tmp_path,
        isolated_runtime,
        stub_ui=stub,
        daemon_enabled=True,
        synth_python=fake_synth,
    )

    r1 = _run_fari(["start", "--json"], env)
    assert r1.returncode == 0, r1.stderr
    p1 = json.loads(r1.stdout)["result"]
    assert p1["ok"] is True
    assert p1["resident"]["action"] == "started"
    assert p1["synth"]["enabled"] is True
    assert p1["synth"]["action"] == "started"

    argv_entries = _read_jsonl(argv_log)
    assert len(argv_entries) == 1
    assert "--mode" in argv_entries[0] and argv_entries[0][argv_entries[0].index("--mode") + 1] == "resident"
    assert "--hidden" in argv_entries[0]

    synth_events = _read_jsonl(synth_log)
    assert any(ev.get("event") == "spawn" for ev in synth_events)
    assert any(ev.get("command") == "ping" for ev in synth_events)

    # Second `fari start` is idempotent: exits 0 and spawns neither a second overlay nor a second synth.
    r2 = _run_fari(["start", "--json"], env)
    assert r2.returncode == 0, r2.stderr
    p2 = json.loads(r2.stdout)["result"]
    assert p2["ok"] is True
    assert p2["resident"]["action"] == "already_running"
    assert p2["synth"]["action"] == "already_running"
    assert len(_read_jsonl(argv_log)) == 1
    assert sum(1 for ev in _read_jsonl(synth_log) if ev.get("event") == "spawn") == 1


def test_start_synth_only_leaves_overlay_alone(tmp_path, isolated_runtime):
    stub, argv_log, _ = _make_stub_overlay(tmp_path)
    fake_synth, synth_log = _make_fake_synth_python(tmp_path)
    env = _isolated_cli_env(
        tmp_path,
        isolated_runtime,
        stub_ui=stub,
        daemon_enabled=True,
        synth_python=fake_synth,
    )

    result = _run_fari(["start", "--synth-only", "--json"], env)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)["result"]
    assert payload["resident"]["action"] == "skipped"
    assert payload["synth"]["action"] == "started"
    assert _read_jsonl(argv_log) == []
    assert any(ev.get("command") == "ping" for ev in _read_jsonl(synth_log))


def test_stop_refuses_when_playing_or_job_running_unless_forced(tmp_path, isolated_runtime):
    stub, _, _ = _make_stub_overlay(tmp_path)
    fake_synth, _ = _make_fake_synth_python(tmp_path)
    env = _isolated_cli_env(
        tmp_path,
        isolated_runtime,
        stub_ui=stub,
        daemon_enabled=True,
        synth_python=fake_synth,
    )
    ui_sock = isolated_runtime / "fari" / "ui.sock"
    synth_sock = isolated_runtime / "fari" / "synth.sock"

    assert _run_fari(["start"], env).returncode == 0
    assert ui_sock.exists() and synth_sock.exists()

    # Active loading job: `fari stop` must refuse and leave both services running.
    playback._ipc_exchange(ui_sock, {"verb": "set_state", "mode": "playback", "job_state": "loading", "job_running": True})
    r_refuse_load = _run_fari(["stop"], env)
    assert r_refuse_load.returncode == 1
    assert "--force" in r_refuse_load.stderr
    assert ui_sock.exists() and synth_sock.exists()

    # Active playback (not at EOF): `fari stop` must also refuse.
    playback._ipc_exchange(
        ui_sock,
        {"verb": "set_state", "mode": "playback", "job_state": "playing", "job_running": False, "eof_reached": False},
    )
    r_refuse_play = _run_fari(["stop"], env)
    assert r_refuse_play.returncode == 1
    assert "--force" in r_refuse_play.stderr
    assert ui_sock.exists() and synth_sock.exists()

    # With `--force`, `fari stop` stops both resident and synth.
    r_force = _run_fari(["stop", "--force", "--json"], env)
    assert r_force.returncode == 0, r_force.stderr
    p_force = json.loads(r_force.stdout)["result"]
    assert p_force["resident"]["stopped"] is True
    assert p_force["synth"]["stopped"] is True
    assert not ui_sock.exists()
    assert not synth_sock.exists()

    # Start again and verify finished playback lingering at EOF does NOT block plain `fari stop`.
    assert _run_fari(["start"], env).returncode == 0
    playback._ipc_exchange(
        ui_sock,
        {"verb": "set_state", "mode": "playback", "job_state": "playing", "job_running": False, "eof_reached": True},
    )
    r_eof_stop = _run_fari(["stop"], env)
    assert r_eof_stop.returncode == 0, r_eof_stop.stderr
    assert not ui_sock.exists()


def test_status_json_and_human_shape(tmp_path, isolated_runtime):
    stub, _, _ = _make_stub_overlay(tmp_path)
    fake_synth, _ = _make_fake_synth_python(tmp_path)
    env = _isolated_cli_env(
        tmp_path,
        isolated_runtime,
        stub_ui=stub,
        daemon_enabled=True,
        synth_python=fake_synth,
    )

    # Stopped state
    r_off = _run_fari(["status", "--json"], env)
    assert r_off.returncode == 0, r_off.stderr
    off = json.loads(r_off.stdout)["result"]
    assert set(off.keys()) == {"resident", "synth"}
    assert set(off["resident"].keys()) == {"running", "socket", "mode", "job_state"}
    assert off["resident"]["running"] is False
    assert off["resident"]["mode"] is None
    assert off["resident"]["job_state"] is None
    assert {"socket", "listening", "interpreter", "runtime", "log"} <= set(off["synth"].keys())
    assert off["synth"]["listening"] is False

    # Running state
    assert _run_fari(["start"], env).returncode == 0
    r_on = _run_fari(["status", "--json"], env)
    assert r_on.returncode == 0, r_on.stderr
    on = json.loads(r_on.stdout)["result"]
    assert on["resident"]["running"] is True
    assert on["resident"]["mode"] == "compose"
    assert on["resident"]["job_state"] == "idle"
    assert on["synth"]["listening"] is True

    # Human-readable default reports both pieces
    r_human = _run_fari(["status"], env)
    assert r_human.returncode == 0, r_human.stderr
    assert "resident: running" in r_human.stdout
    assert "synth: listening" in r_human.stdout


def test_bare_settings_opens_settings_and_snapshot_matches_catalog(tmp_path, isolated_runtime):
    stub, argv_log, ipc_log = _make_stub_overlay(tmp_path)
    env = _isolated_cli_env(tmp_path, isolated_runtime, stub_ui=stub)
    ui_sock = isolated_runtime / "fari" / "ui.sock"

    # When nothing is running, bare `fari settings` spawns `--mode settings`.
    r1 = _run_fari(["settings"], env)
    assert r1.returncode == 0, r1.stderr
    _wait_socket_ready(ui_sock)
    argv_entries = _read_jsonl(argv_log)
    assert len(argv_entries) == 1
    assert "--mode" in argv_entries[0] and argv_entries[0][argv_entries[0].index("--mode") + 1] == "settings"

    # When resident is already running, bare `fari settings` sends IPC `settings`.
    r2 = _run_fari(["settings"], env)
    assert r2.returncode == 0, r2.stderr
    assert len(_read_jsonl(argv_log)) == 1
    assert {"verb": "settings"} in _read_jsonl(ipc_log)

    # `fari settings snapshot` emits the same catalog JSON as build_ui_snapshot().
    r_snap = _run_fari(["settings", "snapshot"], env)
    assert r_snap.returncode == 0, r_snap.stderr
    snap = json.loads(r_snap.stdout)
    expected = playback.build_ui_snapshot(api.default_config(), config_path=Path(env["FARI_CONFIG"]), environ=env)
    assert snap["schema"] == "fari/ui-catalog-1"
    assert snap["default_route"] == expected["default_route"]
    assert snap["default_prep"] == expected["default_prep"]
    assert snap["settings"] == expected["settings"]
    assert [it["id"] for it in snap["items"]] == [it["id"] for it in expected["items"]]


@pytest.mark.parametrize(
    "argv",
    [
        ["open"],
        ["open", "--snapshot"],
        ["open", "--route", "local:kokoro"],
        ["open", "--setup", "fast"],
        ["open", "--prep", "none"],
        ["customize"],
        ["daemon"],
        ["daemon", "status"],
        ["daemon", "start"],
        ["daemon", "stop"],
    ],
)
def test_removed_subcommands_are_unknown(tmp_path, isolated_runtime, argv):
    env = _isolated_cli_env(tmp_path, isolated_runtime)
    res = _run_fari(argv, env)
    assert res.returncode == 2
    assert "invalid choice" in res.stderr


def test_fari_ui_resolution_precedence_and_doctor_reports_path(tmp_path, monkeypatch, capsys):
    fake_home = tmp_path / "home"
    libexec_bin = fake_home / ".local" / "libexec" / "fari" / "fari-ui"
    libexec_bin.parent.mkdir(parents=True, exist_ok=True)
    libexec_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    libexec_bin.chmod(0o755)

    path_dir = tmp_path / "path-bin"
    path_dir.mkdir()
    path_bin = path_dir / "fari-ui"
    path_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path_bin.chmod(0o755)

    override_bin = tmp_path / "override-fari-ui"
    override_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    override_bin.chmod(0o755)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("PATH", str(path_dir))
    monkeypatch.setattr(sys, "argv", ["fari"])
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "empty-prefix"))

    # 1. FARI_UI_BIN wins over libexec and PATH.
    monkeypatch.setenv("FARI_UI_BIN", str(override_bin))
    assert playback.fari_ui_binary() == str(override_bin)

    # 2. Without FARI_UI_BIN, libexec wins over PATH.
    monkeypatch.delenv("FARI_UI_BIN", raising=False)
    assert playback.fari_ui_binary() == str(libexec_bin)

    # 3. Prefix relative to invoked `bin/fari` wins over ~/.local/libexec.
    custom_prefix = tmp_path / "custom-prefix"
    custom_libexec = custom_prefix / "libexec" / "fari" / "fari-ui"
    custom_libexec.parent.mkdir(parents=True, exist_ok=True)
    custom_libexec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    custom_libexec.chmod(0o755)
    monkeypatch.setattr(sys, "argv", [str(custom_prefix / "bin" / "fari")])
    assert playback.fari_ui_binary() == str(custom_libexec)

    # 4. PATH is used as last resort when neither FARI_UI_BIN nor libexec exists.
    custom_libexec.unlink()
    libexec_bin.unlink()
    monkeypatch.setattr(sys, "argv", ["fari"])
    assert playback.fari_ui_binary() == str(path_bin)

    # 5. `fari doctor` reports the resolved overlay path.
    configured = api.default_config()
    configured["speech"]["play"] = False
    configured["prep"].update(enabled=False, backend="")
    monkeypatch.setattr(cli.synth, "interpreter", lambda _py: tmp_path / "python")
    monkeypatch.setattr(cli.synth, "socket_path", lambda: tmp_path / "synth.sock")
    monkeypatch.setattr(cli.runtime, "inspect", lambda _py, _sp: {})
    monkeypatch.setattr(cli.credentials, "inspect_configured_keys", lambda *_a, **_kw: ([], [], []))
    args = cli.argparse.Namespace(config_path=tmp_path / "config.toml")
    assert cli.doctor(args, configured) == 0
    out = capsys.readouterr().out
    assert f"overlay: {path_bin}" in out


def test_make_install_gui_installs_into_libexec(tmp_path):
    prefix = tmp_path / "prefix"
    res = subprocess.run(
        ["make", "install-gui", f"PREFIX={prefix}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr
    installed = prefix / "libexec" / "fari" / "fari-ui"
    assert installed.is_file()
    assert os.access(installed, os.X_OK)
    assert not (prefix / "bin" / "fari-ui").exists()
    unit = (prefix / "share/systemd/user/fari-ui.service").read_text()
    assert f'ExecStart="{installed}" --mode resident --hidden --overlay' in unit
    assert "Restart=on-failure" in unit
    assert (prefix / "share/fari/hyprland.lua").read_bytes() == (
        REPO_ROOT / "gui/desktop/hyprland.lua"
    ).read_bytes()
    assert list((prefix / "share" / "fari" / "fonts").glob("*.ttf"))
