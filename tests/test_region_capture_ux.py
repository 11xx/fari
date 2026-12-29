"""Tests for supervised Region and Scroll capture UX and global rotulus session fallback."""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from fari import playback, region


def _isolated_env(tmp_path: Path, fake_bin: Path | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("FARI_"):
            env.pop(key, None)
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    env["XDG_DATA_HOME"] = str(tmp_path / "data")
    env["XDG_CONFIG_HOME"] = str(tmp_path / "config")
    env["XDG_STATE_HOME"] = str(tmp_path / "state")
    env["XDG_CACHE_HOME"] = str(tmp_path / "cache")
    env["XDG_RUNTIME_DIR"] = str(runtime_dir)
    env["AUTHINFO"] = str(tmp_path / "authinfo-missing")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    if fake_bin is not None:
        env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    return env


def _write_exe(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_fake_tools(tmp_path: Path, *, ocr_text: str = "Captured screen text.") -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    log_file = tmp_path / "events.log"
    _write_exe(
        bin_dir / "slurp",
        """import os, sys
if os.environ.get("FAKE_SLURP_CANCEL") == "1":
    sys.stderr.write("selection cancelled\\n")
    sys.exit(1)
print(os.environ.get("FAKE_SLURP_GEOM", "100,200 500x300"))
""",
    )
    _write_exe(
        bin_dir / "tesseract",
        f"""import os, sys
print(os.environ.get("FAKE_OCR_TEXT", {ocr_text!r}))
""",
    )
    _write_exe(
        bin_dir / "notify-send",
        f"""import sys
with open({str(log_file)!r}, "a", encoding="utf-8") as fp:
    fp.write("notify:" + " ".join(sys.argv[1:]) + "\\n")
""",
    )
    _write_exe(
        bin_dir / "rotulus",
        f"""import json, os, signal, sys, time
from pathlib import Path
args = sys.argv[1:]
sub = args[0]
if sub in ("config", "text"):
    with open({str(log_file)!r}, "a", encoding="utf-8") as fp:
        fp.write("asked:" + json.dumps(args) + "\\n")
    answer = os.environ.get("FAKE_ROTULUS_TEXT")
    if sub == "text" and answer:
        print(answer)
    sys.exit(0 if sub == "config" or answer else 3)
def opt(k):
    return args[args.index(k) + 1]
out = Path(opt("-o"))
sdir = Path(opt("--strips-dir"))
rjson = Path(opt("--result-json"))
log = Path({str(log_file)!r})
with log.open("a", encoding="utf-8") as fp:
    fp.write("argv:" + json.dumps(args) + "\\n")
if "--geometry" in args:
    geom = opt("--geometry")
elif os.environ.get("FAKE_SELECT_CANCEL") == "1":
    sys.exit(130)
else:
    geom = "100,200 500x300"
layers = os.environ.get("FAKE_LAYERS") if "--layers" in args else "included"
if not layers:
    sys.stderr.write("rotulus: unknown option --layers\\n")
    sys.exit(2)
if sub == "shot":
    if "--geometry" in args and os.environ.get("FAKE_RETAKE_FAIL") == "1":
        sys.exit(1)
    with log.open("a", encoding="utf-8") as fp:
        fp.write(f"shot:{{time.monotonic():.6f}}\\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(str(out))
    sdir.mkdir(parents=True, exist_ok=True)
    s1 = sdir / "strip-0001.png"
    s1.write_bytes(b"STRIP")
    rjson.write_text(json.dumps({{
        "schema": "rotulus/capture-1",
        "path": str(out),
        "format": "png",
        "geometry": geom,
        "width": 500,
        "height": 300,
        "layers": layers,
        "gaps": [],
        "strips": [{{"index": 1, "path": str(s1), "y_start": 0, "y_end": 300, "height": 300, "cut_kind": "end"}}],
    }}), encoding="utf-8")
    sys.exit(0)
if sub == "scroll":
    ready = Path(opt("--ready-file"))
    with log.open("a", encoding="utf-8") as fp:
        fp.write(f"scroll_start:{{time.monotonic():.6f}}\\n")
    finish = False
    cancelled = False
    def on_usr1(_s, _f):
        global finish
        finish = True
    def on_term(_s, _f):
        global cancelled
        cancelled = True
    signal.signal(signal.SIGUSR1, on_usr1)
    signal.signal(signal.SIGTERM, on_term)
    ready.parent.mkdir(parents=True, exist_ok=True)
    said = "" if layers == "silent" else f"layers={{layers}}\\n"
    ready.write_text(f"ready\\n{{said}}later=line\\n", encoding="utf-8")
    deadline = time.monotonic() + 10.0
    while not finish and not cancelled and time.monotonic() < deadline:
        time.sleep(0.02)
    ready.unlink(missing_ok=True)
    if cancelled:
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "left-behind.png").write_bytes(b"STRIP")
        sys.exit(130)
    if not finish:
        sys.stderr.write("timed out waiting for SIGUSR1\\n")
        sys.exit(2)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"PNG")
    sdir.mkdir(parents=True, exist_ok=True)
    s1 = sdir / "strip-0001.png"
    s1.write_bytes(b"STRIP")
    rjson.write_text(json.dumps({{
        "schema": "rotulus/capture-1",
        "path": str(out),
        "format": "png",
        "geometry": geom,
        "width": 500,
        "height": 900,
        "layers": layers,
        "gaps": [],
        "strips": [{{"index": 1, "path": str(s1), "y_start": 0, "y_end": 900, "height": 900, "cut_kind": "end"}}],
    }}), encoding="utf-8")
    sys.exit(0)
sys.exit(2)
""",
    )
    return bin_dir, log_file


def _read_events_until(
    status_r: int,
    pcm_r: int,
    *,
    on_event: Any = None,
    timeout: float = 10.0,
) -> tuple[list[dict[str, Any]], bytearray]:
    events: list[dict[str, Any]] = []
    pcm_buf = bytearray()
    line_buf = bytearray()
    open_fds = {status_r, pcm_r}
    deadline = time.monotonic() + timeout
    while open_fds and time.monotonic() < deadline:
        readable, _, _ = select.select(list(open_fds), [], [], 0.1)
        for fd in readable:
            chunk = os.read(fd, 8192)
            if not chunk:
                open_fds.discard(fd)
                continue
            if fd == pcm_r:
                pcm_buf.extend(chunk)
                continue
            line_buf.extend(chunk)
            while b"\n" in line_buf:
                raw, _, rest = line_buf.partition(b"\n")
                line_buf = bytearray(rest)
                if raw.strip():
                    ev = json.loads(raw.decode("utf-8"))
                    events.append(ev)
                    if on_event is not None:
                        on_event(ev)
    return events, pcm_buf


def _launch_supervised_region(
    action: str,
    env: dict[str, str],
    extra_args: list[str] = (),
) -> tuple[subprocess.Popen[str], int, int, int]:
    st_r, st_w = os.pipe()
    pcm_r, pcm_w = os.pipe()
    ack_r, ack_w = os.pipe()
    os.set_inheritable(st_w, True)
    os.set_inheritable(pcm_w, True)
    os.set_inheritable(ack_r, True)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "fari",
            "region",
            action,
            "--surface",
            "overlay",
            "--status-fd",
            str(st_w),
            "--pcm-fd",
            str(pcm_w),
            "--capture-ack-fd",
            str(ack_r),
            "--route",
            "fixture:tone",
            "--prep",
            "none",
            *extra_args,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        pass_fds=(st_w, pcm_w, ack_r),
        env=env,
    )
    os.close(st_w)
    os.close(pcm_w)
    os.close(ack_r)
    return proc, st_r, pcm_r, ack_w


def test_supervised_region_single_waits_for_ack_and_streams_pcm(tmp_path):
    bin_dir, log_file = _make_fake_tools(tmp_path)
    env = _isolated_env(tmp_path, bin_dir)
    proc, st_r, pcm_r, ack_w = _launch_supervised_region("single", env)
    ack_sent_at: list[float] = []

    def handle_ev(ev: dict[str, Any]) -> None:
        if ev["event"] == "capture_region":
            time.sleep(0.12)
            ack_sent_at.append(time.monotonic())
            os.write(ack_w, b"ok\n")
            os.close(ack_w)

    try:
        events, pcm_buf = _read_events_until(st_r, pcm_r, on_event=handle_ev)
    finally:
        os.close(st_r)
        os.close(pcm_r)
    _stdout, stderr = proc.communicate(timeout=10)
    assert proc.returncode == 0, stderr

    names = [ev["event"] for ev in events if ev["event"] != "text"]
    assert names == [
        "selecting",
        "capture_region",
        "ocr",
        "accepted",
        "notice",  # the stand-in reads no text, so Tesseract does
        "synthesizing",
        "first_audio",
        "playing",
        "complete",
    ]
    cap_ev = next(ev for ev in events if ev["event"] == "capture_region")
    assert cap_ev["geometry"] == "100,200 500x300"
    assert cap_ev["mode"] == "single"

    assert ack_sent_at
    shot_lines = [line for line in log_file.read_text(encoding="utf-8").splitlines() if line.startswith("shot:")]
    assert shot_lines
    shot_ts = float(shot_lines[0].split(":", 1)[1])
    assert shot_ts >= ack_sent_at[0] - 0.005

    rate, ch, width, flags = playback.decode_pcm_header(bytes(pcm_buf[:20]))
    assert rate == 24000 and ch == 1 and width == 2 and flags == 0
    assert bytes(pcm_buf).endswith(playback.encode_pcm_eof())


def test_supervised_region_single_cancel_and_empty_ocr(tmp_path):
    bin_dir, log_file = _make_fake_tools(tmp_path)
    env = _isolated_env(tmp_path, bin_dir)
    env["FAKE_SLURP_CANCEL"] = "1"
    proc, st_r, pcm_r, ack_w = _launch_supervised_region("single", env)
    try:
        events, _ = _read_events_until(st_r, pcm_r)
    finally:
        os.close(st_r)
        os.close(pcm_r)
        os.close(ack_w)
    _stdout, stderr = proc.communicate(timeout=10)
    assert proc.returncode == 130, stderr
    assert [ev["event"] for ev in events] == ["selecting", "cancelled"]
    assert not log_file.exists() or "notify:" not in log_file.read_text(encoding="utf-8")

    # Empty OCR emits failed with EmptyOCR error_class and user-facing reason.
    env2 = _isolated_env(tmp_path / "empty", bin_dir)
    env2["FAKE_OCR_TEXT"] = "   \n  "
    proc2, st_r2, pcm_r2, ack_w2 = _launch_supervised_region("single", env2, ["--keep", "nothing"])

    def ack_now(ev: dict[str, Any]) -> None:
        if ev["event"] == "capture_region":
            os.write(ack_w2, b"ok\n")
            os.close(ack_w2)

    try:
        events2, _ = _read_events_until(st_r2, pcm_r2, on_event=ack_now)
    finally:
        os.close(st_r2)
        os.close(pcm_r2)
    proc2.communicate(timeout=10)
    assert proc2.returncode == 1
    assert [ev["event"] for ev in events2] == ["selecting", "capture_region", "ocr", "failed"]
    assert events2[-1]["error_class"] == "EmptyOCR"
    assert events2[-1]["reason"] == "No text found in captured region"


def test_supervised_region_scroll_finish_cancel_and_conflict(tmp_path):
    bin_dir, log_file = _make_fake_tools(tmp_path)
    env = _isolated_env(tmp_path, bin_dir)
    proc, st_r, pcm_r, ack_w = _launch_supervised_region("scroll", env)

    def handle_scroll(ev: dict[str, Any]) -> None:
        if ev["event"] == "capture_region":
            os.write(ack_w, b"ok\n")
            os.close(ack_w)
        elif ev["event"] == "capturing":
            proc.send_signal(signal.SIGUSR1)

    try:
        events, pcm_buf = _read_events_until(st_r, pcm_r, on_event=handle_scroll)
    finally:
        os.close(st_r)
        os.close(pcm_r)
    _stdout, stderr = proc.communicate(timeout=10)
    assert proc.returncode == 0, stderr
    names = [ev["event"] for ev in events if ev["event"] != "text"]
    assert names == [
        "selecting",
        "capture_region",
        "capturing",
        "ocr",
        "accepted",
        "notice",  # the stand-in reads no text, so Tesseract does
        "synthesizing",
        "first_audio",
        "playing",
        "complete",
    ]
    assert bytes(pcm_buf).endswith(playback.encode_pcm_eof())
    assert not (Path(env["XDG_RUNTIME_DIR"]) / "fari" / "region" / "scroll.json").exists()
    assert "scroll_start:" in log_file.read_text(encoding="utf-8")

    # Cancel via SIGTERM emits cancelled and exits 130 cleanly.
    proc_c, st_rc, pcm_rc, ack_wc = _launch_supervised_region("scroll", env)

    def handle_cancel(ev: dict[str, Any]) -> None:
        if ev["event"] == "capture_region":
            os.write(ack_wc, b"ok\n")
            os.close(ack_wc)
        elif ev["event"] == "capturing":
            proc_c.send_signal(signal.SIGTERM)

    try:
        events_c, _ = _read_events_until(st_rc, pcm_rc, on_event=handle_cancel)
    finally:
        os.close(st_rc)
        os.close(pcm_rc)
    proc_c.communicate(timeout=10)
    assert proc_c.returncode == 130
    assert [ev["event"] for ev in events_c] == ["selecting", "capture_region", "capturing", "cancelled"]
    assert not (Path(env["XDG_RUNTIME_DIR"]) / "fari" / "region" / "scroll.json").exists()

    # Conflict when a live global rotulus session already exists.
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        rot_dir = Path(env["XDG_RUNTIME_DIR"]) / "rotulus"
        rot_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        (rot_dir / "session.json").write_text(json.dumps({"pid": sleeper.pid}), encoding="utf-8")
        proc_x, st_rx, pcm_rx, ack_wx = _launch_supervised_region("scroll", env)
        try:
            events_x, _ = _read_events_until(st_rx, pcm_rx)
        finally:
            os.close(st_rx)
            os.close(pcm_rx)
            os.close(ack_wx)
        proc_x.communicate(timeout=10)
        assert proc_x.returncode == 1
        assert [ev["event"] for ev in events_x] == ["failed"]
        assert events_x[0]["error_class"] == "AlreadyActive"
        assert events_x[0]["reason"] == "A scroll capture is already active"
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)


def test_global_rotulus_session_fallback_for_status_scroll_and_cancel(tmp_path, monkeypatch):
    rt = tmp_path / "runtime"
    rot_dir = rt / "rotulus"
    rot_dir.mkdir(mode=0o700, parents=True)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(rt))
    monkeypatch.setattr(region, "notify", lambda *a, **k: None)

    # session.json fallback for status + scroll toggle (SIGUSR1).
    marker_usr1 = tmp_path / "usr1"
    ready_usr1 = tmp_path / "usr1.ready"
    p1 = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import signal, time; from pathlib import Path; "
                f"signal.signal(signal.SIGUSR1, lambda *_: Path({str(marker_usr1)!r}).write_text('ok')); "
                f"Path({str(ready_usr1)!r}).write_text('ready'); "
                "time.sleep(30)"
            ),
        ]
    )
    try:
        deadline_ready = time.monotonic() + 3.0
        while not ready_usr1.exists() and time.monotonic() < deadline_ready:
            time.sleep(0.01)
        assert ready_usr1.exists()
        (rot_dir / "session.json").write_text(json.dumps({"pid": p1.pid, "geometry": "1,2 300x200"}), encoding="utf-8")
        assert region.cmd_status() == 0
        assert region.cmd_scroll_toggle({"region": {}, "speech": {}, "library": {}}) == 0
        deadline = time.monotonic() + 3.0
        while not marker_usr1.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker_usr1.exists()
        assert (rot_dir / "session.json").exists()
    finally:
        p1.terminate()
        p1.wait(timeout=5)

    # session.pid fallback for cancel (SIGTERM).
    (rot_dir / "session.json").unlink(missing_ok=True)
    p2 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (rot_dir / "session.pid").write_text(f"{p2.pid}\n", encoding="utf-8")
        assert region.cmd_status() == 0
        assert region.cmd_cancel() == 0
        assert p2.wait(timeout=5) in (-signal.SIGTERM, 143)
    finally:
        if p2.poll() is None:
            p2.terminate()
            p2.wait(timeout=5)
