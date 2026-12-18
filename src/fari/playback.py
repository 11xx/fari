"""Published playback contracts: framed PCM header, session.json, IPC control, and preemption."""

from __future__ import annotations

import array
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .protocol import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH

PCM_STREAM_MAGIC = b"FARIPCM1"
PCM_HEADER_STRUCT = struct.Struct("<8sIHHI")  # magic, sample_rate, channels, sample_width, flags
PCM_FRAME_STRUCT = struct.Struct("<I")

SESSION_SCHEMA = "fari/session-1"
CONTROL_VERBS = frozenset({"pause", "resume", "toggle", "seek", "speed", "replay", "stop", "status"})
OPUS_VALID_RATES = frozenset({8000, 12000, 16000, 24000, 48000})


def runtime_dir() -> Path:
    configured = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    root = Path(configured) / "fari" if configured else Path(f"/tmp/fari-{os.getuid()}")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def session_path() -> Path:
    return runtime_dir() / "session.json"


def mpv_config_dir() -> Path:
    configured = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(configured) if configured else (Path.home() / ".config")
    path = base / "fari" / "mpv"
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse_linger(value: object) -> float | None:
    """Parse ``speech.linger``: ``0`` -> 0.0, ``never`` -> None, positive number -> seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        secs = float(value)
        if secs < 0:
            raise ValueError(f"speech.linger must be >= 0 or 'never': {value!r}")
        return secs
    text = str(value).strip().lower()
    if not text or text == "0":
        return 0.0
    if text == "never":
        return None
    if text.endswith("s"):
        text = text[:-1]
    secs = float(text)
    if secs < 0:
        raise ValueError(f"speech.linger must be >= 0 or 'never': {value!r}")
    return secs


def opus_safe_rate(sample_rate: int) -> int:
    """Return an Opus-valid sample rate (resampling 44.1 kHz etc. to 48 kHz)."""
    if sample_rate in OPUS_VALID_RATES:
        return sample_rate
    return 48000


def resample_s16le_mono(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Stdlib linear resampler for mono signed 16-bit PCM when rates differ."""
    if src_rate == dst_rate or not pcm:
        return pcm
    usable = len(pcm) - (len(pcm) % SAMPLE_WIDTH)
    if usable <= 0:
        return b""
    src = array.array("h")
    src.frombytes(pcm[:usable])
    if sys.byteorder != "little":
        src.byteswap()
    n_src = len(src)
    if n_src == 0:
        return b""
    n_dst = max(1, int(round(n_src * dst_rate / src_rate)))
    dst = array.array("h", [0]) * n_dst
    ratio = (n_src - 1) / max(1, n_dst - 1) if n_dst > 1 else 0.0
    for i in range(n_dst):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        s0 = src[idx]
        s1 = src[idx + 1] if idx + 1 < n_src else s0
        val = int(round(s0 + (s1 - s0) * frac))
        dst[i] = max(-32768, min(32767, val))
    if sys.byteorder != "little":
        dst.byteswap()
    return dst.tobytes()


def encode_pcm_header(
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
    sample_width: int = SAMPLE_WIDTH,
    flags: int = 0,
) -> bytes:
    return PCM_HEADER_STRUCT.pack(PCM_STREAM_MAGIC, sample_rate, channels, sample_width, flags)


def decode_pcm_header(raw: bytes) -> tuple[int, int, int, int]:
    if len(raw) < PCM_HEADER_STRUCT.size:
        raise ValueError("truncated framed PCM header")
    magic, rate, ch, width, flags = PCM_HEADER_STRUCT.unpack(raw[: PCM_HEADER_STRUCT.size])
    if magic != PCM_STREAM_MAGIC:
        raise ValueError(f"invalid framed PCM magic: {magic!r}")
    return rate, ch, width, flags


def encode_pcm_frame(chunk: bytes) -> bytes:
    return PCM_FRAME_STRUCT.pack(len(chunk)) + chunk


def encode_pcm_eof() -> bytes:
    return PCM_FRAME_STRUCT.pack(0)


def fari_ui_binary() -> str | None:
    """Resolve the ``fari-ui`` executable via ``FARI_UI_BIN`` or ``PATH``."""
    override = os.environ.get("FARI_UI_BIN", "").strip()
    if override:
        return override if os.access(override, os.X_OK) else None
    return shutil.which("fari-ui")


def resolve_player_kind(configured: str, *, window: bool) -> tuple[str, list[str] | None]:
    """Resolve ``speech.player`` into ``('fari-ui'|'mpv'|'custom', custom_argv)``."""
    raw = configured.strip()
    if not raw or raw == "auto":
        if window and fari_ui_binary():
            return "fari-ui", None
        return "mpv", None
    if raw == "fari-ui":
        if not fari_ui_binary():
            raise FileNotFoundError("fari-ui not found on PATH; build it with `make gui` or set speech.player=auto")
        return "fari-ui", None
    if raw == "mpv":
        return "mpv", None
    return "custom", None


def active_player_status(configured: str) -> tuple[str, bool, str]:
    """Report ``(resolved_name, available, detail)`` for ``fari doctor``."""
    raw = configured.strip() or "auto"
    if raw == "auto":
        exe = fari_ui_binary()
        if exe:
            return "fari-ui (auto)", True, exe
        mpv = shutil.which("mpv")
        return "mpv (auto fallback)", mpv is not None, mpv or "missing"
    if raw == "fari-ui":
        exe = fari_ui_binary()
        return "fari-ui", exe is not None, exe or "missing"
    if raw == "mpv":
        exe = shutil.which("mpv")
        return "mpv", exe is not None, exe or "missing"
    first = raw.split()[0]
    exe = shutil.which(first)
    return f"custom ({first})", exe is not None or Path(first).is_file(), raw


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def write_session(data: dict[str, Any]) -> Path:
    path = session_path()
    payload = {"schema": SESSION_SCHEMA, "started_at": datetime.now(UTC).isoformat(), **data}
    tmp = path.with_name(f".session.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_session() -> dict[str, Any] | None:
    path = session_path()
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        pid = int(data.get("pid", 0))
    except (OSError, ValueError, json.JSONDecodeError):
        path.unlink(missing_ok=True)
        return None
    if not pid_alive(pid):
        path.unlink(missing_ok=True)
        return None
    return data


def clear_session(pid: int | None = None) -> None:
    path = session_path()
    if not path.exists():
        return
    if pid is not None:
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
            if int(current.get("pid", 0)) != pid:
                return
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    path.unlink(missing_ok=True)


def _ipc_exchange(sock_path: Path, payload: dict[str, Any], timeout: float = 1.5) -> dict[str, Any]:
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
    line = buf.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
    if not line:
        return {}
    try:
        parsed = json.loads(line)
        return parsed if isinstance(parsed, dict) else {"data": parsed}
    except json.JSONDecodeError:
        return {"raw": line}


class MpvIpcClient:
    """Thin JSON-IPC client for plain ``mpv`` implementing the 8 published control verbs."""

    def __init__(self, sock_path: Path) -> None:
        self.sock_path = sock_path

    def command(self, *args: Any, timeout: float = 1.5) -> dict[str, Any]:
        return _ipc_exchange(self.sock_path, {"command": list(args)}, timeout=timeout)

    def get_property(self, name: str, timeout: float = 1.0) -> Any:
        resp = self.command("get_property", name, timeout=timeout)
        return resp.get("data")

    def set_property(self, name: str, value: Any, timeout: float = 1.0) -> dict[str, Any]:
        return self.command("set_property", name, value, timeout=timeout)

    def dispatch_verb(self, verb: str, arg: str | None = None) -> dict[str, Any]:
        if verb not in CONTROL_VERBS:
            raise ValueError(f"unknown control verb: {verb!r}")
        if verb == "pause":
            self.set_property("pause", True)
            return {"ok": True, "paused": True}
        if verb == "resume":
            self.set_property("pause", False)
            return {"ok": True, "paused": False}
        if verb == "toggle":
            self.command("cycle", "pause")
            return {"ok": True, "paused": bool(self.get_property("pause"))}
        if verb == "speed":
            if arg is None:
                raise ValueError("speed verb requires a positive float argument")
            val = float(arg)
            if val <= 0:
                raise ValueError("speed must be greater than zero")
            self.set_property("speed", val)
            return {"ok": True, "speed": float(self.get_property("speed") or val)}
        if verb == "replay":
            self.command("seek", 0.0, "absolute")
            self.set_property("pause", False)
            pos = self.get_property("time-pos")
            return {"ok": True, "time_pos": float(pos) if pos is not None else 0.0, "paused": False}
        if verb == "stop":
            try:
                self.command("quit")
            except OSError:
                pass
            return {"ok": True, "stopped": True}
        if verb == "seek":
            if arg is None:
                raise ValueError("seek verb requires seconds (e.g. +10, -10, or 45)")
            ranges = self.get_property("seekable-ranges") or []
            cur = float(self.get_property("time-pos") or 0.0)
            if arg.startswith(("+", "-")):
                target = max(0.0, cur + float(arg))
            else:
                target = max(0.0, float(arg))
            max_end = max((float(r.get("end", 0.0)) for r in ranges if isinstance(r, dict)), default=None)
            if max_end is not None and max_end > 0.0:
                target = min(target, max_end)
            self.command("seek", target, "absolute")
            actual = self.get_property("time-pos")
            return {
                "ok": True,
                "requested": target,
                "time_pos": float(actual) if actual is not None else target,
                "seekable_ranges": ranges,
            }
        # status
        return {
            "ok": True,
            "time_pos": self.get_property("time-pos"),
            "paused": bool(self.get_property("pause")),
            "speed": self.get_property("speed"),
            "eof_reached": bool(self.get_property("eof-reached")),
            "seekable_ranges": self.get_property("seekable-ranges") or [],
        }


def control_active_session(verb: str, arg: str | None = None) -> dict[str, Any]:
    """Send one of the 8 published verbs to the active player in ``session.json``."""
    if verb not in CONTROL_VERBS:
        raise ValueError(f"unknown control verb: {verb!r}")
    sess = read_session()
    if sess is None:
        raise RuntimeError("no active fari playback session")
    sock_raw = str(sess.get("control_socket", "")).strip()
    if not sock_raw:
        raise RuntimeError("active session has no control socket")
    sock = Path(sock_raw)
    kind = str(sess.get("player_kind", "mpv"))
    if kind == "mpv":
        result = MpvIpcClient(sock).dispatch_verb(verb, arg)
    else:
        req: dict[str, Any] = {"verb": verb}
        if arg is not None:
            req["arg"] = arg
        result = _ipc_exchange(sock, req)
    result["session"] = sess
    return result


def preempt_active_player(grace_seconds: float = 0.5) -> bool:
    """Stop any currently active player so two voices never overlap."""
    sess = read_session()
    if sess is None:
        return False
    pid = int(sess.get("pid", 0))
    sock_raw = str(sess.get("control_socket", "")).strip()
    if sock_raw and Path(sock_raw).exists():
        try:
            control_active_session("stop")
        except Exception:
            pass
    deadline = time.monotonic() + grace_seconds
    while pid > 0 and pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    if pid > 0 and pid_alive(pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    clear_session(pid)
    return True


def spawn_linger_watchdog(pid: int, linger_seconds: float, sock_path: Path | None) -> None:
    """Detach a tiny background timer that closes a lingering player after ``linger_seconds``."""
    if pid <= 0 or linger_seconds <= 0:
        return
    code = (
        "import os, signal, time, pathlib\n"
        f"pid = {pid}\n"
        f"deadline = time.monotonic() + {linger_seconds!r}\n"
        f"sock = pathlib.Path({str(sock_path or '')!r})\n"
        "while time.monotonic() < deadline:\n"
        "    try:\n"
        "        os.kill(pid, 0)\n"
        "    except OSError:\n"
        "        break\n"
        "    time.sleep(0.25)\n"
        "else:\n"
        "    try:\n"
        "        os.kill(pid, signal.SIGTERM)\n"
        "    except OSError:\n"
        "        pass\n"
    )
    subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
