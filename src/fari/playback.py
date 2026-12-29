"""Published playback contracts: framed PCM header, session.json, IPC control, and preemption."""

from __future__ import annotations

import array
import json
import math
import os
import secrets
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from . import casting, catalog, credentials, dialects, errors, library, policy, prep, script, telemetry
from . import config as configlib
from .protocol import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH

PCM_STREAM_MAGIC = b"FARIPCM1"
PCM_HEADER_STRUCT = struct.Struct("<8sIHHI")  # magic, sample_rate, channels, sample_width, flags
PCM_FRAME_STRUCT = struct.Struct("<I")

SESSION_SCHEMA = "fari/session-1"
CONTROL_VERBS = frozenset({"pause", "resume", "toggle", "seek", "speed", "replay", "stop", "status"})
UI_MODE_VERBS = frozenset({"open", "settings"})
UI_SETTINGS_KEYS: tuple[str, ...] = (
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
)
OPUS_VALID_RATES = frozenset({8000, 12000, 16000, 24000, 48000})


def runtime_dir() -> Path:
    configured = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    root = Path(configured) / "fari" if configured else Path(f"/tmp/fari-{os.getuid()}")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def cache_dir() -> Path:
    configured = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(configured) if configured else (Path.home() / ".cache")
    root = base / "fari"
    root.mkdir(parents=True, exist_ok=True)
    return root


def catalog_cache_path() -> Path:
    return cache_dir() / "ui-catalog.json"


def ui_socket_path() -> Path:
    return runtime_dir() / "ui.sock"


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


class PcmResampler:
    """Streaming linear resampler for mono signed 16-bit PCM across rate boundaries."""

    def __init__(self, src_rate: int, dst_rate: int) -> None:
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError(f"sample rates must be positive: {src_rate} -> {dst_rate}")
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self._carry = b""
        self._prev: int | None = None
        self._in_offset = 0
        self._out_index = 0

    def process(self, pcm: bytes) -> bytes:
        if not pcm:
            return b""
        if self.src_rate == self.dst_rate:
            return pcm
        data = self._carry + pcm
        rem = len(data) % SAMPLE_WIDTH
        if rem:
            self._carry = data[-rem:]
            data = data[:-rem]
        else:
            self._carry = b""
        if not data:
            return b""
        src = array.array("h")
        src.frombytes(data)
        if sys.byteorder != "little":
            src.byteswap()
        n = len(src)
        dst = array.array("h")
        src_rate = self.src_rate
        dst_rate = self.dst_rate
        in_offset = self._in_offset
        out_index = self._out_index
        prev = self._prev
        while True:
            local_pos = (out_index * src_rate) / dst_rate - in_offset
            if local_pos > n - 1:
                break
            idx = math.floor(local_pos)
            frac = local_pos - idx
            s0 = prev if idx < 0 else src[idx]
            s1 = src[idx + 1] if idx + 1 < n else s0
            assert s0 is not None and s1 is not None
            val = int(round(s0 + (s1 - s0) * frac))
            dst.append(max(-32768, min(32767, val)))
            out_index += 1
        self._prev = src[-1]
        self._in_offset = in_offset + n
        self._out_index = out_index
        if sys.byteorder != "little":
            dst.byteswap()
        return dst.tobytes()

    def flush(self) -> bytes:
        if self.src_rate == self.dst_rate or self._prev is None:
            self._carry = b""
            return b""
        dst = array.array("h")
        while self._out_index * self.src_rate < self._in_offset * self.dst_rate:
            dst.append(self._prev)
            self._out_index += 1
        self._carry = b""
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


def _libexec_ui_candidates() -> list[Path]:
    """Candidate internal libexec paths for ``fari-ui``, ordered by prefix specificity."""
    candidates: list[Path] = []
    argv0 = (sys.argv[0] or "").strip() if sys.argv else ""
    if argv0:
        exe_path = Path(argv0)
        if not exe_path.is_absolute():
            found = shutil.which(argv0)
            exe_path = Path(found) if found else exe_path.resolve()
        if exe_path.parent.name == "bin":
            candidates.append(exe_path.parent.parent / "libexec" / "fari" / "fari-ui")
    if sys.prefix:
        candidates.append(Path(sys.prefix) / "libexec" / "fari" / "fari-ui")
    candidates.append(Path.home() / ".local" / "libexec" / "fari" / "fari-ui")

    seen: set[Path] = set()
    unique: list[Path] = []
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


def fari_ui_binary() -> str | None:
    """Resolve ``fari-ui`` via ``FARI_UI_BIN``, internal libexec, then ``PATH``."""
    override = os.environ.get("FARI_UI_BIN", "").strip()
    if override:
        return override if (os.path.isfile(override) and os.access(override, os.X_OK)) else None
    for candidate in _libexec_ui_candidates():
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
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
            raise FileNotFoundError(
                "fari-ui not found; install it with `make install-gui`, set FARI_UI_BIN, or set speech.player=auto"
            )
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
    """Send one of the 8 published verbs to the active player in ``session.json`` or resident ``fari-ui``."""
    if verb not in CONTROL_VERBS:
        raise ValueError(f"unknown control verb: {verb!r}")
    sess = read_session()
    if sess is not None:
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

    resident_sock = ui_socket_path()
    if resident_sock.exists():
        req = {"verb": verb}
        if arg is not None:
            req["arg"] = arg
        try:
            result = _ipc_exchange(resident_sock, req)
        except OSError as err:
            raise RuntimeError("no active fari playback session") from err
        result["session"] = {
            "player_kind": "fari-ui",
            "control_socket": str(resident_sock),
        }
        return result
    raise RuntimeError("no active fari playback session")


def preempt_active_player(grace_seconds: float = 0.5) -> bool:
    """Stop any currently active player so two voices never overlap."""
    stopped_any = False
    stopped_sock: Path | None = None
    sess = read_session()
    if sess is not None:
        pid = int(sess.get("pid", 0))
        sock_raw = str(sess.get("control_socket", "")).strip()
        if sock_raw and Path(sock_raw).exists():
            stopped_sock = Path(sock_raw)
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
        stopped_any = True

    resident_sock = ui_socket_path()
    if resident_sock.exists() and resident_sock != stopped_sock:
        try:
            resp = _ipc_exchange(resident_sock, {"verb": "stop_playback"}, timeout=0.4)
            if resp.get("ok") is True:
                stopped_any = True
        except OSError:
            pass
    return stopped_any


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


def _privacy_badge(spec: catalog.RouteSpec, today: date) -> str:
    if spec.is_local:
        return "local"
    eff = spec.privacy.effective(today)
    if eff.training_claim == "none" and eff.retention_claim == "zero":
        return "ZDR"
    if eff.training_claim == "none":
        return f"no-train/{eff.retention_claim}"
    return "cloud"


_PROVIDER_GROUP_ORDER = {
    "local": 0,
    "gemini": 1,
    "openai": 2,
    "elevenlabs": 3,
    "openrouter": 4,
}

_PROVIDER_GROUP_NAMES = {
    "local": "On this computer",
    "gemini": "Google",
    "openai": "OpenAI",
    "elevenlabs": "ElevenLabs",
    "openrouter": "OpenRouter",
}

_SOURCE_KIND_LABELS = {
    "keyring": "keyring",
    "pass": "pass",
    "rbw": "rbw",
    "env": "env",
    "authinfo": "legacy authinfo",
}

_ROUTE_DISPLAY_NAMES = {
    "local:kokoro": "Kokoro",
    "openrouter:kokoro-82m": "Kokoro 82M",
    "openrouter:gemini-3.8-flash-lite-tts": "Gemini 3.8 Flash Lite",
    "openrouter:gemini-3.8-flash-tts": "Gemini 3.8 Flash",
    "openrouter:qwen3-tts": "Qwen3 TTS 1.7B",
    "openrouter:eleven-v4-turbo": "Eleven v4 Turbo",
    "openrouter:eleven-v4": "Eleven v4",
    "gemini:gemini-3.8-flash-lite-tts": "Gemini 3.8 Flash Lite",
    "gemini:gemini-3.8-flash-tts": "Gemini 3.8 Flash",
    "openai:gpt-4o-mini-tts": "GPT-4o mini TTS",
}


def _route_display_name(spec: catalog.RouteSpec) -> str:
    known = _ROUTE_DISPLAY_NAMES.get(spec.route)
    if known:
        return known
    tail = spec.route.split(":", 1)[1] if ":" in spec.route else spec.route
    parts = [p for p in tail.replace("_", "-").split("-") if p]
    formatted: list[str] = []
    for part in parts:
        low = part.lower()
        if low in {"tts", "gpt"}:
            formatted.append(low.upper())
        elif low.startswith("v") and len(low) > 1 and low[1].isdigit():
            formatted.append(low)
        elif any(ch.isdigit() for ch in part):
            formatted.append(part.upper() if low.endswith(("m", "b")) else part)
        else:
            formatted.append(part.capitalize())
    return " ".join(formatted) if formatted else spec.route


def _route_subtitle(spec: catalog.RouteSpec) -> str:
    parts: list[str] = []
    if spec.voices:
        n = len(spec.voices)
        parts.append(f"{n} voice" if n == 1 else f"{n} voices")
    caps = set(spec.capabilities)
    if "multi_speaker_2" in caps and "style" in caps:
        parts.append("style, 2 speakers")
    elif "multi_speaker_2" in caps:
        parts.append("two speakers")
    elif "style" in caps:
        parts.append("style prompts")
    if not parts and "streaming" in caps:
        parts.append("streaming")
    if spec.provider == "openrouter":
        parts.append("via OpenRouter")
    return ", ".join(parts)


def _declared_provider_tier(
    configured: dict[str, Any],
    spec: catalog.RouteSpec,
    *,
    state_keys: Mapping[str, Any] | None = None,
) -> str:
    skeys = credentials.read_keys_state() if state_keys is None else state_keys
    _, state_entry = credentials.lookup_key_entry(skeys, spec.provider, spec.auth_host)
    if isinstance(state_entry, Mapping) and state_entry.get("tier") is not None:
        raw = str(state_entry.get("tier", "unknown")).strip().lower()
        if raw:
            return raw
    keys_cfg = configured.get("keys")
    if not isinstance(keys_cfg, dict):
        return "unknown"
    _, entry = credentials.lookup_key_entry(keys_cfg, spec.provider, spec.auth_host)
    if not isinstance(entry, dict):
        return "unknown"
    raw = str(entry.get("tier", "unknown")).strip().lower()
    return raw or "unknown"


def _provider_group_name(provider: str) -> str:
    low = (provider or "").strip().lower()
    known = _PROVIDER_GROUP_NAMES.get(low)
    if known:
        return known
    if low:
        return provider.capitalize()
    return "Models"


def _provider_group_meta(
    configured: dict[str, Any],
    spec: catalog.RouteSpec,
    *,
    state_keys: Mapping[str, Any] | None = None,
    key_records: Mapping[str, Mapping[str, Any]] | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str, str]:
    """Return ``(group, group_note, tier)`` for ``spec`` without decrypting secrets."""
    if spec.is_local or spec.provider == "local":
        return "On this computer", "private", "free"
    declared = _declared_provider_tier(configured, spec, state_keys=state_keys)
    group = _provider_group_name(spec.provider)
    if spec.provider == "gemini":
        if declared == "free":
            tier = "free tier"
        elif declared in {"paid", "zdr_enterprise"}:
            tier = "paid"
        else:
            tier = "free tier" if spec.free_tier_privacy is not None else "paid"
    elif spec.provider == "openrouter":
        tier = "paid" if spec.is_metered else "free"
    elif not spec.is_metered:
        tier = "free"
    elif declared == "free":
        tier = "free tier"
    else:
        tier = "paid"

    rec: Mapping[str, Any] | None = None
    if key_records is not None:
        rec = key_records.get(spec.provider.strip().lower())
    else:
        snaps = credentials.snapshot_keys(configured, environ=environ)
        for item in snaps:
            if str(item.get("provider", "")).strip().lower() == spec.provider.strip().lower():
                rec = item
                break

    src_lbl = ""
    if isinstance(rec, Mapping) and rec.get("configured"):
        src_lbl = _SOURCE_KIND_LABELS.get(str(rec.get("source_kind", "")).strip().lower(), "")

    if not src_lbl:
        return group, "no key set", tier
    if not credentials.provider_tier_applicable(spec.provider):
        return group, src_lbl, tier
    return group, f"{src_lbl}, {tier}", tier


def _route_zdr_blocked(
    spec: catalog.RouteSpec | None,
    *,
    strict_zdr: bool,
    declared_tier: str,
) -> bool:
    """Report whether strict ZDR blocks ``spec`` for the active key tier."""
    if not strict_zdr or spec is None or spec.is_local:
        return False
    if declared_tier == "zdr_enterprise":
        return False
    return spec.privacy.retention_claim != "zero"


def _median_first_audio_ms_by_route() -> dict[str, int]:
    """Compute per-route median first-audio latency (ms) from fari telemetry."""
    try:
        entries = telemetry.read_events()
    except Exception:
        return {}
    samples: dict[str, list[float]] = {}
    for entry in entries:
        route = str(entry.get("route", "")).strip()
        if not route:
            continue
        timings = entry.get("stage_timings")
        if not isinstance(timings, dict):
            continue
        val = timings.get("first_audio_seconds")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            samples.setdefault(route, []).append(float(val))
    medians: dict[str, int] = {}
    for route, vals in samples.items():
        if vals:
            medians[route] = int(round(statistics.median(vals) * 1000.0))
    return medians


def _build_snapshot_settings(
    configured: dict[str, Any],
    *,
    explained: dict[str, Any] | None = None,
    config_path: Path | None = None,
    settings_path: Path | None = None,
    environ: dict[str, str] | None = None,
    cli_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build the per-key settings metadata block for the overlay Settings view."""
    report = (
        explained
        if isinstance(explained, dict)
        else configlib.explain(
            path=config_path,
            environ=environ,
            settings=settings_path,
            cli_overrides=cli_overrides,
        )
    )
    exp_values = report.get("values") if isinstance(report, dict) else None
    if not isinstance(exp_values, dict):
        exp_values = {}

    out: dict[str, dict[str, Any]] = {}
    for dotted in UI_SETTINGS_KEYS:
        sec, key = dotted.split(".", 1)
        exp = exp_values.get(dotted)
        if isinstance(exp, dict):
            value = exp.get("value")
            origin = str(exp.get("origin", "default"))
            config_value = exp.get("config_value")
        else:
            value = configlib.DEFAULTS[sec][key]
            origin = "default"
            config_value = value
        sec_cfg = configured.get(sec)
        if origin not in {"env", "cli"} and isinstance(sec_cfg, dict) and key in sec_cfg and sec_cfg[key] != value:
            value = sec_cfg[key]
        out[dotted] = {
            "value": value,
            "origin": origin,
            "config_value": config_value,
        }
    return out


def _resolve_latest_take(environ: dict[str, str] | None = None) -> library.Take | None:
    """Locate the latest retained take in the active library root."""
    try:
        root = library.resolve_root(environ=environ).path
    except library.LibraryError:
        return None
    take = library.latest_take(root)
    if take is not None:
        return take
    readings = library.list_readings(root, limit=1)
    if not readings:
        return None
    latest_take_id = readings[0].get("latest_take_id")
    if not latest_take_id:
        return None
    candidate = root / "readings" / str(readings[0]["id"]) / "takes" / str(latest_take_id)
    if (candidate / "take.json").is_file():
        try:
            return library.Take.open_path(candidate, root=root)
        except (OSError, ValueError, library.LibraryError):
            return None
    return None


def _join_label_list(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _build_expression_hints(
    active_family: str,
    active_is_local: bool,
    fallback_families: list[str],
    *,
    active_route: str = "",
    active_spec: catalog.RouteSpec | None = None,
    fallback_routes: list[tuple[str, str, catalog.RouteSpec | None]] | None = None,
) -> dict[str, str]:
    """Build honest, plain-English hints describing what each active route honors."""
    clean_hint = "One voice reads everything straight through, with only light text cleanup."
    speakers_hint = "Each speaker gets their own voice, read plainly."

    route_entries: list[tuple[str, str, catalog.RouteSpec | None]] = [
        (active_family, active_route, active_spec)
    ]
    if fallback_routes is not None:
        route_entries.extend(fallback_routes)
    else:
        for fam in fallback_families:
            route_entries.append((fam, "local:kokoro" if fam == "kokoro" else "", None))

    expressive_labels: list[str] = []
    plain_labels: list[str] = []
    for fam, route_id, spec in route_entries:
        if not fam or fam == "fixture":
            continue
        label = casting.family_label(fam)
        if route_id or spec is not None:
            prof = dialects.dialect_for_route(route_id, spec)
            honors = prof.honors_delivery
        else:
            honors = fam in {"gemini", "openai", "elevenlabs"}
        if honors:
            if label not in expressive_labels:
                expressive_labels.append(label)
        else:
            if label not in plain_labels and label not in expressive_labels:
                plain_labels.append(label)
    # Remove any label from plain_labels if another active route in that family honors delivery.
    plain_labels = [lbl for lbl in plain_labels if lbl not in expressive_labels]

    if expressive_labels and plain_labels:
        exp_phrase = _join_label_list(expressive_labels)
        plain_phrase = _join_label_list(plain_labels)
        exp_verb = "plays" if len(expressive_labels) == 1 else "play"
        keep_verb = "keeps" if len(plain_labels) == 1 else "keep"
        read_verb = "reads" if len(plain_labels) == 1 else "read"
        directed_hint = (
            f"Each speaker gets their own voice, and {exp_phrase} {exp_verb} the mood of each line. "
            f"{plain_phrase} {keep_verb} the voices and {read_verb} the mood plainly."
        )
    elif expressive_labels:
        exp_phrase = _join_label_list(expressive_labels)
        exp_verb = "plays" if len(expressive_labels) == 1 else "play"
        directed_hint = f"Each speaker gets their own voice, and {exp_phrase} {exp_verb} the mood of each line."
    elif active_family == "kokoro" and active_is_local and len(plain_labels) <= 1:
        directed_hint = (
            "Each speaker gets their own voice, with pauses where the scene needs them. "
            "Kokoro reads the mood plainly."
        )
    else:
        all_plain = plain_labels or [casting.family_label(active_family)]
        all_phrase = _join_label_list(all_plain)
        verb = "reads" if len(all_plain) == 1 else "read"
        directed_hint = f"Each speaker gets their own voice. {all_phrase} {verb} the mood plainly."

    return {
        "clean": clean_hint,
        "speakers": speakers_hint,
        "directed": directed_hint,
    }


def _build_snapshot_cast(
    configured: dict[str, Any],
    loaded: dict[str, catalog.RouteSpec],
    *,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build the top-level ``cast`` object for the Settings UI snapshot contract."""
    speech_cfg = configured.get("speech", {})
    active_route = str(speech_cfg.get("route", "local:kokoro") or "local:kokoro").strip()
    fallback_route = str(speech_cfg.get("fallback_route", "") or "").strip()
    local_fallback = bool(speech_cfg.get("local_fallback", True))

    active_spec = loaded.get(active_route)
    active_is_local = (
        active_spec.is_local if active_spec is not None else active_route.startswith(("local:", "fixture:"))
    )
    active_family = casting.route_family(active_spec if active_spec is not None else active_route)

    active_family_order: list[str] = []
    fallback_families: list[str] = []
    fallback_route_entries: list[tuple[str, str, catalog.RouteSpec | None]] = []
    if active_family != "fixture":
        active_family_order.append(active_family)
    if not active_is_local:
        if fallback_route and fallback_route in loaded:
            fb_spec = loaded[fallback_route]
            fb_fam = casting.route_family(fb_spec)
            if fb_fam != "fixture":
                if fb_fam not in active_family_order:
                    active_family_order.append(fb_fam)
                if fb_fam != active_family and fb_fam not in fallback_families:
                    fallback_families.append(fb_fam)
                fallback_route_entries.append((fb_fam, fallback_route, fb_spec))
        if local_fallback and "kokoro" in {
            casting.route_family(s) for s in loaded.values() if s.provider != "fixture"
        }:
            if "kokoro" not in active_family_order:
                active_family_order.append("kokoro")
            if active_family != "kokoro" and "kokoro" not in fallback_families:
                fallback_families.append("kokoro")
            fallback_route_entries.append(("kokoro", "local:kokoro", loaded.get("local:kokoro")))
    active_families = set(active_family_order)

    by_family: dict[str, list[catalog.RouteSpec]] = {}
    for spec in loaded.values():
        if spec.provider == "fixture":
            continue
        fam = casting.route_family(spec)
        if fam == "fixture":
            continue
        by_family.setdefault(fam, []).append(spec)

    def _roster_rep(fam: str, specs: list[catalog.RouteSpec]) -> catalog.RouteSpec:
        if fam == "kokoro":
            for s in specs:
                if s.route == "local:kokoro":
                    return s
        if fam == "elevenlabs":
            for s in specs:
                if s.provider == "elevenlabs":
                    return s
        if fam == "gemini":
            for s in specs:
                if s.provider == "gemini":
                    return s
        for s in specs:
            if s.route == active_route:
                return s
        return sorted(specs, key=lambda s: s.route)[0]

    def _narrator_rep(fam: str, specs: list[catalog.RouteSpec]) -> catalog.RouteSpec:
        for s in specs:
            if s.route == active_route:
                return s
        for s in specs:
            if fallback_route and s.route == fallback_route:
                return s
        return _roster_rep(fam, specs)

    ordered_families: list[str] = []
    for fam in active_family_order:
        if fam in by_family and fam not in ordered_families:
            ordered_families.append(fam)
    for fam in casting.FAMILY_ORDER:
        if fam in by_family and fam not in ordered_families:
            ordered_families.append(fam)
    for fam in sorted(by_family):
        if fam not in ordered_families:
            ordered_families.append(fam)

    pins: dict[str, dict[str, str]] = {}
    raw_cast = configured.get("cast")
    if isinstance(raw_cast, dict):
        for speaker in sorted(raw_cast):
            entry = raw_cast[speaker]
            if not isinstance(entry, dict):
                continue
            raw_voices = entry.get("voices")
            if not isinstance(raw_voices, dict):
                continue
            vmap = {
                str(fam).strip(): str(vid).strip()
                for fam, vid in sorted(raw_voices.items())
                if str(fam).strip() and str(vid).strip()
            }
            if vmap:
                pins[str(speaker)] = vmap

    pins_lower = {sp.strip().lower(): vmap for sp, vmap in pins.items()}

    families_out: list[dict[str, Any]] = []
    summary_out: dict[str, str] = {}
    for fam in ordered_families:
        specs = by_family[fam]
        roster_spec = _roster_rep(fam, specs)
        narr_spec = _narrator_rep(fam, specs)
        voices_out = [casting.describe_voice(fam, v).to_dict() for v in casting.all_voices(roster_spec)]
        families_out.append(
            {
                "id": fam,
                "label": casting.family_label(fam),
                "active": fam in active_families,
                "voices": voices_out,
            }
        )
        try:
            narrator_voice = catalog.resolve_route_voice(narr_spec, speech_cfg)
        except ValueError:
            narrator_voice = narr_spec.default_voice or (narr_spec.voices[0] if narr_spec.voices else "")
        narrator_label = casting.describe_voice(fam, narrator_voice).label if narrator_voice else ""
        pinned_count = sum(1 for vmap in pins.values() if fam in vmap)
        if pinned_count > 0:
            summary_out[fam] = f"Narrator {narrator_label}, {pinned_count} pinned, others chosen per reading"
        else:
            summary_out[fam] = f"Narrator {narrator_label}, others chosen per reading"

    last_reading: dict[str, Any] | None = None
    latest_take = _resolve_latest_take(environ)
    if latest_take is not None and latest_take.brief_path is not None:
        brief = script.read_brief(latest_take.brief_path)
        if brief is not None:
            run_id = latest_take.id
            speakers_rows: list[dict[str, Any]] = []
            for member in brief.cast:
                if not member.name:
                    continue
                is_narr = (
                    member.is_narrator
                    or member.name.lower() == "narrator"
                    or (bool(brief.narrator) and member.name.lower() == brief.narrator.lower())
                )
                pin_map = pins.get(member.name) or pins_lower.get(member.name.lower()) or {}
                speakers_rows.append(
                    {
                        "name": member.name,
                        "is_narrator": bool(is_narr),
                        "voices": dict(sorted(member.voices.items())),
                        "pinned_families": sorted(pin_map.keys()),
                    }
                )
            # Narrator always appears first, preserving appearance order for others.
            speakers_rows.sort(key=lambda row: (0 if row["is_narrator"] else 1))
            last_reading = {
                "run_id": run_id,
                "speakers": speakers_rows,
            }

    return {
        "families": families_out,
        "pins": pins,
        "last_reading": last_reading,
        "summary": summary_out,
        "expression_hints": _build_expression_hints(
            active_family,
            active_is_local,
            fallback_families,
            active_route=active_route,
            active_spec=active_spec,
            fallback_routes=fallback_route_entries,
        ),
    }


def build_ui_snapshot(
    configured: dict[str, Any],
    *,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    explained: dict[str, Any] | None = None,
    config_path: Path | None = None,
    settings_path: Path | None = None,
    environ: dict[str, str] | None = None,
    cli_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the JSON snapshot of configured setups, catalog routes, badges, and prices for ``fari-ui``."""
    now = date.today() if today is None else today
    loaded = catalog.load_catalog() if route_catalog is None else route_catalog
    ranked = catalog.rank_routes(loaded, include_fixtures=False, today=now)
    grouped_routes = sorted(
        ranked,
        key=lambda spec: (
            _PROVIDER_GROUP_ORDER.get(spec.provider, 99),
            spec.provider if spec.provider not in _PROVIDER_GROUP_ORDER else "",
        ),
    )
    first_audio_ms = _median_first_audio_ms_by_route()
    state_keys = credentials.read_keys_state(environ=environ)
    key_items = credentials.snapshot_keys(configured, route_catalog=loaded, environ=environ)
    key_records_by_provider: dict[str, Mapping[str, Any]] = {}
    for rec in key_items:
        pkey = str(rec.get("provider", "")).strip().lower()
        if pkey and (pkey not in key_records_by_provider or rec.get("configured")):
            key_records_by_provider[pkey] = rec
    keys_map = configured.get("keys")
    cfg_keys = keys_map if isinstance(keys_map, dict) else None

    def _passive_prep_reason(backend: str) -> str:
        canonical = prep.resolve_backend(backend)
        if canonical in {"", "none"}:
            return ""
        spec = prep.BACKEND_SPECS.get(canonical)
        if spec is None:
            return "unknown backend"
        if spec.kind == "cli":
            return "" if shutil.which(spec.command) is not None else f"{spec.command} is not installed"
        if credentials.has_credential_configured(
            spec.name,
            auth_host=spec.auth_host,
            env_vars=spec.env_vars,
            keys_config=cfg_keys,
            state_keys=state_keys,
            environ=environ,
        ):
            return ""
        entry = prep.curated_backend(canonical)
        return f"needs a {entry.provider if entry else canonical} key"

    strict_zdr = bool(configured.get("routing", {}).get("zdr", False))
    items: list[dict[str, Any]] = []
    setups = configured.get("setups") or {}
    if isinstance(setups, dict):
        for name in sorted(setups):
            entry = setups[name]
            if not isinstance(entry, dict):
                continue
            route_id = str(entry.get("route", "")).strip() or "local:kokoro"
            spec = loaded.get(route_id)
            badge = _privacy_badge(spec, now) if spec is not None else "cloud"
            price = round(spec.estimate_usd(1000, today=now, use_standard_only=True), 5) if spec is not None else 0.0
            declared_tier = (
                _declared_provider_tier(configured, spec, state_keys=state_keys)
                if spec is not None
                else "unknown"
            )
            eff_price = (
                0.0
                if (spec is None or not spec.is_metered or declared_tier == "free")
                else round(spec.estimate_usd(1000, today=now, use_standard_only=False), 6)
            )
            is_local = bool(spec.is_local) if spec is not None else route_id.startswith("local:")
            cost_basis = "local" if is_local else ("free" if eff_price <= 0.0 else "metered")
            tier = (
                _provider_group_meta(
                    configured,
                    spec,
                    state_keys=state_keys,
                    key_records=key_records_by_provider,
                    environ=environ,
                )[2]
                if spec is not None
                else ("paid" if price > 0.0 else "free")
            )
            sub = _route_display_name(spec) if spec is not None else route_id
            voice = str(entry.get("voice", "")).strip()
            if voice:
                sub = f"{sub}, {voice}"
            item: dict[str, Any] = {
                "kind": "setup",
                "id": name,
                "label": name,
                "name": name,
                "subtitle": sub,
                "group": "Your setups",
                "group_note": "saved",
                "tier": tier,
                "route": route_id,
                "badge": badge,
                "price_per_1k": price,
                "effective_usd_per_1k": eff_price,
                "is_local": is_local,
                "cost_basis": cost_basis,
                "prep_backend": str(entry.get("prep_backend", "")).strip(),
                "zdr_blocked": _route_zdr_blocked(
                    spec, strict_zdr=strict_zdr, declared_tier=declared_tier
                ),
            }
            if route_id in first_audio_ms:
                item["first_audio_ms"] = first_audio_ms[route_id]
            items.append(item)

    for spec in grouped_routes:
        declared_tier = _declared_provider_tier(configured, spec, state_keys=state_keys)
        eff_price = (
            0.0
            if (not spec.is_metered or declared_tier == "free")
            else round(spec.estimate_usd(1000, today=now, use_standard_only=False), 6)
        )
        cost_basis = "local" if spec.is_local else ("free" if eff_price <= 0.0 else "metered")
        group, group_note, tier = _provider_group_meta(
            configured,
            spec,
            state_keys=state_keys,
            key_records=key_records_by_provider,
            environ=environ,
        )
        item = {
            "kind": "route",
            "id": spec.route,
            "label": spec.route,
            "name": _route_display_name(spec),
            "subtitle": _route_subtitle(spec),
            "group": group,
            "group_note": group_note,
            "tier": tier,
            "route": spec.route,
            "badge": _privacy_badge(spec, now),
            "price_per_1k": round(spec.estimate_usd(1000, today=now, use_standard_only=True), 5),
            "effective_usd_per_1k": eff_price,
            "is_local": bool(spec.is_local),
            "cost_basis": cost_basis,
            "prep_backend": "",
            "zdr_blocked": _route_zdr_blocked(
                spec, strict_zdr=strict_zdr, declared_tier=declared_tier
            ),
        }
        if spec.route in first_audio_ms:
            item["first_audio_ms"] = first_audio_ms[spec.route]
        items.append(item)

    speech_cfg = configured.get("speech", {})
    routing_cfg = configured.get("routing", {})
    prep_cfg = configured.get("prep", {})
    prep_enabled = bool(prep_cfg.get("enabled", False))
    def _prep_declared_tier(backend: str) -> str:
        canonical = prep.resolve_backend(backend)
        p_spec = prep.BACKEND_SPECS.get(canonical)
        if p_spec is None:
            return "unknown"
        if p_spec.cost_basis == "free":
            return "free"
        if p_spec.is_subscription_cli:
            return "subscription"
        _, state_entry = credentials.lookup_key_entry(state_keys, p_spec.name, p_spec.auth_host)
        if isinstance(state_entry, Mapping) and state_entry.get("tier") is not None:
            raw = str(state_entry.get("tier", "unknown")).strip().lower()
            if raw:
                return raw
        if isinstance(cfg_keys, Mapping):
            _, cfg_entry = credentials.lookup_key_entry(cfg_keys, p_spec.name, p_spec.auth_host)
            if isinstance(cfg_entry, Mapping) and cfg_entry.get("tier") is not None:
                raw = str(cfg_entry.get("tier", "unknown")).strip().lower()
                if raw:
                    return raw
        return "unknown"

    prep_entries, effective_prep_entry, fallback_prep_entry = prep.describe_entries(
        configured, reason_fn=_passive_prep_reason
    )
    for row in prep_entries:
        row["usd_per_1k"] = round(
            prep.estimate_prep_usd(
                str(row.get("backend", "")),
                1000,
                declared_tier=_prep_declared_tier(str(row.get("backend", ""))),
                model=str(row.get("model", "")),
            ),
            6,
        )
    prep_errors = prep.prep_config_errors(configured)
    prep_error = "; ".join(prep_errors)
    by_id = {row["id"]: row for row in prep_entries}
    configured_entry_id = str(prep_cfg.get("entry", "")).strip()
    selected_entry = by_id.get(configured_entry_id) if configured_entry_id else None
    if configured_entry_id and selected_entry is None:
        default_prep = "none"
        prep_on = ""
        default_backend = str(configlib.DEFAULTS["prep"]["backend"])
        default_entry = prep.curated_backend(default_backend)
        default_model = default_entry.models[0].id if default_entry is not None else ""
    elif selected_entry is not None and selected_entry["enabled"] and selected_entry["available"]:
        default_backend = str(selected_entry["backend"])
        default_model = str(selected_entry["model"])
        prep_on = default_backend
        default_prep = default_backend if prep_enabled else "none"
    else:
        configured_prep = prep.resolve_backend(str(prep_cfg.get("backend", "")))
        default_prep = (
            configured_prep if (prep_enabled and configured_prep not in {"", "none"}) else "none"
        )
        prep_on = configured_prep if configured_prep not in {"", "none"} else ""
        default_backend = prep_on or str(configlib.DEFAULTS["prep"]["backend"])
        default_entry = prep.curated_backend(default_backend)
        default_model = str(prep_cfg.get("model", "")).strip() if prep_on else ""
        if not default_model and default_entry is not None:
            enabled_model = next(
                (
                    m
                    for m in default_entry.models
                    if (cand := by_id.get(f"{default_entry.backend}:{m.id}")) is not None
                    and cand["enabled"]
                ),
                None,
            )
            default_model = enabled_model.id if enabled_model is not None else ""

    return {
        "schema": "fari/ui-catalog-1",
        "default_route": str(speech_cfg.get("route", "local:kokoro")) or "local:kokoro",
        "default_setup": str(routing_cfg.get("setup", "")).strip(),
        "default_prep": default_prep,
        "prep_on_backend": prep_on or default_backend,
        "prep_default_backend": default_backend,
        "prep_default_model": default_model,
        "prep_entry": effective_prep_entry,
        "prep_fallback_entry": fallback_prep_entry,
        "prep_entries": prep_entries,
        "prep_items": prep_snapshot_items(
            default_backend,
            reason_fn=_passive_prep_reason,
            tier_fn=_prep_declared_tier,
        ),
        "retry_headroom": policy.DEFAULT_RETRY_HEADROOM,
        "prep": {
            "error": prep_error,
            "errors": prep_errors,
        },
        "keys": key_items,
        "settings": _build_snapshot_settings(
            configured,
            explained=explained,
            config_path=config_path,
            settings_path=settings_path,
            environ=environ,
            cli_overrides=cli_overrides,
        ),
        "cast": _build_snapshot_cast(configured, loaded, environ=environ),
        "items": items,
    }


def _prep_badge(backend: str, model: str = "") -> str:
    return prep.prep_badge(backend, model)


def prep_snapshot_items(
    default_backend: str,
    *,
    reason_fn: Callable[[str], str] | None = None,
    tier_fn: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """The curated prep backends for the overlay's dropdown: the default first, then API
    backends, then subscription CLIs, each with its best model and the alternatives."""
    get_reason = prep.unavailable_reason if reason_fn is None else reason_fn
    entries = list(prep.PREP_CATALOG)
    entries.sort(key=lambda e: (e.backend != default_backend, e.group != "API"))
    out: list[dict[str, Any]] = []
    for entry in entries:
        best = next((m for m in entry.models if m.default_enabled), entry.models[0])
        reason = get_reason(entry.backend)
        declared_tier = tier_fn(entry.backend) if tier_fn is not None else "unknown"
        out.append(
            {
                "backend": entry.backend,
                "name": best.name,
                "short": best.short,
                "provider": entry.provider,
                "group": entry.group,
                "badge": _prep_badge(entry.backend, best.id),
                "available": not reason,
                "reason": reason,
                "model": best.id,
                "usd_per_1k": round(
                    prep.estimate_prep_usd(
                        entry.backend, 1000, declared_tier=declared_tier, model=best.id
                    ),
                    6,
                ),
                "models": [
                    {
                        "id": m.id,
                        "name": m.name,
                        "short": m.short,
                        "default_enabled": m.default_enabled,
                        "note": m.note,
                        "usd_per_1k": round(
                            prep.estimate_prep_usd(
                                entry.backend, 1000, declared_tier=declared_tier, model=m.id
                            ),
                            6,
                        ),
                    }
                    for m in entry.models
                ],
            }
        )
    return out


def saved_speed(fallback: float) -> float:
    """Return the listening speed ``fari-ui`` remembers, or ``fallback`` when it has none."""
    try:
        raw = json.loads((configlib.state_dir() / "player.json").read_text(encoding="utf-8"))
        value = float(raw["speed"])
    except (OSError, ValueError, KeyError, TypeError):
        return fallback
    return value if 0.25 <= value <= 4.0 else fallback


def write_ui_snapshot(
    configured: dict[str, Any],
    *,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    config_path: Path | None = None,
) -> Path:
    """Atomically write the route/setup catalog cache for ``fari-ui`` under ``XDG_CACHE_HOME/fari``."""
    snapshot = build_ui_snapshot(
        configured,
        today=today,
        route_catalog=route_catalog,
        config_path=config_path,
    )
    path = catalog_cache_path()
    tmp = path.with_name(f".ui-catalog.{os.getpid()}.tmp")
    # Written before a reading plays, so it takes the encoder's fast path without indentation.
    tmp.write_text(json.dumps(snapshot, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def refresh_ui_snapshot(
    configured: dict[str, Any],
    *,
    config_path: Path | None = None,
) -> Path | None:
    """Best-effort refresh of the cached ``fari-ui`` catalog snapshot."""
    try:
        return write_ui_snapshot(configured, config_path=config_path)
    except Exception:
        return None


def probe_resident_ui(timeout: float = 1.0) -> dict[str, Any] | None:
    """Query the resident ``fari-ui`` control socket with ``status``; return None if unreachable."""
    sock = ui_socket_path()
    if not sock.exists():
        return None
    try:
        resp = _ipc_exchange(sock, {"verb": "status"}, timeout=timeout)
    except OSError:
        return None
    if resp.get("ok") is True:
        return resp
    return None


def resident_status(timeout: float = 1.0) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return the normalized resident status dict and raw IPC response."""
    sock = ui_socket_path()
    raw = probe_resident_ui(timeout=timeout)
    if raw is None:
        return (
            {
                "running": False,
                "socket": str(sock),
                "mode": None,
                "job_state": None,
            },
            None,
        )
    mode = str(raw.get("mode", "")).strip() or None
    job_state = str(raw.get("job_state", "")).strip() or None
    return (
        {
            "running": True,
            "socket": str(sock),
            "mode": mode,
            "job_state": job_state,
        },
        raw,
    )


def resident_is_busy(raw_status: dict[str, Any] | None) -> bool:
    """Return True if the resident overlay is currently playing audio or running a job."""
    if not isinstance(raw_status, dict):
        return False
    if raw_status.get("job_running") is True:
        return True
    job_state = str(raw_status.get("job_state") or "").strip().lower()
    if job_state == "loading":
        return True
    if job_state == "playing":
        return raw_status.get("eof_reached") is not True
    if (
        raw_status.get("has_audio") is True
        and raw_status.get("paused") is False
        and raw_status.get("eof_reached") is not True
    ):
        return True
    return False


def start_resident_ui(configured: dict[str, Any], *, ready_timeout: float = 3.0) -> dict[str, Any]:
    """Start the resident ``fari-ui`` overlay hidden if it is not already running."""
    sock_path = ui_socket_path()
    if probe_resident_ui(timeout=0.5) is not None:
        return {
            "ok": True,
            "action": "already_running",
            "socket": str(sock_path),
        }

    snap_path: Path | None = None
    try:
        snap_path = write_ui_snapshot(configured)
    except OSError:
        snap_path = None

    exe = fari_ui_binary()
    if not exe:
        raise FileNotFoundError(
            "fari-ui executable not found; install it with `make install-gui` or set FARI_UI_BIN"
        )

    cmd = [
        exe,
        "--mode",
        "resident",
        "--hidden",
        "--control-socket",
        str(sock_path),
        "--overlay",
    ]
    if snap_path is not None:
        cmd.extend(["--catalog-json", str(snap_path)])

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    deadline = time.monotonic() + max(0.1, ready_timeout)
    delay = 0.01
    while time.monotonic() < deadline:
        if probe_resident_ui(timeout=0.3) is not None:
            return {
                "ok": True,
                "action": "started",
                "pid": proc.pid,
                "socket": str(sock_path),
                "command": cmd,
            }
        rc = proc.poll()
        if rc is not None:
            if rc == 0 and probe_resident_ui(timeout=0.5) is not None:
                return {
                    "ok": True,
                    "action": "already_running",
                    "socket": str(sock_path),
                }
            raise RuntimeError(f"resident overlay exited with status {rc}")
        time.sleep(delay)
        delay = min(0.05, delay * 1.5)

    if probe_resident_ui(timeout=0.3) is not None:
        return {
            "ok": True,
            "action": "started",
            "pid": proc.pid,
            "socket": str(sock_path),
            "command": cmd,
        }
    raise RuntimeError(f"resident overlay did not open control socket {sock_path}")


def stop_resident_ui(*, timeout: float = 2.0) -> dict[str, Any]:
    """Send ``stop`` to the resident overlay if running and wait briefly for it to close."""
    sock_path = ui_socket_path()
    if probe_resident_ui(timeout=0.5) is None:
        return {
            "ok": True,
            "stopped": False,
            "socket": str(sock_path),
        }
    try:
        _ipc_exchange(sock_path, {"verb": "stop"}, timeout=1.0)
    except OSError:
        pass
    deadline = time.monotonic() + max(0.1, timeout)
    while time.monotonic() < deadline:
        if probe_resident_ui(timeout=0.15) is None:
            break
        time.sleep(0.02)
    sess = read_session()
    if sess is not None and str(sess.get("control_socket", "")).strip() == str(sock_path):
        clear_session()
    return {
        "ok": True,
        "stopped": True,
        "socket": str(sock_path),
    }


def _ui_sockets() -> list[tuple[Path, dict[str, Any]]]:
    """Where an overlay may listen, with its session: the active player first, then the resident one."""
    candidates: list[tuple[Path, dict[str, Any]]] = []
    sess = read_session()
    if sess is not None and str(sess.get("player_kind", "")) == "fari-ui":
        sock_raw = str(sess.get("control_socket", "")).strip()
        if sock_raw:
            candidates.append((Path(sock_raw), sess))

    resident_sock = ui_socket_path()
    if not any(sock == resident_sock for sock, _ in candidates):
        candidates.append((resident_sock, {"player_kind": "fari-ui", "control_socket": str(resident_sock)}))
    return candidates


def send_ui_verb(
    verb: str,
    *,
    route: str = "",
    setup: str = "",
    prep_backend: str = "",
    timeout: float = 1.0,
) -> dict[str, Any] | None:
    """Send a mode-morph verb (``open`` or ``settings``) to an active or resident ``fari-ui``."""
    if verb not in UI_MODE_VERBS:
        raise ValueError(f"unknown UI mode verb: {verb!r}")
    req: dict[str, Any] = {"verb": verb}
    if route:
        req["route"] = route
    if setup:
        req["setup"] = setup
    if prep_backend:
        req["prep"] = prep_backend

    for sock, meta in _ui_sockets():
        if not sock.exists():
            continue
        try:
            resp = _ipc_exchange(sock, req, timeout=timeout)
        except OSError:
            continue
        if resp.get("ok") is True:
            resp["session"] = meta
            return resp
    return None


def open_picture_in_ui(configured: dict[str, Any], capture_id: str, *, ready_timeout: float = 5.0) -> str:
    """Have the overlay read a held picture, and start it when it is away: ``running`` or ``started``."""
    request = {"verb": "open_picture", "arg": capture_id}
    how = "running"
    deadline = time.monotonic() + ready_timeout
    answer: dict[str, Any] | None = None
    while answer is None:
        for sock, _ in _ui_sockets():
            try:
                answer = _ipc_exchange(sock, request, timeout=2.0)
                break
            except TimeoutError:
                raise errors.FariError(errors.DEPENDENCY, "the overlay does not answer") from None
            except OSError:
                continue
        if answer is not None:
            break
        if how == "running":
            if not fari_ui_binary():
                raise errors.FariError(
                    errors.DEPENDENCY, "the overlay is not installed, install it with `make install-gui`"
                )
            launch_ui("open", configured)
            how = "started"
        elif time.monotonic() >= deadline:
            raise errors.FariError(errors.DEPENDENCY, "the overlay did not start")
        time.sleep(0.03)
    # An overlay that does not know the verb answers with its status.
    if answer.get("capture") != capture_id:
        reason = str(answer.get("error") or "it is older than this fari, restart it")
        raise errors.FariError(errors.DEPENDENCY, f"the overlay did not take the picture: {reason}")
    return how


def launch_ui(
    mode: str,
    configured: dict[str, Any],
    *,
    wait: bool = False,
) -> dict[str, Any]:
    """Open or morph the unified ``fari-ui`` floating overlay into ``open`` or ``settings`` mode."""
    if mode not in UI_MODE_VERBS:
        raise ValueError(f"unknown UI mode: {mode!r}")

    # Refresh the catalog cache before IPC or launch so an existing overlay also sees fresh routes.
    snap_path: Path | None = None
    try:
        snap_path = write_ui_snapshot(configured)
    except OSError:
        snap_path = None

    ipc_resp = send_ui_verb(mode)
    if ipc_resp is not None:
        return {"ok": True, "action": "ipc", "mode": mode, "response": ipc_resp}

    exe = fari_ui_binary()
    if not exe:
        raise FileNotFoundError(
            "fari-ui executable not found; install it with `make install-gui` or set FARI_UI_BIN"
        )

    sock_path = ui_socket_path()
    linger = parse_linger(configured.get("speech", {}).get("linger", "600"))
    cmd = [
        exe,
        "--mode",
        mode,
        "--control-socket",
        str(sock_path),
        "--overlay",
        "--linger",
        "never" if linger is None else str(int(round(linger))),
    ]
    if snap_path is not None:
        cmd.extend(["--catalog-json", str(snap_path)])

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    write_session(
        {
            "pid": proc.pid,
            "player_kind": "fari-ui",
            "mode": mode,
            "route": str(configured.get("speech", {}).get("route", "local:kokoro")),
            "setup": str(configured.get("routing", {}).get("setup", "")),
            "run_path": None,
            "sample_rate": SAMPLE_RATE,
            "control_socket": str(sock_path),
            "timeline_path": None,
            "linger_seconds": linger,
        }
    )
    if wait:
        proc.wait()
    return {
        "ok": True,
        "action": "spawn",
        "mode": mode,
        "pid": proc.pid,
        "control_socket": str(sock_path),
        "command": cmd,
    }
