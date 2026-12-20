#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GUI_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
FARI_UI_BIN="${FARI_UI_BIN:-$GUI_DIR/build/fari-ui}"

if [[ ! -x "$FARI_UI_BIN" ]]; then
    echo "shots.sh: fari-ui binary not executable: $FARI_UI_BIN" >&2
    exit 1
fi

CACHE_BASE="${XDG_CACHE_HOME:-$HOME/.cache}"
OUT_DIR="${SHOTS_OUT_DIR:-$CACHE_BASE/fari/shots}"
SIZE="${SHOTS_SIZE:-640x480}"
PICKER_SIZE="${SHOTS_PICKER_SIZE:-640x640}"
SCALE="${SHOTS_SCALE:-1}"
BACKDROP="${SHOTS_BACKDROP:-}"

mkdir -p "$OUT_DIR"
WORK_DIR="$(mktemp -d "$CACHE_BASE/fari/shots-work-XXXXXX")"
cleanup() {
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

mkdir -p "$WORK_DIR/config" "$WORK_DIR/state" "$WORK_DIR/cache" "$WORK_DIR/runtime"
chmod 700 "$WORK_DIR/runtime"

CAT_JSON="$WORK_DIR/catalog.json"
PCM_FILE="$WORK_DIR/fixture.faripcm"

cat >"$CAT_JSON" <<'EOF'
{
  "default_route": "local:kokoro",
  "default_prep": "none",
  "prep_on_backend": "openrouter",
  "prep_default_backend": "openrouter",
  "prep_default_model": "deepseek/deepseek-v4.1-flash-1214",
  "prep_items": [
    {
      "backend": "openrouter",
      "name": "DeepSeek V4.1 Flash",
      "short": "DeepSeek Flash",
      "provider": "OpenRouter",
      "group": "API",
      "badge": "ZDR",
      "available": true,
      "model": "deepseek/deepseek-v4.1-flash-1214",
      "models": [
        {"id": "deepseek/deepseek-v4.1-flash-1214", "name": "DeepSeek V4.1 Flash", "short": "DeepSeek Flash"},
        {"id": "openai/gpt-oss-20b", "name": "GPT-OSS 20B", "short": "GPT-OSS"}
      ]
    },
    {
      "backend": "groq",
      "name": "GPT-OSS 20B",
      "short": "Groq",
      "provider": "Groq",
      "group": "API",
      "badge": "Free",
      "available": true,
      "model": "openai/gpt-oss-20b",
      "models": [
        {"id": "openai/gpt-oss-20b", "name": "GPT-OSS 20B", "short": "GPT-OSS"}
      ]
    }
  ],
  "items": [
    {
      "kind": "route",
      "id": "local:kokoro",
      "route": "local:kokoro",
      "name": "Kokoro 82M",
      "provider": "Local",
      "group": "On this machine",
      "badge": "Free",
      "tier": "free",
      "price_per_1k": 0.0,
      "ttfa_ms": 420
    },
    {
      "kind": "route",
      "id": "openrouter:gemini-3.8-flash-lite-tts",
      "route": "openrouter:gemini-3.8-flash-lite-tts",
      "name": "Gemini Flash Lite TTS",
      "provider": "OpenRouter",
      "group": "Cloud ZDR",
      "badge": "ZDR",
      "tier": "paid",
      "price_per_1k": 0.0012,
      "ttfa_ms": 780
    },
    {
      "kind": "route",
      "id": "openai:gpt-4o-mini-tts",
      "route": "openai:gpt-4o-mini-tts",
      "name": "GPT-4o Mini TTS",
      "provider": "OpenAI",
      "group": "Cloud ZDR",
      "badge": "ZDR",
      "tier": "paid",
      "price_per_1k": 0.015,
      "ttfa_ms": 920
    }
  ]
}
EOF

python3 - "$FARI_UI_BIN" "$WORK_DIR" "$OUT_DIR" "$CAT_JSON" "$PCM_FILE" "$SIZE" "$PICKER_SIZE" "$SCALE" "$BACKDROP" <<'PY'
import json
import math
import os
import socket
import struct
import subprocess
import sys
import time

(
    bin_path,
    work_dir,
    out_dir,
    cat_json,
    pcm_file,
    size,
    picker_size,
    scale,
    backdrop,
) = sys.argv[1:10]

skins = os.environ.get("SHOTS_SKINS", "studio reader glass liquid console").split()
themes = os.environ.get("SHOTS_THEMES", "dark light").split()

# Build a 4.0 s 24 kHz mono s16le FARIPCM1 fixture with varied speech-like modulation.
rate = 24000
duration_s = 4.0
total_samples = int(rate * duration_s)
header = b"FARIPCM1" + struct.pack("<IHHI", rate, 1, 2, 0)
samples = bytearray(total_samples * 2)
for i in range(total_samples):
    t = i / rate
    env = 0.25 + 0.75 * abs(math.sin(2.0 * math.pi * 1.4 * t)) * (0.6 + 0.4 * math.sin(2.0 * math.pi * 0.35 * t))
    sig = (
        0.55 * math.sin(2.0 * math.pi * 210.0 * t)
        + 0.30 * math.sin(2.0 * math.pi * 640.0 * t)
        + 0.15 * math.sin(2.0 * math.pi * 1850.0 * t)
    )
    val = max(-32767, min(32767, int(sig * env * 22000.0)))
    struct.pack_into("<h", samples, i * 2, val)
with open(pcm_file, "wb") as fh:
    fh.write(header)
    fh.write(struct.pack("<I", len(samples)))
    fh.write(samples)
    fh.write(struct.pack("<I", 0))


def base_env():
    env = os.environ.copy()
    env.pop("WAYLAND_DISPLAY", None)
    env["FARI_DAEMON_ENABLED"] = "0"
    env["XDG_CONFIG_HOME"] = os.path.join(work_dir, "config")
    env["XDG_STATE_HOME"] = os.path.join(work_dir, "state")
    env["XDG_CACHE_HOME"] = os.path.join(work_dir, "cache")
    env["XDG_RUNTIME_DIR"] = os.path.join(work_dir, "runtime")
    return env


def send_ipc(sock_path, payload):
    data = (json.dumps(payload) + "\n").encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5.0)
        s.connect(sock_path)
        s.sendall(data)
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
    if not buf:
        raise RuntimeError(f"empty IPC response for {payload}")
    resp = json.loads(buf.decode("utf-8").splitlines()[0])
    if not resp.get("ok"):
        raise RuntimeError(f"IPC failed for {payload}: {resp}")
    return resp


def wait_ready(sock_path, proc):
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"fari-ui exited early with code {proc.returncode}")
        try:
            send_ipc(sock_path, {"verb": "status"})
            return
        except OSError:
            time.sleep(0.02)
    raise RuntimeError(f"timed out waiting for control socket {sock_path}")


def start_session(name, mode, canvas_size, stdin_path=None, status_fd=None):
    sock_path = os.path.join(work_dir, "runtime", f"{name}.sock")
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    cmd = [
        bin_path,
        "--offscreen",
        canvas_size,
        "--scale",
        scale,
        "--mode",
        mode,
        "--control-socket",
        sock_path,
        "--catalog-json",
        cat_json,
    ]
    if status_fd is not None:
        cmd.extend(["--status-fd", str(status_fd)])
    if backdrop:
        cmd.extend(["--backdrop", backdrop])
    stdin_fh = open(stdin_path, "rb") if stdin_path else subprocess.DEVNULL
    pass_fds = (status_fd,) if status_fd is not None else ()
    try:
        proc = subprocess.Popen(cmd, stdin=stdin_fh, env=base_env(), pass_fds=pass_fds)
    finally:
        if stdin_path:
            stdin_fh.close()
    wait_ready(sock_path, proc)
    return proc, sock_path


def stop_session(proc, sock_path):
    try:
        send_ipc(sock_path, {"verb": "stop"})
    except Exception:
        pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


count = 0

# 1. Compose view across skins x themes.
proc, sock = start_session("compose", "open", size)
try:
    send_ipc(sock, {"verb": "set_text", "text": "The harbour was still as the morning ferry cleared the breakwater."})
    for skin in skins:
        for theme in themes:
            send_ipc(sock, {"verb": "skin", "arg": skin})
            send_ipc(sock, {"verb": "theme", "arg": theme})
            out_path = os.path.join(out_dir, f"compose-{skin}-{theme}.png")
            send_ipc(sock, {"verb": "dump", "arg": out_path})
            count += 1
finally:
    stop_session(proc, sock)

# 2. Picker open view across skins x themes.
proc, sock = start_session("picker", "open", picker_size)
try:
    send_ipc(sock, {"verb": "set_text", "text": "The harbour was still."})
    for skin in skins:
        for theme in themes:
            send_ipc(sock, {"verb": "skin", "arg": skin})
            send_ipc(sock, {"verb": "theme", "arg": theme})
            send_ipc(sock, {"verb": "picker", "arg": "open"})
            out_path = os.path.join(out_dir, f"picker-{skin}-{theme}.png")
            send_ipc(sock, {"verb": "dump", "arg": out_path})
            count += 1
finally:
    stop_session(proc, sock)

# 3. Customize (Appearance) view across skins x themes.
proc, sock = start_session("customize", "customize", size)
try:
    for skin in skins:
        for theme in themes:
            send_ipc(sock, {"verb": "skin", "arg": skin})
            send_ipc(sock, {"verb": "theme", "arg": theme})
            out_path = os.path.join(out_dir, f"customize-{skin}-{theme}.png")
            send_ipc(sock, {"verb": "dump", "arg": out_path})
            count += 1
finally:
    stop_session(proc, sock)

# 4. Playback view (with fixture FARIPCM1 audio state) across skins x themes.
proc, sock = start_session("playback", "playback", size, stdin_path=pcm_file)
try:
    send_ipc(sock, {"verb": "seek", "arg": "1.4"})
    for skin in skins:
        for theme in themes:
            send_ipc(sock, {"verb": "skin", "arg": skin})
            send_ipc(sock, {"verb": "theme", "arg": theme})
            out_path = os.path.join(out_dir, f"playback-{skin}-{theme}.png")
            send_ipc(sock, {"verb": "dump", "arg": out_path})
            count += 1
finally:
    stop_session(proc, sock)

# 5. Playback pill with a run notice across skins x themes.
st_r, st_w = os.pipe()
os.set_inheritable(st_r, True)
proc, sock = start_session("notice", "playback", size, stdin_path=pcm_file, status_fd=st_r)
os.close(st_r)
try:
    notice_ev = (
        json.dumps(
            {
                "schema": "fari/status-1",
                "event": "notice",
                "route": "openrouter:gemini-3.8-flash-lite-tts",
                "from_route": "openai:gpt-4o-mini-tts",
                "reason": "rejected API key (HTTP 401)",
                "message": "Continuing on openrouter:gemini-3.8-flash-lite-tts: rejected API key (HTTP 401)",
                "chunk_index": 0,
            }
        )
        + "\n"
    ).encode("utf-8")
    os.write(st_w, notice_ev)
    send_ipc(sock, {"verb": "seek", "arg": "1.4"})
    for skin in skins:
        for theme in themes:
            send_ipc(sock, {"verb": "skin", "arg": skin})
            send_ipc(sock, {"verb": "theme", "arg": theme})
            out_path = os.path.join(out_dir, f"notice-{skin}-{theme}.png")
            send_ipc(sock, {"verb": "dump", "arg": out_path})
            count += 1
finally:
    os.close(st_w)
    stop_session(proc, sock)

print(f"shots: wrote {count} PNGs to {out_dir}")
PY
