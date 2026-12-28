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
SETTINGS_SIZE="${SHOTS_SETTINGS_SIZE:-800x640}"
RECENT_SIZE="${SHOTS_RECENT_SIZE:-640x920}"
SCALE="${SHOTS_SCALE:-1}"
BACKDROP="${SHOTS_BACKDROP:-}"

mkdir -p "$OUT_DIR"
WORK_DIR="$(mktemp -d "$CACHE_BASE/fari/shots-work-XXXXXX")"
cleanup() {
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

mkdir -p "$WORK_DIR/config" "$WORK_DIR/state" "$WORK_DIR/cache" "$WORK_DIR/data" "$WORK_DIR/runtime"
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
  "prep_entry": "openrouter:deepseek/deepseek-v4.1-flash-1214",
  "prep_fallback_entry": "gemini:gemini-3.5-flash-lite",
  "prep_entries": [
    {
      "id": "openrouter:deepseek/deepseek-v4.1-flash-1214",
      "backend": "openrouter",
      "model": "deepseek/deepseek-v4.1-flash-1214",
      "effort": "lowest",
      "label": "DeepSeek V4.1 Flash",
      "short": "DeepSeek Flash",
      "provider": "OpenRouter",
      "group": "API",
      "origin": "curated",
      "enabled": true,
      "hidden": false,
      "available": true,
      "badge": "ZDR",
      "effort_supported": true,
      "pin": {
        "tag": "modal/fast",
        "prompt_usd_per_mtok": 0.14,
        "completion_usd_per_mtok": 0.28,
        "discount": 0.5,
        "set_at": "2026-12-19",
        "state": "active"
      }
    },
    {
      "id": "gemini:gemini-3.5-flash-lite",
      "backend": "gemini",
      "model": "gemini-3.5-flash-lite",
      "effort": "lowest",
      "label": "Gemini 3.5 Flash Lite",
      "short": "Flash Lite",
      "provider": "Gemini API",
      "group": "API",
      "origin": "curated",
      "enabled": true,
      "hidden": false,
      "available": true,
      "badge": "free",
      "effort_supported": false,
      "pin": null
    },
    {
      "id": "groq:qwen/qwen3.8-27b",
      "backend": "groq",
      "model": "qwen/qwen3.8-27b",
      "effort": "lowest",
      "label": "Qwen 3.8 27B",
      "short": "Qwen 3.8",
      "provider": "Groq",
      "group": "API",
      "origin": "curated",
      "enabled": true,
      "hidden": false,
      "available": true,
      "badge": "ZDR",
      "effort_supported": true,
      "pin": null
    },
    {
      "id": "claude:claude-opus-5-5#low",
      "backend": "claude",
      "model": "claude-opus-5-5",
      "effort": "low",
      "label": "Claude Opus, low effort",
      "short": "Claude Opus",
      "provider": "Claude Code",
      "group": "Subscription CLI",
      "origin": "custom",
      "enabled": true,
      "hidden": false,
      "available": true,
      "badge": "",
      "effort_supported": true,
      "pin": null
    },
    {
      "id": "openrouter:mistralai/mistral-small-3.2-24b-instruct",
      "backend": "openrouter",
      "model": "mistralai/mistral-small-3.2-24b-instruct",
      "effort": "lowest",
      "label": "Mistral Small 3.2",
      "short": "Mistral Small",
      "provider": "OpenRouter",
      "group": "API",
      "origin": "curated",
      "enabled": true,
      "hidden": false,
      "available": true,
      "badge": "ZDR",
      "effort_supported": false,
      "pin": null
    },
    {
      "id": "openai:gpt-4o-mini",
      "backend": "openai",
      "model": "gpt-4o-mini",
      "effort": "lowest",
      "label": "GPT-4o mini",
      "short": "GPT-4o mini",
      "provider": "OpenAI",
      "group": "API",
      "origin": "curated",
      "enabled": true,
      "hidden": true,
      "available": true,
      "badge": "ZDR",
      "effort_supported": false,
      "pin": null
    },
    {
      "id": "groq:qwen/qwen3.8-27b",
      "backend": "groq",
      "model": "qwen/qwen3.8-27b",
      "effort": "lowest",
      "label": "Qwen 3.8 27B",
      "short": "Qwen 3.8",
      "provider": "Groq",
      "group": "API",
      "origin": "curated",
      "enabled": true,
      "hidden": true,
      "available": true,
      "badge": "ZDR",
      "effort_supported": false,
      "pin": null
    }
  ],
  "settings": {
    "prep.enabled": {"value": true, "origin": "default", "config_value": false},
    "prep.entry": {"value": "openrouter:deepseek/deepseek-v4.1-flash-1214", "origin": "default", "config_value": ""},
    "prep.fallback_entry": {"value": "gemini:gemini-3.5-flash-lite", "origin": "default", "config_value": ""},
    "speech.fallback_route": {"value": "openrouter:gemini-3.8-flash-lite-tts", "origin": "config", "config_value": "openrouter:gemini-3.8-flash-lite-tts"},
    "speech.local_fallback": {"value": true, "origin": "settings", "config_value": false},
    "speech.expression": {"value": "directed", "origin": "default", "config_value": "directed"},
    "speech.sound_effects": {"value": false, "origin": "default", "config_value": false},
    "speech.horizon_seconds": {"value": 60.0, "origin": "settings", "config_value": 90.0},
    "speech.max_in_flight": {"value": 3, "origin": "config", "config_value": 3},
    "routing.zdr": {"value": true, "origin": "default", "config_value": true},
    "routing.training": {"value": "forbid", "origin": "config", "config_value": "forbid"},
    "routing.max_cost_usd": {"value": 0.05, "origin": "settings", "config_value": 0.25},
    "library.keep": {"value": "everything", "origin": "default", "config_value": "everything"},
    "logs.keep": {"value": true, "origin": "default", "config_value": true},
    "library.prune_audio_days": {"value": 0, "origin": "default", "config_value": 0}
  },
  "cast": {
    "families": [
      {
        "id": "kokoro",
        "label": "Kokoro",
        "active": true,
        "voices": [
          {"id": "af_heart", "label": "Heart", "description": "warm"},
          {"id": "af_bella", "label": "Bella", "description": "clear"},
          {"id": "am_fenrir", "label": "Fenrir", "description": "deep"},
          {"id": "bf_emma", "label": "Emma", "description": "crisp"}
        ]
      },
      {
        "id": "gemini",
        "label": "Gemini",
        "active": true,
        "voices": [
          {"id": "Aoede", "label": "Aoede", "description": "breezy"},
          {"id": "Leda", "label": "Leda", "description": "youthful"},
          {"id": "Callirrhoe", "label": "Callirrhoe", "description": "easy-going"},
          {"id": "Despina", "label": "Despina", "description": "smooth"},
          {"id": "Kore", "label": "Kore", "description": "firm"},
          {"id": "Laomedeia", "label": "Laomedeia", "description": "upbeat"},
          {"id": "Sulafat", "label": "Sulafat", "description": "warm"},
          {"id": "Puck", "label": "Puck", "description": "spirited"}
        ]
      },
      {
        "id": "elevenlabs",
        "label": "ElevenLabs",
        "active": false,
        "voices": [
          {"id": "rachel", "label": "Rachel", "description": "calm"}
        ]
      }
    ],
    "pins": {
      "Pneuma": {"gemini": "Aoede"},
      "Host": {"gemini": "Puck"}
    },
    "last_reading": {
      "run_id": "run-s7-fixture",
      "speakers": [
        {
          "name": "Narrator",
          "is_narrator": true,
          "voices": {"kokoro": "af_heart", "gemini": "Kore"},
          "pinned_families": []
        },
        {
          "name": "Pneuma",
          "is_narrator": false,
          "voices": {"kokoro": "af_bella", "gemini": "Aoede"},
          "pinned_families": ["gemini"]
        },
        {
          "name": "Xyris",
          "is_narrator": false,
          "voices": {"kokoro": "am_fenrir", "gemini": "Leda"},
          "pinned_families": []
        }
      ]
    },
    "summary": {
      "kokoro": "Narrator Heart, others chosen per reading",
      "gemini": "Narrator Kore, 2 pinned, others chosen per reading",
      "elevenlabs": "Narrator Rachel, others chosen per reading"
    },
    "expression_hints": {
      "clean": "One narrator voice reads the whole text cleanly, without character changes or mood acting.",
      "speakers": "Each speaker gets a voice. Both Gemini and Kokoro keep the voices and read each line plainly.",
      "directed": "Each speaker gets a voice, and Gemini plays the mood of each line. Kokoro keeps the voices and reads the mood plainly."
    }
  },
  "keys": [
    {
      "host": "openrouter.ai",
      "provider": "openrouter",
      "tier": "paid",
      "configured": true,
      "capabilities": [],
      "missing_permissions": [],
      "disabled_features": [],
      "allowance": null
    },
    {
      "host": "generativelanguage.googleapis.com",
      "provider": "gemini",
      "tier": "free",
      "configured": true,
      "capabilities": [],
      "missing_permissions": [],
      "disabled_features": [],
      "allowance": null
    },
    {
      "host": "api.elevenlabs.io",
      "provider": "elevenlabs",
      "tier": "free",
      "configured": true,
      "capabilities": ["tts", "sfx"],
      "missing_permissions": ["voices_read"],
      "disabled_features": ["voices_read"],
      "allowance": {
        "character_count": 0,
        "character_limit": 10000,
        "remaining": 10000
      }
    },
    {
      "host": "api.groq.com",
      "provider": "groq",
      "tier": "paid",
      "configured": true,
      "capabilities": [],
      "missing_permissions": [],
      "disabled_features": [],
      "allowance": null
    }
  ],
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
        {"id": "anthropic/claude-haiku-5.5", "name": "Claude Haiku 5.5", "short": "Haiku 5.5"}
      ]
    },
    {
      "backend": "groq",
      "name": "Qwen 3.8 27B",
      "short": "Qwen 3.8",
      "provider": "Groq",
      "group": "API",
      "badge": "Free",
      "available": true,
      "model": "qwen/qwen3.8-27b",
      "models": [
        {"id": "qwen/qwen3.8-27b", "name": "Qwen 3.8 27B", "short": "Qwen 3.8"}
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

python3 - "$FARI_UI_BIN" "$WORK_DIR" "$OUT_DIR" "$CAT_JSON" "$PCM_FILE" "$SIZE" "$PICKER_SIZE" "$SETTINGS_SIZE" "$RECENT_SIZE" "$SCALE" "$BACKDROP" <<'PY'
from datetime import datetime, timedelta, timezone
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
    settings_size,
    recent_size,
    scale,
    backdrop,
) = sys.argv[1:12]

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


def base_env(fari_bin=None):
    env = os.environ.copy()
    env.pop("WAYLAND_DISPLAY", None)
    env["FARI_DAEMON_ENABLED"] = "0"
    env["XDG_CONFIG_HOME"] = os.path.join(work_dir, "config")
    env["XDG_STATE_HOME"] = os.path.join(work_dir, "state")
    env["XDG_CACHE_HOME"] = os.path.join(work_dir, "cache")
    env["XDG_DATA_HOME"] = os.path.join(work_dir, "data")
    env["XDG_RUNTIME_DIR"] = os.path.join(work_dir, "runtime")
    if fari_bin:
        env["FARI_BIN"] = fari_bin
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


def start_session(name, mode, canvas_size, stdin_path=None, status_fd=None, fari_bin=None):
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
        proc = subprocess.Popen(cmd, stdin=stdin_fh, env=base_env(fari_bin=fari_bin), pass_fds=pass_fds)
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

stub_empty_fari = os.path.join(work_dir, "stub-empty-fari.sh")
with open(stub_empty_fari, "w", encoding="utf-8") as efh:
    efh.write(
        "#!/bin/sh\n"
        'if [ "$1" = "readings" ]; then\n'
        """  printf '{"schema":"fari.result/1","ok":true,"result":[]}\\n'\n"""
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
os.chmod(stub_empty_fari, 0o755)

# 1. Compose view across skins x themes (no readings: Recent section stays hidden).
proc, sock = start_session("compose", "open", size, fari_bin=stub_empty_fari)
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

# 1b. Compose view with Recent readings (expanded with row 0 hovered, and collapsed) across skins x themes.
now_local = datetime.now().astimezone()
today_ts = now_local.replace(hour=9, minute=40, second=0, microsecond=0).astimezone(timezone.utc)
yest_eve = (now_local - timedelta(days=1)).replace(hour=19, minute=22, second=0, microsecond=0).astimezone(timezone.utc)
yest_am = (now_local - timedelta(days=1)).replace(hour=8, minute=15, second=0, microsecond=0).astimezone(timezone.utc)
older_1 = (now_local - timedelta(days=3)).replace(hour=14, minute=10, second=0, microsecond=0).astimezone(timezone.utc)
older_2 = (now_local - timedelta(days=5)).replace(hour=11, minute=5, second=0, microsecond=0).astimezone(timezone.utc)

recent_json_path = os.path.join(work_dir, "recent.json")
with open(recent_json_path, "w", encoding="utf-8") as rfh:
    json.dump(
        {
            "schema": "fari.result/1",
            "ok": True,
            "result": [
                {
                    "id": "rdg_01shotsrecentmulti00001",
                    "title": "Harbour weather bulletin for the northern coast",
                    "kind": "speak",
                    "created_at": today_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "voice": "Gemini Flash",
                    "speakers": 3,
                    "has_audio": True,
                    "audio_seconds": 339.0,
                },
                {
                    "id": "rdg_01shotsrecentkokor00002",
                    "title": "Notes on ferry schedules and winter tide tables across the bay",
                    "kind": "speak",
                    "created_at": yest_eve.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "voice": "Kokoro",
                    "speakers": 1,
                    "has_audio": True,
                    "audio_seconds": 1034.0,
                },
                {
                    "id": "rdg_01shotsrecentregin00003",
                    "title": "Release checklist for the quarterly field manual update",
                    "kind": "region",
                    "created_at": yest_am.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "voice": "",
                    "speakers": 1,
                    "has_audio": True,
                    "audio_seconds": 48.0,
                },
                {
                    "id": "rdg_01shotsrecenttext000004",
                    "title": "Draft summary of workshop minutes and action items",
                    "kind": "speak",
                    "created_at": older_1.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "voice": "OpenAI",
                    "speakers": 1,
                    "has_audio": False,
                    "audio_seconds": None,
                },
                {
                    "id": "rdg_01shotsrecentopena00005",
                    "title": "Short field report from the eastern weather station",
                    "kind": "speak",
                    "created_at": older_2.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "voice": "OpenAI",
                    "speakers": 1,
                    "has_audio": True,
                    "audio_seconds": 142.0,
                },
            ],
        },
        rfh,
    )

stub_recent_fari = os.path.join(work_dir, "stub-recent-fari.sh")
with open(stub_recent_fari, "w", encoding="utf-8") as sfh:
    sfh.write(
        "#!/bin/sh\n"
        'if [ "$1" = "readings" ]; then\n'
        f'  cat "{recent_json_path}"\n'
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "settings" ] && [ "$2" = "snapshot" ]; then\n'
        f'  cat "{cat_json}"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
os.chmod(stub_recent_fari, 0o755)

proc, sock = start_session("compose-recent", "open", recent_size, fari_bin=stub_recent_fari)
try:
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        st = send_ipc(sock, {"verb": "status"})
        if st.get("recent_state") == "ready" and st.get("recent_count", 0) == 5:
            break
        time.sleep(0.02)
    for skin in skins:
        for theme in themes:
            send_ipc(sock, {"verb": "skin", "arg": skin})
            send_ipc(sock, {"verb": "theme", "arg": theme})
            send_ipc(sock, {"verb": "recent", "arg": "expand"})
            send_ipc(sock, {"verb": "recent_hover", "arg": "0"})
            exp_path = os.path.join(out_dir, f"compose-recent-{skin}-{theme}.png")
            send_ipc(sock, {"verb": "dump", "arg": exp_path})
            count += 1
            send_ipc(sock, {"verb": "recent_hover", "arg": "-1"})
            send_ipc(sock, {"verb": "recent", "arg": "collapse"})
            coll_path = os.path.join(out_dir, f"compose-recent-collapsed-{skin}-{theme}.png")
            send_ipc(sock, {"verb": "dump", "arg": coll_path})
            count += 1
    # Nothing kept, the trash under the pointer, and the offer to undo a deletion.
    send_ipc(sock, {"verb": "recent", "arg": "expand"})
    send_ipc(sock, {"verb": "keep_nothing", "arg": "on"})
    for skin in skins:
        for theme in themes:
            send_ipc(sock, {"verb": "skin", "arg": skin})
            send_ipc(sock, {"verb": "theme", "arg": theme})
            send_ipc(sock, {"verb": "recent_delete_hover", "arg": "1"})
            send_ipc(sock, {"verb": "dump", "arg": os.path.join(out_dir, f"compose-unkept-{skin}-{theme}.png")})
            count += 1
    send_ipc(sock, {"verb": "keep_nothing", "arg": "off"})
    send_ipc(sock, {"verb": "recent_hover", "arg": "-1"})
    for skin in skins:
        for theme in themes:
            send_ipc(sock, {"verb": "skin", "arg": skin})
            send_ipc(sock, {"verb": "theme", "arg": theme})
            send_ipc(sock, {"verb": "recent_delete", "arg": "1"})
            send_ipc(sock, {"verb": "dump", "arg": os.path.join(out_dir, f"compose-undo-{skin}-{theme}.png")})
            count += 1
            send_ipc(sock, {"verb": "undo_delete"})
            time.sleep(0.45)  # a second deletion right after the first is taken for a double click
    # The one-reading instruction with its voice choice open.
    send_ipc(sock, {"verb": "recent", "arg": "collapse"})
    send_ipc(sock, {"verb": "steer", "arg": "open", "text": "Summarise to three points"})
    send_ipc(sock, {"verb": "reading_voice", "arg": "female"})
    send_ipc(sock, {"verb": "voice_choice", "arg": "open"})
    for skin in skins:
        for theme in themes:
            send_ipc(sock, {"verb": "skin", "arg": skin})
            send_ipc(sock, {"verb": "theme", "arg": theme})
            send_ipc(sock, {"verb": "dump", "arg": os.path.join(out_dir, f"compose-voice-{skin}-{theme}.png")})
            count += 1
finally:
    stop_session(proc, sock)

# 2. Picker open view across skins x themes.
proc, sock = start_session("picker", "open", picker_size, fari_bin=stub_empty_fari)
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

# 3. Settings views (Appearance, Prep, Speech, Privacy, and Model detail) across skins x themes.
stub_fari = os.path.join(work_dir, "stub-fari.sh")
with open(stub_fari, "w", encoding="utf-8") as sfh:
    sfh.write(
        "#!/bin/sh\n"
        'if [ "$1" = "settings" ] && [ "$2" = "snapshot" ]; then\n'
        f'  cat "{cat_json}"\n'
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "prep" ] && [ "$2" = "providers" ]; then\n'
        """  printf '[{"tag":"modal/fast","provider_name":"Modal","zdr":true,"prompt_usd_per_mtok":0.14,"completion_usd_per_mtok":0.28,"discount":0.5,"estimated_seconds":0.5,"throughput_tps":220.0,"estimated_cost_usd":0.00024},{"tag":"deepinfra","provider_name":"DeepInfra","zdr":true,"prompt_usd_per_mtok":0.20,"completion_usd_per_mtok":0.40,"discount":0.0,"estimated_seconds":0.8,"throughput_tps":140.0,"estimated_cost_usd":0.00034}]\\n'\n"""
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "storage" ]; then\n'
        """  printf '{"schema":"fari.result/1","ok":true,"result":{"root":"/home/user/.local/share/fari/library","root_source":"default","library":{"bytes":46137344,"readings":54,"takes":61},"audio_cache":{"bytes":169869312,"entries":120,"max_bytes":2147483648},"prep_cache":{"bytes":6291456,"entries":42,"max_bytes":268435456},"total_bytes":222298112,"keep":"everything","logs_keep":true,"prune_audio_days":0}}\\n'\n"""
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "readings" ]; then\n'
        """  printf '{"schema":"fari.result/1","ok":true,"result":[]}\\n'\n"""
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
os.chmod(stub_fari, 0o755)

proc, sock = start_session("settings", "open", settings_size, fari_bin=stub_fari)
try:
    send_ipc(sock, {"verb": "settings", "arg": "appearance"})
    for skin in skins:
        for theme in themes:
            send_ipc(sock, {"verb": "skin", "arg": skin})
            send_ipc(sock, {"verb": "theme", "arg": theme})
            for tab in ("appearance", "prep", "speech", "privacy", "storage"):
                send_ipc(sock, {"verb": "settings_tab", "arg": tab})
                if tab == "storage":
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        st = send_ipc(sock, {"verb": "status"})
                        if st.get("settings_storage_state") == "ready":
                            break
                        time.sleep(0.02)
                out_path = os.path.join(out_dir, f"settings-{tab}-{skin}-{theme}.png")
                send_ipc(sock, {"verb": "dump", "arg": out_path})
                count += 1
                if tab == "storage" and ((skin == "liquid" and theme == "dark") or (skin == "studio" and theme == "light")):
                    send_ipc(sock, {"verb": "settings_storage_arm", "arg": "audio"})
                    armed_path = os.path.join(out_dir, f"settings-storage-armed-{skin}-{theme}.png")
                    send_ipc(sock, {"verb": "dump", "arg": armed_path})
                    count += 1
                    send_ipc(sock, {"verb": "settings_storage_arm", "arg": "none"})
                    send_ipc(sock, {"verb": "settings_set", "arg": "library.prune_audio_days", "value": "30"})
                    prune_path = os.path.join(out_dir, f"settings-storage-prune-on-{skin}-{theme}.png")
                    send_ipc(sock, {"verb": "dump", "arg": prune_path})
                    count += 1
                    send_ipc(sock, {"verb": "settings_set", "arg": "library.prune_audio_days", "value": "0"})
                if tab == "appearance":
                    legacy_path = os.path.join(out_dir, f"customize-{skin}-{theme}.png")
                    send_ipc(sock, {"verb": "dump", "arg": legacy_path})
                    count += 1
                if tab == "speech":
                    send_ipc(sock, {"verb": "settings_scroll", "arg": "bottom"})
                    scrolled_path = os.path.join(out_dir, f"settings-speech-scrolled-{skin}-{theme}.png")
                    send_ipc(sock, {"verb": "dump", "arg": scrolled_path})
                    count += 1
                    send_ipc(sock, {"verb": "settings_cast", "arg": "gemini"})
                    cast_path = os.path.join(out_dir, f"settings-cast-{skin}-{theme}.png")
                    send_ipc(sock, {"verb": "dump", "arg": cast_path})
                    count += 1
                    send_ipc(sock, {"verb": "settings_cast_speaker", "arg": "Pneuma"})
                    voice_path = os.path.join(out_dir, f"settings-voice-{skin}-{theme}.png")
                    send_ipc(sock, {"verb": "dump", "arg": voice_path})
                    count += 1
            send_ipc(sock, {"verb": "settings_open_entry", "arg": "openrouter:deepseek/deepseek-v4.1-flash-1214"})
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                st = send_ipc(sock, {"verb": "status"})
                if st.get("settings_providers_state") == "ready":
                    break
                time.sleep(0.02)
            out_path = os.path.join(out_dir, f"settings-detail-{skin}-{theme}.png")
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

# 6. A kept and an unkept reading, collapsed and expanded, across skins x themes.
for name, identity in (
    ("kept", {"reading_id": "reading_01shotsreading0000000001", "keep": "everything"}),
    ("unkept", {"keep": "nothing"}),
):
    for view, mode, canvas in (("pill", "playback", size), ("expanded", "nowplaying", size)):
        if name == "kept" and view == "pill":
            continue  # looks like the plain pill
        st_r, st_w = os.pipe()
        os.set_inheritable(st_r, True)
        proc, sock = start_session(f"{name}-{view}", mode, canvas, stdin_path=pcm_file, status_fd=st_r)
        os.close(st_r)
        try:
            event = {
                "schema": "fari/status-1",
                "event": "text",
                **identity,
                "title": "Harbour weather bulletin",
                "text": "The harbour was still as the morning ferry cleared the breakwater. Gulls followed it out.",
                "start_seconds": 0.0,
            }
            os.write(st_w, (json.dumps(event) + "\n").encode("utf-8"))
            send_ipc(sock, {"verb": "seek", "arg": "1.4"})
            for skin in skins:
                for theme in themes:
                    send_ipc(sock, {"verb": "skin", "arg": skin})
                    send_ipc(sock, {"verb": "theme", "arg": theme})
                    out_path = os.path.join(out_dir, f"{name}-{view}-{skin}-{theme}.png")
                    send_ipc(sock, {"verb": "dump", "arg": out_path})
                    count += 1
        finally:
            os.close(st_w)
            stop_session(proc, sock)

print(f"shots: wrote {count} PNGs to {out_dir}")
PY

# The fixtures ship with the shots so other tools can show the same state.
cp "$CAT_JSON" "$OUT_DIR/catalog.json"
cp "$PCM_FILE" "$OUT_DIR/fixture.faripcm"
