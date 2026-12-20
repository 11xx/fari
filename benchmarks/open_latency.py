"""Reproducible end-to-end open-latency and idle-memory benchmark for the fari Wayland overlay.

Measures monotonic time from launching the open command (e.g. ``fari-ui --mode open``
or bare ``fari``) to the first presented Wayland frame reported by ``fari-ui`` via
``FARI_UI_FIRST_FRAME_LOG``, across every post-login state:

- ``first_after_login``: first open after starting ``fari-ui --mode resident --hidden``;
- ``wake_after_shed``: wake after the hidden resident has shed its renderer/buffers;
- ``wake_right_after_close``: wake immediately after hiding the overlay;
- ``cold_warm_cache`` / ``cold``: cold start with no resident (warm vs empty cache).

Also samples idle memory (deduplicated ``Private_Dirty + Anonymous + Swap`` from
``/proc/<pid>/smaps``, plus RSS, PSS, and file-backed clean pages) 10 s after hiding
and again 10 s after 5 open/close cycles.

All runs use isolated XDG state, config, cache, and runtime directories with
``FARI_DAEMON_ENABLED=0`` so the operator's live state, config, and synth daemon
remain untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_fari_bin() -> str:
    venv_fari = _repo_root() / ".venv" / "bin" / "fari"
    if venv_fari.is_file() and os.access(venv_fari, os.X_OK):
        return str(venv_fari)
    return shutil.which("fari") or "fari"


def _default_fari_ui_bin() -> str:
    local_ui = _repo_root() / "gui" / "build" / "fari-ui"
    if local_ui.is_file() and os.access(local_ui, os.X_OK):
        return str(local_ui)
    return shutil.which("fari-ui") or "fari-ui"


def _prepare_runtime_dir(runtime_dir: Path, orig_runtime: str, wayland_display: str) -> None:
    runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if wayland_display and not os.path.isabs(wayland_display) and orig_runtime:
        src = Path(orig_runtime) / wayland_display
        dst = runtime_dir / wayland_display
        if src.exists() and not dst.exists():
            dst.symlink_to(src)


def _build_env(
    *,
    root: Path,
    cache_dir: Path,
    fari_bin: str,
    fari_ui_bin: str,
    log_path: Path,
    orig_runtime: str,
    wayland_display: str,
) -> dict[str, str]:
    state_dir = root / "state"
    config_dir = root / "config"
    runtime_dir = root / "runtime"
    state_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "fari").mkdir(parents=True, exist_ok=True)
    (config_dir / "fari" / "config.toml").write_text("[daemon]\nenabled = false\n", encoding="utf-8")
    cache_dir.mkdir(parents=True, exist_ok=True)
    _prepare_runtime_dir(runtime_dir, orig_runtime, wayland_display)

    env = dict(os.environ)
    env["XDG_STATE_HOME"] = str(state_dir)
    env["XDG_CONFIG_HOME"] = str(config_dir)
    env["XDG_CACHE_HOME"] = str(cache_dir)
    env["XDG_RUNTIME_DIR"] = str(runtime_dir)
    env["FARI_DAEMON_ENABLED"] = "0"
    env["FARI_BIN"] = fari_bin
    env["FARI_UI_BIN"] = fari_ui_bin
    env["FARI_UI_FIRST_FRAME_LOG"] = str(log_path)
    return env


def _count_fari_processes() -> dict[str, int]:
    fari_ui = 0
    synthd = 0
    my_pid = os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == my_pid:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not cmdline:
            continue
        parts = [p for p in cmdline.split(b"\x00") if p]
        if not parts:
            continue
        argv0_name = Path(parts[0].decode("utf-8", errors="replace")).name
        if argv0_name == "fari-ui":
            fari_ui += 1
        if b"fari.synthd" in parts:
            synthd += 1
    return {"fari_ui": fari_ui, "synthd": synthd}


def _descendant_pids(root_pid: int) -> list[int]:
    """Return ``root_pid`` plus all live descendant PIDs."""
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            rparen = stat_text.rfind(")")
            if rparen < 0:
                continue
            fields = stat_text[rparen + 2 :].split()
            if len(fields) >= 2:
                ppid = int(fields[1])
                children.setdefault(ppid, []).append(pid)
        except (OSError, ValueError):
            continue
    seen: list[int] = []
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        if Path(f"/proc/{cur}").is_dir():
            seen.append(cur)
            stack.extend(children.get(cur, []))
    return seen


def _read_smaps_memory(pid: int) -> dict[str, float] | None:
    """Read deduplicated private memory and RSS/PSS/file-backed totals in MiB for one PID."""
    rollup_path = Path(f"/proc/{pid}/smaps_rollup")
    smaps_path = Path(f"/proc/{pid}/smaps")
    if not rollup_path.is_file():
        return None
    rollup: dict[str, int] = {}
    try:
        for line in rollup_path.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            parts = val.strip().split()
            if parts and parts[0].isdigit():
                rollup[key] = int(parts[0])
    except OSError:
        return None

    dedup_private_kib = 0
    if smaps_path.is_file():
        try:
            in_vma = False
            v_pd = 0
            v_anon = 0
            v_swap = 0
            for line in smaps_path.read_text(encoding="utf-8").splitlines():
                head = line.split(None, 1)[0]
                if "-" in head and not head.endswith(":"):
                    if in_vma:
                        dedup_private_kib += max(v_pd, v_anon) + v_swap
                    in_vma = True
                    v_pd = v_anon = v_swap = 0
                elif ":" in line:
                    key, val = line.split(":", 1)
                    parts = val.strip().split()
                    if parts and parts[0].isdigit():
                        kib = int(parts[0])
                        if key == "Private_Dirty":
                            v_pd = kib
                        elif key == "Anonymous":
                            v_anon = kib
                        elif key == "Swap":
                            v_swap = kib
            if in_vma:
                dedup_private_kib += max(v_pd, v_anon) + v_swap
        except OSError:
            dedup_private_kib = max(rollup.get("Private_Dirty", 0), rollup.get("Anonymous", 0)) + rollup.get("Swap", 0)
    else:
        dedup_private_kib = max(rollup.get("Private_Dirty", 0), rollup.get("Anonymous", 0)) + rollup.get("Swap", 0)

    file_kib = rollup.get("Private_Clean", 0) + rollup.get("Shared_Clean", 0)
    return {
        "private_mib": round(dedup_private_kib / 1024.0, 2),
        "private_dirty_mib": round(rollup.get("Private_Dirty", 0) / 1024.0, 2),
        "anonymous_mib": round(rollup.get("Anonymous", 0) / 1024.0, 2),
        "swap_mib": round(rollup.get("Swap", 0) / 1024.0, 2),
        "rss_mib": round(rollup.get("Rss", 0) / 1024.0, 2),
        "pss_mib": round(rollup.get("Pss", 0) / 1024.0, 2),
        "file_backed_mib": round(file_kib / 1024.0, 2),
    }


def _read_tree_memory(root_pid: int) -> dict[str, Any]:
    pids = _descendant_pids(root_pid)
    totals = {
        "private_mib": 0.0,
        "private_dirty_mib": 0.0,
        "anonymous_mib": 0.0,
        "swap_mib": 0.0,
        "rss_mib": 0.0,
        "pss_mib": 0.0,
        "file_backed_mib": 0.0,
    }
    alive_pids: list[int] = []
    for pid in pids:
        snap = _read_smaps_memory(pid)
        if snap is None:
            continue
        alive_pids.append(pid)
        for k in totals:
            totals[k] = round(totals[k] + snap[k], 2)
    return {"pids": alive_pids, "process_count": len(alive_pids), **totals}


def _reap_proc(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
    else:
        try:
            proc.wait(timeout=0.5)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _stop_isolated_synthd(runtime_dir: Path) -> None:
    synth_sock = runtime_dir / "fari" / "synth.sock"
    if not synth_sock.exists():
        return
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(0.5)
            conn.connect(str(synth_sock))
            conn.sendall(b'{"command": "stop"}\n')
            conn.recv(256)
    except OSError:
        pass


def _read_log_entries(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for raw in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed.get("event") == "first_frame":
            entries.append(parsed)
    return entries


def _wait_for_entry(log_path: Path, prev_count: int, timeout_s: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        entries = _read_log_entries(log_path)
        if len(entries) > prev_count:
            return entries[prev_count]
        time.sleep(0.001)
    raise TimeoutError(f"timed out waiting for first_frame entry #{prev_count + 1} in {log_path}")


def _send_ipc(sock_path: Path, payload: dict[str, Any], timeout: float = 1.0) -> dict[str, Any] | None:
    if not sock_path.exists():
        return None
    try:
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
        return json.loads(line) if line else None
    except (OSError, json.JSONDecodeError):
        return None


def _find_control_socket(runtime_dir: Path) -> Path | None:
    fari_rt = runtime_dir / "fari"
    sess_file = fari_rt / "session.json"
    if sess_file.is_file():
        try:
            sess = json.loads(sess_file.read_text(encoding="utf-8"))
            sock = str(sess.get("control_socket", "")).strip()
            if sock and Path(sock).exists():
                return Path(sock)
        except (OSError, json.JSONDecodeError):
            pass
    default_sock = fari_rt / "ui.sock"
    if default_sock.exists():
        return default_sock
    return None


def _wait_resident_ready(runtime_dir: Path, timeout_s: float = 10.0) -> Path:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        sock = _find_control_socket(runtime_dir)
        if sock is not None:
            resp = _send_ipc(sock, {"verb": "status"}, timeout=1.0)
            if isinstance(resp, dict) and resp.get("ok") is True:
                return sock
        time.sleep(0.01)
    raise TimeoutError(f"timed out waiting for resident fari-ui IPC socket in {runtime_dir}")


def _stop_overlay(pid: int | None, runtime_dir: Path) -> None:
    sock = _find_control_socket(runtime_dir)
    if sock is not None:
        _send_ipc(sock, {"verb": "stop"}, timeout=0.5)
    if pid is not None and pid > 0:
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except OSError:
                return
            time.sleep(0.01)
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except OSError:
                return
            time.sleep(0.01)
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _phase_breakdown(t0_ns: int, entry: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {
        "total_ms": round((int(entry["first_frame_ns"]) - t0_ns) / 1e6, 3),
    }
    start_ns = int(entry.get("start_ns") or 0)
    if start_ns >= t0_ns:
        out["launcher_ms"] = round((start_ns - t0_ns) / 1e6, 3)
    prev = start_ns
    for field, label in (
        ("catalog_ns", "catalog_ms"),
        ("vulkan_ns", "backend_ms"),
        ("fonts_ns", "fonts_ms"),
        ("portal_ns", "portal_ms"),
        ("surface_ns", "surface_ms"),
        ("first_frame_ns", "first_draw_ms"),
    ):
        val = int(entry.get(field) or 0)
        if val > 0 and prev > 0 and val >= prev:
            out[label] = round((val - prev) / 1e6, 3)
            prev = val
    return out


def _open_cmd(entry_mode: str, fari_bin: str, fari_ui_bin: str, output_name: str = "") -> list[str]:
    if entry_mode == "fari-open":
        return [fari_bin, "open"]
    if entry_mode == "fari-ui":
        cmd = [fari_ui_bin, "--mode", "open"]
        if output_name:
            cmd.extend(["--output", output_name])
        return cmd
    raise ValueError(f"unknown entry mode: {entry_mode!r}")


def _run_cold_iteration(
    *,
    entry_mode: str,
    fari_bin: str,
    fari_ui_bin: str,
    cache_dir: Path,
    orig_runtime: str,
    wayland_display: str,
    seed_catalog: bool,
    output_name: str = "",
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="fari-open-bench-") as td:
        root = Path(td)
        log_path = root / "first-frame.jsonl"
        env = _build_env(
            root=root,
            cache_dir=cache_dir,
            fari_bin=fari_bin,
            fari_ui_bin=fari_ui_bin,
            log_path=log_path,
            orig_runtime=orig_runtime,
            wayland_display=wayland_display,
        )
        if seed_catalog:
            subprocess.run(
                [fari_bin, "open", "--snapshot"],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            )
        cmd = _open_cmd(entry_mode, fari_bin, fari_ui_bin, output_name)
        t0_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        ui_pid: int | None = None
        try:
            entry = _wait_for_entry(log_path, 0, timeout_s=15.0)
            ui_pid = int(entry.get("pid") or 0) or None
            row = _phase_breakdown(t0_ns, entry)
            row["pid"] = ui_pid
            if ui_pid:
                mem = _read_smaps_memory(ui_pid)
                if mem is not None:
                    row["rss_mib"] = mem["rss_mib"]
                    row["private_mib"] = mem["private_mib"]
            return row
        finally:
            _stop_overlay(ui_pid, root / "runtime")
            _stop_isolated_synthd(root / "runtime")
            _reap_proc(proc)


def _run_first_after_login_iteration(
    *,
    entry_mode: str,
    fari_bin: str,
    fari_ui_bin: str,
    cache_dir: Path,
    orig_runtime: str,
    wayland_display: str,
    output_name: str = "",
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="fari-open-login-") as td:
        root = Path(td)
        log_path = root / "first-frame.jsonl"
        env = _build_env(
            root=root,
            cache_dir=cache_dir,
            fari_bin=fari_bin,
            fari_ui_bin=fari_ui_bin,
            log_path=log_path,
            orig_runtime=orig_runtime,
            wayland_display=wayland_display,
        )
        resident = subprocess.Popen(
            [fari_ui_bin, "--mode", "resident", "--hidden"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            _wait_resident_ready(root / "runtime", timeout_s=10.0)
            cmd = _open_cmd(entry_mode, fari_bin, fari_ui_bin, output_name)
            t0_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            opener = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            entry = _wait_for_entry(log_path, 0, timeout_s=10.0)
            try:
                opener.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                _reap_proc(opener)
            else:
                _reap_proc(opener)
            row = _phase_breakdown(t0_ns, entry)
            row["wake"] = bool(entry.get("wake", False))
            return row
        finally:
            _stop_overlay(resident.pid, root / "runtime")
            _stop_isolated_synthd(root / "runtime")
            _reap_proc(resident)


def _run_resident_suite(
    *,
    entry_mode: str,
    runs: int,
    fari_bin: str,
    fari_ui_bin: str,
    orig_runtime: str,
    wayland_display: str,
    shared_cache: Path,
    idle_wait_s: float,
    memory_cycles: int,
    output_name: str = "",
) -> dict[str, Any]:
    """Measure wake-after-shed, wake-right-after-close, and idle memory (10 s + after 5 cycles)."""
    with tempfile.TemporaryDirectory(prefix="fari-open-resident-") as td:
        root = Path(td)
        log_path = root / "first-frame.jsonl"
        env = _build_env(
            root=root,
            cache_dir=shared_cache,
            fari_bin=fari_bin,
            fari_ui_bin=fari_ui_bin,
            log_path=log_path,
            orig_runtime=orig_runtime,
            wayland_display=wayland_display,
        )
        cmd = _open_cmd(entry_mode, fari_bin, fari_ui_bin, output_name)
        resident = subprocess.Popen(
            [fari_ui_bin, "--mode", "resident", "--hidden"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            sock = _wait_resident_ready(root / "runtime", timeout_s=10.0)
            time.sleep(0.2)
            mem_hidden_login = _read_tree_memory(resident.pid)

            def do_open() -> dict[str, Any]:
                prev_count = len(_read_log_entries(log_path))
                t0_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                proc = subprocess.Popen(
                    cmd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                entry = _wait_for_entry(log_path, prev_count, timeout_s=10.0)
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    _reap_proc(proc)
                else:
                    _reap_proc(proc)
                row = _phase_breakdown(t0_ns, entry)
                row["wake"] = bool(entry.get("wake", False))
                return row

            # 1. Open once, hide, wait idle_wait_s (10 s) to measure Bound 2 first sample.
            do_open()
            _send_ipc(sock, {"verb": "hide"}, timeout=1.0)
            time.sleep(idle_wait_s)
            mem_hidden_10s = _read_tree_memory(resident.pid)

            # 2. Wake after shed (hide + settle between every iteration).
            wake_after_shed_rows: list[dict[str, Any]] = []
            for idx in range(runs):
                row = do_open()
                row["iteration"] = idx + 1
                wake_after_shed_rows.append(row)
                _send_ipc(sock, {"verb": "hide"}, timeout=1.0)
                time.sleep(0.15)

            # 3. Wake right after close (hide -> immediate open with zero sleep).
            wake_right_after_close_rows: list[dict[str, Any]] = []
            for idx in range(runs):
                row = do_open()
                row["iteration"] = idx + 1
                wake_right_after_close_rows.append(row)
                _send_ipc(sock, {"verb": "hide"}, timeout=1.0)

            # 4. Perform N explicit open/close cycles and wait idle_wait_s (10 s) for creep check.
            for _ in range(memory_cycles):
                do_open()
                time.sleep(0.05)
                _send_ipc(sock, {"verb": "hide"}, timeout=1.0)
                time.sleep(0.05)
            time.sleep(idle_wait_s)
            mem_after_cycles_10s = _read_tree_memory(resident.pid)

            return {
                "wake_after_shed": {
                    "summary": _summarize(wake_after_shed_rows),
                    "samples": wake_after_shed_rows,
                },
                "wake_right_after_close": {
                    "summary": _summarize(wake_right_after_close_rows),
                    "samples": wake_right_after_close_rows,
                },
                "memory": {
                    "idle_wait_s": idle_wait_s,
                    "cycles": memory_cycles,
                    "hidden_at_login": mem_hidden_login,
                    "hidden_after_wait": mem_hidden_10s,
                    "after_cycles_wait": mem_after_cycles_10s,
                },
            }
        finally:
            _stop_overlay(resident.pid, root / "runtime")
            _stop_isolated_synthd(root / "runtime")
            _reap_proc(resident)


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    totals = [float(r["total_ms"]) for r in rows]
    return {
        "runs": len(totals),
        "min_ms": round(min(totals), 3),
        "median_ms": round(statistics.median(totals), 3),
        "worst_ms": round(max(totals), 3),
        "samples_ms": [round(v, 3) for v in totals],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=10, help="iterations per state (default: 10)")
    parser.add_argument(
        "--entry",
        choices=("fari-open", "fari-ui"),
        default="fari-ui",
        help="command invoked by the keybind (default: fari-ui)",
    )
    parser.add_argument("--fari-bin", default=_default_fari_bin())
    parser.add_argument("--fari-ui-bin", default=_default_fari_ui_bin())
    parser.add_argument("--output", default="", help="optional wl_output name (e.g. DP-1 or DP-2)")
    parser.add_argument(
        "--idle-wait",
        type=float,
        default=10.0,
        help="seconds to wait after hiding before sampling idle memory (default: 10.0)",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=5,
        help="open/close cycles before final idle memory sample (default: 5)",
    )
    parser.add_argument(
        "--cold-runs",
        type=int,
        default=None,
        help="iterations for cold no-resident states (defaults to --runs)",
    )
    parser.add_argument(
        "--hide-between",
        action="store_true",
        help="kept for CLI compatibility (resident suite always hides between wake iterations)",
    )
    parser.add_argument(
        "--include-warm-cache-cold",
        action="store_true",
        help="kept for CLI compatibility (cold warm-cache state is always measured)",
    )
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be >= 1")
    cold_runs = args.runs if args.cold_runs is None else args.cold_runs
    if cold_runs < 1:
        parser.error("--cold-runs must be >= 1")

    wayland_display = os.environ.get("WAYLAND_DISPLAY", "").strip()
    orig_runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if not wayland_display:
        print("WAYLAND_DISPLAY is not set", file=sys.stderr)
        return 1

    procs_before = _count_fari_processes()

    cold_empty_cache_rows: list[dict[str, Any]] = []
    for _ in range(cold_runs):
        with tempfile.TemporaryDirectory(prefix="fari-cold-cache-") as cd:
            cold_empty_cache_rows.append(
                _run_cold_iteration(
                    entry_mode=args.entry,
                    fari_bin=args.fari_bin,
                    fari_ui_bin=args.fari_ui_bin,
                    cache_dir=Path(cd),
                    orig_runtime=orig_runtime,
                    wayland_display=wayland_display,
                    seed_catalog=False,
                    output_name=args.output,
                )
            )

    with tempfile.TemporaryDirectory(prefix="fari-shared-cache-") as cd:
        shared_cache = Path(cd)
        # Prime disk caches (catalog + font list) once outside timed runs.
        _run_cold_iteration(
            entry_mode=args.entry,
            fari_bin=args.fari_bin,
            fari_ui_bin=args.fari_ui_bin,
            cache_dir=shared_cache,
            orig_runtime=orig_runtime,
            wayland_display=wayland_display,
            seed_catalog=True,
            output_name=args.output,
        )

        cold_warm_cache_rows: list[dict[str, Any]] = []
        for _ in range(cold_runs):
            cold_warm_cache_rows.append(
                _run_cold_iteration(
                    entry_mode=args.entry,
                    fari_bin=args.fari_bin,
                    fari_ui_bin=args.fari_ui_bin,
                    cache_dir=shared_cache,
                    orig_runtime=orig_runtime,
                    wayland_display=wayland_display,
                    seed_catalog=False,
                    output_name=args.output,
                )
            )

        first_after_login_rows: list[dict[str, Any]] = []
        for idx in range(args.runs):
            row = _run_first_after_login_iteration(
                entry_mode=args.entry,
                fari_bin=args.fari_bin,
                fari_ui_bin=args.fari_ui_bin,
                cache_dir=shared_cache,
                orig_runtime=orig_runtime,
                wayland_display=wayland_display,
                output_name=args.output,
            )
            row["iteration"] = idx + 1
            first_after_login_rows.append(row)

        resident_report = _run_resident_suite(
            entry_mode=args.entry,
            runs=args.runs,
            fari_bin=args.fari_bin,
            fari_ui_bin=args.fari_ui_bin,
            orig_runtime=orig_runtime,
            wayland_display=wayland_display,
            shared_cache=shared_cache,
            idle_wait_s=args.idle_wait,
            memory_cycles=args.cycles,
            output_name=args.output,
        )

    procs_after = _count_fari_processes()
    report: dict[str, Any] = {
        "entry": args.entry,
        "output": args.output or "default",
        "fari_bin": args.fari_bin,
        "fari_ui_bin": args.fari_ui_bin,
        "wayland_display": wayland_display,
        "processes_before": procs_before,
        "processes_after": procs_after,
        "first_after_login": {
            "summary": _summarize(first_after_login_rows),
            "samples": first_after_login_rows,
        },
        "wake_after_shed": resident_report["wake_after_shed"],
        "wake_right_after_close": resident_report["wake_right_after_close"],
        "cold_warm_cache": {
            "summary": _summarize(cold_warm_cache_rows),
            "samples": cold_warm_cache_rows,
        },
        "cold_empty_cache": {
            "summary": _summarize(cold_empty_cache_rows),
            "samples": cold_empty_cache_rows,
        },
        "memory": resident_report["memory"],
    }
    print(json.dumps(report, indent=2))
    leaked = (
        procs_after["synthd"] > procs_before["synthd"]
        or procs_after["fari_ui"] > procs_before["fari_ui"]
    )
    return 1 if leaked else 0


if __name__ == "__main__":
    raise SystemExit(main())
