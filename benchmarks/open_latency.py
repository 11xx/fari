"""Reproducible end-to-end open-latency benchmark for the fari Wayland overlay.

Measures monotonic time from launching the open command (e.g. ``fari open`` or
``fari-ui --mode open``) to the first committed Wayland/Vulkan frame reported
by ``fari-ui`` via ``FARI_UI_FIRST_FRAME_LOG``.

All runs use isolated XDG state, config, cache, and runtime directories so the
operator's live ``~/.config/fari``, ``~/.local/state/fari``, and
``$XDG_RUNTIME_DIR/fari`` remain untouched.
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


def _count_synthd_processes() -> int:
    count = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if b"fari.synthd" in cmdline.split(b"\x00"):
            count += 1
    return count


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
        time.sleep(0.002)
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


def _read_memory_mib(pid: int) -> tuple[float | None, float | None]:
    rss: float | None = None
    pss: float | None = None
    status_path = Path(f"/proc/{pid}/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss = round(int(parts[1]) / 1024.0, 2)
                        break
        except OSError:
            pass
    smaps_path = Path(f"/proc/{pid}/smaps_rollup")
    if smaps_path.is_file():
        try:
            for line in smaps_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("Pss:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        pss = round(int(parts[1]) / 1024.0, 2)
                        break
        except OSError:
            pass
    return rss, pss


def _read_rss_mib(pid: int) -> float | None:
    rss, _ = _read_memory_mib(pid)
    return rss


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
        ("vulkan_ns", "vulkan_ms"),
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


def _open_cmd(entry_mode: str, fari_bin: str, fari_ui_bin: str) -> list[str]:
    if entry_mode == "fari-open":
        return [fari_bin, "open"]
    if entry_mode == "fari-ui":
        return [fari_ui_bin, "--mode", "open"]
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
            # Seed the catalog cache once outside the timed window for warm-cache cold starts.
            subprocess.run(
                [fari_bin, "open", "--snapshot"],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            )
        cmd = _open_cmd(entry_mode, fari_bin, fari_ui_bin)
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
                row["rss_mib"] = _read_rss_mib(ui_pid)
            return row
        finally:
            _stop_overlay(ui_pid, root / "runtime")
            _stop_isolated_synthd(root / "runtime")
            _reap_proc(proc)


def _run_warm_suite(
    *,
    entry_mode: str,
    runs: int,
    fari_bin: str,
    fari_ui_bin: str,
    orig_runtime: str,
    wayland_display: str,
    hide_between: bool,
    shared_cache: Path | None = None,
) -> tuple[list[dict[str, Any]], float | None, float | None]:
    with tempfile.TemporaryDirectory(prefix="fari-open-warm-") as td:
        root = Path(td)
        cache_dir = shared_cache if shared_cache is not None else (root / "cache")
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
        cmd = _open_cmd(entry_mode, fari_bin, fari_ui_bin)
        # Prime the running / resident fari-ui instance once before timing warm wakes.
        prime = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        ui_pid: int | None = None
        rows: list[dict[str, Any]] = []
        idle_rss: float | None = None
        idle_pss: float | None = None
        try:
            first = _wait_for_entry(log_path, 0, timeout_s=15.0)
            ui_pid = int(first.get("pid") or 0) or None
            sock = _find_control_socket(root / "runtime")
            # Wait briefly for control socket to be ready.
            deadline = time.monotonic() + 2.0
            while sock is None and time.monotonic() < deadline:
                time.sleep(0.01)
                sock = _find_control_socket(root / "runtime")
            if hide_between and sock is not None:
                _send_ipc(sock, {"verb": "hide"}, timeout=1.0)
                time.sleep(0.05)
                if ui_pid:
                    idle_rss, idle_pss = _read_memory_mib(ui_pid)
            elif ui_pid:
                idle_rss, idle_pss = _read_memory_mib(ui_pid)

            for idx in range(runs):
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
                row["iteration"] = idx + 1
                rows.append(row)
                if hide_between and sock is not None:
                    _send_ipc(sock, {"verb": "hide"}, timeout=1.0)
                    time.sleep(0.04)
            if hide_between and ui_pid:
                idle_rss, idle_pss = _read_memory_mib(ui_pid)
            return rows, idle_rss, idle_pss
        finally:
            _stop_overlay(ui_pid, root / "runtime")
            _stop_isolated_synthd(root / "runtime")
            _reap_proc(prime)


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
    parser.add_argument("--runs", type=int, default=5, help="iterations per mode (default: 5)")
    parser.add_argument(
        "--entry",
        choices=("fari-open", "fari-ui"),
        default="fari-open",
        help="command invoked by the keybind",
    )
    parser.add_argument("--fari-bin", default=_default_fari_bin())
    parser.add_argument("--fari-ui-bin", default=_default_fari_ui_bin())
    parser.add_argument(
        "--hide-between",
        action="store_true",
        help="send IPC 'hide' between warm iterations to measure resident unmapped->mapped wake",
    )
    parser.add_argument(
        "--include-warm-cache-cold",
        action="store_true",
        help="also measure cold process startup with warm XDG_CACHE_HOME",
    )
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be >= 1")
    wayland_display = os.environ.get("WAYLAND_DISPLAY", "").strip()
    orig_runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if not wayland_display:
        print("WAYLAND_DISPLAY is not set", file=sys.stderr)
        return 1

    synthd_before = _count_synthd_processes()
    cold_rows: list[dict[str, Any]] = []
    for _ in range(args.runs):
        with tempfile.TemporaryDirectory(prefix="fari-cold-cache-") as cd:
            cold_rows.append(
                _run_cold_iteration(
                    entry_mode=args.entry,
                    fari_bin=args.fari_bin,
                    fari_ui_bin=args.fari_ui_bin,
                    cache_dir=Path(cd),
                    orig_runtime=orig_runtime,
                    wayland_display=wayland_display,
                    seed_catalog=False,
                )
            )

    warm_cache_cold_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="fari-shared-cache-") as cd:
        shared_cache = Path(cd)
        # Prime Vulkan/catalog cache once outside timed runs.
        _run_cold_iteration(
            entry_mode=args.entry,
            fari_bin=args.fari_bin,
            fari_ui_bin=args.fari_ui_bin,
            cache_dir=shared_cache,
            orig_runtime=orig_runtime,
            wayland_display=wayland_display,
            seed_catalog=True,
        )
        if args.include_warm_cache_cold:
            for _ in range(args.runs):
                warm_cache_cold_rows.append(
                    _run_cold_iteration(
                        entry_mode=args.entry,
                        fari_bin=args.fari_bin,
                        fari_ui_bin=args.fari_ui_bin,
                        cache_dir=shared_cache,
                        orig_runtime=orig_runtime,
                        wayland_display=wayland_display,
                        seed_catalog=False,
                    )
                )

        warm_rows, idle_rss, idle_pss = _run_warm_suite(
            entry_mode=args.entry,
            runs=args.runs,
            fari_bin=args.fari_bin,
            fari_ui_bin=args.fari_ui_bin,
            orig_runtime=orig_runtime,
            wayland_display=wayland_display,
            hide_between=args.hide_between,
            shared_cache=shared_cache,
        )

    synthd_after = _count_synthd_processes()
    report: dict[str, Any] = {
        "entry": args.entry,
        "fari_bin": args.fari_bin,
        "fari_ui_bin": args.fari_ui_bin,
        "wayland_display": wayland_display,
        "synthd_before": synthd_before,
        "synthd_after": synthd_after,
        "cold": {
            "summary": _summarize(cold_rows),
            "samples": cold_rows,
        },
        "warm": {
            "summary": _summarize(warm_rows),
            "idle_rss_mib": idle_rss,
            "idle_pss_mib": idle_pss,
            "hide_between": args.hide_between,
            "samples": warm_rows,
        },
    }
    if warm_cache_cold_rows:
        report["cold_warm_cache"] = {
            "summary": _summarize(warm_cache_cold_rows),
            "samples": warm_cache_cold_rows,
        }
    print(json.dumps(report, indent=2))
    return 1 if synthd_after > synthd_before else 0


if __name__ == "__main__":
    raise SystemExit(main())
