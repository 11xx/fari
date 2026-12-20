#!/usr/bin/env python3
"""Measure time to first prepared chunk and first audio across isolated readings.

Each trial runs a fresh ``fari speak`` process with isolated XDG directories and
``--no-play`` so every trial starts with cold network connections and never
touches the operator's configuration, state, or resident processes.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_ROUTE = "gemini:gemini-3.8-flash-lite-tts"
DEFAULT_PREP = "openrouter:deepseek/deepseek-v4.1-flash-1214"
DEFAULT_TEXT = (
    "The harbour was still at first light, and the ferry horn carried across the bay."
)
BUILTIN_PREVIEW_SENTENCES = frozenset(
    {
        "The quick brown fox jumps over the lazy dog.",
        "The harbour was still at first light, and the ferry horn carried across the bay.",
        "Pack my box with five dozen liquor jugs while the clock strikes twelve.",
    }
)


def _toml_quote(value: str) -> str:
    return json.dumps(value)


def _write_isolated_config(config_root: Path, prep_entry: str) -> None:
    fari_dir = config_root / "fari"
    fari_dir.mkdir(parents=True, exist_ok=True)
    lines = ["[prep]"]
    if not prep_entry or prep_entry.strip().lower() == "none":
        lines.append("enabled = false")
        lines.append('backend = "none"')
    else:
        lines.append("enabled = true")
        lines.append(f"entry = {_toml_quote(prep_entry.strip())}")
    (fari_dir / "config.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def run_trial(
    *,
    route: str,
    prep_entry: str,
    text: str,
    expression: str | None = None,
    max_cost: float = 0.05,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="fari-measure-") as tmp:
        root = Path(tmp)
        xdg_config = root / "config"
        xdg_state = root / "state"
        xdg_data = root / "data"
        xdg_cache = root / "cache"
        xdg_runtime = root / "runtime"
        for directory in (xdg_config, xdg_state, xdg_data, xdg_cache, xdg_runtime):
            directory.mkdir(parents=True, exist_ok=True)

        _write_isolated_config(xdg_config, prep_entry)

        env = dict(os.environ)
        env["XDG_CONFIG_HOME"] = str(xdg_config)
        env["XDG_STATE_HOME"] = str(xdg_state)
        env["XDG_DATA_HOME"] = str(xdg_data)
        env["XDG_CACHE_HOME"] = str(xdg_cache)
        env["XDG_RUNTIME_DIR"] = str(xdg_runtime)
        # Drop any inherited FARI_* prep/route overrides so the trial is deterministic.
        for key in list(env):
            if key.startswith("FARI_"):
                env.pop(key, None)

        cmd = [
            sys.executable,
            "-m",
            "fari",
            "speak",
            "--route",
            route,
            "--no-local-fallback",
            "--no-play",
            "--no-daemon",
            "--max-cost",
            f"{max_cost:.4f}",
            "--json",
        ]
        if expression:
            cmd.extend(["--expression", expression])
        if text.strip() in BUILTIN_PREVIEW_SENTENCES:
            cmd.append("--public-preview")
        else:
            cmd.append("--no-zdr")
        cmd.extend(["--", text])

        proc = subprocess.run(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err_lines = " ".join((proc.stderr or proc.stdout).split())
            raise RuntimeError(f"fari speak failed (exit {proc.returncode}): {err_lines}")

        raw_payload = json.loads(proc.stdout)
        payload = raw_payload.get("result", raw_payload) if isinstance(raw_payload, dict) else {}
        telemetry_rows = _read_jsonl(xdg_state / "fari" / "telemetry.jsonl")
        usage_rows = _read_jsonl(xdg_data / "fari" / "usage.jsonl")

        timings = {}
        prep_fallback_used = False
        outcome = "unknown"
        if telemetry_rows:
            last_tel = telemetry_rows[-1]
            timings = dict(last_tel.get("stage_timings") or {})
            prep_fallback_used = bool(last_tel.get("prep_fallback_used", False))
            outcome = str(last_tel.get("outcome") or "unknown")

        first_prepared = timings.get(
            "first_prepared_seconds", payload.get("first_prepared_seconds")
        )
        first_audio = timings.get("first_audio_seconds", payload.get("first_audio_seconds"))
        total_seconds = timings.get("total_seconds", payload.get("total_seconds"))
        spend_usd = sum(float(row.get("actual_usd") or 0.0) for row in usage_rows)

        return {
            "outcome": outcome,
            "prep_fallback_used": prep_fallback_used,
            "first_prepared_seconds": first_prepared,
            "first_audio_seconds": first_audio,
            "total_seconds": total_seconds,
            "audio_seconds": payload.get("audio_seconds"),
            "spend_usd": round(spend_usd, 6),
        }


def summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "median": round(statistics.median(ordered), 3),
        "min": round(ordered[0], 3),
        "max": round(ordered[-1], 3),
        "spread": round(ordered[-1] - ordered[0], 3),
    }


def _fmt_metric(name: str, values: list[float]) -> str:
    if not values:
        return f"{name:<24} (no data)"
    stats = summarize(values)
    return (
        f"{name:<24} median={stats['median']:6.3f}s  "
        f"min={stats['min']:6.3f}s  max={stats['max']:6.3f}s  "
        f"spread={stats['spread']:6.3f}s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure first_prepared_seconds and first_audio_seconds across N isolated runs."
    )
    parser.add_argument("--route", default=DEFAULT_ROUTE, help="Synthesis route id")
    parser.add_argument(
        "--prep",
        dest="prep_entry",
        default=DEFAULT_PREP,
        help="Preparation entry id (<backend>:<model>[#<effort>]) or 'none'",
    )
    parser.add_argument("-n", "--runs", type=int, default=5, help="Number of readings to run")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="Fixed short text to read")
    parser.add_argument("--expression", default=None, help="Optional expression level override")
    parser.add_argument(
        "--max-cost",
        type=float,
        default=0.05,
        help="Per-run max cost ceiling in USD (default: 0.05)",
    )
    parser.add_argument("--json", action="store_true", help="Print results as JSON")
    args = parser.parse_args(argv)

    if args.runs < 1:
        raise SystemExit("--runs must be at least 1")

    trials: list[dict[str, Any]] = []
    for idx in range(1, args.runs + 1):
        trial = run_trial(
            route=args.route,
            prep_entry=args.prep_entry,
            text=args.text,
            expression=args.expression,
            max_cost=args.max_cost,
        )
        trial["trial"] = idx
        trials.append(trial)
        if not args.json:
            fp = trial["first_prepared_seconds"]
            fa = trial["first_audio_seconds"]
            tot = trial["total_seconds"]
            fp_s = f"{fp:6.3f}s" if isinstance(fp, (int, float)) else "   n/a"
            fa_s = f"{fa:6.3f}s" if isinstance(fa, (int, float)) else "   n/a"
            tot_s = f"{tot:6.3f}s" if isinstance(tot, (int, float)) else "   n/a"
            print(
                f"run {idx}/{args.runs}: first_prepared={fp_s}  "
                f"first_audio={fa_s}  total={tot_s}  "
                f"spend=${trial['spend_usd']:.5f}  "
                f"prep_fallback={trial['prep_fallback_used']}",
                flush=True,
            )

    fp_vals = [
        float(t["first_prepared_seconds"])
        for t in trials
        if isinstance(t["first_prepared_seconds"], (int, float))
    ]
    fa_vals = [
        float(t["first_audio_seconds"])
        for t in trials
        if isinstance(t["first_audio_seconds"], (int, float))
    ]
    tot_vals = [
        float(t["total_seconds"])
        for t in trials
        if isinstance(t["total_seconds"], (int, float))
    ]
    total_spend = round(sum(float(t["spend_usd"]) for t in trials), 6)

    report = {
        "route": args.route,
        "prep": args.prep_entry,
        "runs": args.runs,
        "text_chars": len(args.text),
        "total_spend_usd": total_spend,
        "summary": {
            "first_prepared_seconds": summarize(fp_vals) if fp_vals else None,
            "first_audio_seconds": summarize(fa_vals) if fa_vals else None,
            "total_seconds": summarize(tot_vals) if tot_vals else None,
        },
        "trials": trials,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print()
        print(f"route={args.route}  prep={args.prep_entry}  runs={args.runs}")
        print(_fmt_metric("first_prepared_seconds", fp_vals))
        print(_fmt_metric("first_audio_seconds", fa_vals))
        print(_fmt_metric("total_seconds", tot_vals))
        print(f"total_spend_usd          ${total_spend:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
