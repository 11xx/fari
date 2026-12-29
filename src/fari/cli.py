"""Command-line entry point."""

from __future__ import annotations

import argparse
import codecs
import contextlib
import contextvars
import getpass
import io
import json
import math
import os
import re
import select
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import textwrap
import traceback
import wave
from collections.abc import Iterable, Iterator
from copy import deepcopy
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from . import (
    audio,
    batch,
    cache,
    captures,
    casting,
    catalog,
    cli_output,
    config,
    contract,
    credentials,
    deletion,
    direction,
    dubbing as dubbing_mod,
    duration as duration_mod,
    errors,
    estimate as estimate_mod,
    export as export_mod,
    ids,
    jobs,
    joins,
    language,
    library,
    lipsync as lipsync_mod,
    manifest as manifest_mod,
    pipeline,
    playback as playback_mod,
    policy,
    prep,
    project_flow,
    protocol,
    provenance as provenance_mod,
    recognize,
    region,
    runtime,
    script,
    script_text,
    status as status_mod,
    steer,
    subtitles as subtitles_mod,
    synth,
    telemetry,
    timing as timing_mod,
    usage,
    variations as variations_mod,
)
from .adapters import elevenlabs as elevenlabs_adapter
from .adapters import http_transport
from .adapters.openai_speech import list_openrouter_speech_models

Settings = dict[str, dict[str, Any]]


def read_input(source: str) -> str:
    if source == "-":
        return sys.stdin.read()
    return Path(source).expanduser().read_text(encoding="utf-8")


def _language_tag(value: str) -> str:
    try:
        return language.normalize(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


# How long a pipe that has delivered something may take to deliver more of the opening.
_BURST_SECONDS = 0.05
_READ_BYTES = 1 << 16


def _iter_stdin() -> Iterator[str]:
    """Yield the lines a pipe holds at first as one piece, and every later line as it comes.

    What the opening is written in decides the voice, and one line is often only a title.
    """
    try:
        fd = sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):
        yield from iter(sys.stdin.readline, "")
        return
    decode = codecs.getincrementaldecoder(sys.stdin.encoding or "utf-8")(sys.stdin.errors or "strict")
    decoder = io.IncrementalNewlineDecoder(decode, translate=True)
    opened = False
    tail = ""
    while True:
        data = os.read(fd, _READ_BYTES)
        ended = not data
        while not opened and not ended and len(data) < _READ_BYTES and select.select([fd], [], [], _BURST_SECONDS)[0]:
            more = os.read(fd, _READ_BYTES)
            data += more
            ended = not more
        lines, newline, tail = (tail + decoder.decode(data, final=ended)).rpartition("\n")
        if lines or newline:
            yield from io.StringIO(lines + newline, newline="\n") if opened else (lines + newline,)
            opened = True
        if ended:
            if tail:
                yield tail
            return


def _stdin_is_regular_file() -> bool:
    try:
        mode = os.fstat(sys.stdin.fileno()).st_mode
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        return False
    return stat.S_ISREG(mode)


def stream_input(source: str) -> str | Iterator[str]:
    if source == "-" and not sys.stdin.isatty() and not _stdin_is_regular_file():
        return _iter_stdin()
    return read_input(source)


def apply_overrides(configured: dict[str, dict[str, Any]], args: argparse.Namespace) -> None:
    """Fold command-line options into the loaded configuration.

    Named ``[setups.<name>]`` bundles are expanded first so explicit CLI flags
    always take precedence over setup defaults.
    """
    setup_name = str(args.setup or configured.get("routing", {}).get("setup", "")).strip()
    if setup_name:
        config.apply_setup(configured, setup_name)
        configured.setdefault("routing", dict(config.DEFAULTS["routing"]))["setup"] = ""

    prev_prep_backend = prep.resolve_backend(str(configured.get("prep", {}).get("backend", "")))
    overrides = {
        "prep": {
            "model": args.prep_model,
            "unwrap": args.unwrap,
            "chunk_chars": args.chunk_chars,
            "first_chunk_chars": args.first_chunk_chars,
            "max_in_flight": args.prep_max_in_flight,
        },
        "speech": {
            "route": args.route,
            "fallback_route": args.fallback_route,
            "local_fallback": args.local_fallback,
            "expression": getattr(args, "expression", None),
            "clip": args.clip,
            "style": args.style,
            "gen_voice": args.gen_voice,
            "voice_variety": getattr(args, "voice_variety", None),
            "voice_gender": getattr(args, "voice_gender", None),
            "accent": getattr(args, "accent", None),
            "language": getattr(args, "text_language", None),
            "gen_speed": args.gen_speed,
            "gen_lang": args.gen_lang,
            "gen_device": args.gen_device,
            "speed": args.speed,
            "player": getattr(args, "player", None),
            "linger": getattr(args, "linger", None),
            "window": args.window,
            "cover": args.cover,
            "play": None if args.no_play is False else False,
            "wait": None if args.detach is False else False,
        },
        "routing": {
            "zdr": args.zdr,
            "training": "allow" if args.allow_training else None,
            "batch_retention": "allow" if getattr(args, "allow_batch_retention", False) else None,
            "allow_subscription_cli": True if args.allow_subscription_prep else None,
            "public_preview": True if args.public_preview else None,
            "max_cost_usd": args.max_cost,
        },
        "library": {
            "keep": getattr(args, "keep", None),
            "opus_bitrate": args.opus_bitrate,
        },
        "daemon": {"enabled": None if args.no_daemon is False else False},
    }
    for section, values in overrides.items():
        if section not in configured:
            configured[section] = dict(config.DEFAULTS[section])
        for key, value in values.items():
            if value is not None:
                configured[section][key] = value

    prep_cfg = configured["prep"]
    if args.prep_backend is not None:
        prep_cfg["entry"] = ""
        if args.prep_backend == "none":
            prep_cfg["enabled"] = False
            prep_cfg["backend"] = "none"
        else:
            if prev_prep_backend and prev_prep_backend != args.prep_backend and args.prep_model is None:
                prep_cfg["model"] = ""
            prep_cfg["backend"] = args.prep_backend
            if args.prep_enabled is None:
                prep_cfg["enabled"] = True
    elif args.prep_model is not None and str(prep_cfg.get("entry", "")).strip():
        entry_id = str(prep_cfg.get("entry", "")).strip()
        by_id = {e.id: e for e in prep.list_entries(configured)}
        entry = by_id.get(entry_id)
        if entry is not None and entry.enabled and prep.available(entry.backend):
            prep_cfg["backend"] = entry.backend
        prep_cfg["entry"] = ""
    if args.prep_enabled is not None:
        prep_cfg["enabled"] = args.prep_enabled

    if getattr(args, "accent", None) is not None:
        # A reading override follows the reading even if availability changes its route.
        configured["speech"]["accents"] = {}
    casting.choose_for_one_reading(
        configured["speech"],
        accent=getattr(args, "accent", None) or "",
        gender=getattr(args, "voice_gender", None) or "",
        variety=getattr(args, "voice_variety", None) or "",
    )
    if args.gen_voice is not None:
        active_route = str(configured["speech"].get("route") or "local:kokoro") or "local:kokoro"
        catalog.set_reading_voice(configured["speech"], active_route, args.gen_voice)


_JSON_PARSE_ERRORS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "fari_json_parse_errors",
    default=False,
)


@contextlib.contextmanager
def _json_parse_errors(enabled: bool) -> Iterator[None]:
    token = _JSON_PARSE_ERRORS.set(enabled)
    try:
        yield
    finally:
        _JSON_PARSE_ERRORS.reset(token)


def _argv_wants_json(argv: list[str]) -> bool:
    for tok in argv:
        if tok == "--":
            return False
        if tok == "--json":
            return True
    return False


def _request_conflicts(args: argparse.Namespace) -> list[str]:
    conflicts: list[str] = []
    if getattr(args, "words", None):
        conflicts.append("positional text")
    if getattr(args, "input", None) is not None:
        conflicts.append("--input/--file")
    if getattr(args, "source", None) is not None:
        conflicts.append("--source")
    flag_checks: tuple[tuple[str, str, bool], ...] = (
        ("prep_enabled", "--prep/--no-prep", False),
        ("prep_backend", "--prep-backend", False),
        ("prep_model", "--prep-model", False),
        ("unwrap", "--unwrap/--no-unwrap", False),
        ("chunk_chars", "--chunk-chars", False),
        ("first_chunk_chars", "--first-chunk-chars", False),
        ("prep_max_in_flight", "--prep-max-in-flight", False),
        ("setup", "--setup", False),
        ("route", "--route", False),
        ("fallback_route", "--fallback-route", False),
        ("local_fallback", "--local-fallback/--no-local-fallback", False),
        ("expression", "--expression", False),
        ("style", "--style", False),
        ("clip", "--clip", False),
        ("gen_voice", "--voice/--gen-voice", False),
        ("voice_variety", "--voice-variety", False),
        ("voice_gender", "--voice-gender", False),
        ("accent", "--accent", False),
        ("text_language", "--language", False),
        ("steer", "--steer", False),
        ("gen_speed", "--gen-speed", False),
        ("gen_lang", "--lang/--gen-lang", False),
        ("gen_device", "--device/--gen-device", False),
        ("speed", "--speed/--player-speed", False),
        ("player", "--player", False),
        ("linger", "--linger", False),
        ("window", "--window/--no-window", False),
        ("cover", "--cover", False),
        ("max_cost", "--max-cost", False),
        ("zdr", "--zdr/--no-zdr", False),
        ("allow_training", "--allow-training", True),
        ("allow_subscription_prep", "--allow-subscription-prep", True),
        ("public_preview", "--public-preview", True),
        ("keep", "--keep", False),
        ("opus_bitrate", "--opus-bitrate", False),
        ("no_play", "--no-play", True),
        ("detach", "--detach", True),
        ("no_daemon", "--no-daemon", True),
        ("no_pack", "--no-pack", False),
        ("captures", "--capture", True),
    )
    for attr, label, is_bool_flag in flag_checks:
        val = getattr(args, attr, None)
        if is_bool_flag:
            if bool(val):
                conflicts.append(label)
        elif val is not None:
            conflicts.append(label)
    return conflicts


def _steer_plan(args: argparse.Namespace) -> steer.SteerPlan | None:
    """Read ``--steer``, leaving out whatever a dedicated flag already decides."""
    planned = steer.as_plan(getattr(args, "steer", None))
    if planned is None:
        return None
    return planned.yielding(
        direction=getattr(args, "style", None) is not None,
        pace=getattr(args, "speed", None) is not None,
        accent=getattr(args, "accent", None) is not None,
    )


def _held_captures(wanted: Iterable[str]) -> tuple[list[Path], list[str]]:
    """Find the named captures, and say which of them are gone."""
    held: list[Path] = []
    missing: list[str] = []
    for capture_id in dict.fromkeys(wanted):
        found = captures.find(capture_id)
        if found is None:
            missing.append(f"Capture {capture_id} is not held any more, so its picture is not kept.")
        else:
            held.append(found)
    return held, missing


def speak(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    request_path = getattr(args, "request", None)
    emitter = getattr(args, "_status_emitter", None)
    status_fd = getattr(args, "status_fd", None)
    owned_emitter = False
    if emitter is None and status_fd is not None:
        emitter = status_mod.StatusEmitter.from_fd(status_fd)
        owned_emitter = True
    try:
        if request_path is not None:
            conflicts = _request_conflicts(args)
            if conflicts:
                joined = ", ".join(conflicts)
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"--request cannot be combined with {joined}",
                )
            req = contract.load_speak_request_file(request_path)
            receipt = contract.execute_speak_request(
                req,
                configuration=configured,
                cli_root=getattr(args, "root", None),
                status=emitter,
                surface=getattr(args, "surface", None),
                pcm_fd=getattr(args, "pcm_fd", None),
            )
            if args.json:
                cli_output.emit_success(receipt)
            else:
                if not receipt.get("replayed"):
                    for fb in receipt.get("fallbacks") or ():
                        if isinstance(fb, dict) and fb.get("stage") == "prep" and fb.get("reason"):
                            one_line = " ".join(str(fb["reason"]).split())
                            print(
                                f"fari: preparation failed, using deterministic text: {one_line}",
                                file=sys.stderr,
                            )
                    for message in receipt.get("notices") or ():
                        print(f"fari: {message}", file=sys.stderr)
                if receipt.get("take_path") is not None:
                    print(receipt["take_path"])
            return 0

        input_source = "-" if args.input is None else args.input
        source_label = "text" if args.source is None else args.source
        source_text = " ".join(args.words) if args.words else stream_input(input_source)
        held, missing = _held_captures(getattr(args, "captures", None) or ())
        result = pipeline.speak(
            source_text,
            configured,
            source=source_label,
            interactive=True,
            kind="region" if held else "speak",
            attach=(lambda reading: region.attach_captures(reading, held)) if held else None,
            notices=missing,
            status=emitter,
            surface=getattr(args, "surface", None),
            pcm_fd=getattr(args, "pcm_fd", None),
            root=getattr(args, "root", None),
            keep=getattr(args, "keep", None),
            no_pack=getattr(args, "no_pack", None),
            steer=_steer_plan(args),
        )
    finally:
        if owned_emitter and emitter is not None:
            emitter.close()
    for message in result.fallbacks:
        one_line = " ".join(str(message).split())
        print(f"fari: preparation failed, using deterministic text: {one_line}", file=sys.stderr)
    for message in result.notices:
        print(f"fari: {message}", file=sys.stderr)
    if args.json:
        cli_output.emit_success(result.speak_result())
    elif result.run_path is not None:
        print(result.run_path)
    return 0


def _duration(seconds: object) -> str:
    if not isinstance(seconds, (int, float)):
        return "-"
    minutes, remainder = divmod(round(seconds), 60)
    return f"{minutes}:{remainder:02d}"


def init_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Initialize a fari project root."""
    target = library.resolve_init_target(args.dir, getattr(args, "root", None))
    manifest, created = library.init_root(
        target,
        lossless=getattr(args, "lossless", None),
    )
    if args.json:
        payload: dict[str, Any] = {
            "root": str(target),
            "project_id": manifest["project_id"],
            "created_at": manifest["created_at"],
            "created": created,
            "settings": manifest.get("settings", {}),
        }
        if "keep" in manifest and manifest["keep"] is not None:
            payload["keep"] = manifest["keep"]
        cli_output.emit_success(payload)
        return 0
    verb = "initialized" if created else "already initialized"
    print(f"{verb} {manifest['project_id']} at {target}")
    return 0


def _parse_project_setting_value(key: str, raw: str) -> Any:
    if key in library.EXPORT_SETTINGS:
        return raw.strip().lower()
    if key in {"lossless", "no_pack", "stems"}:
        low = raw.strip().lower()
        if low in config.TRUE:
            return True
        if low in config.FALSE:
            return False
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"project setting {key!r} must be true or false, not {raw!r}",
        )
    if key == "sample_rate":
        try:
            val = int(raw.strip())
        except ValueError as err:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"project setting 'sample_rate' must be a positive integer, not {raw!r}",
            ) from err
        if val <= 0:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"project setting 'sample_rate' must be positive, not {raw!r}",
            )
        return val
    if key == "keep":
        low = raw.strip().lower()
        if low not in config.KEEP_LEVELS:
            allowed = ", ".join(config.KEEP_LEVELS)
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"project setting 'keep' must be one of {allowed}, not {raw!r}",
            )
        return low
    if key == "loudness":
        spec = export_mod.parse_loudness(raw)
        assert spec is not None
        return raw.strip().lower() if spec.preset is not None else spec.target_lufs
    return raw


def project_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Inspect or edit project-local settings stored in ``fari.json``."""
    resolved = library.resolve_root(getattr(args, "root", None))
    if not (resolved.path / library.MARKER).is_file():
        raise library.LibraryError(f"no initialized fari root at {resolved.path}; run 'fari init'")
    action = args.project_action
    if action == "show":
        settings_map = library.load_project_settings(resolved.path)
        if args.json:
            cli_output.emit_success({"root": str(resolved.path), "settings": settings_map})
            return 0
        if not settings_map:
            print(f"{resolved.path}: (no project settings)")
            return 0
        for key in sorted(settings_map):
            print(f"{key} = {json.dumps(settings_map[key], ensure_ascii=False)}")
        return 0
    if action == "set":
        key = str(args.key).strip()
        if not key:
            raise errors.FariError(errors.INVALID_REQUEST, "setting key must not be empty")
        value = _parse_project_setting_value(key, str(args.value))
        updated = library.save_project_settings(resolved.path, {key: value})
        if args.json:
            cli_output.emit_success({"root": str(resolved.path), "settings": updated})
            return 0
        print(f"{key} = {json.dumps(updated[key], ensure_ascii=False)}")
        return 0
    if action == "unset":
        key = str(args.key).strip()
        if not key:
            raise errors.FariError(errors.INVALID_REQUEST, "setting key must not be empty")
        updated = library.save_project_settings(resolved.path, {key: None})
        if args.json:
            cli_output.emit_success({"root": str(resolved.path), "settings": updated})
            return 0
        print(f"unset {key}")
        return 0
    raise ValueError(f"unknown project action: {action}")


def _project_plan_lines(item: dict[str, Any]) -> None:
    state = "up to date" if item["up_to_date"] else (
        f"{len(item['render'])} of {item['lines']} lines to synthesize, "
        f"{len(item['changed_joins'])} joins change, about ${item['estimated_usd']:.4f}"
    )
    print(f"{item['source']}  {item['reading_id']}  {state}")
    for line in item["render"]:
        print(f"  {line['alias']:<16} {line['speaker']} ({line['voice']}): {library.title(line['text'])}")


def project_flow_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Prepare, plan, render, or check the chapters of a project."""
    root = library.resolve_root(getattr(args, "root", None)).path
    action = args.project_action
    if action == "prepare":
        if args.prep_enabled is None and args.prep_backend is None:
            trial = deepcopy(configured)
            trial["prep"]["enabled"] = True
            if pipeline._requested_prep_label(trial) != "none":
                configured = trial
        payload = project_flow.prepare(root, configured, args.files, force=args.force)
        if args.json:
            cli_output.emit_success(payload)
            return 0
        for item in payload["chapters"]:
            state = "prepared" if item["changed"] else "unchanged"
            print(f"{item['source']}  {item['reading_id']}  {state}, {item['lines']} lines")
            for alias in item.get("picks_dropped", ()):
                print(f"fari: the text of {alias} changed, so its pick was dropped", file=sys.stderr)
        for message in payload["notices"]:
            print(f"fari: {message}", file=sys.stderr)
        return 0
    if action == "check":
        checked = [
            {"source": chapter.source, "take_id": take.id, "joins": joins.check_take(take)}
            for chapter in project_flow.load_chapters(root, args.chapters)
            for take in [library.find_take_for_ref(root, chapter.reading.id)]
        ]
        if args.json:
            cli_output.emit_success({"chapters": checked})
            return 0
        _print_joins(checked, every=True)
        return 0
    plans, cfg = project_flow.plan_render(root, configured, args.chapters)
    planned = [plan.to_dict() for plan in plans]
    if not args.json:
        for item in planned:
            _project_plan_lines(item)
        print(f"estimated total: ${sum(item['estimated_usd'] for item in planned):.4f}", flush=True)
    if args.dry_run:
        if args.json:
            cli_output.emit_success({"chapters": planned})
        return 0
    rendered = project_flow.render(root, plans, cfg)
    if args.json:
        cli_output.emit_success({"chapters": rendered})
        return 0
    for item in rendered:
        print(f"{item['source']}  {item['take_id']}")
        for message in item.get("notices", ()):
            print(f"fari: {message}", file=sys.stderr)
    _print_joins(rendered)
    return 0


def _print_joins(chapters: list[dict[str, Any]], *, every: bool = False) -> None:
    for item in chapters:
        flagged = [join for join in item["joins"] if join["issues"]]
        print(f"{item['source']}: {len(item['joins'])} joins, {len(flagged)} to listen to")
        for join in item["joins"] if every else flagged:
            if not join["measured"]:
                detail = "not measured, both lines share one request"
            else:
                level = join.get("level_jump_db")
                detail = f"{join['silence_ms']} ms silence" + (
                    f", level {level:+.1f} dB" if level is not None else ""
                )
            issues = f"  [{', '.join(join['issues'])}]" if join["issues"] else ""
            print(f"  {join['at_seconds']:>8.2f}s  {join['before']} > {join['after']}: {detail}{issues}")


def lexicon_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """List or edit the pronunciations every reading in the project uses."""
    root = library.resolve_root(getattr(args, "root", None)).path
    words = library.load_project_lexicon(root)
    if args.lexicon_action != "list":
        word = " ".join(args.word.split())
        if not word:
            raise ValueError("word must not be empty")
        words = {known: value for known, value in words.items() if known.lower() != word.lower()}
        if args.lexicon_action == "set":
            respelling = " ".join(args.respelling.split())
            if not respelling:
                raise ValueError("respelling must not be empty")
            words[word] = respelling
        library.save_project_lexicon(root, words)
    found: dict[str, str] = {}
    for chapter in project_flow.load_chapters(root):
        found = library.merge_lexicon(chapter.brief.lexicon, found)
    pinned = {word.lower() for word in words}
    suggested = {word: value for word, value in found.items() if word.lower() not in pinned}
    if args.json:
        cli_output.emit_success({"root": str(root), "words": words, "from_preparation": suggested})
        return 0
    for word in sorted(words, key=str.lower):
        print(f"{word} = {words[word]}")
    if args.lexicon_action == "list":
        for word in sorted(suggested, key=str.lower):
            print(f"{word} = {suggested[word]}  (from preparation, not pinned)")
    return 0


def readings_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """List readings in the resolved root, newest first."""
    resolved = library.resolve_root(getattr(args, "root", None))
    summaries = library.list_readings(
        resolved.path,
        limit=args.limit,
        caller=getattr(args, "caller", None),
    )
    if args.json:
        cli_output.emit_success(summaries)
        return 0
    for summary in summaries:
        count = summary["take_count"]
        takes_label = f"{count} {'take' if count == 1 else 'takes'}"
        print(
            f"{summary['id']}  {summary['state']:<11} {takes_label:<8} "
            f"{_duration(summary['audio_seconds']):>6}  {summary['title']}"
        )
    return 0


def library_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Inspect or reindex the resolved fari library."""
    resolved = library.resolve_root(getattr(args, "root", None))
    action = args.library_action
    if action == "reindex":
        report = library.reindex(resolved.path)
        if args.json:
            cli_output.emit_success(report)
            return 0
        print(
            f"reindexed {report['readings']} readings, {report['takes']} takes "
            f"in {report['root']} ({report['project_id']})"
        )
        return 0
    if action == "info":
        info = library.library_info(resolved)
        if args.json:
            cli_output.emit_success(info)
            return 0
        print(f"root: {info['root']} ({info['source']})")
        print(f"project_id: {info['project_id'] or 'uninitialized'}")
        print(f"readings: {info['readings']}")
        print(f"takes: {info['takes']}")
        print(f"bytes: {info['bytes']}")
        return 0
    if action == "prune":
        raw_days = getattr(args, "days", None)
        if raw_days is not None:
            days = int(raw_days)
        else:
            days = int(
                configured.get("library", config.DEFAULTS["library"]).get(
                    "prune_audio_days",
                    config.DEFAULTS["library"]["prune_audio_days"],
                )
            )
        if days <= 0:
            raise ValueError(
                "prune days must be >= 1; pass --days N or set library.prune_audio_days"
            )
        report = library.prune_audio(
            resolved,
            days=days,
            dry_run=bool(getattr(args, "dry_run", False)),
        )
        if args.json:
            cli_output.emit_success(report)
            return 0
        verb = "would prune" if report["dry_run"] else "pruned"
        print(
            f"{verb} {report['pruned_takes']} takes, "
            f"{report['reclaimed_bytes']} bytes from {report['root']} (older than {report['days']} days)"
        )
        return 0
    if action in {"delete", "restore"}:
        if action == "delete":
            report = deletion.delete_reading(resolved.path, args.ref, set_aside=bool(args.set_aside))
        else:
            report = deletion.restore_reading(resolved.path, args.id)
        if args.json:
            cli_output.emit_success(report)
            return 0
        print(f"{report['state'].replace('_', ' ')} {report['id']}  {report['title']}")
        if report["state"] == "set_aside":
            print(f"undo with: fari library restore {report['id']}")
        return 0
    raise ValueError(f"unknown library action: {action}")


def _format_bytes(size: int) -> str:
    """Format byte counts with B, KB, MB, GB (one decimal under 10, matching the GUI)."""
    n = max(0, int(size))
    if n < 1024:
        return f"{n} B"
    units = ("KB", "MB", "GB")
    val = float(n) / 1024.0
    u = 0
    while u < 2 and val >= 1024.0:
        val /= 1024.0
        u += 1
    tenths = math.floor(val * 10.0 + 0.5) / 10.0
    if u < 2 and tenths >= 1024.0:
        val = tenths / 1024.0
        u += 1
        tenths = math.floor(val * 10.0 + 0.5) / 10.0
    if tenths >= 10.0:
        whole = math.floor(val + 0.5)
        if u < 2 and whole >= 1024.0:
            whole /= 1024.0
            u += 1
            tenths = math.floor(whole * 10.0 + 0.5) / 10.0
            if tenths < 10.0 and abs(tenths - math.floor(tenths)) >= 0.05:
                return f"{tenths:.1f} {units[u]}"
            return f"{int(tenths)} {units[u]}"
        return f"{int(whole)} {units[u]}"
    if abs(tenths - math.floor(tenths)) < 0.05:
        return f"{int(tenths)} {units[u]}"
    return f"{tenths:.1f} {units[u]}"


def storage_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Report library and cache storage usage alongside retention settings."""
    resolved = library.resolve_root(getattr(args, "root", None))
    lib_info = library.library_info(resolved)
    cinfo = cache.cache_info(configured.get("cache", config.DEFAULTS["cache"]))
    lib_cfg = configured.get("library", config.DEFAULTS["library"])
    logs_cfg = configured.get("logs", config.DEFAULTS["logs"])
    lib_bytes = int(lib_info["bytes"])
    audio_bytes = int(cinfo["audio"]["bytes"])
    prep_bytes = int(cinfo["prep"]["bytes"])
    report: dict[str, Any] = {
        "root": str(lib_info["root"]),
        "root_source": str(lib_info["source"]),
        "library": {
            "bytes": lib_bytes,
            "readings": int(lib_info["readings"]),
            "takes": int(lib_info["takes"]),
        },
        "audio_cache": {
            "bytes": audio_bytes,
            "entries": int(cinfo["audio"]["entries"]),
            "max_bytes": int(cinfo["audio"]["max_bytes"]),
        },
        "prep_cache": {
            "bytes": prep_bytes,
            "entries": int(cinfo["prep"]["entries"]),
            "max_bytes": int(cinfo["prep"]["max_bytes"]),
        },
        "total_bytes": lib_bytes + audio_bytes + prep_bytes,
        "keep": str(lib_cfg.get("keep", config.DEFAULTS["library"]["keep"])),
        "logs_keep": bool(logs_cfg.get("keep", config.DEFAULTS["logs"]["keep"])),
        "prune_audio_days": int(
            lib_cfg.get("prune_audio_days", config.DEFAULTS["library"]["prune_audio_days"])
        ),
    }
    if args.json:
        cli_output.emit_success(report)
        return 0
    print(f"root: {report['root']} ({report['root_source']})")
    print(
        f"library: {_format_bytes(report['library']['bytes'])} "
        f"({report['library']['readings']} readings, {report['library']['takes']} takes)"
    )
    print(
        f"audio cache: {_format_bytes(report['audio_cache']['bytes'])} "
        f"({report['audio_cache']['entries']} entries, cap {_format_bytes(report['audio_cache']['max_bytes'])})"
    )
    print(
        f"prep cache: {_format_bytes(report['prep_cache']['bytes'])} "
        f"({report['prep_cache']['entries']} entries, cap {_format_bytes(report['prep_cache']['max_bytes'])})"
    )
    print(f"total: {_format_bytes(report['total_bytes'])}")
    print(f"keep: {report['keep']}")
    print(f"logs_keep: {str(report['logs_keep']).lower()}")
    print(f"prune_audio_days: {report['prune_audio_days']}")
    return 0


def cache_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Inspect or clear the content-addressed audio and preparation caches."""
    action = args.cache_action
    cache_cfg = configured.get("cache", config.DEFAULTS["cache"])
    if action == "info":
        info = cache.cache_info(cache_cfg)
        if args.json:
            cli_output.emit_success(info)
            return 0
        print(f"enabled: {str(info['enabled']).lower()}")
        a = info["audio"]
        p = info["prep"]
        print(
            f"audio: {a['path']} ({a['entries']} entries, {a['bytes']} bytes, cap {a['max_mb']} MB)"
        )
        print(
            f"prep: {p['path']} ({p['entries']} entries, {p['bytes']} bytes, cap {p['max_mb']} MB)"
        )
        return 0
    if action == "clear":
        only_audio = bool(getattr(args, "audio", False))
        only_prep = bool(getattr(args, "prep", False))
        clear_audio = True if not (only_audio or only_prep) else only_audio
        clear_prep = True if not (only_audio or only_prep) else only_prep
        report = cache.clear_cache(audio=clear_audio, prep=clear_prep)
        if args.json:
            cli_output.emit_success(report)
            return 0
        if clear_audio:
            a = report["audio"]
            print(
                f"cleared audio: {a['removed_entries']} entries, "
                f"{a['removed_bytes']} bytes ({a['path']})"
            )
        if clear_prep:
            p = report["prep"]
            print(
                f"cleared prep: {p['removed_entries']} entries, "
                f"{p['removed_bytes']} bytes ({p['path']})"
            )
        return 0
    raise ValueError(f"unknown cache action: {action}")


def _emit_replay_text(take: library.Take, emitter: status_mod.StatusEmitter) -> None:
    """Emit spoken text events for a replayed take so Now Playing shows title and text."""
    title_str = take.title
    timeline = take.timeline_path
    emitted = False
    if timeline is not None and timeline.is_file():
        default_rate = audio.SAMPLE_RATE
        synth_meta = take.manifest.get("synthesizer")
        if isinstance(synth_meta, dict):
            sr = synth_meta.get("sample_rate")
            if isinstance(sr, int) and not isinstance(sr, bool) and sr > 0:
                default_rate = sr
        try:
            with timeline.open(encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        entry = json.loads(stripped)
                    except ValueError:
                        continue
                    if not isinstance(entry, dict):
                        continue
                    text = str(entry.get("text") or "")
                    if not text:
                        continue
                    rate = entry.get("sample_rate")
                    sr = rate if isinstance(rate, int) and not isinstance(rate, bool) and rate > 0 else default_rate
                    start_sample = entry.get("start_sample")
                    start_s = (
                        float(start_sample) / float(sr)
                        if isinstance(start_sample, int) and not isinstance(start_sample, bool) and start_sample >= 0
                        else 0.0
                    )
                    emit_sample = (
                        start_sample
                        if isinstance(start_sample, int) and not isinstance(start_sample, bool) and start_sample >= 0
                        else 0
                    )
                    emitter.emit(
                        "text",
                        title=title_str,
                        text=text,
                        start_sample=emit_sample,
                        sample_rate=sr,
                        start_seconds=round(start_s, 3),
                    )
                    emitted = True
        except OSError:
            pass
    if not emitted:
        speech = take.speech_path
        speech_text = ""
        if speech is not None and speech.is_file():
            try:
                speech_text = speech.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                speech_text = ""
        if speech_text or title_str:
            emitter.emit("text", title=title_str, text=speech_text, start_seconds=0.0)


def replay(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Play a retained take's audio without synthesis."""
    pcm_fd = getattr(args, "pcm_fd", None)
    emitter = getattr(args, "_status_emitter", None)
    pcm_handed_off = False
    try:
        resolved = library.resolve_root(getattr(args, "root", None))
        take = library.find_take_for_replay(resolved.path, args.ref)
        recording = take.audio
        if recording is None:
            raise FileNotFoundError(f"take {take.id} kept no audio")
        print(f"{take.id}  {take.title}", file=sys.stderr)
        change_summary = script.read_change_summary(take.script_path)
        text_language = str(take.manifest.get("language") or "") or None
        if change_summary is not None:
            print(f"fari: the text of this reading was changed: {change_summary}", file=sys.stderr)
        route_label = take.route or "replay"
        if pcm_fd is not None:
            if emitter is not None:
                emitter.identify(
                    reading_id=take.reading.id,
                    keep="everything",
                    language=text_language,
                    **script.altered_fields(change_summary),
                )
                emitter.name_cast(casting.described_cast(take.manifest.get("cast") or {}))
                emitter.emit("accepted", route=route_label)
                _emit_replay_text(take, emitter)
            player_fd = audio.FdPlayer(pcm_fd, sample_rate=audio.SAMPLE_RATE)
            pcm_handed_off = True
            sent_first = False
            try:
                for chunk in audio.decode(recording, sample_rate=audio.SAMPLE_RATE):
                    if chunk and not sent_first:
                        sent_first = True
                        if emitter is not None:
                            emitter.emit("first_audio", route=route_label)
                            emitter.emit("playing", route=route_label)
                    player_fd.write(chunk)
                    if player_fd.stopped:
                        break
            finally:
                player_fd.close()
            if emitter is not None:
                emitter.emit("complete", route=route_label, stopped=player_fd.stopped)
            return 0
    finally:
        if pcm_fd is not None and not pcm_handed_off:
            try:
                os.close(pcm_fd)
            except OSError:
                pass
    player_opts = pipeline.playback(configured["speech"])
    player_opts.update(
        route=take.route or "replay",
        run_path=take.path,
        timeline_path=take.timeline_path,
        explicit_speed=args.speed is not None,
    )
    player = audio.Player(**player_opts)
    try:
        for chunk in audio.decode(recording):
            player.write(chunk)
            if player.stopped:
                break
    finally:
        player.close()
    if configured["speech"]["wait"] and not player.stopped:
        player.wait()
    return 0


def export_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Export a retained take to FLAC, WAV, or Opus with optional per-speaker stems."""
    resolved = library.resolve_root(getattr(args, "root", None))
    take = library.find_take_for_ref(resolved.path, args.ref)
    default_bitrate = int(
        configured.get("library", config.DEFAULTS["library"]).get(
            "opus_bitrate", config.DEFAULTS["library"]["opus_bitrate"]
        )
    )
    project = library.load_project_settings(resolved.path)
    fmt = args.export_format or project.get("format") or export_mod.DEFAULT_FORMAT
    loudness = project.get("loudness") if args.loudness is None else args.loudness
    subtitles = args.subtitles or project.get("subtitles") or "none"
    if subtitles != "none":
        subtitle_path = export_mod.resolve_output_path(take, fmt, args.out, cwd=Path.cwd()).with_suffix(
            f".{subtitles}"
        )
        if subtitle_path.exists() and not args.force:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"output file already exists: {subtitle_path}; pass --force to overwrite",
            )
    payload = export_mod.export_take(
        take,
        fmt=fmt,
        out=args.out,
        stems=bool(project.get("stems", False) if args.stems is None else args.stems),
        bitrate=args.bitrate,
        default_opus_bitrate=default_bitrate,
        force=bool(args.force),
        loudness=None if loudness == "off" else loudness,
        true_peak=args.true_peak,
        sample_rate=project.get("sample_rate") if args.sample_rate is None else args.sample_rate,
        bit_depth=args.bit_depth,
        trim_silence=bool(args.trim_silence),
        pad_ms=args.pad_ms,
        fade_ms=args.fade_ms,
        chapters=bool(args.chapters),
        chapters_out=args.chapters_out,
        split=args.split,
        strict_cuts=bool(args.strict_cuts),
        embed_provenance=bool(getattr(args, "embed_provenance", False)),
    )
    if subtitles != "none":
        written = subtitles_mod.export_subtitles(
            take,
            fmt=subtitles,
            out=subtitle_path,
            force=bool(args.force),
            cache_enabled=bool(configured.get("cache", {}).get("enabled", True)),
        )
        payload["subtitles"] = {"path": str(written["path"]), "format": subtitles}
    if args.json:
        cli_output.emit_success(payload)
        return 0
    print(payload["path"])
    if payload.get("subtitles"):
        print(payload["subtitles"]["path"])
    for message in payload["notices"]:
        print(f"fari: {message}", file=sys.stderr)
    return 0


def handoff_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Export a self-contained ``fari.manifest/1`` handoff bundle for a retained take."""
    resolved = library.resolve_root(getattr(args, "root", None))
    take = library.find_take_for_ref(resolved.path, args.ref)
    default_bitrate = int(
        configured.get("library", config.DEFAULTS["library"]).get(
            "opus_bitrate", config.DEFAULTS["library"]["opus_bitrate"]
        )
    )
    cache_enabled = bool(
        configured.get("cache", config.DEFAULTS["cache"]).get("enabled", True)
    )
    res = manifest_mod.handoff_take(
        take,
        out=args.out,
        fmt=str(args.handoff_format),
        bitrate=args.bitrate,
        default_opus_bitrate=default_bitrate,
        stems=bool(args.stems),
        split=args.split,
        strict_cuts=bool(args.strict_cuts),
        chapters=bool(args.chapters),
        subtitle_formats=args.subtitles,
        subtitle_style=str(args.subtitle_style),
        speakers=bool(args.speakers),
        include_cues=bool(args.include_cues),
        lipsync=bool(args.lipsync),
        viseme_set=str(args.viseme_set),
        timing=bool(args.timing),
        recompute_timing=bool(args.recompute_timing),
        timing_method=str(args.timing_method),
        loudness=args.loudness,
        true_peak=args.true_peak,
        sample_rate=args.sample_rate,
        bit_depth=args.bit_depth,
        trim_silence=bool(args.trim_silence),
        pad_ms=args.pad_ms,
        fade_ms=args.fade_ms,
        fps=args.fps,
        embed_provenance=bool(args.embed_provenance),
        include_text=bool(args.include_text),
        cache_enabled=cache_enabled,
        manifest_only=bool(args.manifest_only),
        force=bool(args.force),
    )
    doc = res["manifest"]
    if args.json:
        if res["manifest_path"] is not None:
            cli_output.emit_success(
                {
                    **doc,
                    "directory": res["directory"],
                    "manifest_path": res["manifest_path"],
                }
            )
        else:
            cli_output.emit_success(doc)
        return 0
    if res["manifest_path"] is not None:
        print(res["manifest_path"])
        for message in doc["notices"]:
            print(f"fari: {message}", file=sys.stderr)
        return 0
    print(json.dumps(doc, indent=2, ensure_ascii=False))
    return 0


def fit_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Fit a retained take or selected lines to target durations via post-processing."""
    resolved = library.resolve_root(getattr(args, "root", None))
    take = library.find_take_for_ref(resolved.path, args.ref)
    default_bitrate = int(
        configured.get("library", config.DEFAULTS["library"]).get(
            "opus_bitrate", config.DEFAULTS["library"]["opus_bitrate"]
        )
    )
    payload = duration_mod.fit_take(
        take,
        target_seconds=args.target,
        targets_file=args.targets,
        from_script=bool(args.from_script),
        out=args.out,
        fmt=args.fit_format,
        split=args.split,
        engine=str(args.engine),
        min_ratio=float(args.min_ratio),
        max_ratio=float(args.max_ratio),
        tolerance_ms=float(args.tolerance_ms),
        misfit=str(args.misfit),
        strict=bool(args.strict),
        force=bool(args.force),
        default_opus_bitrate=default_bitrate,
    )
    if args.json:
        cli_output.emit_success(payload)
        return 0
    print(payload["path"])
    for misfit in payload["misfits"]:
        label = misfit["line_id"] or misfit["alias"] or misfit["segment_id"] or "take"
        print(
            f"fari: misfit {label}: {misfit['original_seconds']:.3f}s -> "
            f"{misfit['target_seconds']:.3f}s (required={misfit['required_ratio']:.3f}, "
            f"applied={misfit['applied_ratio']:.3f}, {misfit['reason']})",
            file=sys.stderr,
        )
    return 0


def dub_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Manage ElevenLabs dubbing jobs."""
    resolved = library.resolve_root(getattr(args, "root", None))
    action = args.dub_action
    if action == "create":
        payload = dubbing_mod.submit_dub(
            configured,
            resolved.path,
            file_path=args.file,
            source_url=args.url,
            target_lang=str(args.target_lang),
            source_lang=args.source_lang,
            num_speakers=int(args.speakers),
            watermark=bool(args.watermark),
            start_time=args.start_time,
            end_time=args.end_time,
            highest_resolution=bool(args.highest_resolution),
            drop_background_audio=bool(args.drop_background),
            name=args.name,
            wait=bool(args.wait),
            poll_interval=float(args.poll_interval),
            timeout=float(args.timeout),
            out=args.out,
            transcript=args.transcript,
            force=bool(args.force),
            route=args.route,
            zdr=args.zdr,
            allow_training=True if args.allow_training else None,
        )
        if args.json:
            cli_output.emit_success(payload)
            return 0
        print(payload["dubbing_id"])
        if payload.get("artifacts", {}).get("audio_path"):
            print(payload["artifacts"]["audio_path"])
        return 0
    if action == "status":
        payload = dubbing_mod.check_dub_status(
            configured,
            resolved.path,
            str(args.dubbing_id),
            route=args.route,
        )
        if args.json:
            cli_output.emit_success(payload)
            return 0
        print(f"{payload['dubbing_id']}  {payload.get('status', 'unknown')}")
        return 0
    if action == "download":
        payload = dubbing_mod.fetch_dub(
            configured,
            resolved.path,
            str(args.dubbing_id),
            lang=str(args.lang),
            out=args.out,
            transcript=args.transcript,
            force=bool(args.force),
            route=args.route,
        )
        if args.json:
            cli_output.emit_success(payload)
            return 0
        artifacts = payload.get("artifacts", {})
        if artifacts.get("audio_path"):
            print(artifacts["audio_path"])
        if artifacts.get("transcript_path"):
            print(artifacts["transcript_path"])
        return 0
    if action == "delete":
        payload = dubbing_mod.delete_dub(
            configured,
            resolved.path,
            str(args.dubbing_id),
            route=args.route,
        )
        if args.json:
            cli_output.emit_success(payload)
            return 0
        print(f"deleted {payload['dubbing_id']}")
        return 0
    raise ValueError(f"unknown dub action: {action}")


def timing_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Compute or inspect word and point-cue timings for a retained take."""
    resolved = library.resolve_root(getattr(args, "root", None))
    take = library.find_take_for_ref(resolved.path, args.ref)
    cache_enabled = bool(
        configured.get("cache", config.DEFAULTS["cache"]).get("enabled", True)
    )
    payload = timing_mod.compute_take_timing(
        take,
        method=str(args.method),
        recompute=bool(args.recompute),
        cache_enabled=cache_enabled,
    )
    if args.json:
        cli_output.emit_success(payload)
        return 0
    print(payload["path"])
    sources_str = ", ".join(f"{k}={v}" for k, v in payload["sources"].items()) or "none"
    print(
        f"cues={payload['cue_count']} words={payload['word_count']} "
        f"point_cues={payload['point_cue_count']} estimated={payload['estimated_count']} "
        f"sources={sources_str}"
    )
    for cue in payload["cues"][:20]:
        est_mark = " (est)" if cue["estimated"] else ""
        print(
            f"  {cue['start_seconds']:8.3f} -> {cue['end_seconds']:8.3f}  "
            f"[{cue['source']}{est_mark}] {cue['speaker']}: {cue['display']}"
        )
    if payload["cue_count"] > 20:
        print(f"  ... ({payload['cue_count'] - 20} more cues)")
    return 0


def lipsync_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Derive per-line phoneme and viseme lip-sync data for a retained take."""
    resolved = library.resolve_root(getattr(args, "root", None))
    take = library.find_take_for_ref(resolved.path, args.ref)
    cache_enabled = bool(
        configured.get("cache", config.DEFAULTS["cache"]).get("enabled", True)
    )
    payload = lipsync_mod.compute_take_lipsync(
        take,
        viseme_set=str(args.viseme_set),
        fps=args.fps,
        min_rest_ms=float(args.min_rest_ms),
        recompute_timing=bool(args.recompute_timing),
        timing_method=str(args.timing_method),
        cache_enabled=cache_enabled,
    )
    if args.out is not None:
        out_path = lipsync_mod.resolve_output_path(args.out)
        lipsync_mod.write_lipsync(out_path, payload, force=bool(args.force))
        if args.json:
            cli_output.emit_success({**payload, "path": str(out_path)})
            return 0
        print(str(out_path))
        return 0
    if args.json:
        cli_output.emit_success(payload)
        return 0
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def subtitles_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Export SRT, WebVTT, ASS, or JSON subtitles for a retained take."""
    resolved = library.resolve_root(getattr(args, "root", None))
    take = library.find_take_for_ref(resolved.path, args.ref)
    cache_enabled = bool(
        configured.get("cache", config.DEFAULTS["cache"]).get("enabled", True)
    )
    res = subtitles_mod.export_subtitles(
        take,
        fmt=args.subtitle_format,
        style=str(args.subtitle_style),
        out=args.out,
        max_chars=int(args.max_chars),
        max_lines=int(args.max_lines),
        min_duration=float(args.min_duration),
        max_duration=float(args.max_duration),
        min_gap=float(args.min_gap),
        words_per_cue=int(args.words_per_cue),
        speakers=bool(args.speakers),
        include_cues=bool(args.include_cues),
        fps=args.fps,
        recompute_timing=bool(args.recompute_timing),
        timing_method=str(args.timing_method),
        cache_enabled=cache_enabled,
        force=bool(args.force),
    )
    doc = res["document"]
    if args.json:
        if res["path"] is not None:
            cli_output.emit_success(
                {
                    "schema": doc["schema"],
                    "take_id": doc["take_id"],
                    "reading_id": doc["reading_id"],
                    "path": res["path"],
                    "format": res["format"],
                    "style": doc["style"],
                    "fps": doc["fps"],
                    "cue_count": len(doc["cues"]),
                    "estimated": doc["estimated"],
                    "sources": doc["sources"],
                    "notices": doc["notices"],
                    "bytes": res["bytes"],
                }
            )
        else:
            cli_output.emit_success(
                {
                    **doc,
                    "format": res["format"],
                    "content": res["content"],
                }
            )
        return 0
    if res["path"] is not None:
        print(res["path"])
    else:
        sys.stdout.write(res["content"])
        sys.stdout.flush()
    for message in doc["notices"]:
        print(f"fari: {message}", file=sys.stderr)
    return 0


def cast_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Manage project-level ``cast.toml`` pins, accents, styles, and browse catalog voices."""
    action = args.cast_action
    if action == "voices":
        route_id = (
            str(args.route).strip()
            if getattr(args, "route", None)
            else str(configured.get("speech", {}).get("route", "local:kokoro") or "local:kokoro").strip()
        )
        spec = catalog.get_route(route_id)
        family = casting.route_family(spec)
        accent_filter = casting.normalize_accent(str(getattr(args, "accent", "") or ""))
        infos = casting.list_voices_for_route(
            spec,
            accent=accent_filter,
            daemon_python=str(configured.get("daemon", {}).get("python", "")),
        )
        payload = {
            "route": spec.route,
            "family": family,
            "accent_filter": accent_filter or None,
            "voices": [info.to_catalog_dict(family) for info in infos],
        }
        if args.json:
            cli_output.emit_success(payload)
            return 0
        print(f"route: {spec.route} (family: {family})")
        if not infos:
            print("no matching voices")
            return 0
        for info in infos:
            meta_parts = [p for p in (info.gender, info.accent, info.lang) if p]
            meta_str = f" [{', '.join(meta_parts)}]" if meta_parts else ""
            desc_str = f"  {info.description}" if info.description else ""
            print(f"  {info.id:<16} {info.label:<16}{meta_str}{desc_str}")
        return 0

    resolved = library.resolve_root(getattr(args, "root", None))
    project_cast = library.load_project_cast(resolved.path)
    cast_file = library.cast_path(resolved.path)

    if action == "audition":
        payload = project_flow.audition(
            resolved.path,
            configured,
            args.speaker,
            voices=args.voice,
            count=args.count,
            accent=args.character_accent,
            line=args.line,
            out_dir=args.out_dir,
            play=args.play,
        )
        if args.json:
            cli_output.emit_success(payload)
            return 0
        print(f"{payload['speaker']}, {payload['chapter']} {payload['line']}: {payload['text']}")
        for item in payload["voices"]:
            print(f"  {item['voice']:<16} {item['path']}")
        print(
            f"pin one: fari cast set {shlex.quote(payload['speaker'])} "
            f"--family {payload['family']} --voice VOICE"
        )
        return 0

    if action == "list" and args.evidence:
        evidence = project_flow.cast_evidence(resolved.path, configured)
        if args.json:
            cli_output.emit_success({"root": str(resolved.path), "evidence": evidence})
            return 0
        for item in evidence:
            accent = f", {item['accent']}" if item["accent"] else ""
            state = "pinned" if item["pinned"] else "proposed"
            hint = f"  hint: {item['voice_hint']}" if item["voice_hint"] else ""
            print(f"{item['speaker']}: {item['lines']} lines, {item['voice']}{accent} ({state}){hint}")
            for sample in item["samples"]:
                print(f"  {sample['chapter']} {sample['line']}: {library.title(sample['text'])}")
        return 0

    if action == "list":
        effective = library.merge_cast_pins(configured.get("cast"), project_cast)
        payload = {
            "root": str(resolved.path),
            "cast_file": str(cast_file),
            "project": project_cast,
            "effective": effective,
        }
        if args.json:
            cli_output.emit_success(payload)
            return 0
        if not effective:
            print(f"no cast entries configured (project file: {cast_file})")
            return 0
        print(f"root: {resolved.path} ({cast_file})")
        for speaker in sorted(effective, key=lambda s: s.lower()):
            entry = effective[speaker]
            parts: list[str] = []
            voices_map = entry.get("voices")
            if isinstance(voices_map, dict) and voices_map:
                v_str = ", ".join(f"{fam}={vid}" for fam, vid in sorted(voices_map.items()))
                parts.append(f"voices: {v_str}")
            for field_name in ("accent", "style", "route"):
                if entry.get(field_name):
                    parts.append(f"{field_name}={entry[field_name]}")
            src = "project" if speaker in project_cast else "settings"
            print(f"  {speaker} ({src}): {'; '.join(parts)}")
        return 0

    if action == "set":
        speaker = " ".join(str(args.speaker).split()).strip()
        if not speaker:
            raise ValueError("speaker name must not be empty")
        family = str(getattr(args, "family", None) or "").strip().lower()
        voice = str(getattr(args, "voice", None) or "").strip()
        accent_raw = getattr(args, "accent", None)
        accent = casting.normalize_accent(str(accent_raw)) if accent_raw is not None else None
        style_raw = getattr(args, "style", None)
        style = str(style_raw).strip() if style_raw is not None else None
        route_raw = getattr(args, "route", None)
        route_val = str(route_raw).strip() if route_raw is not None else None

        if not any((voice, accent is not None and accent != "", style is not None and style != "", route_val is not None and route_val != "")):
            raise ValueError("pass at least one of --voice, --accent, --style, or --route")

        loaded_catalog = catalog.load_catalog()
        if route_val:
            route_spec = catalog.get_route(route_val, catalog=loaded_catalog)
            if not family and voice:
                family = casting.route_family(route_spec)

        if voice:
            if not family:
                active_route = str(configured.get("speech", {}).get("route", "local:kokoro") or "local:kokoro").strip()
                if active_route in loaded_catalog:
                    family = casting.route_family(loaded_catalog[active_route])
                else:
                    raise ValueError("pass --family when setting --voice")
            matching_specs = [
                spec for spec in loaded_catalog.values() if casting.route_family(spec) == family
            ]
            if matching_specs:
                canonical_voice: str | None = None
                for cand in matching_specs:
                    if not cand.voices:
                        canonical_voice = voice
                        break
                    matched = catalog._canonical_voice_name(cand, voice)
                    if matched is not None:
                        canonical_voice = matched
                        break
                if canonical_voice is None:
                    valid_set = sorted({v for cand in matching_specs for v in cand.voices})
                    valid_str = ", ".join(valid_set)
                    raise ValueError(
                        f"voice {voice!r} is not valid for family {family!r}; valid voices: {valid_str}"
                    )
                voice = canonical_voice

        existing_key = next(
            (k for k in project_cast if k.lower() == speaker.lower()),
            speaker,
        )
        entry = dict(project_cast.get(existing_key, {}))
        if voice:
            voices_map = dict(entry.get("voices") or {})
            voices_map[family] = voice
            entry["voices"] = voices_map
        if accent:
            entry["accent"] = accent
        if style:
            entry["style"] = style
        if route_val:
            entry["route"] = route_val
        project_cast[existing_key] = entry
        saved_path = library.save_project_cast(resolved.path, project_cast)
        payload = {
            "root": str(resolved.path),
            "cast_file": str(saved_path),
            "speaker": existing_key,
            "entry": entry,
        }
        if args.json:
            cli_output.emit_success(payload)
            return 0
        print(f"updated {existing_key} in {saved_path}")
        return 0

    if action == "unset":
        speaker = " ".join(str(args.speaker).split()).strip()
        family = str(getattr(args, "family", None) or "").strip().lower()
        target_key = next((k for k in project_cast if k.lower() == speaker.lower()), None)
        removed = False
        if target_key is not None:
            if family:
                entry = dict(project_cast[target_key])
                voices_map = dict(entry.get("voices") or {})
                if family in voices_map:
                    del voices_map[family]
                    removed = True
                if voices_map:
                    entry["voices"] = voices_map
                else:
                    entry.pop("voices", None)
                if entry:
                    project_cast[target_key] = entry
                else:
                    del project_cast[target_key]
            else:
                del project_cast[target_key]
                removed = True
            if removed:
                library.save_project_cast(resolved.path, project_cast)
        payload = {
            "root": str(resolved.path),
            "cast_file": str(cast_file),
            "speaker": target_key or speaker,
            "family": family or None,
            "removed": removed,
        }
        if args.json:
            cli_output.emit_success(payload)
            return 0
        if removed:
            label = f"{target_key or speaker} ({family})" if family else (target_key or speaker)
            print(f"removed {label} from {cast_file}")
        else:
            print(f"no matching entry for {speaker} in {cast_file}")
        return 0

    raise ValueError(f"unknown cast action: {action}")


def estimate_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Estimate synthesis duration, wall time, cost, budget fit, and policy warnings."""
    ref = getattr(args, "ref", None)
    words = list(getattr(args, "words", ()) or ())
    input_path = getattr(args, "input", None)
    if ref and (words or input_path is not None):
        raise ValueError("--ref cannot be combined with positional text or -i/--input")
    prep_override = getattr(args, "prep_backend", None)
    route_override = getattr(args, "route", None)
    batch_mode = bool(getattr(args, "batch", False))
    if ref:
        resolved = library.resolve_root(getattr(args, "root", None))
        payload = estimate_mod.estimate_ref(
            resolved.path,
            ref,
            configured,
            route=route_override,
            prep_override=prep_override,
            batch=batch_mode,
            steer=_steer_plan(args),
        )
    else:
        if words:
            source_text = " ".join(words)
        elif input_path is not None:
            source_text = read_input(input_path)
        else:
            source_text = read_input("-")
        payload = estimate_mod.estimate_text(
            source_text,
            configured,
            route=route_override,
            prep_override=prep_override,
            batch=batch_mode,
            steer=_steer_plan(args),
        )
    if args.json:
        cli_output.emit_success(payload)
        return 0
    print(f"route: {payload['route']} (cost basis: {payload['cost_basis']})")
    print(
        f"prep: {payload['prep_backend']} ({'enabled' if payload['prep_enabled'] else 'disabled'})"
    )
    print(
        f"size: {payload['chars']} chars, {payload['words']} words, "
        f"{payload['segments']} segments, {payload['chunks']} chunks"
    )
    print(
        f"time: ~{payload['estimated_audio_seconds']:.2f}s audio, "
        f"~{payload['estimated_wall_seconds']:.2f}s wall"
    )
    budget_state = "within budget" if payload["within_budget"] else "OVER BUDGET"
    print(
        f"cost: ${payload['estimated_total_usd']:.6f} total "
        f"(synth ${payload['estimated_synth_usd']:.6f} + prep ${payload['estimated_prep_usd']:.6f}; "
        f"ceiling ${payload['max_cost_usd']:.4f}, {budget_state})"
    )
    for warning in payload["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


def provenance_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Inspect or write the ``fari.provenance/1`` record for a take."""
    resolved = library.resolve_root(getattr(args, "root", None))
    take = library.find_take_for_ref(resolved.path, args.ref)
    include_text = bool(getattr(args, "include_text", False))
    if getattr(args, "write", False):
        out_path, doc = provenance_mod.write_take_provenance(take, include_text=include_text)
    else:
        out_path = take.path / provenance_mod.PROVENANCE_FILENAME
        doc = provenance_mod.build_take_provenance(take, include_text=include_text)
    if args.json:
        cli_output.emit_success(doc)
        return 0
    synth = doc["synthesizer"]
    print(f"take: {doc['take_id']} ({doc['schema']})")
    print(f"disclosure: {doc['disclosure']}")
    print(
        f"synthesizer: {synth['route']} ({synth['provider']}/{synth['model']} "
        f"voice={synth['voice']} {synth['sample_rate']} Hz)"
    )
    print(f"routes_used: {', '.join(synth['routes_used'])}")
    print(f"source_sha256: {doc['source']['source_sha256']} ({doc['source']['source_chars']} chars)")
    print(f"privacy: zdr={doc['privacy']['zdr']} retention={doc['privacy']['retention_claim']} training={doc['privacy']['training_claim']}")
    print(f"usage: ${doc['usage']['total_usd']:.6f} ({doc['usage']['cost_basis']})")
    print(f"usage_rights: {doc['usage_rights']['note']}")
    if getattr(args, "write", False):
        print(f"wrote: {out_path}")
    return 0


def _write_private_text(path: Path, content: str) -> None:
    """Write ``content`` to ``path`` with mode 0600."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(content)


def _strip_leading_error_comments(text: str) -> str:
    lines = text.splitlines(keepends=True)
    while lines and lines[0].startswith("# error:"):
        lines.pop(0)
    return "".join(lines)


def _run_script_render(
    reading: library.Reading,
    script_id: str,
    args: argparse.Namespace,
    configured: dict[str, dict[str, Any]],
) -> int:
    configured = project_flow.project_config(reading.root, configured, reading=reading)
    emitter = getattr(args, "_status_emitter", None)
    status_fd = getattr(args, "status_fd", None)
    owned_emitter = False
    if emitter is None and status_fd is not None:
        emitter = status_mod.StatusEmitter.from_fd(status_fd)
        owned_emitter = True
    try:
        result = pipeline.render_script(
            reading,
            script_id,
            configured,
            status=emitter,
            surface=getattr(args, "surface", None),
            pcm_fd=getattr(args, "pcm_fd", None),
            keep=getattr(args, "keep", None),
            no_pack=getattr(args, "no_pack", None),
        )
    finally:
        if owned_emitter and emitter is not None:
            emitter.close()
    for message in result.notices:
        print(f"fari: {message}", file=sys.stderr)
    if getattr(args, "json", False):
        cli_output.emit_success(result.speak_result())
    elif result.run_path is not None:
        print(result.run_path)
    return 0


def script_show_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Print the ``fari-script/1`` plain-text form of a reading's script."""
    resolved = library.resolve_root(getattr(args, "root", None))
    reading, matched_take = library.find_reading_for_ref(resolved.path, args.ref)
    script_id = library.resolve_reading_script(
        reading,
        take=matched_take,
        script_ref=getattr(args, "script", None),
        prefer="latest_take",
    )
    sdir = reading.script_dir(script_id)
    segments = script.read_script(sdir / "script.json")
    brief = script.read_brief(sdir / "brief.json")
    text = script_text.to_text(
        segments,
        reading_id=reading.id,
        script_id=script_id,
        brief=brief,
    )
    if args.json:
        cli_output.emit_success(
            {
                "reading_id": reading.id,
                "script_id": script_id,
                "text": text,
            }
        )
        return 0
    sys.stdout.write(text)
    return 0


def script_edit_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Edit a reading's script in ``$VISUAL`` / ``$EDITOR`` and save a new immutable version."""
    resolved = library.resolve_root(getattr(args, "root", None))
    reading, matched_take = library.find_reading_for_ref(resolved.path, args.ref)
    prefer = (
        "latest_take"
        if (args.ref != "latest" and matched_take is not None)
        else "newest_script"
    )
    source_script_id = library.resolve_reading_script(
        reading,
        take=matched_take,
        script_ref=getattr(args, "script", None),
        prefer=prefer,
    )
    parent_dir = reading.script_dir(source_script_id)
    parent_segments = script.read_script(parent_dir / "script.json")
    parent_brief = script.read_brief(parent_dir / "brief.json")
    default_lang = (
        parent_segments[0].lang
        if parent_segments
        else str(configured.get("speech", {}).get("gen_lang", "a") or "a")
    )
    initial_text = script_text.to_text(
        parent_segments,
        reading_id=reading.id,
        script_id=source_script_id,
        brief=parent_brief,
    )

    editor_raw = (
        os.environ.get("VISUAL", "").strip()
        or os.environ.get("EDITOR", "").strip()
        or "vi"
    )
    editor_cmd = shlex.split(editor_raw) or ["vi"]

    edit_dir = library.edit_root()
    edit_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(edit_dir, 0o700)
    edit_path = edit_dir / f"{source_script_id}.txt"
    cmd = [*editor_cmd, str(edit_path)]

    def _no_changes() -> int:
        if getattr(args, "json", False):
            cli_output.emit_success(
                {
                    "reading_id": reading.id,
                    "script_id": source_script_id,
                    "changed": False,
                }
            )
        else:
            print("no changes")
        return 0

    parsed: list[script_text.ParsedSegment] | None = None
    current_buffer = initial_text
    try:
        while True:
            _write_private_text(edit_path, current_buffer)
            try:
                proc = subprocess.run(cmd, check=False)
            except FileNotFoundError as err:
                raise errors.DependencyError(f"editor not found: {editor_cmd[0]}") from err
            if proc.returncode != 0:
                return _no_changes()
            if not edit_path.is_file():
                return _no_changes()
            edited_text = edit_path.read_text(encoding="utf-8")
            if not edited_text.strip():
                return _no_changes()
            if _strip_leading_error_comments(edited_text) == initial_text:
                return _no_changes()
            try:
                parsed = script_text.from_text(edited_text)
                break
            except script_text.ScriptParseError as parse_err:
                if not sys.stdin.isatty():
                    raise errors.FariError(errors.INVALID_REQUEST, str(parse_err)) from parse_err
                cleaned = _strip_leading_error_comments(edited_text)
                current_buffer = f"# error: line {parse_err.line}: {parse_err.reason}\n{cleaned}"
    finally:
        edit_path.unlink(missing_ok=True)

    assert parsed is not None
    new_script_id = ids.new_id("script")
    new_segments = script_text.to_segments(parsed, lang=default_lang)
    new_brief = deepcopy(parent_brief) if parent_brief is not None else script.DocumentBrief()
    for seg in parsed:
        new_brief.ensure_speaker(
            seg.speaker,
            voice_hint="",
            is_narrator=(seg.speaker.strip().lower() == "narrator"),
        )
    new_dir = reading.add_script(new_script_id, parent=source_script_id)
    script.write_script(
        new_dir / "script.json",
        new_segments,
        change_summary=script.read_change_summary(parent_dir / "script.json"),
    )
    script.write_brief(new_dir / "brief.json", new_brief)

    if getattr(args, "render", False):
        if not getattr(args, "json", False):
            print(new_script_id)
        return _run_script_render(reading, new_script_id, args, configured)

    if getattr(args, "json", False):
        cli_output.emit_success(
            {
                "reading_id": reading.id,
                "script_id": new_script_id,
                "parent": source_script_id,
                "changed": True,
            }
        )
    else:
        print(new_script_id)
    return 0


def script_render_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Render a reading's script version into a new take without running prep."""
    resolved = library.resolve_root(getattr(args, "root", None))
    reading, matched_take = library.find_reading_for_ref(resolved.path, args.ref)
    script_id = library.resolve_reading_script(
        reading,
        take=matched_take,
        script_ref=getattr(args, "script", None),
        prefer="newest_script",
    )
    return _run_script_render(reading, script_id, args, configured)


def script_vary_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Generate multiple alternate takes for one script line and record them."""
    resolved = library.resolve_root(getattr(args, "root", None))
    reading, matched_take = library.find_reading_for_ref(resolved.path, args.ref)
    script_id = library.resolve_reading_script(
        reading,
        take=matched_take,
        script_ref=getattr(args, "script", None),
        prefer="newest_script",
    )
    configured = project_flow.project_config(reading.root, configured, reading=reading)
    payload = variations_mod.vary_line(
        reading,
        script_id,
        configured,
        line_ref=str(args.line),
        count=int(args.count),
        out_dir=getattr(args, "out_dir", None),
        play=bool(getattr(args, "play", False)),
    )
    if args.json:
        cli_output.emit_success(payload)
        return 0
    print(payload["script_id"])
    for item in payload["variations"]:
        extra = f"  {item['path']}" if item.get("path") else ""
        print(
            f"  variant={item['variant']}  {item['audio_seconds']:.3f}s  "
            f"{item['render_key']}{extra}"
        )
    return 0


def script_pick_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Select the active variation for one script line and optionally re-render."""
    resolved = library.resolve_root(getattr(args, "root", None))
    reading, matched_take = library.find_reading_for_ref(resolved.path, args.ref)
    script_id = library.resolve_reading_script(
        reading,
        take=matched_take,
        script_ref=getattr(args, "script", None),
        prefer="newest_script",
    )
    payload = variations_mod.pick_variation(
        reading,
        script_id,
        line_ref=str(args.line),
        variant=int(args.variant),
    )
    if getattr(args, "render", False):
        configured = project_flow.project_config(reading.root, configured, reading=reading)
        result = pipeline.render_script(
            reading,
            payload["script_id"],
            configured,
            keep=getattr(args, "keep", None),
            no_pack=getattr(args, "no_pack", None),
        )
        for message in result.notices:
            print(f"fari: {message}", file=sys.stderr)
        payload["take_id"] = result.take_id
        payload["take_path"] = str(result.run_path) if result.run_path is not None else None
        payload["cached_segments"] = len(result.cached_segment_ids)
    if args.json:
        cli_output.emit_success(payload)
        return 0
    print(payload["script_id"])
    if payload.get("take_id"):
        print(payload["take_id"])
    return 0


def _has_wayland_display() -> bool:
    return bool(os.environ.get("WAYLAND_DISPLAY", "").strip())


def show_cmd(args: argparse.Namespace, configured: dict[str, Any]) -> int:
    """Show the floating overlay in Compose mode (waking the resident when running)."""
    if not _has_wayland_display():
        raise errors.FariError(
            errors.INVALID_CONFIGURATION,
            "no Wayland display (WAYLAND_DISPLAY is unset); "
            "use `fari speak` to read text or `fari --help` for commands.",
        )
    playback_mod.launch_ui("open", configured)
    return 0


def start_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Start the resident overlay hidden and warm the synthesizer when enabled."""
    if getattr(args, "synth_only", False):
        sock = playback_mod.ui_socket_path()
        resident_res = {"action": "skipped", "socket": str(sock)}
    else:
        resident_res = playback_mod.start_resident_ui(configured)
    deletion.empty_trash(library.default_root())

    synth_path = synth.socket_path()
    daemon_cfg = configured["daemon"]
    synth_enabled = bool(daemon_cfg.get("enabled", True)) and float(daemon_cfg.get("idle_timeout", 0)) > 0
    synth_res: dict[str, Any]
    if synth_enabled:
        conn = synth.connect(synth_path)
        was_listening = conn is not None
        if conn is not None:
            conn.close()
        synthesizer = synth.build(configured["speech"], daemon_cfg)
        if not synthesizer.ping():
            raise errors.FariError(errors.DEPENDENCY, "the synthesis daemon did not start")
        synth_res = {
            "enabled": True,
            "action": "already_running" if was_listening else "started",
            "socket": str(synth_path),
        }
    else:
        synth_res = {
            "enabled": False,
            "action": "disabled",
            "socket": str(synth_path),
        }

    if args.json:
        cli_output.emit_success(
            {
                "ok": True,
                "resident": {
                    "action": resident_res["action"],
                    "socket": resident_res["socket"],
                },
                "synth": synth_res,
            }
        )
        return 0

    r_label = {"already_running": "already running", "skipped": "left alone"}.get(resident_res["action"], "started")
    print(f"resident: {r_label} ({resident_res['socket']})")
    if not synth_res["enabled"]:
        print("synth: disabled")
    else:
        s_label = "already running" if synth_res["action"] == "already_running" else "started"
        print(f"synth: {s_label} ({synth_res['socket']})")
    return 0


def stop_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Stop the resident overlay and the synthesizer, refusing during active playback or jobs unless --force."""
    resident_info, resident_raw = playback_mod.resident_status()
    if resident_info["running"] and not args.force and playback_mod.resident_is_busy(resident_raw):
        job_state = str(resident_info.get("job_state") or "").strip().lower()
        if job_state == "loading":
            reason = "resident overlay is preparing or synthesizing a reading"
        elif job_state == "playing":
            reason = "resident overlay is currently playing"
        else:
            reason = "resident overlay has an active job"
        raise errors.FariError(
            errors.INTERNAL,
            f"refusing to stop: {reason}; pass --force to stop anyway",
        )

    res_stop = playback_mod.stop_resident_ui()
    synth_stopped = synth.stop()
    synth_path = synth.socket_path()

    if args.json:
        cli_output.emit_success(
            {
                "ok": True,
                "resident": {
                    "stopped": bool(res_stop["stopped"]),
                    "socket": res_stop["socket"],
                },
                "synth": {
                    "stopped": bool(synth_stopped),
                    "socket": str(synth_path),
                },
            }
        )
        return 0

    print(f"resident: {'stopped' if res_stop['stopped'] else 'not running'}")
    print(f"synth: {'stopped' if synth_stopped else 'not running'}")
    return 0


def status_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Report both the resident overlay and the synthesizer."""
    synth_path = synth.socket_path()
    interpreter = synth.interpreter(str(configured["daemon"]["python"]))
    connection = synth.connect(synth_path)
    listening = connection is not None
    if connection is not None:
        connection.close()
    synth_info = {
        "socket": str(synth_path),
        "listening": listening,
        "interpreter": str(interpreter) if interpreter else None,
        "runtime": runtime.inspect(interpreter, configured["speech"]),
        "log": str(synth.runtime_root() / "synthd.log"),
    }
    resident_info, _ = playback_mod.resident_status()
    payload = {
        "resident": resident_info,
        "synth": synth_info,
    }
    if args.json:
        cli_output.emit_success(payload)
        return 0

    if resident_info["running"]:
        mode = resident_info["mode"] or "unknown"
        job_state = resident_info["job_state"] or "idle"
        print(f"resident: running (mode={mode}, job={job_state})")
    else:
        print("resident: not running")
    print(f"  socket: {resident_info['socket']}")

    print(f"synth: {'listening' if synth_info['listening'] else 'not listening'}")
    print(f"  socket: {synth_info['socket']}")
    print(f"  interpreter: {synth_info['interpreter'] or 'not found'}")
    print(f"  log: {synth_info['log']}")
    rt = synth_info["runtime"]
    if isinstance(rt, dict):
        verification = rt.get("verification")
        if verification:
            print(f"  runtime: {verification}")
        if "error" in rt:
            print(f"  error: {rt['error']}")
    return 0


def logs_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Print recent content-free telemetry records."""
    entries = telemetry.read_events(
        since=args.since,
        failures_only=args.failures,
    )
    if args.json:
        cli_output.emit_success(entries)
        return 0
    if not entries:
        print("no matching telemetry events" if (args.since or args.failures) else "no telemetry events recorded")
        return 0
    for entry in entries:
        print(telemetry.format_event(entry))
    return 0


def usage_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    """Report recorded usage receipts from the standalone ledger."""
    entries = usage.read_all()
    summary = usage.summarize(entries)
    if args.json:
        cli_output.emit_success(summary)
        return 0
    if not summary["groups"]:
        print("no usage receipts recorded yet")
        return 0
    for group in summary["groups"]:
        print(
            f"{group['stage']:<6} {group['route']:<24} "
            f"{group['calls']:>4} calls  {group['audio_seconds']:>7.1f}s  "
            f"${group['actual_usd']:.4f}"
        )
    print(f"total  {summary['calls']} calls  ${summary['total_usd']:.4f}")
    return 0


def models_cmd(args: argparse.Namespace, configured: dict[str, Any]) -> int:
    """List catalog routes ranked strictly by standard rate."""
    today = date.today()
    routes = catalog.rank_routes(
        include_fixtures=args.all,
        tag=args.tag,
        zdr_only=args.zdr,
        today=today,
    )
    rows = []
    for spec in routes:
        eff_priv = spec.privacy.effective(today)
        std_1k = spec.estimate_usd(1000, today=today, use_standard_only=True)
        eff_1k = spec.estimate_usd(1000, today=today)
        promo_active = spec.promotion is not None and spec.promotion.is_active(today)
        rows.append(
            {
                "route": spec.route,
                "provider": spec.provider,
                "model": spec.model,
                "standard_usd_per_1k_chars": round(std_1k, 5),
                "effective_usd_per_1k_chars": round(eff_1k, 5),
                "promo_active": promo_active,
                "promo_last_day": spec.promotion.last_day.isoformat() if spec.promotion else None,
                "price_stale": spec.is_price_stale(today),
                "privacy": eff_priv.as_dict(),
                "capabilities": list(spec.capabilities),
                "tags": list(spec.tags),
                "voices_url": spec.voices_url,
                "model_url": spec.model_url,
            }
        )
    if args.json:
        cli_output.emit_success(rows)
        return 0
    for row in rows:
        priv = row["privacy"]
        if priv["training"] == "none" and priv["retention"] == "zero":
            badge = "ZDR"
        elif priv["training"] == "none":
            badge = f"no-train/{priv['retention']}"
        else:
            badge = f"train:{priv['training']}"
        if row["price_stale"]:
            badge += ",PRICE-STALE"
        rate = f"${row['standard_usd_per_1k_chars']:.4f}/1k"
        if row["promo_active"]:
            rate += f" (promo ${row['effective_usd_per_1k_chars']:.4f} thru {row['promo_last_day']})"
        print(f"{row['route']:<38} {badge:<18} {rate}")
    return 0


VOICE_PREVIEW_LINE = policy.BUILTIN_PREVIEW_SENTENCES[1]


def resolve_preview_route(
    family: str,
    configured: dict[str, Any],
    *,
    route_override: str | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
) -> catalog.RouteSpec:
    """Resolve the catalog route used to preview a voice in ``family``."""
    loaded = catalog.load_catalog() if route_catalog is None else route_catalog
    fam = family.strip().lower()
    if not fam:
        raise ValueError("voice family cannot be empty")
    if route_override:
        spec = catalog.get_route(route_override, catalog=loaded)
        if casting.route_family(spec) != fam:
            raise ValueError(
                f"route {spec.route!r} belongs to family {casting.route_family(spec)!r}, not {fam!r}"
            )
        return spec

    speech_cfg = configured.get("speech", {})
    for candidate_route in (
        str(speech_cfg.get("route", "") or "").strip(),
        str(speech_cfg.get("fallback_route", "") or "").strip(),
    ):
        if candidate_route and candidate_route in loaded:
            cand_spec = loaded[candidate_route]
            if casting.route_family(cand_spec) == fam:
                return cand_spec

    if fam == "kokoro" and "local:kokoro" in loaded:
        return loaded["local:kokoro"]

    for spec in catalog.rank_routes(loaded, include_fixtures=False):
        if casting.route_family(spec) == fam:
            return spec
    raise ValueError(f"unknown voice family: {family!r}")


def preview_voice(
    family: str,
    voice: str,
    configured: dict[str, Any],
    *,
    route_override: str | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    today: date | None = None,
) -> tuple[catalog.RouteSpec, str, pipeline.Result]:
    """Speak one short neutral line in ``voice`` through the active privacy and cost preflight."""
    spec = resolve_preview_route(
        family, configured, route_override=route_override, route_catalog=route_catalog
    )
    canonical = catalog._canonical_voice_name(spec, voice.strip())
    if canonical is None:
        valid = ", ".join(spec.voices)
        raise ValueError(
            f"voice {voice!r} is not supported by route {spec.route!r}; valid voices: {valid}"
        )

    preview_cfg = deepcopy(configured)
    preview_cfg["routing"]["setup"] = ""
    preview_cfg["prep"]["enabled"] = False
    preview_cfg["library"]["keep"] = "nothing"
    speech_cfg = preview_cfg["speech"]
    speech_cfg["route"] = spec.route
    speech_cfg["fallback_route"] = ""
    speech_cfg["local_fallback"] = False
    speech_cfg["expression"] = "clean"
    speech_cfg["window"] = False
    speech_cfg["linger"] = "0"
    speech_cfg["gen_voice"] = canonical
    speech_cfg["voices"] = {spec.route: canonical}
    speech_cfg["accent"] = ""
    speech_cfg["accents"] = {}
    # The line is in English, and its voice is the one asked about.
    speech_cfg["language"] = "en"
    if spec.route == "local:kokoro":
        speech_cfg["gen_lang"] = casting.kokoro_lang_for_voice(
            canonical, str(speech_cfg.get("gen_lang", "a"))
        )

    result = pipeline.speak(
        VOICE_PREVIEW_LINE,
        preview_cfg,
        source="voice-preview",
        today=today,
        route_catalog=route_catalog,
        keep="nothing",
    )
    return spec, canonical, result


VOICE_CHOICES = ("keep", "avoid", "allow")


def choose_voice_cmd(args: argparse.Namespace, configured: dict[str, Any], action: str, voice: str) -> int:
    """Save a voice as its family's own, or decide whether it may be drawn."""
    spec = catalog.get_route(args.route or str(configured["speech"].get("route") or "local:kokoro"))
    family = casting.route_family(spec)
    canonical = catalog._canonical_voice_name(spec, voice.strip()) if voice.strip() else None
    if not canonical:
        raise ValueError(f"voice {voice!r} is not supported by route {spec.route!r}")

    def save(key: str, value: Any) -> None:
        config.set_setting(key, value, config_path=args.config_path)

    if action == "keep":
        save(f"speech.voices.{family}", canonical)
        if (configured["speech"].get("voices") or {}).get(spec.route):
            # An exact route entry would go on hiding the family's voice.
            save(f"speech.voices.{spec.route}", canonical)
    before = casting.avoided_voices(configured["speech"], family)
    avoided = [v for v in before if v.strip().lower() != canonical.lower()]
    if action == "avoid":
        avoided.append(canonical)
    if avoided != list(before):
        save(f"speech.voices_avoided.{family}", avoided)
    reloaded, _ = config.load(args.config_path)
    playback_mod.refresh_ui_snapshot(reloaded, config_path=args.config_path)
    saved = catalog.saved_voice(spec, reloaded["speech"])[0]
    if args.json:
        cli_output.emit_success(
            {
                "action": action,
                "route": spec.route,
                "family": family,
                "voice": canonical,
                "saved_voice": saved,
                "avoided": avoided,
            }
        )
        return 0
    label = casting.family_label(family)
    if action == "keep":
        print(f"{canonical} now reads everything on {label}")
    elif action == "allow":
        print(f"{canonical} may be drawn on {label}")
    else:
        print(f"{canonical} is never drawn on {label}")
        if saved.lower() == canonical.lower():
            print(f"it is still the saved voice: fari settings unset speech.voices.{family}")
    return 0


def voices_cmd(args: argparse.Namespace, configured: dict[str, Any]) -> int:
    """List voices for a route, preview one, or keep, avoid and allow one."""
    pos = list(getattr(args, "voice_args", ()) or ())
    if pos and pos[0] in VOICE_CHOICES:
        if len(pos) != 2:
            raise ValueError(f"usage: fari voices {pos[0]} VOICE [--route ROUTE]")
        return choose_voice_cmd(args, configured, pos[0], pos[1])
    if pos:
        if pos[0] != "preview" or len(pos) != 3:
            raise ValueError(
                "usage: fari voices preview <family> <voice>, fari voices keep|avoid|allow VOICE "
                "(or fari voices --route ROUTE)"
            )
        _, family, voice = pos
        spec, canonical, result = preview_voice(
            family,
            voice,
            configured,
            route_override=args.route,
        )
        if args.json:
            cli_output.emit_success(
                {
                    "family": casting.route_family(spec),
                    "route": spec.route,
                    "voice": canonical,
                    "audio_seconds": round(result.audio_seconds, 3),
                    "synthesis": result.synth_source,
                }
            )
        return 0

    if not args.route:
        raise ValueError("pass --route ROUTE or 'preview <family> <voice>'")
    spec = catalog.get_route(args.route)
    speech_cfg = configured.get("speech", {})
    active_voice, voice_origin = catalog.voice_preference(spec, speech_cfg)
    accents = casting.accents_for_route(spec)
    voices = list(spec.voices)
    if args.live and spec.provider == "openrouter":
        try:
            cred = credentials.resolve_credential(
                spec.provider,
                auth_host=spec.auth_host,
                env_vars=spec.env_vars,
                keys_config=configured.get("keys", {}),
            )
            api_key: str | None = cred.secret
        except ValueError:
            api_key = None
        for item in list_openrouter_speech_models(spec.base_url, api_key=api_key):
            if item.get("id") == spec.model:
                for mod in item.get("output_modalities", []):
                    params = mod.get("supported_parameters", {}) if isinstance(mod, dict) else {}
                    voice_spec = params.get("voice")
                    found = (
                        voice_spec.get("values") or voice_spec.get("enum")
                        if isinstance(voice_spec, dict)
                        else None
                    )
                    if isinstance(found, list) and found:
                        voices = [str(v) for v in found]
                        break
    payload = {
        "route": spec.route,
        "model": spec.model,
        "default_voice": spec.default_voice,
        "voices": voices,
        "voices_url": spec.voices_url,
        "model_url": spec.model_url,
        "sample_audio_url": spec.sample_audio_url,
        "accents": accents,
        "preference": {
            "voice": active_voice,
            "source": voice_origin,
            "accent": casting.scene_accent(speech_cfg, spec),
        },
    }
    if args.voice_accent:
        family = casting.route_family(spec)
        payload["accent_voices"] = [
            casting.describe_voice(family, v).to_catalog_dict(family)
            for v in casting.native_voices(spec, args.voice_accent)
        ]
    if spec.voice_ids:
        payload["voice_ids"] = spec.voice_id_map()
    if args.json:
        cli_output.emit_success(payload)
        return 0
    print(f"route: {spec.route}")
    print(f"default voice: {spec.default_voice or 'unset'}")
    if spec.voices_url:
        print(f"voices page: {spec.voices_url}")
    if spec.model_url:
        print(f"model page: {spec.model_url}")
    if voices:
        print("voices: " + ", ".join(voices))
    else:
        print("voices: (see voices page)")
    print(f"voice in use: {active_voice or 'unset'} (from {voice_origin})")
    print("accents:")
    for level in direction.SUPPORT_LEVELS:
        labels = [a["label"] for a in accents if a["support"] == level]
        if labels:
            print(f"  {_ACCENT_SUPPORT_TEXT[level]}: {', '.join(labels)}")
    for entry in payload.get("accent_voices", ()):
        print(f"  {entry['id']:<24} {entry['gender']:<8} {entry['description']}")
    return 0


_ACCENT_SUPPORT_TEXT = {
    "native": "native voices",
    "directed": "follows a direction",
    "unverified": "may not follow",
    "unavailable": "not available",
}


def _print_job_summary(job: jobs.JobRecord, *, as_json: bool) -> None:
    if as_json:
        cli_output.emit_success(job.to_dict())
        return
    counts = ", ".join(f"{k}={v}" for k, v in sorted(job.segment_counts().items()))
    print(f"{job.job_id}  {job.status:10}  {job.route}  [{counts}]  reserved=${job.reserved_ceiling_usd:.4f} settled=${job.settled_usd:.4f}")
    print(f"  run: {job.run_path}")
    if job.provider_batch_id:
        print(f"  provider_batch: {job.provider_batch_id}")


def batch_submit_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    script_args: dict[str, Any] = {}
    if args.ref:
        if args.words or args.input != "-":
            raise ValueError("--ref cannot be combined with text or -i/--input")
        root = library.resolve_root(getattr(args, "root", None)).path
        reading, take = library.find_reading_for_ref(root, args.ref)
        script_id = library.resolve_reading_script(
            reading, take=take, script_ref=args.script, prefer="newest_script"
        )
        configured = project_flow.project_config(root, configured, reading=reading)
        script_args = {"reading": reading, "script_id": script_id}
        source_text = ""
    else:
        source_text = " ".join(args.words) if args.words else read_input(args.input)
    job = batch.submit_job(
        source_text,
        configured,
        source=args.source,
        verify_hook=args.verify_hook,
        root=getattr(args, "root", None),
        keep=getattr(args, "keep", None),
        **script_args,
    )
    _print_job_summary(job, as_json=args.json)
    return 0


def batch_status_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    if args.job:
        job = jobs.resolve_job(args.job)
        _print_job_summary(job, as_json=args.json)
        return 0
    entries = jobs.list_indexed_jobs()
    if args.json:
        cli_output.emit_success(entries)
        return 0
    if not entries:
        print("no batch jobs recorded")
        return 0
    for item in entries:
        counts = ", ".join(f"{k}={v}" for k, v in sorted((item.get("segment_counts") or {}).items()))
        print(f"{item['job_id']}  {item['status']:10}  {item['route']}  [{counts}]  settled=${item.get('settled_usd', 0.0):.4f}")
    return 0


def batch_fetch_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    job = batch.fetch_job(args.job, configured)
    _print_job_summary(job, as_json=args.json)
    return 0 if job.status in {"submitted", "complete", "verified"} else 1


def batch_resume_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    job = batch.resume_job(args.job, configured, realtime_fallback=args.realtime_fallback)
    _print_job_summary(job, as_json=args.json)
    return 0 if job.status in {"submitted", "complete", "verified"} else 1


def batch_cancel_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    job = batch.cancel_job(args.job, configured)
    _print_job_summary(job, as_json=args.json)
    return 0


def region_cmd(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    region_cfg = configured.setdefault("region", dict(config.DEFAULTS["region"]))
    if getattr(args, "ocr", None) is not None:
        region_cfg["ocr"] = args.ocr
    if getattr(args, "language", None) is not None:
        region_cfg["language"] = args.language
        region_cfg["languages"] = recognize.tags_of_packs(args.language)
    for key in ("reader", "languages"):
        if getattr(args, key, None) is not None:
            region_cfg[key] = config.coerce("region", key, getattr(args, key), config.DEFAULTS["region"][key])
    if getattr(args, "psm", None) is not None:
        region_cfg["psm"] = args.psm
    if getattr(args, "image_format", None) is not None:
        region_cfg["image_format"] = args.image_format
    if getattr(args, "refuse_gaps", False):
        region_cfg["refuse_gaps"] = True
    if getattr(args, "region_route", None) is not None:
        region_cfg["route"] = args.region_route
    if getattr(args, "region_setup", None) is not None:
        region_cfg["setup"] = args.region_setup
    if getattr(args, "region_prep", None) is not None:
        region_cfg["prep"] = args.region_prep
    if getattr(args, "region_prep_model", None) is not None:
        region_cfg["prep_model"] = args.region_prep_model
    if getattr(args, "region_steer", None):
        region_cfg["steer"] = steer.plan(args.region_steer).instruction
    if getattr(args, "window", None) is not None:
        region_cfg["window"] = args.window
    if getattr(args, "overlay", None) is not None:
        region_cfg["overlay"] = args.overlay
    if getattr(args, "max_cost", None) is not None:
        configured.setdefault("routing", dict(config.DEFAULTS["routing"]))["max_cost_usd"] = args.max_cost

    action = args.region_action
    region_extra: dict[str, Any] = {}
    if getattr(args, "root", None) is not None:
        region_extra["root"] = args.root
    if getattr(args, "keep", None) is not None:
        region_extra["keep"] = args.keep
    emitter = getattr(args, "_status_emitter", None)
    owned_emitter = False
    status_fd = getattr(args, "status_fd", None)
    if emitter is None and status_fd is not None:
        emitter = status_mod.StatusEmitter.from_fd(status_fd)
        owned_emitter = True
    pcm_fd = getattr(args, "pcm_fd", None)
    capture_ack_fd = getattr(args, "capture_ack_fd", None)
    surface = getattr(args, "surface", None)
    if action in {"read", "single", "scroll"}:
        if emitter is not None:
            region_extra["status"] = emitter
        if pcm_fd is not None:
            region_extra["pcm_fd"] = pcm_fd
        if capture_ack_fd is not None:
            region_extra["capture_ack_fd"] = capture_ack_fd
        if surface is not None:
            region_extra["surface"] = surface
        if getattr(args, "to_text", False):
            region_extra["to_text"] = True
    try:
        if action == "read":
            return region.cmd_read(configured, geometry=args.geometry, capture=args.held_capture, **region_extra)
        if action == "single":
            try:
                run_dir = region.cmd_single(configured, geometry=args.geometry, **region_extra)
            except region.CaptureCancelled:
                if emitter is not None:
                    return 130
                raise
            if run_dir is not None:
                print(run_dir)
            return 0
        if action == "ingest":
            payload = region.cmd_ingest(configured, args.capture_source, **region_extra)
            if getattr(args, "json", False):
                cli_output.emit_success(payload)
            elif payload.get("reading_id") is not None and payload.get("root") is not None:
                print(Path(payload["root"]) / "readings" / payload["reading_id"])
            return 0
        if action == "scroll":
            if args.replaces is not None:
                region_extra["replaces"] = args.replaces
            return region.cmd_scroll_toggle(configured, geometry=args.geometry, **region_extra)
    finally:
        if owned_emitter and emitter is not None:
            emitter.close()
    if action == "cancel":
        return region.cmd_cancel()
    if action == "status":
        return region.cmd_status()
    if action == "open":
        opened = region.cmd_open(configured, args.picture)
        if args.json:
            cli_output.emit_success(opened)
        return 0
    if action == "reader":
        report = region.reader_status(region_cfg)
        if args.json:
            cli_output.emit_success(report)
        else:
            print(recognize.status_line(report))
        return 0
    if action == "doctor":
        cap_bin = region.capture_binary()
        cap_ok = shutil.which(cap_bin) is not None or Path(cap_bin).is_file()
        print(f"capture: {cap_bin}")
        print(f"region route: {region_cfg.get('route', 'local:kokoro')}")
        reader = region.reader_status(region_cfg)
        print(f"ocr: {region_cfg.get('ocr', 'auto')}")
        print(f"text reader: {recognize.status_line(reader)}")
        print(f"{'ok' if cap_ok else 'missing':8} capture backend ({Path(cap_bin).name})")
        # rotulus selects a region itself, except where the overlay must hear of the place before the picture.
        slurp_ok = shutil.which("slurp") is not None
        slurp_needed = not region.is_rotulus(cap_bin)
        slurp_use = "" if slurp_needed else " (optional: scroll without --geometry)"
        print(f"{'ok' if slurp_ok else 'missing':8} slurp{slurp_use}")
        reader_ok = reader["state"] == "ready"
        print(f"{'ok' if reader_ok else 'missing':8} text reader")
        offered = region.read_aloud_in_rotulus()
        if offered:
            print(f"read aloud in Rotulus: {offered}")
        return 0 if (cap_ok and (slurp_ok or not slurp_needed) and reader_ok) else 1
    raise ValueError(f"unknown region action: {action}")


def _collect_cli_overrides(
    configured: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, dict[str, Any]]:
    """Extract only the settings explicitly overridden by command-line flags."""
    prev_prep_backend = prep.resolve_backend(str(configured.get("prep", {}).get("backend", "")))
    raw_overrides: dict[str, dict[str, Any]] = {
        "prep": {
            "model": args.prep_model,
            "unwrap": args.unwrap,
            "chunk_chars": args.chunk_chars,
            "first_chunk_chars": args.first_chunk_chars,
            "max_in_flight": args.prep_max_in_flight,
        },
        "speech": {
            "route": args.route,
            "fallback_route": args.fallback_route,
            "local_fallback": args.local_fallback,
            "expression": getattr(args, "expression", None),
            "clip": args.clip,
            "style": args.style,
            "gen_voice": args.gen_voice,
            "voice_variety": getattr(args, "voice_variety", None),
            "voice_gender": getattr(args, "voice_gender", None),
            "accent": getattr(args, "accent", None),
            "language": getattr(args, "text_language", None),
            "gen_speed": args.gen_speed,
            "gen_lang": args.gen_lang,
            "gen_device": args.gen_device,
            "speed": args.speed,
            "player": getattr(args, "player", None),
            "linger": getattr(args, "linger", None),
            "window": args.window,
            "cover": args.cover,
            "play": None if args.no_play is False else False,
            "wait": None if args.detach is False else False,
        },
        "routing": {
            "setup": args.setup,
            "zdr": args.zdr,
            "training": "allow" if args.allow_training else None,
            "batch_retention": "allow" if getattr(args, "allow_batch_retention", False) else None,
            "allow_subscription_cli": True if args.allow_subscription_prep else None,
            "public_preview": True if args.public_preview else None,
            "max_cost_usd": args.max_cost,
        },
        "library": {
            "keep": getattr(args, "keep", None),
            "opus_bitrate": args.opus_bitrate,
        },
        "daemon": {"enabled": None if args.no_daemon is False else False},
    }
    cli_overrides: dict[str, dict[str, Any]] = {}
    for section, values in raw_overrides.items():
        present = {key: value for key, value in values.items() if value is not None}
        if present:
            cli_overrides[section] = present

    if args.prep_backend is not None:
        prep_ov = cli_overrides.setdefault("prep", {})
        if str(configured.get("prep", {}).get("entry", "")).strip():
            prep_ov["entry"] = ""
        if args.prep_backend == "none":
            prep_ov["enabled"] = False
            prep_ov["backend"] = "none"
        else:
            if prev_prep_backend and prev_prep_backend != args.prep_backend and args.prep_model is None:
                prep_ov["model"] = ""
            prep_ov["backend"] = args.prep_backend
            if args.prep_enabled is None:
                prep_ov["enabled"] = True
    elif args.prep_model is not None and str(configured.get("prep", {}).get("entry", "")).strip():
        cli_overrides.setdefault("prep", {})["entry"] = ""
    if args.prep_enabled is not None:
        cli_overrides.setdefault("prep", {})["enabled"] = args.prep_enabled

    if args.gen_voice is not None:
        active_route = (
            str(args.route or configured.get("speech", {}).get("route") or "local:kokoro")
            or "local:kokoro"
        )
        cli_overrides.setdefault("speech", {})["voices"] = {active_route: args.gen_voice}
    return cli_overrides


def settings_cmd(args: argparse.Namespace, configured: dict[str, Any]) -> int:
    """Open the overlay Settings card, print the catalog snapshot, or edit settings.toml."""
    action = getattr(args, "settings_action", None)
    if action is None:
        if not _has_wayland_display():
            raise errors.FariError(
                errors.INVALID_CONFIGURATION,
                "no Wayland display (WAYLAND_DISPLAY is unset); "
                "use `fari settings show`, `fari settings set`, or `fari --help`.",
            )
        result = playback_mod.launch_ui("settings", configured)
        if getattr(args, "json", False):
            cli_output.emit_success(result)
        return 0
    if action == "snapshot":
        snap = playback_mod.build_ui_snapshot(configured, config_path=args.config_path)
        playback_mod.refresh_ui_snapshot(configured, config_path=args.config_path)
        print(json.dumps(snap, indent=2, ensure_ascii=False))
        return 0
    if action == "set":
        canonical_key, coerced, _ = config.set_setting(
            args.key,
            args.value,
            config_path=args.config_path,
        )
        reloaded, _ = config.load(args.config_path)
        playback_mod.refresh_ui_snapshot(reloaded, config_path=args.config_path)
        print(f"{canonical_key} = {_shown(coerced)}")
        return 0
    if action == "unset":
        canonical_key, removed, _ = config.unset_setting(args.key)
        reloaded, _ = config.load(args.config_path)
        playback_mod.refresh_ui_snapshot(reloaded, config_path=args.config_path)
        print(f"unset {canonical_key}" if removed else f"{canonical_key} not set")
        return 0
    if action == "show":
        raw, target = config.show_settings()
        if getattr(args, "json", False):
            cli_output.emit_success(raw)
            return 0
        if target.exists():
            text = target.read_text(encoding="utf-8").rstrip("\n")
            if text:
                print(text)
        return 0
    raise ValueError(f"unknown settings action: {action}")


def _format_promo(discount: float, overrides: Any) -> str:
    parts: list[str] = []
    if discount > 0.0:
        pct = discount * 100.0 if discount <= 1.0 else discount
        parts.append(f"{pct:g}% off")
    if overrides:
        parts.append("scheduled")
    return ", ".join(parts) if parts else "-"


def _format_mtok_price(prompt_mtok: float, completion_mtok: float) -> str:
    def _one(val: float) -> str:
        if val == 0.0 or val >= 0.01:
            return f"${val:.3f}"
        return f"${val:.4f}"

    return f"{_one(prompt_mtok)}/{_one(completion_mtok)}"


def prep_cmd(args: argparse.Namespace, configured: dict[str, Any]) -> int:
    """Inspect preparation entries, OpenRouter ZDR providers, and provider pins."""
    action = args.prep_action
    if action == "entries":
        rows, effective_entry, fallback_entry = prep.describe_entries(configured)
        enriched = [
            {
                **row,
                "selected": row["id"] == effective_entry,
                "fallback": bool(fallback_entry) and row["id"] == fallback_entry,
            }
            for row in rows
        ]
        if args.json:
            cli_output.emit_success(enriched)
            return 0
        for row in enriched:
            states: list[str] = []
            if row["selected"]:
                states.append("selected")
            if row["fallback"]:
                states.append("fallback")
            if not row["enabled"]:
                states.append("disabled")
            if row["hidden"]:
                states.append("hidden")
            if row["available"]:
                states.append("available")
            else:
                reason = row["reason"] or "unavailable"
                states.append(f"unavailable ({reason})")
            pin = row.get("pin")
            if isinstance(pin, dict) and pin.get("tag"):
                states.append(f"pin={pin['tag']} ({pin.get('state') or 'active'})")
            print(f"{row['id']:<48} {row['origin']:<8} {row['effort']:<7} {', '.join(states)}")
        return 0

    if action == "providers":
        model = (args.model or "").strip() or prep.default_openrouter_model(configured)
        endpoints = prep.fetch_openrouter_endpoints(
            model,
            keys_config=configured.get("keys"),
        )
        rows = [ep.to_dict() for ep in endpoints]
        if args.json:
            cli_output.emit_success(rows)
            return 0
        if not endpoints:
            print(f"no ZDR endpoints found for {model}")
            return 0
        print(
            f"{'TAG':<26} {'PRICE ($/Mtok)':<17} {'PROMO':<18} "
            f"{'P50':>7} {'TPS':>6} {'UPTIME':>7} {'EST TIME':>9} {'EST COST':>11}"
        )
        for ep in endpoints:
            price = _format_mtok_price(ep.prompt_usd_per_mtok, ep.completion_usd_per_mtok)
            promo = _format_promo(ep.discount, ep.overrides)
            p50 = f"{ep.p50_latency_ms:.0f}ms" if ep.p50_latency_ms is not None else "-"
            tps = f"{ep.throughput_tps:.0f}" if ep.throughput_tps is not None else "-"
            up = f"{ep.uptime_pct:.1f}%" if ep.uptime_pct is not None else "-"
            est_t = f"{ep.estimated_seconds:.2f}s" if ep.estimated_seconds is not None else "-"
            est_c = f"${ep.estimated_cost_usd:.6f}"
            print(
                f"{ep.tag:<26} {price:<17} {promo:<18} "
                f"{p50:>7} {tps:>6} {up:>7} {est_t:>9} {est_c:>11}"
            )
        return 0

    if action == "pin":
        entry_id = args.entry_id.strip()
        raw_tag = args.tag.strip()
        entries = {entry.id: entry for entry in prep.list_entries(configured)}
        entry = entries.get(entry_id)
        if entry is None:
            raise ValueError(f"unknown prep entry: {entry_id}")
        if entry.backend != "openrouter":
            raise ValueError(
                f"provider pins are only supported for openrouter entries, not {entry.backend}"
            )
        if not entry.model:
            raise ValueError(f"prep entry {entry.id} has no OpenRouter model")
        endpoints = prep.fetch_openrouter_endpoints(
            entry.model,
            keys_config=configured.get("keys"),
        )
        matched = next((ep for ep in endpoints if ep.tag.lower() == raw_tag.lower()), None)
        if matched is None:
            avail = ", ".join(ep.tag for ep in endpoints[:8])
            suffix = f"; available ZDR tags: {avail}" if avail else ""
            raise ValueError(
                f"provider tag {raw_tag!r} is not an available ZDR endpoint for {entry.model}{suffix}"
            )
        pin = prep.PrepPin(
            tag=matched.tag,
            prompt_usd_per_mtok=matched.prompt_usd_per_mtok,
            completion_usd_per_mtok=matched.completion_usd_per_mtok,
            discount=matched.discount,
            set_at=date.today().isoformat(),
            state="active",
        )
        config.set_prep_pin(entry.id, pin, config_path=args.config_path)
        reloaded, _ = config.load(args.config_path)
        playback_mod.refresh_ui_snapshot(reloaded, config_path=args.config_path)
        if args.json:
            cli_output.emit_success({"entry": entry.id, "pin": pin.to_dict()})
            return 0
        promo = _format_promo(pin.discount, matched.overrides)
        promo_note = f", {promo}" if promo != "-" else ""
        print(
            f"pinned {entry.id} to {pin.tag} "
            f"({_format_mtok_price(pin.prompt_usd_per_mtok, pin.completion_usd_per_mtok)} per Mtok{promo_note})"
        )
        return 0

    if action == "unpin":
        entry_id = args.entry_id.strip()
        removed, _ = config.clear_prep_pin(entry_id, config_path=args.config_path)
        reloaded, _ = config.load(args.config_path)
        playback_mod.refresh_ui_snapshot(reloaded, config_path=args.config_path)
        if args.json:
            cli_output.emit_success({"entry": entry_id, "unpinned": removed})
            return 0
        print(f"unpinned {entry_id}" if removed else f"{entry_id} had no pin")
        return 0

    raise ValueError(f"unknown prep action: {action}")


def _read_keyring_secret(provider: str, *, use_stdin: bool) -> str:
    if use_stdin:
        raw = sys.stdin.read()
        for line in raw.splitlines():
            candidate = line.strip()
            if candidate:
                return candidate
        raise ValueError(f"empty API key for {provider}")
    if not sys.stdin.isatty():
        raise ValueError("pass --stdin to read the API key from non-interactive stdin")
    value = getpass.getpass(f"API key for {provider}: ").strip()
    if not value:
        raise ValueError(f"empty API key for {provider}")
    return value


def _shadowing_env_var(env_vars: tuple[str, ...]) -> str:
    for var in env_vars:
        if os.environ.get(var, "").strip():
            return var
    return ""


def _detect_elevenlabs_tier(secret: str, *, source: str, fingerprint: str) -> str:
    """Best-effort ElevenLabs subscription tier probe; defaults to 'paid' on error."""
    try:
        from .adapters import elevenlabs as elevenlabs_mod

        probe_cred = credentials.ResolvedCredential(
            provider="elevenlabs",
            secret=secret,
            source=source,
            fingerprint=fingerprint,
            declared_tier="unknown",
        )
        allowance, _ = elevenlabs_mod.fetch_subscription(probe_cred, timeout=3.0)
        if isinstance(allowance, dict):
            provider_tier = str(allowance.get("provider_tier") or "").strip().lower()
            if provider_tier == "free":
                return "free"
    except Exception:
        pass
    return "paid"


def keys_cmd(args: argparse.Namespace, configured: dict[str, Any]) -> int:
    """Manage runtime API key pointers and secret backends without editing config.toml."""
    action = args.keys_action
    routes = catalog.load_catalog()

    if action == "list":
        items = credentials.snapshot_keys(configured, route_catalog=routes)
        state_path = str(credentials.keys_state_path())
        if args.json:
            cli_output.emit_success({"state_path": state_path, "keys": items})
            return 0
        print(f"state: {state_path}")
        for item in items:
            src = item["source"] or "not set"
            fp_tag = f"#{item['fingerprint_short']}" if item["fingerprint_short"] else "-"
            caps = ",".join(item["capabilities"]) if item["capabilities"] else "-"
            missing = ",".join(item["missing_permissions"]) if item["missing_permissions"] else "-"
            line = (
                f"{item['provider']:<12} {src:<34} {fp_tag:<10} "
                f"tier={item['tier']:<14} caps={caps} missing={missing}"
            )
            print(line)
            if item.get("warning"):
                print(f"  warning: {item['warning']}")
        return 0

    if action == "browse":
        backend = args.backend
        if backend == "pass":
            store = credentials.pass_store_dir()
            entries = credentials.pass_list_entries(store)
            payload: dict[str, Any] = {
                "backend": "pass",
                "status": "available" if store.is_dir() else "absent",
                "entries": entries,
                "binary_available": shutil.which("pass") is not None,
            }
        elif backend == "rbw":
            status, rbw_entries = credentials.rbw_list_entries()
            payload = {
                "backend": "rbw",
                "status": status,
                "entries": rbw_entries,
            }
        elif backend == "keyring":
            if not credentials.keyring_available():
                payload = {"backend": "keyring", "status": "absent", "entries": []}
            else:
                try:
                    names = credentials.keyring_list()
                    payload = {"backend": "keyring", "status": "available", "entries": names}
                except credentials.MissingCredentialError as err:
                    payload = {
                        "backend": "keyring",
                        "status": "error",
                        "entries": [],
                        "error": str(err),
                    }
        else:
            raise ValueError(f"unknown secret backend: {backend}")

        if args.json:
            cli_output.emit_success(payload)
            return 0
        print(f"{backend}: {payload['status']}")
        if payload.get("error"):
            print(f"  error: {payload['error']}")
        for entry in payload["entries"]:
            if isinstance(entry, dict):
                folder = entry.get("folder") or ""
                label = f"{folder}/{entry['name']}" if folder else entry["name"]
                print(f"  {entry['id']}  {label}")
            else:
                print(f"  {entry}")
        return 0

    if action == "set":
        if args.stdin and not args.keyring:
            raise ValueError("--stdin is only valid with --keyring")
        provider, auth_host, env_vars = credentials.normalize_key_provider(args.provider, routes)
        state_map = credentials.read_keys_state()
        _, existing = credentials.lookup_key_entry(state_map, provider, auth_host)

        if args.keyring:
            secret = _read_keyring_secret(provider, use_stdin=bool(args.stdin))
            credentials.keyring_store(provider, secret)
            fp = credentials.fingerprint(secret)
            secret_spec = f"keyring:{provider}"
        elif args.pass_entry is not None:
            pass_entry = args.pass_entry.strip()
            secret = credentials.pass_credential(pass_entry)
            fp = credentials.fingerprint(secret)
            secret_spec = f"pass:{pass_entry}"
        elif args.rbw is not None:
            rbw_ref = args.rbw.strip()
            secret = credentials.rbw_credential(rbw_ref)
            fp = credentials.fingerprint(secret)
            secret_spec = f"rbw:{rbw_ref}"
        else:
            raise ValueError("specify one of --keyring, --pass <entry>, or --rbw <id>")

        try:
            if args.tier is not None:
                tier_to_save = args.tier
            elif (
                isinstance(existing, dict)
                and existing.get("key_fingerprint") == fp
                and existing.get("tier")
                and str(existing["tier"]).strip().lower() != "unknown"
            ):
                tier_to_save = str(existing["tier"]).strip().lower()
            elif provider == "elevenlabs":
                tier_to_save = _detect_elevenlabs_tier(
                    secret,
                    source=secret_spec,
                    fingerprint=fp,
                )
            elif provider == "gemini":
                tier_to_save = "paid"
            else:
                tier_to_save = "unknown"
        finally:
            del secret

        saved = credentials.set_key_state_entry(
            provider,
            secret=secret_spec,
            tier=tier_to_save,
            key_fingerprint=fp,
            aliases_to_remove=((auth_host,) if auth_host else ()),
        )
        shadow = _shadowing_env_var(env_vars)
        warning = (
            f"env:{shadow} is currently set and takes precedence over {secret_spec}"
            if shadow
            else None
        )
        playback_mod.refresh_ui_snapshot(configured, config_path=args.config_path)
        result = {
            "provider": provider,
            "host": auth_host,
            "source": secret_spec,
            "source_kind": credentials.source_kind(secret_spec),
            "fingerprint_short": credentials.fingerprint_short(fp),
            "tier": saved["tier"],
            "state_path": str(credentials.keys_state_path()),
            "warning": warning,
        }
        if args.json:
            cli_output.emit_success(result)
            return 0
        print(
            f"set {provider}: {secret_spec} "
            f"#{result['fingerprint_short']} tier={result['tier']}"
        )
        if warning:
            print(f"warning: {warning}", file=sys.stderr)
        return 0

    if action == "unset":
        provider, auth_host, _ = credentials.normalize_key_provider(args.provider, routes)
        removed = credentials.unset_key_state_entry(
            provider, aliases=((auth_host,) if auth_host else ())
        )
        keyring_deleted = False
        if args.delete_keyring:
            keyring_deleted = credentials.keyring_clear(provider)
        playback_mod.refresh_ui_snapshot(configured, config_path=args.config_path)
        result = {
            "provider": provider,
            "host": auth_host,
            "removed": removed is not None,
            "keyring_deleted": keyring_deleted,
            "state_path": str(credentials.keys_state_path()),
        }
        if args.json:
            cli_output.emit_success(result)
            return 0
        if removed is not None:
            suffix = " (keyring entry deleted)" if keyring_deleted else ""
            print(f"unset {provider}{suffix}")
        elif keyring_deleted:
            print(f"{provider} had no keys.json entry (keyring entry deleted)")
        else:
            print(f"{provider} had no keys.json entry")
        return 0

    if action == "tier":
        provider, auth_host, env_vars = credentials.normalize_key_provider(args.provider, routes)
        new_tier = args.tier
        pinned = False
        fp_to_save: str | None = None
        src = ""
        if new_tier in {"paid", "zdr_enterprise"}:
            cred = credentials.resolve_credential(
                provider,
                auth_host=auth_host,
                env_vars=env_vars,
                keys_config=configured.get("keys"),
            )
            fp_to_save = cred.fingerprint
            src = cred.source
            pinned = True
        saved = credentials.set_key_state_entry(
            provider,
            tier=new_tier,
            key_fingerprint=fp_to_save,
            aliases_to_remove=((auth_host,) if auth_host else ()),
        )
        playback_mod.refresh_ui_snapshot(configured, config_path=args.config_path)
        saved_fp = str(saved.get("key_fingerprint", "") or "")
        result = {
            "provider": provider,
            "host": auth_host,
            "tier": saved["tier"],
            "source": src,
            "fingerprint_short": credentials.fingerprint_short(saved_fp),
            "pinned": pinned,
            "state_path": str(credentials.keys_state_path()),
        }
        if args.json:
            cli_output.emit_success(result)
            return 0
        pin_note = f" (pinned #{result['fingerprint_short']})" if pinned else ""
        print(f"tier {provider}: {result['tier']}{pin_note}")
        return 0

    if action == "test":
        provider, auth_host, env_vars = credentials.normalize_key_provider(args.provider, routes)
        cred = credentials.resolve_credential(
            provider,
            auth_host=auth_host,
            env_vars=env_vars,
            keys_config=configured.get("keys"),
        )
        persisted = credentials.get_key_capability_record(cred.fingerprint)
        raw_missing = persisted.get("missing_permissions")
        missing_map = (
            {str(k): dict(v) for k, v in raw_missing.items() if isinstance(v, dict)}
            if isinstance(raw_missing, dict)
            else {}
        )
        raw_allowance = persisted.get("allowance")
        allowance = dict(raw_allowance) if isinstance(raw_allowance, dict) else None
        missing_perms = sorted(missing_map)
        disabled_features = sorted(
            {
                str(meta.get("feature") or credentials.permission_to_feature(perm)).strip().lower()
                for perm, meta in missing_map.items()
            }
        )
        result = {
            "provider": provider,
            "host": auth_host,
            "ok": True,
            "source": cred.source,
            "source_kind": credentials.source_kind(cred.source),
            "fingerprint_short": credentials.fingerprint_short(cred.fingerprint),
            "tier": cred.declared_tier,
            "capabilities": list(cred.declared_capabilities),
            "missing_permissions": missing_perms,
            "disabled_features": disabled_features,
            "allowance": allowance,
            "warning": cred.tier_warning,
        }
        if args.json:
            cli_output.emit_success(result)
            return 0
        print(
            f"ok {provider}: source={cred.source} "
            f"#{result['fingerprint_short']} tier={cred.declared_tier}"
        )
        if cred.declared_capabilities:
            print(f"  capabilities: {', '.join(cred.declared_capabilities)}")
        if missing_perms:
            print(f"  missing permissions: {', '.join(missing_perms)}")
        if cred.tier_warning:
            print(f"  warning: {cred.tier_warning}")
        return 0

    raise ValueError(f"unknown keys action: {action}")


def config_cmd(args: argparse.Namespace, configured: dict[str, Any]) -> int:
    """Explain effective configuration values and their origin layers."""
    if args.config_action != "explain":
        raise ValueError(f"unknown config action: {args.config_action}")
    cli_overrides = _collect_cli_overrides(configured, args)
    report = config.explain(args.config_path, os.environ, cli_overrides=cli_overrides)
    if args.json:
        cli_output.emit_success(report)
        return 0
    print(f"config:   {report['paths']['config']}")
    print(f"settings: {report['paths']['settings']}")
    print()
    for dotted, entry in report["values"].items():
        val = _shown(entry["value"])
        origin = entry["origin"]
        if origin == "settings" or entry["config_value"] != entry["value"]:
            cfg_val = _shown(entry["config_value"])
            detail = f"{origin}; config: {cfg_val}"
        else:
            detail = origin
        print(f"{dotted:<28} {val:<18} ({detail})")
    return 0


def control_cmd(args: argparse.Namespace, configured: dict[str, Any]) -> int:
    """Send a control verb (pause|resume|toggle|seek|speed|replay|stop|status) to the active player."""
    result = playback_mod.control_active_session(args.verb, args.arg)
    if args.json:
        cli_output.emit_success(result)
    else:
        pos = result.get("time_pos")
        paused = result.get("paused")
        speed = result.get("speed")
        parts = [f"ok ({args.verb})"]
        if pos is not None:
            parts.append(f"pos={float(pos):.2f}s")
        if paused is not None:
            parts.append("paused" if paused else "playing")
        if speed is not None:
            parts.append(f"speed={float(speed):.2f}x")
        print("  ".join(parts))
    return 0


def _sfx_default_output(prompt: str) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "-", prompt.lower()).strip("-")[:32] or "sfx"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return playback_mod.cache_dir() / "sfx" / f"{slug}-{stamp}.wav"


def _write_wav_24k(path: Path, pcm: bytes, sample_rate: int = 24000) -> None:
    aligned = pcm[: len(pcm) - (len(pcm) % protocol.SAMPLE_WIDTH)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(protocol.SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(aligned)


def sfx_cmd(args: argparse.Namespace, configured: dict[str, Any]) -> int:
    """Generate one sound effect via ElevenLabs ``/v1/sound-generation``."""
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        raise ValueError("sound effect prompt cannot be empty")
    out_path = Path(args.out) if args.out else _sfx_default_output(prompt)
    suffix = out_path.suffix.lower()
    if suffix == ".mp3":
        output_format = "mp3_44100_128"
    elif suffix == ".pcm":
        output_format = "pcm_24000"
    else:
        output_format = "pcm_24000"

    cred = credentials.resolve_credential(
        "elevenlabs",
        auth_host=elevenlabs_adapter.DEFAULT_AUTH_HOST,
        env_vars=("ELEVENLABS_API_KEY",),
        keys_config=configured.get("keys", {}),
    )

    raw_audio, notice = elevenlabs_adapter.generate_sound_effect(
        prompt,
        cred,
        duration_seconds=args.seconds,
        output_format=output_format,
    )

    if notice:
        print(f"fari: {notice}", file=sys.stderr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if suffix in {".mp3", ".pcm"}:
        out_path.write_bytes(raw_audio)
        audio_seconds = (
            round(len(raw_audio) / (24000 * protocol.SAMPLE_WIDTH), 3)
            if suffix == ".pcm"
            else args.seconds
        )
    else:
        _write_wav_24k(out_path, raw_audio, sample_rate=24000)
        aligned_len = len(raw_audio) - (len(raw_audio) % protocol.SAMPLE_WIDTH)
        audio_seconds = round(aligned_len / (24000 * protocol.SAMPLE_WIDTH), 3)

    cost_basis = "free-tier" if cred.declared_tier == "free" else "metered"
    receipt = usage.Receipt(
        stage="sfx",
        route="elevenlabs:sound-generation",
        model="sound-generation",
        provider="elevenlabs",
        key_fingerprint=cred.fingerprint,
        credential_source=cred.source,
        declared_tier=cred.declared_tier,
        privacy_claims={"training": "allowed" if cred.declared_tier == "free" else "none", "retention": "retained"},
        policy_satisfied="sfx",
        cost_basis=cost_basis,
        estimated_units={"seconds": float(args.seconds)} if args.seconds is not None else {},
        actual_units={"bytes": len(raw_audio), **({"audio_seconds": audio_seconds} if audio_seconds is not None else {})},
        estimated_usd=0.0,
        actual_usd=0.0,
        ephemeral=True,
        outcome="complete",
    )
    if bool(configured.get("logs", {}).get("keep", True)):
        try:
            usage.record(receipt)
        except OSError:
            pass

    if args.json:
        cli_output.emit_success(
            {
                "path": str(out_path),
                "format": output_format,
                "bytes": len(raw_audio),
                "audio_seconds": audio_seconds,
                "credential_source": cred.source,
            }
        )
    else:
        print(out_path)
    return 0


def doctor(args: argparse.Namespace, configured: dict[str, Any]) -> int:
    prep_config = configured["prep"]
    prep_enabled = bool(prep_config.get("enabled", False))
    prep_entry_errors = prep.prep_config_errors(configured)
    backend = prep.resolve_backend(str(prep_config.get("backend", ""))) or "none"
    configured_entry = str(prep_config.get("entry", "")).strip()
    unknown_selected_entry = False
    if configured_entry:
        by_id = {e.id: e for e in prep.list_entries(configured)}
        entry_obj = by_id.get(configured_entry)
        if entry_obj is None:
            unknown_selected_entry = True
            backend = "none"
        elif entry_obj.enabled and prep.available(entry_obj.backend):
            backend = entry_obj.backend
    interpreter = synth.interpreter(str(configured["daemon"]["python"]))
    cover = _cover(str(configured["speech"]["cover"]))
    report = runtime.inspect(interpreter, configured["speech"])
    today = date.today()
    routes = catalog.load_catalog()
    stale_prices = [r.route for r in routes.values() if r.is_price_stale(today)]
    stale_privacy = [r.route for r in routes.values() if r.privacy.is_stale(today)]
    expired_promos = [r.route for r in routes.values() if r.promo_expired(today)]

    key_records, key_notices, key_warnings = credentials.inspect_configured_keys(
        configured,
        route_catalog=routes,
        fetch_allowance=True,
    )

    player_name, player_ok, player_detail = playback_mod.active_player_status(
        str(configured["speech"].get("player", "auto"))
    )
    prep_required = prep_enabled
    prep_ok = (
        (not unknown_selected_entry)
        and (prep.available(backend) if backend != "none" else (not prep_enabled))
    )
    checks = [
        ("synthesis interpreter", interpreter is not None, True),
        ("synthesis runtime and Kokoro assets", "error" not in report, True),
        (f"player: {player_name} ({player_detail})", player_ok, bool(configured["speech"]["play"])),
        (
            f"cover art: {cover}",
            cover is not None,
            bool(configured["speech"]["play"] and configured["speech"]["window"]),
        ),
        (
            "ffmpeg, for Opus audio; without it audio is kept as WAV",
            shutil.which("ffmpeg") is not None,
            False,
        ),
        (f"prep backend: {backend}", prep_ok, prep_required),
        ("prep entries valid", not prep_entry_errors, True),
        ("catalog pricing fresh", not stale_prices, False),
        ("catalog privacy claims fresh", not stale_privacy, False),
        ("configured key-tier fingerprints match", not key_warnings, False),
    ]
    ui_bin = playback_mod.fari_ui_binary()
    resolved_root = library.resolve_root(getattr(args, "root", None))
    cinfo = cache.cache_info(configured.get("cache", config.DEFAULTS["cache"]))
    print(f"config: {args.config_path}")
    print(f"library: {resolved_root.path} ({resolved_root.source})")
    print(
        f"audio cache: {cinfo['audio']['bytes']} bytes "
        f"({cinfo['audio']['entries']} entries, cap {cinfo['audio']['max_mb']} MB, {cinfo['audio']['path']})"
    )
    print(
        f"prep cache: {cinfo['prep']['bytes']} bytes "
        f"({cinfo['prep']['entries']} entries, cap {cinfo['prep']['max_mb']} MB, {cinfo['prep']['path']})"
    )
    print(f"route: {configured['speech'].get('route', 'local:kokoro')}")
    print(f"prep: {'enabled' if prep_enabled else 'disabled'} ({backend})")
    print(f"zdr: {configured.get('routing', {}).get('zdr', False)}")
    print(f"interpreter: {interpreter or 'not found'}")
    print(f"overlay: {ui_bin or 'not found'}")
    print(f"socket: {synth.socket_path()}")
    for name, value in report.items():
        print(f"{name}: {value}")
    if key_records:
        for krec in key_records:
            if not (
                krec["configured"]
                or krec.get("warning")
                or krec["missing_permissions"]
                or krec.get("allowance")
            ):
                continue
            caps = ", ".join(krec["capabilities"]) if krec["capabilities"] else "none"
            missing = (
                ", ".join(krec["missing_permissions"])
                if krec["missing_permissions"]
                else "none"
            )
            parts = [
                f"key {krec['host']}: tier={krec['tier']}",
                f"capabilities=[{caps}]",
                f"missing=[{missing}]",
            ]
            if krec["source"]:
                parts.append(f"source={krec['source']}")
            allowance = krec.get("allowance")
            if isinstance(allowance, dict) and "character_limit" in allowance:
                rem = int(allowance.get("remaining", 0))
                limit = int(allowance.get("character_limit", 0))
                used = int(allowance.get("character_count", 0))
                parts.append(f"allowance={rem}/{limit} remaining ({used} used)")
            print(" ".join(parts))
    if expired_promos:
        print("expired promotions (standard rate applies): " + ", ".join(expired_promos))
    for err in prep_entry_errors:
        print(f"error: {err}")
    for notice in key_notices:
        print(f"notice: {notice}")
    for warning in key_warnings:
        print(f"warning: {warning}")
    failed = False
    for name, present, required in checks:
        state = "ok" if present else ("missing" if required else "optional")
        print(f"{state:8} {name}")
        failed = failed or (required and not present)
    return int(failed)


def _cover(configured: str) -> Path | None:
    try:
        return audio.cover_path(configured)
    except OSError:
        return None


HEADING = re.compile(r"^([a-z][a-z ]*):$", re.MULTILINE)
OPTION = re.compile(r"^( {2,4})(-\S.*?)(\s{2,}|$)", re.MULTILINE)
SUBCOMMAND = re.compile(r"^( {4})(\S+)(\s{2,})", re.MULTILINE)
BRACKETED = re.compile(r"\[[^\[\]]*\]")


def styles() -> tuple[str, str, str]:
    """Bold, dim, and reset — empty unless the listing is going to a terminal."""
    plain = os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb"
    if plain or not sys.stdout.isatty():
        return "", "", ""
    return "\033[1m", "\033[2m", "\033[0m"


def paint(listing: str) -> str:
    """Set the listing: headings and names bold, resolved values dim."""
    bold, dim, reset = styles()
    if not bold:
        return listing
    usage, separator, body = listing.partition("\n\n")
    usage = usage.replace("usage:", f"{dim}usage:{reset}", 1)
    body = HEADING.sub(rf"{bold}\1:{reset}", body)
    body = OPTION.sub(rf"\1{bold}\2{reset}\3", body)
    body = SUBCOMMAND.sub(rf"\1{bold}\2{reset}\3", body)
    body = BRACKETED.sub(lambda found: f"{dim}{found.group()}{reset}", body)
    return usage + separator + body


def _normalize_prep_argv(args: list[str]) -> list[str]:
    """Translate legacy ``--prep BACKEND`` / ``--prep none`` on ``speak`` and ``config explain``.

    Bare ``--prep`` and ``--no-prep`` toggle preparation using the configured
    backend; ``--prep NAME`` (where ``NAME`` is a known backend or ``none``)
    and ``--prep=NAME`` remain supported for callers such as ``fari-ui`` and
    existing scripts without consuming positional words after bare ``--prep``.
    """
    out: list[str] = []
    in_prep_cmd = False
    subcommand_seen = False
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            out.extend(args[i:])
            break
        if not subcommand_seen:
            if tok in {"--config", "--root"} and i + 1 < n:
                out.extend(args[i : i + 2])
                i += 2
                continue
            if tok.startswith(("--config=", "--root=")):
                out.append(tok)
                i += 1
                continue
            if tok.startswith("-"):
                out.append(tok)
                i += 1
                continue
            subcommand_seen = True
            in_prep_cmd = tok in {"speak", "config"}
            out.append(tok)
            i += 1
            continue
        if in_prep_cmd:
            if tok.startswith("--prep="):
                val = tok.split("=", 1)[1]
                if prep.resolve_backend(val) == "none":
                    out.append("--no-prep")
                else:
                    out.extend(["--prep", "--prep-backend", val])
                i += 1
                continue
            if tok == "--prep" and i + 1 < n and prep.is_known_backend(args[i + 1]):
                val = args[i + 1]
                if prep.resolve_backend(val) == "none":
                    out.append("--no-prep")
                else:
                    out.extend(["--prep", "--prep-backend", val])
                i += 2
                continue
        out.append(tok)
        i += 1
    return out


class Parser(argparse.ArgumentParser):
    """An ``ArgumentParser`` whose listing is set for the terminal it prints to."""

    # The subcommand meant when none is named.
    implied_command = ""

    def format_help(self) -> str:
        return paint(super().format_help())

    def error(self, message: str) -> None:  # type: ignore[override]
        if _JSON_PARSE_ERRORS.get():
            raise errors.FariError(errors.INVALID_REQUEST, message)
        super().error(message)

    def parse_known_args(self, args=None, namespace=None):  # type: ignore[override]
        raw = list(sys.argv[1:]) if args is None else list(args)
        if self.implied_command and (not raw or (raw[0].startswith("-") and raw[0] not in {"-h", "--help"})):
            raw.insert(0, self.implied_command)
        return super().parse_known_args(_normalize_prep_argv(raw), namespace)


class Help(argparse.RawDescriptionHelpFormatter):
    """Lay out the listing: verbatim epilog, one help column, unbroken names."""

    def __init__(self, prog: str) -> None:
        super().__init__(prog, max_help_position=32)

    def _split_lines(self, text: str, width: int) -> list[str]:
        return textwrap.wrap(text, width, break_on_hyphens=False)


def _shown(value: Any) -> str:
    """One setting's effective value, as the help listing prints it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value) if value != "" else "unset"


def add_playback_options(
    parser: argparse.ArgumentParser, settings: Settings
) -> Any:
    """Declare how speech is played, and return the group, for anything that plays it."""

    def about(section: str, key: str, text: str) -> str:
        return f"{text} [{_shown(settings[section][key])}]"

    def switch(section: str, key: str, text: str, state: str) -> str:
        return f"{text} [{state} now: {_shown(settings[section][key])}]"

    playback = parser.add_argument_group("playback")
    playback.add_argument(
        "--player-speed",
        "--speed",
        dest="speed",
        type=float,
        metavar="RATE",
        help=about(
            "speech",
            "speed",
            "rate the player speaks at, time-stretched with pitch correction, "
            "leaving pronunciation and the retained audio as they were spoken",
        ),
    )
    playback.add_argument(
        "--window",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=about(
            "speech",
            "window",
            "play in an mpv window carrying the cover art, mpv's controls, and a timer",
        ),
    )
    playback.add_argument(
        "--cover",
        metavar="IMAGE",
        help=about(
            "speech", "cover", "image the window displays; unset is the bundled artwork"
        ),
    )
    playback.add_argument(
        "--player",
        metavar="PLAYER",
        help=about("speech", "player", "playback backend: auto, fari-ui, mpv, or a custom command"),
    )
    playback.add_argument(
        "--linger",
        metavar="SPEC",
        help=about("speech", "linger", "seconds a windowed player stays open after EOF (0, seconds, or never)"),
    )
    playback.add_argument(
        "--detach",
        action="store_true",
        help=switch("speech", "wait", "return before playback ends", "waiting"),
    )
    return playback


def add_speech_options(parser: argparse.ArgumentParser, settings: Settings) -> None:
    """Declare every option that bends a setting, showing where it stands.

    The help listing is the reference for the command: each option carries the
    setting it overrides and, in brackets, what the layers below the command
    line currently resolve that setting to.
    """

    def about(section: str, key: str, text: str) -> str:
        return f"{text} [{_shown(settings[section][key])}]"

    def switch(section: str, key: str, text: str, state: str) -> str:
        return f"{text} [{state} now: {_shown(settings[section][key])}]"

    preparation = parser.add_argument_group("preparation")
    preparation.add_argument(
        "--prep",
        action=argparse.BooleanOptionalAction,
        dest="prep_enabled",
        default=None,
        help=about(
            "prep",
            "enabled",
            "enable model preparation after deterministic cleanup "
            "(--prep BACKEND also selects a backend; --prep none disables)",
        ),
    )
    active_backends = ", ".join(b for b in prep.BACKENDS if b != "none")
    preparation.add_argument(
        "--prep-backend",
        type=prep.resolve_backend,
        choices=prep.BACKENDS,
        metavar="NAME",
        help=about(
            "prep",
            "backend",
            f"preparation backend ({active_backends}; agy aliases antigravity, luna aliases codex)",
        ),
    )
    preparation.add_argument(
        "--prep-model",
        metavar="NAME",
        help=about("prep", "model", "optional model override; unset uses the provider's model"),
    )
    preparation.add_argument(
        "--unwrap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=about("prep", "unwrap", "remove visual line wraps, keeping paragraph breaks"),
    )
    preparation.add_argument(
        "--chunk-chars",
        type=int,
        metavar="N",
        help=about("prep", "chunk_chars", "characters per prepared chunk"),
    )
    preparation.add_argument(
        "--first-chunk-chars",
        type=int,
        metavar="N",
        help=about(
            "prep",
            "first_chunk_chars",
            "characters in the opening chunk, which sets time to first audio",
        ),
    )
    preparation.add_argument(
        "--prep-max-in-flight",
        type=int,
        metavar="N",
        help=about(
            "prep",
            "max_in_flight",
            "maximum chunks queued in flight ahead of playback",
        ),
    )

    generation = parser.add_argument_group("generation")
    generation.add_argument(
        "--setup",
        metavar="NAME",
        help="named [setups.<name>] bundle (route, voice, style, policy)",
    )
    generation.add_argument(
        "--route",
        metavar="ROUTE",
        help=about("speech", "route", "synthesis route from catalog.toml (default stays local:kokoro)"),
    )
    generation.add_argument(
        "--fallback-route",
        dest="fallback_route",
        metavar="ROUTE",
        help=about(
            "speech",
            "fallback_route",
            "optional cloud fallback route tried on availability failures before local Kokoro",
        ),
    )
    generation.add_argument(
        "--local-fallback",
        dest="local_fallback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=about(
            "speech",
            "local_fallback",
            "fall back to local Kokoro on availability failures or mid-reading cost ceilings",
        ),
    )
    generation.add_argument(
        "--expression",
        choices=config.EXPRESSION_LEVELS,
        metavar="LEVEL",
        help=about(
            "speech",
            "expression",
            "expressive prep level when prep is enabled (clean, speakers, directed)",
        ),
    )
    generation.add_argument(
        "--style",
        metavar="TEXT",
        help=about("speech", "style", "delivery style hint for cloud routes that support style"),
    )
    generation.add_argument(
        "--clip",
        metavar="SPEC",
        help=about(
            "speech",
            "clip",
            "bound a run by duration or characters (e.g. 60s, 1.5m, 800c) for quick auditioning",
        ),
    )
    generation.add_argument(
        "--gen-voice",
        "--voice",
        dest="gen_voice",
        metavar="NAME",
        help=about("speech", "gen_voice", "voice name for the active route"),
    )
    generation.add_argument(
        "--voice-variety",
        dest="voice_variety",
        choices=config.VOICE_VARIETY_MODES,
        metavar="MODE",
        help=about(
            "speech",
            "voice_variety",
            "voice for a reading without a chosen one: off keeps one, rotate and random take one with "
            "the preferred accent and gender, any takes any voice; unset is random when you ask for a reading",
        ),
    )
    generation.add_argument(
        "--voice-gender",
        dest="voice_gender",
        choices=config.VOICE_GENDERS,
        metavar="GENDER",
        help=about("speech", "voice_gender", "preferred gender of the narrator (female or male)"),
    )
    generation.add_argument(
        "--accent",
        dest="accent",
        metavar="ACCENT",
        help=about(
            "speech",
            "accent",
            "accent for this reading, overriding backend defaults (natural to clear)",
        ),
    )
    generation.add_argument(
        "--language",
        dest="text_language",
        type=_language_tag,
        metavar="TAG",
        help=about(
            "speech",
            "language",
            'language of the text: auto tells it from the text, or a tag or name such as "pt" or "Portuguese"',
        ),
    )
    generation.add_argument(
        "--steer",
        metavar="TEXT",
        help=(
            "one instruction for this reading, in your own words: tone, pace and accent "
            '("slower, warm, British accent"), or a change to the text ("summarize, skip the part on Venice"), '
            "which needs a preparation model; --style, --speed and --accent win over it"
        ),
    )
    generation.add_argument(
        "--gen-speed",
        type=float,
        metavar="RATE",
        help=about(
            "speech",
            "gen_speed",
            "rate Kokoro generates at; anything but 1.0 changes how words are "
            "pronounced and the retained audio keeps it, so listen faster with "
            "--player-speed instead",
        ),
    )
    generation.add_argument(
        "--gen-lang",
        "--lang",
        dest="gen_lang",
        metavar="CODE",
        help=about("speech", "gen_lang", "Kokoro language code"),
    )
    generation.add_argument(
        "--gen-device",
        "--device",
        dest="gen_device",
        choices=("cpu", "cuda", "auto"),
        help=about("speech", "gen_device", "where synthesis runs"),
    )

    routing_group = parser.add_argument_group("routing and privacy")
    routing_group.add_argument(
        "--max-cost",
        type=float,
        metavar="USD",
        help=about("routing", "max_cost_usd", "maximum USD spend ceiling including retry headroom"),
    )
    routing_group.add_argument(
        "--zdr",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=about("routing", "zdr", "require zero data retention and no training for cloud egress"),
    )
    routing_group.add_argument(
        "--allow-training",
        action="store_true",
        help="explicitly allow routes whose privacy claim permits provider training",
    )
    routing_group.add_argument(
        "--allow-subscription-prep",
        action="store_true",
        help="allow unverified subscription CLI prep backends under ZDR for this run",
    )
    routing_group.add_argument(
        "--public-preview",
        action="store_true",
        help="bypass strict privacy checks only when speaking a fixed built-in preview sentence",
    )

    playback = add_playback_options(parser, settings)
    playback.add_argument(
        "--no-play",
        action="store_true",
        help=switch("speech", "play", "synthesize without playing", "playing"),
    )

    retention = parser.add_argument_group("library")
    retention.add_argument(
        "--keep",
        choices=config.KEEP_LEVELS,
        metavar="LEVEL",
        help=about("library", "keep", "retention level: everything, text, or nothing"),
    )
    retention.add_argument(
        "--opus-bitrate",
        type=int,
        metavar="KBPS",
        help=about("library", "opus_bitrate", "bitrate for Opus audio"),
    )

    resident = parser.add_argument_group("daemon")
    resident.add_argument(
        "--no-daemon",
        action="store_true",
        help=switch(
            "daemon",
            "enabled",
            "synthesize in a one-shot process, paying the cold start inline",
            "resident",
        ),
    )


def _epilog(config_path: Path) -> str:
    """Where settings come from, printed under every listing that shows them."""
    return f"""settings resolve in one order, each layer overriding the one before it:
  1. the built-in defaults
  2. the configuration file: {config_path}
  3. the settings file: {config.settings_path()}
  4. the environment, one variable per setting, named FARI_<SECTION>_<KEY>:
     FARI_SPEECH_SPEED=1.4  FARI_SPEECH_WINDOW=1  FARI_DAEMON_ENABLED=0
  5. the options above

a value in [brackets] is what the first four layers resolve that setting to
now, so this listing describes the command as it is about to behave.

readings are stored in the active project root (or {library.default_root()}),
with `latest` pointing at the most recent take; `fari readings` lists them,
`fari replay` plays a take again, `fari init` creates a project root, and
`fari library info` reports root totals.
`fari config explain` reports each setting's effective value and origin layer.
`fari doctor` checks what a run needs before it starts."""


def build_parser(config_path: Path, configured: Settings | None = None) -> argparse.ArgumentParser:
    settings = config.DEFAULTS if configured is None else configured
    root = Parser(
        prog="fari",
        description=(
            "Prepare arbitrary text and speak it with low latency.\n\n"
            "Run `fari` or `fari gui` to open the floating overlay in compose mode."
        ),
        epilog=_epilog(config_path),
        formatter_class=Help,
    )
    root.add_argument(
        "--config",
        type=Path,
        default=config_path,
        dest="config_path",
        metavar="FILE",
        help=f"configuration file to read [{config_path}]",
    )
    root.add_argument(
        "--root",
        default=None,
        dest="root",
        metavar="DIR",
        help="library or project root directory (overrides FARI_ROOT and discovery)",
    )
    root.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="show full Python tracebacks on errors",
    )
    root.set_defaults(handler=show_cmd, **_speech_defaults())
    subcommands = root.add_subparsers(dest="command", required=False, metavar="COMMAND")

    gui_parser = subcommands.add_parser(
        "gui",
        help="open the floating overlay in compose mode (same as bare `fari`)",
        description=(
            "Open the floating overlay in compose mode, waking the resident overlay "
            "when running. Equivalent to running bare `fari`."
        ),
        formatter_class=Help,
    )
    gui_parser.set_defaults(handler=show_cmd, **_speech_defaults())

    start_parser = subcommands.add_parser(
        "start",
        help="start the resident overlay hidden and warm the synthesizer",
        description=(
            "Start the resident overlay hidden if it is not running, and warm the "
            "local synthesizer when daemon.enabled is true. Idempotent and suitable "
            "for login autostart."
        ),
        formatter_class=Help,
    )
    start_parser.add_argument(
        "--synth-only",
        action="store_true",
        help="warm only the synthesizer and leave the overlay alone",
    )
    start_parser.add_argument("--json", action="store_true", help="emit startup status as JSON")
    start_parser.set_defaults(handler=start_cmd, **_speech_defaults())

    stop_parser = subcommands.add_parser(
        "stop",
        help="stop the resident overlay and the synthesizer",
        description=(
            "Stop both the resident overlay and the local synthesizer. "
            "Refuses when the resident is playing or running a job unless --force is given."
        ),
        formatter_class=Help,
    )
    stop_parser.add_argument(
        "--force",
        action="store_true",
        help="stop even if the resident overlay is playing or running a job",
    )
    stop_parser.add_argument("--json", action="store_true", help="emit stop status as JSON")
    stop_parser.set_defaults(handler=stop_cmd, **_speech_defaults())

    status_parser = subcommands.add_parser(
        "status",
        help="report the resident overlay and the synthesizer",
        description=(
            "Report whether the resident overlay and the local synthesizer are running, "
            "with sockets, active overlay mode, job state, and runtime verification."
        ),
        formatter_class=Help,
    )
    status_parser.add_argument("--json", action="store_true", help="emit status as JSON")
    status_parser.set_defaults(handler=status_cmd, **_speech_defaults())

    say = subcommands.add_parser(
        "speak",
        help="speak text from arguments, a file, or stdin",
        description="Speak text, returning once the speech has been played.",
        epilog=_epilog(config_path),
        formatter_class=Help,
    )
    say.add_argument("words", nargs="*", help="text to speak; omit to read --input")
    say.add_argument(
        "-i", "--input", "--file", dest="input", default=None, metavar="FILE",
        help="file to read, or - for stdin [-]",
    )
    say.add_argument(
        "--request",
        default=None,
        metavar="FILE",
        help="JSON fari.speak-request/1 file, or - for stdin (exclusive with text and speech/prep flags)",
    )
    say.add_argument("--source", default=None, help="label recorded in the manifest [text]")
    say.add_argument(
        "--capture",
        dest="captures",
        action="append",
        default=None,
        metavar="ID",
        help="keep this screen capture with the reading, as `fari region --to-text` reports it; may be repeated",
    )
    say.add_argument(
        "--no-pack",
        dest="no_pack",
        action="store_true",
        default=None,
        help="disable multi-speaker batch packing so every segment gets exact synthesis boundaries",
    )
    say.add_argument("--json", action="store_true", help="emit one fari.result/1 JSON envelope")
    say.add_argument("--debug", action="store_true", default=argparse.SUPPRESS, help="show full Python tracebacks on errors")
    say.add_argument("--status-fd", type=int, default=None, help=argparse.SUPPRESS)
    say.add_argument("--pcm-fd", type=int, default=None, help=argparse.SUPPRESS)
    say.add_argument("--surface", choices=("cli", "overlay", "region"), default=None, help=argparse.SUPPRESS)
    add_speech_options(say, settings)
    say.set_defaults(handler=speak)

    init_parser = subcommands.add_parser(
        "init",
        help="initialize a fari project root",
        description=(
            "Create fari.json in DIR (defaulting to the current directory, or --root). "
            "Idempotent for an existing fari project; refuses symlinks and nested or "
            "foreign archive roots."
        ),
        formatter_class=Help,
    )
    init_parser.add_argument(
        "dir",
        nargs="?",
        default=None,
        metavar="DIR",
        help="directory to initialize [current directory]",
    )
    init_parser.add_argument(
        "--lossless",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="retain lossless audio.flac alongside audio.opus in project takes [true]",
    )
    init_parser.add_argument("--json", action="store_true", help="emit project metadata as JSON")
    init_parser.set_defaults(handler=init_cmd, **_speech_defaults())

    project_parser = subcommands.add_parser(
        "project",
        help="inspect or edit project-local settings in fari.json",
        formatter_class=Help,
    )
    project_sub = project_parser.add_subparsers(dest="project_action", required=True)
    proj_show = project_sub.add_parser(
        "show",
        help="show project settings from fari.json",
        formatter_class=Help,
    )
    proj_show.add_argument("--json", action="store_true", help="emit project settings as JSON")
    proj_show.set_defaults(handler=project_cmd, **_speech_defaults())

    proj_set = project_sub.add_parser(
        "set",
        help="set one project setting in fari.json (e.g. lossless false, no_pack true)",
        formatter_class=Help,
    )
    proj_set.add_argument("key", metavar="KEY", help="project setting name")
    proj_set.add_argument("value", metavar="VALUE", help="setting value")
    proj_set.add_argument("--json", action="store_true", help="emit updated settings as JSON")
    proj_set.set_defaults(handler=project_cmd, **_speech_defaults())

    proj_unset = project_sub.add_parser(
        "unset",
        help="remove one project setting from fari.json",
        formatter_class=Help,
    )
    proj_unset.add_argument("key", metavar="KEY", help="project setting name")
    proj_unset.add_argument("--json", action="store_true", help="emit updated settings as JSON")
    proj_unset.set_defaults(handler=project_cmd, **_speech_defaults())

    listing = subcommands.add_parser(
        "readings",
        help="list readings in the resolved library root",
        description=(
            "List readings in the resolved root, newest first: id, latest take state, "
            "take count, audio length, and title."
        ),
        formatter_class=Help,
    )
    listing.add_argument("--limit", type=int, default=None, metavar="N", help="maximum readings to show")
    listing.add_argument("--caller", default=None, metavar="NAME", help="filter readings by caller id")
    listing.add_argument("--json", action="store_true", help="list readings as JSON")
    listing.set_defaults(handler=readings_cmd, **_speech_defaults())

    lib_parser = subcommands.add_parser(
        "library",
        help="inspect, rebuild, prune, or delete from the library",
        formatter_class=Help,
    )
    lib_sub = lib_parser.add_subparsers(dest="library_action", required=True)
    lib_info = lib_sub.add_parser(
        "info",
        help="report the resolved root, project id, reading and take counts, and bytes",
        formatter_class=Help,
    )
    lib_info.add_argument("--json", action="store_true", help="emit library info as JSON")
    lib_info.set_defaults(handler=library_cmd, **_speech_defaults())

    lib_reindex = lib_sub.add_parser(
        "reindex",
        help="rebuild library.sqlite3 from reading and take manifests",
        formatter_class=Help,
    )
    lib_reindex.add_argument("--json", action="store_true", help="emit reindex counts as JSON")
    lib_reindex.set_defaults(handler=library_cmd, **_speech_defaults())

    lib_prune = lib_sub.add_parser(
        "prune",
        help="drop audio files from default-library takes older than N days",
        description=(
            "Remove audio files from takes in the default library older than N days, "
            "keeping text, scripts, source, and operation receipts. Project roots are never pruned."
        ),
        formatter_class=Help,
    )
    lib_prune.add_argument(
        "--days",
        type=int,
        default=None,
        metavar="N",
        help=(
            "age threshold in days "
            f"[library.prune_audio_days: {settings['library']['prune_audio_days']}]"
        ),
    )
    lib_prune.add_argument(
        "--dry-run",
        action="store_true",
        help="report takes that would be pruned without removing audio",
    )
    lib_prune.add_argument("--json", action="store_true", help="emit prune summary as JSON")
    lib_prune.set_defaults(handler=library_cmd, **_speech_defaults())

    lib_delete = lib_sub.add_parser(
        "delete",
        help="delete one reading with every take, script and cached copy",
        description=(
            "Delete one reading: its source, scripts, takes and audio, and the audio, word timings and "
            "prepared text the caches hold for it. Exported files and content-free usage receipts stay."
        ),
        formatter_class=Help,
    )
    lib_delete.add_argument(
        "ref", metavar="REF", help="a reading or take TypeID, a unique prefix of its random part, or latest"
    )
    lib_delete.add_argument(
        "--set-aside",
        action="store_true",
        help=f"keep it restorable for {int(deletion.UNDO_SECONDS // 60)} minutes before erasing it",
    )
    lib_delete.add_argument("--json", action="store_true", help="emit the deletion report as JSON")
    lib_delete.set_defaults(handler=library_cmd, **_speech_defaults())

    lib_restore = lib_sub.add_parser(
        "restore", help="bring back a reading deleted with --set-aside", formatter_class=Help
    )
    lib_restore.add_argument("id", metavar="READING", help="reading TypeID")
    lib_restore.add_argument("--json", action="store_true", help="emit the restored reading as JSON")
    lib_restore.set_defaults(handler=library_cmd, **_speech_defaults())

    storage_parser = subcommands.add_parser(
        "storage",
        help="report library and cache space usage alongside retention settings",
        formatter_class=Help,
    )
    storage_parser.add_argument("--json", action="store_true", help="emit storage summary as JSON")
    storage_parser.set_defaults(handler=storage_cmd, **_speech_defaults())

    again = subcommands.add_parser(
        "replay",
        help="play a retained take again, without synthesizing",
        description="Play a retained take's audio through the configured player.",
        epilog=_epilog(config_path),
        formatter_class=Help,
    )
    again.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, a unique prefix of its random part, or a path [latest]",
    )
    again.add_argument("--status-fd", type=int, default=None, help=argparse.SUPPRESS)
    again.add_argument("--pcm-fd", type=int, default=None, help=argparse.SUPPRESS)
    again.set_defaults(handler=replay, **_speech_defaults())
    add_playback_options(again, settings)

    proj_prepare = project_sub.add_parser(
        "prepare",
        help="prepare chapter files into scripts with one shared cast, without rendering",
        description=(
            "Register FILEs as chapters, in order, and prepare new or changed ones. Without FILE, "
            "every chapter whose source changed. Picks and manual edits stay on lines whose text "
            "did not change."
        ),
        formatter_class=Help,
    )
    proj_prepare.add_argument("files", nargs="*", metavar="FILE", help="chapter source files")
    proj_prepare.add_argument("--force", action="store_true", help="prepare again even if the source did not change")
    proj_render = project_sub.add_parser(
        "render",
        help="show what would be synthesized and its cost, then render only that",
        formatter_class=Help,
    )
    proj_render.add_argument("--dry-run", action="store_true", help="stop after showing the plan")
    proj_check = project_sub.add_parser(
        "check", help="report silence, clipped edges and level jumps at every join", formatter_class=Help
    )
    for sub in (proj_render, proj_check):
        sub.add_argument("chapters", nargs="*", metavar="CHAPTER", help="chapter file name or reading [all]")
    for sub in (proj_prepare, proj_render, proj_check):
        sub.add_argument("--json", action="store_true", help="emit one fari.result/1 JSON envelope")
    add_speech_options(proj_prepare, settings)
    add_speech_options(proj_render, settings)
    proj_check.set_defaults(**_speech_defaults())
    for sub in (proj_prepare, proj_render, proj_check):
        sub.set_defaults(handler=project_flow_cmd)

    lexicon_parser = subcommands.add_parser(
        "lexicon", help="pin pronunciations for every reading in the project", formatter_class=Help
    )
    lexicon_sub = lexicon_parser.add_subparsers(dest="lexicon_action", required=True)
    for name, text in (
        ("list", "show pinned pronunciations and those found by preparation"),
        ("set", "pin the respelling of a word"),
        ("unset", "remove a pinned word"),
    ):
        lex = lexicon_sub.add_parser(name, help=text, formatter_class=Help)
        if name != "list":
            lex.add_argument("word", metavar="WORD", help="word as written")
        if name == "set":
            lex.add_argument("respelling", metavar="RESPELLING", help="how to say it")
        lex.add_argument("--json", action="store_true", help="emit pronunciations as JSON")
        lex.set_defaults(handler=lexicon_cmd, **_speech_defaults())

    export_parser = subcommands.add_parser(
        "export",
        help="export a retained take to FLAC, WAV, or Opus with optional speaker stems",
        description=(
            "Export a retained take to FLAC, WAV, or Opus, assembling losslessly from "
            "the audio cache when every batch is complete and cached."
        ),
        epilog=_epilog(config_path),
        formatter_class=Help,
    )
    export_parser.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, a unique prefix of its random part, or a path [latest]",
    )
    export_parser.add_argument(
        "--format",
        dest="export_format",
        choices=export_mod.EXPORT_FORMATS,
        default=None,
        help=f"output audio format [project setting, else {export_mod.DEFAULT_FORMAT}]",
    )
    export_parser.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help="output file path or directory [./<reading-title-slug>-<take-id-tail>.<ext>]",
    )
    export_parser.add_argument(
        "--stems",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="write sample-aligned per-speaker stems beside the output file [project setting, else off]",
    )
    export_parser.add_argument(
        "--subtitles",
        choices=(*subtitles_mod.SUBTITLE_FORMATS, "none"),
        default=None,
        help="write subtitles beside the output file [project setting, else none]",
    )
    export_parser.add_argument(
        "--bitrate",
        type=int,
        default=None,
        metavar="KBPS",
        help=(
            "Opus bitrate in kbps when encoding Opus "
            f"[{settings['library']['opus_bitrate']}]"
        ),
    )
    export_parser.add_argument(
        "--loudness",
        default=None,
        metavar="PRESET|LUFS",
        help=(
            "programme-wide loudness target: streaming/video (-14), podcast (-16), "
            "broadcast (-23), LUFS in [-36, -5], or off "
            "[project setting, else off]"
        ),
    )
    export_parser.add_argument(
        "--true-peak",
        type=float,
        default=None,
        metavar="DBTP",
        help=(
            "true-peak ceiling in dBTP in [-6, 0] when --loudness is set "
            f"[{export_mod.DEFAULT_TRUE_PEAK_DBTP:g}]"
        ),
    )
    export_parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        metavar="HZ",
        help="output sample rate in Hz (for example 48000, 44100, 24000, or 16000)",
    )
    export_parser.add_argument(
        "--bit-depth",
        type=int,
        default=None,
        metavar="BITS",
        help="output PCM bit depth for WAV or FLAC (16 or 24)",
    )
    export_parser.add_argument(
        "--trim-silence",
        action="store_true",
        default=False,
        help="trim leading and trailing silence using shared master bounds",
    )
    export_parser.add_argument(
        "--pad-ms",
        type=float,
        default=0.0,
        metavar="MS",
        help="head and tail padding in ms retained when trimming silence [0]",
    )
    export_parser.add_argument(
        "--fade-ms",
        type=float,
        default=None,
        metavar="MS",
        help=(
            "raised-cosine micro-fade in ms at trimmed edges "
            f"[{export_mod.DEFAULT_TRIM_FADE_MS:g} with --trim-silence, 0 otherwise]"
        ),
    )
    export_parser.add_argument(
        "--chapters",
        action="store_true",
        default=False,
        help="embed section chapters in FLAC/Opus output and write a fari.chapters/1 JSON sidecar",
    )
    export_parser.add_argument(
        "--chapters-out",
        default=None,
        metavar="PATH",
        help="write the fari.chapters/1 marker sidecar to PATH",
    )
    export_parser.add_argument(
        "--split",
        choices=export_mod.SPLIT_MODES,
        default=None,
        help="write one mastered clip per section or line with a fari.clips/1 manifest",
    )
    export_parser.add_argument(
        "--strict-cuts",
        action="store_true",
        default=False,
        help="fail instead of warning when --split lines encounters unaligned estimated packed segments",
    )
    export_parser.add_argument(
        "--embed-provenance",
        action="store_true",
        default=False,
        help="embed AI disclosure and provenance tags into exported audio metadata",
    )
    export_parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="overwrite an existing output file or stems directory",
    )
    export_parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit export result in a fari.result/1 envelope",
    )
    export_parser.set_defaults(handler=export_cmd, **_speech_defaults())

    fit_parser = subcommands.add_parser(
        "fit",
        help="fit take or line durations using post-processing audio time-stretching",
        description=(
            "Fit a retained take or individual script lines to target durations via "
            "pitch-preserving ffmpeg rubberband (when available) or chained atempo. "
            "Synthesis model speed parameters are never changed."
        ),
        formatter_class=Help,
    )
    fit_parser.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, a unique prefix of its random part, or a path [latest]",
    )
    fit_mode = fit_parser.add_mutually_exclusive_group(required=True)
    fit_mode.add_argument(
        "--target",
        type=float,
        default=None,
        metavar="SEC",
        help="fit the entire take to SEC seconds",
    )
    fit_mode.add_argument(
        "--targets",
        default=None,
        metavar="FILE",
        help="JSON file mapping line_id, alias, or segment_id to target seconds",
    )
    fit_mode.add_argument(
        "--from-script",
        action="store_true",
        default=False,
        help="read per-line target_seconds from script.json",
    )
    fit_parser.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help="output file path or directory",
    )
    fit_parser.add_argument(
        "--format",
        dest="fit_format",
        choices=duration_mod.VALID_FORMATS,
        default=None,
        help="output audio format (inferred from --out extension, else wav)",
    )
    fit_parser.add_argument(
        "--split",
        choices=("lines",),
        default=None,
        help="write one fitted clip per line alongside the assembled output",
    )
    fit_parser.add_argument(
        "--engine",
        choices=duration_mod.VALID_ENGINES,
        default="auto",
        help="time-stretch engine [auto]",
    )
    fit_parser.add_argument(
        "--min-ratio",
        type=float,
        default=duration_mod.DEFAULT_MIN_RATIO,
        metavar="R",
        help=f"minimum allowed tempo ratio (slowdown bound) [{duration_mod.DEFAULT_MIN_RATIO}]",
    )
    fit_parser.add_argument(
        "--max-ratio",
        type=float,
        default=duration_mod.DEFAULT_MAX_RATIO,
        metavar="R",
        help=f"maximum allowed tempo ratio (speedup bound) [{duration_mod.DEFAULT_MAX_RATIO}]",
    )
    fit_parser.add_argument(
        "--tolerance-ms",
        type=float,
        default=duration_mod.DEFAULT_TOLERANCE_MS,
        metavar="MS",
        help=f"skip stretching when within MS of target [{duration_mod.DEFAULT_TOLERANCE_MS:g}]",
    )
    fit_parser.add_argument(
        "--misfit",
        choices=duration_mod.VALID_MISFIT_MODES,
        default="clamp",
        help="action when required ratio exceeds bounds [clamp]",
    )
    fit_parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="fail with invalid_request if any span falls outside ratio bounds",
    )
    fit_parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="overwrite an existing output file or clips directory",
    )
    fit_parser.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    fit_parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit fari.fit/1 result in a fari.result/1 envelope",
    )
    fit_parser.set_defaults(handler=fit_cmd, **_speech_defaults())

    dub_parser = subcommands.add_parser(
        "dub",
        help="submit, inspect, download, and delete provider dubbing jobs",
        description="Expose ElevenLabs /v1/dubbing jobs with policy checks and local job records.",
        formatter_class=Help,
    )
    dub_sub = dub_parser.add_subparsers(dest="dub_action", required=True)

    d_create = dub_sub.add_parser(
        "create",
        help="submit a new dubbing job from a media file or URL",
        formatter_class=Help,
    )
    d_create.add_argument("file", nargs="?", default=None, metavar="FILE", help="local media file to dub")
    d_create.add_argument("--url", default=None, metavar="URL", help="source media URL to dub")
    d_create.add_argument("--target-lang", required=True, metavar="CODE", help="target language code")
    d_create.add_argument("--source-lang", default=None, metavar="CODE", help="source language code")
    d_create.add_argument("--speakers", type=int, default=0, metavar="N", help="speaker count hint (0=auto) [0]")
    d_create.add_argument("--watermark", action="store_true", default=False, help="request provider watermark")
    d_create.add_argument("--start-time", type=int, default=None, metavar="SEC", help="clip start time in seconds")
    d_create.add_argument("--end-time", type=int, default=None, metavar="SEC", help="clip end time in seconds")
    d_create.add_argument("--highest-resolution", action="store_true", default=False, help="use highest source resolution")
    d_create.add_argument("--drop-background", action="store_true", default=False, help="drop background audio")
    d_create.add_argument("--name", default=None, metavar="NAME", help="optional job label")
    d_create.add_argument("--wait", action="store_true", default=False, help="poll until dubbed or failed")
    d_create.add_argument("--poll-interval", type=float, default=2.0, metavar="SEC", help="poll interval seconds [2]")
    d_create.add_argument("--timeout", type=float, default=300.0, metavar="SEC", help="poll timeout seconds [300]")
    d_create.add_argument("--out", default=None, metavar="PATH", help="download dubbed audio to PATH when --wait finishes")
    d_create.add_argument("--transcript", choices=dubbing_mod.VALID_TRANSCRIPT_FORMATS, default=None, help="also download transcript (srt or webvtt)")
    d_create.add_argument("--force", action="store_true", default=False, help="overwrite existing downloaded files")
    d_create.add_argument("--route", default=None, metavar="ROUTE", help="elevenlabs route id")
    d_create.add_argument("--zdr", dest="zdr", action="store_true", default=None, help="require zero data retention")
    d_create.add_argument("--no-zdr", dest="zdr", action="store_false", help="allow retained provider storage")
    d_create.add_argument("--allow-training", action="store_true", default=False, help="permit training-allowed key tier")
    d_create.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    d_create.add_argument("--json", action="store_true", default=False, help="emit fari.dub/1 record in a fari.result/1 envelope")
    d_create.set_defaults(handler=dub_cmd, **_speech_defaults())

    d_status = dub_sub.add_parser("status", help="check dubbing job status", formatter_class=Help)
    d_status.add_argument("dubbing_id", metavar="DUBBING_ID", help="provider dubbing job ID")
    d_status.add_argument("--route", default=None, metavar="ROUTE", help="elevenlabs route id")
    d_status.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    d_status.add_argument("--json", action="store_true", default=False, help="emit status in a fari.result/1 envelope")
    d_status.set_defaults(handler=dub_cmd, **_speech_defaults())

    d_download = dub_sub.add_parser("download", help="download dubbed audio and optional transcript", formatter_class=Help)
    d_download.add_argument("dubbing_id", metavar="DUBBING_ID", help="provider dubbing job ID")
    d_download.add_argument("--lang", required=True, metavar="CODE", help="target language code to download")
    d_download.add_argument("--out", default=None, metavar="PATH", help="output audio file path or directory")
    d_download.add_argument("--transcript", choices=dubbing_mod.VALID_TRANSCRIPT_FORMATS, default=None, help="also download transcript (srt or webvtt)")
    d_download.add_argument("--force", action="store_true", default=False, help="overwrite existing downloaded files")
    d_download.add_argument("--route", default=None, metavar="ROUTE", help="elevenlabs route id")
    d_download.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    d_download.add_argument("--json", action="store_true", default=False, help="emit download result in a fari.result/1 envelope")
    d_download.set_defaults(handler=dub_cmd, **_speech_defaults())

    d_delete = dub_sub.add_parser("delete", help="delete a dubbing job at the provider", formatter_class=Help)
    d_delete.add_argument("dubbing_id", metavar="DUBBING_ID", help="provider dubbing job ID")
    d_delete.add_argument("--route", default=None, metavar="ROUTE", help="elevenlabs route id")
    d_delete.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    d_delete.add_argument("--json", action="store_true", default=False, help="emit deletion result in a fari.result/1 envelope")
    d_delete.set_defaults(handler=dub_cmd, **_speech_defaults())

    timing_parser = subcommands.add_parser(
        "timing",
        help="compute or inspect durable word and point-cue timings for a take",
        description=(
            "Compute or inspect per-take fari.timing/1 word and cue timings "
            "(timing.jsonl) using provider alignment, espeak-ng DTW, pause "
            "detection, or character-proportional fallback."
        ),
        epilog=_epilog(config_path),
        formatter_class=Help,
    )
    timing_parser.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, a unique prefix of its random part, or a path [latest]",
    )
    timing_parser.add_argument(
        "--recompute",
        action="store_true",
        default=False,
        help="recompute timings even if timing.jsonl already exists",
    )
    timing_parser.add_argument(
        "--method",
        choices=timing_mod.TIMING_METHODS,
        default="auto",
        help="alignment method [auto]",
    )
    timing_parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit timing summary and cues in a fari.result/1 envelope",
    )
    timing_parser.set_defaults(handler=timing_cmd, **_speech_defaults())

    lipsync_parser = subcommands.add_parser(
        "lipsync",
        help="derive per-line phoneme and viseme lip-sync data for a take",
        description=(
            "Derive fari.lipsync/1 IPA phoneme and Rhubarb / Preston Blair "
            "9-shape viseme timings (A..H, X) from a take's fari.timing/1 cues "
            "and espeak-ng G2P."
        ),
        epilog=_epilog(config_path),
        formatter_class=Help,
    )
    lipsync_parser.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, a unique prefix of its random part, or a path [latest]",
    )
    lipsync_parser.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help="output JSON file path or directory (writes lipsync.json inside a directory); omit for stdout",
    )
    lipsync_parser.add_argument(
        "--viseme-set",
        choices=lipsync_mod.VISEME_SETS,
        default=lipsync_mod.DEFAULT_VISEME_SET,
        help=f"target viseme naming set [{lipsync_mod.DEFAULT_VISEME_SET}]",
    )
    lipsync_parser.add_argument(
        "--fps",
        type=float,
        default=None,
        metavar="FPS",
        help="quantize mouth-cue boundaries to frame ticks at FPS",
    )
    lipsync_parser.add_argument(
        "--min-rest-ms",
        type=float,
        default=lipsync_mod.DEFAULT_MIN_REST_MS,
        metavar="MS",
        help=f"minimum silence gap in milliseconds for explicit X rest cues [{lipsync_mod.DEFAULT_MIN_REST_MS:g}]",
    )
    lipsync_parser.add_argument(
        "--recompute-timing",
        action="store_true",
        default=False,
        help="recompute timing.jsonl even if it already exists",
    )
    lipsync_parser.add_argument(
        "--timing-method",
        choices=timing_mod.TIMING_METHODS,
        default="auto",
        help="alignment method when computing timing.jsonl [auto]",
    )
    lipsync_parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="overwrite an existing output file",
    )
    lipsync_parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit lip-sync payload in a fari.result/1 envelope",
    )
    lipsync_parser.set_defaults(handler=lipsync_cmd, **_speech_defaults())

    subtitles_parser = subcommands.add_parser(
        "subtitles",
        help="export SRT, WebVTT, ASS, or JSON subtitles from take timings",
        description=(
            "Export subtitles for a retained take from timing.jsonl (computing "
            "timings automatically when missing). Phrase style is the default; "
            "word and karaoke styles are also supported."
        ),
        epilog=_epilog(config_path),
        formatter_class=Help,
    )
    subtitles_parser.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, a unique prefix of its random part, or a path [latest]",
    )
    subtitles_parser.add_argument(
        "--format",
        dest="subtitle_format",
        choices=subtitles_mod.SUBTITLE_FORMATS,
        default=None,
        help="output format (inferred from --out extension when omitted) [srt]",
    )
    subtitles_parser.add_argument(
        "--style",
        dest="subtitle_style",
        choices=subtitles_mod.SUBTITLE_STYLES,
        default=subtitles_mod.DEFAULT_STYLE,
        help=f"subtitle cue style [{subtitles_mod.DEFAULT_STYLE}]",
    )
    subtitles_parser.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help="output file path, directory, or '-' for stdout [stdout]",
    )
    subtitles_parser.add_argument(
        "--max-chars",
        type=int,
        default=subtitles_mod.DEFAULT_MAX_CHARS,
        metavar="N",
        help=f"maximum characters per line [{subtitles_mod.DEFAULT_MAX_CHARS}]",
    )
    subtitles_parser.add_argument(
        "--max-lines",
        type=int,
        default=subtitles_mod.DEFAULT_MAX_LINES,
        metavar="N",
        help=f"maximum lines per cue [{subtitles_mod.DEFAULT_MAX_LINES}]",
    )
    subtitles_parser.add_argument(
        "--min-duration",
        type=float,
        default=subtitles_mod.DEFAULT_MIN_DURATION,
        metavar="SEC",
        help=f"minimum cue duration in seconds [{subtitles_mod.DEFAULT_MIN_DURATION}]",
    )
    subtitles_parser.add_argument(
        "--max-duration",
        type=float,
        default=subtitles_mod.DEFAULT_MAX_DURATION,
        metavar="SEC",
        help=f"maximum phrase cue duration in seconds [{subtitles_mod.DEFAULT_MAX_DURATION}]",
    )
    subtitles_parser.add_argument(
        "--min-gap",
        type=float,
        default=subtitles_mod.DEFAULT_MIN_GAP,
        metavar="SEC",
        help=f"minimum gap between adjacent cues in seconds [{subtitles_mod.DEFAULT_MIN_GAP}]",
    )
    subtitles_parser.add_argument(
        "--words-per-cue",
        type=int,
        default=subtitles_mod.DEFAULT_WORDS_PER_CUE,
        metavar="N",
        help=f"words per cue in word style [{subtitles_mod.DEFAULT_WORDS_PER_CUE}]",
    )
    subtitles_parser.add_argument(
        "--speakers",
        action="store_true",
        default=False,
        help="include speaker labels (omitting 'narrator')",
    )
    subtitles_parser.add_argument(
        "--include-cues",
        action="store_true",
        default=False,
        help="include non-pause SDH cues such as [laugh] and [sigh]",
    )
    subtitles_parser.add_argument(
        "--fps",
        default=None,
        metavar="FPS",
        help="quantize cue boundaries to video frame rate (e.g. 24, 23.976, 30000/1001, 30, 60)",
    )
    subtitles_parser.add_argument(
        "--recompute-timing",
        action="store_true",
        default=False,
        help="recompute timing.jsonl even if it already exists",
    )
    subtitles_parser.add_argument(
        "--timing-method",
        choices=timing_mod.TIMING_METHODS,
        default="auto",
        help="alignment method when computing timings [auto]",
    )
    subtitles_parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="overwrite an existing --out file",
    )
    subtitles_parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit subtitle export result in a fari.result/1 envelope",
    )
    subtitles_parser.set_defaults(handler=subtitles_cmd, **_speech_defaults())

    cast_parser = subcommands.add_parser(
        "cast",
        help="manage project cast.toml voice pins, accents, and browse route voices",
        description=(
            "List, set, or unset speaker voice pins, accents, styles, and routes "
            "in project-level cast.toml, or browse the active route's voice roster."
        ),
        formatter_class=Help,
    )
    cast_sub = cast_parser.add_subparsers(dest="cast_action", required=True)

    cast_list = cast_sub.add_parser(
        "list",
        help="show project cast.toml and effective merged cast pins",
        formatter_class=Help,
    )
    cast_list.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    cast_list.add_argument(
        "--evidence",
        action="store_true",
        help="show who speaks in the prepared chapters, sample lines, and proposed voices",
    )
    cast_list.add_argument("--json", action="store_true", help="emit cast entries as JSON")
    cast_list.set_defaults(handler=cast_cmd, **_speech_defaults())

    cast_audition = cast_sub.add_parser(
        "audition",
        help="hear one of a character's own lines in several voices before pinning one",
        formatter_class=Help,
    )
    cast_audition.add_argument("speaker", metavar="SPEAKER", help="character in a prepared chapter")
    cast_audition.add_argument(
        "--voice", action="append", default=[], metavar="VOICE", help="voice to try, repeatable [best matches]"
    )
    cast_audition.add_argument("--count", type=int, default=3, metavar="N", help="voices to try without --voice [3]")
    cast_audition.add_argument("--line", default="", metavar="LINE_REF", help="line_id or alias [a medium length line]")
    cast_audition.add_argument("--out-dir", default=None, metavar="DIR", help="WAV directory [<root>/auditions/<speaker>]")
    cast_audition.add_argument("--play", action="store_true", help="play each voice")
    cast_audition.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    cast_audition.add_argument("--json", action="store_true", help="emit audition files as JSON")
    cast_audition.set_defaults(handler=cast_cmd, **_speech_defaults())
    cast_audition.add_argument("--accent", dest="character_accent", default="", metavar="ACCENT", help="accent to try")
    cast_audition.add_argument("--route", default=None, metavar="ROUTE", help="speech route")
    cast_audition.add_argument("--max-cost", type=float, default=None, metavar="USD", help="spend ceiling")

    cast_set = cast_sub.add_parser(
        "set",
        help="atomically update a speaker in project cast.toml",
        formatter_class=Help,
    )
    cast_set.add_argument("speaker", metavar="SPEAKER", help="character or speaker name")
    cast_set.add_argument("--family", metavar="FAM", help="voice family (kokoro, gemini, openai, elevenlabs, openrouter-qwen3)")
    cast_set.add_argument("--voice", metavar="VOICE", help="voice id for --family")
    cast_set.add_argument("--accent", metavar="ACCENT", help="preferred accent for this speaker")
    cast_set.add_argument("--style", metavar="STYLE", help="default delivery style for this speaker")
    cast_set.add_argument("--route", metavar="ROUTE", help="default route for this speaker")
    cast_set.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    cast_set.add_argument("--json", action="store_true", help="emit updated entry as JSON")
    cast_set.set_defaults(handler=cast_cmd, **_speech_defaults())

    cast_unset = cast_sub.add_parser(
        "unset",
        help="remove a speaker or one family pin from project cast.toml",
        formatter_class=Help,
    )
    cast_unset.add_argument("speaker", metavar="SPEAKER", help="character or speaker name")
    cast_unset.add_argument("--family", metavar="FAM", help="remove only this voice family pin")
    cast_unset.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    cast_unset.add_argument("--json", action="store_true", help="emit removal status as JSON")
    cast_unset.set_defaults(handler=cast_cmd, **_speech_defaults())

    cast_voices = cast_sub.add_parser(
        "voices",
        help="list catalog voices with family, gender, language, and accent metadata",
        formatter_class=Help,
    )
    cast_voices.add_argument("--route", metavar="ROUTE", help="catalog route id")
    cast_voices.add_argument("--accent", metavar="ACCENT", help="filter voices by accent")
    cast_voices.add_argument("--json", action="store_true", help="emit voice catalog as JSON")
    cast_voices.set_defaults(handler=cast_cmd, **_speech_defaults())

    estimate_parser = subcommands.add_parser(
        "estimate",
        help="estimate duration, wall time, cost, and policy fit before rendering",
        description=(
            "Dry-run estimator returning fari.estimate/1 for inline text, a file, "
            "stdin (-), or an existing reading/take (--ref REF)."
        ),
        formatter_class=Help,
    )
    estimate_parser.add_argument("words", nargs="*", help="text to estimate")
    estimate_parser.add_argument("-i", "--input", default=None, metavar="FILE", help="input text file, or - for stdin")
    estimate_parser.add_argument("--ref", default=None, metavar="REF", help="existing take or reading reference")
    estimate_parser.add_argument("--route", default=None, metavar="ROUTE", help="synthesis route to estimate")
    estimate_parser.add_argument(
        "--prep",
        dest="prep_backend",
        type=prep.resolve_backend,
        choices=prep.BACKENDS,
        default=None,
        metavar="BACKEND",
        help="preparation backend override (or none)",
    )
    estimate_parser.add_argument("--steer", default=None, metavar="TEXT", help="instruction for the reading; a change to the text adds one preparation call")
    estimate_parser.add_argument("--max-cost", type=float, default=None, metavar="USD", help="budget ceiling override")
    estimate_parser.add_argument("--zdr", action=argparse.BooleanOptionalAction, default=None, help="require zero data retention")
    estimate_parser.add_argument("--batch", action="store_true", default=False, help="estimate using batch pricing")
    estimate_parser.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    estimate_parser.add_argument("--json", action="store_true", help="emit fari.estimate/1 envelope as JSON")
    estimate_parser.set_defaults(handler=estimate_cmd, **_speech_defaults())

    prov_parser = subcommands.add_parser(
        "provenance",
        help="inspect or write a take's fari.provenance/1 record",
        description=(
            "Build, display, or write provenance.json for a take, including AI "
            "disclosure, routes used, privacy claims, usage rights, and timing sources."
        ),
        formatter_class=Help,
    )
    prov_parser.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, prefix, or path [latest]",
    )
    prov_parser.add_argument("--write", action="store_true", default=False, help="write provenance.json into the take directory")
    prov_parser.add_argument("--include-text", action="store_true", default=False, help="include source text inside source summary")
    prov_parser.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    prov_parser.add_argument("--json", action="store_true", help="emit fari.provenance/1 envelope as JSON")
    prov_parser.set_defaults(handler=provenance_cmd, **_speech_defaults())

    handoff_parser = subcommands.add_parser(
        "handoff",
        help="export a self-contained fari.manifest/1 handoff bundle for a take",
        description=(
            "Export a mastered audio file, optional stems, per-line or per-section clips, "
            "chapters, word timings, subtitles, lip-sync cues, and provenance with one "
            "atomic fari.manifest/1 manifest.json."
        ),
        epilog=_epilog(config_path),
        formatter_class=Help,
    )
    handoff_parser.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, a unique prefix of its random part, or a path [latest]",
    )
    handoff_parser.add_argument(
        "--out",
        default=None,
        metavar="DIR",
        help="output bundle directory [./<take_id>-handoff]",
    )
    handoff_parser.add_argument(
        "--format",
        dest="handoff_format",
        choices=export_mod.EXPORT_FORMATS,
        default=manifest_mod.DEFAULT_FORMAT,
        help=f"master and clip audio format [{manifest_mod.DEFAULT_FORMAT}]",
    )
    handoff_parser.add_argument(
        "--bitrate",
        type=int,
        default=None,
        metavar="KBPS",
        help=(
            "Opus bitrate in kbps when encoding Opus "
            f"[{settings['library']['opus_bitrate']}]"
        ),
    )
    handoff_parser.add_argument(
        "--stems",
        action="store_true",
        default=False,
        help="include sample-aligned per-speaker stems under stems/",
    )
    handoff_parser.add_argument(
        "--split",
        choices=manifest_mod.SPLIT_CHOICES,
        default=None,
        help="split clips into lines/ or sections/, or none [lines when timeline exists]",
    )
    handoff_parser.add_argument(
        "--strict-cuts",
        action="store_true",
        default=False,
        help="fail instead of warning when line splitting hits unaligned estimated packed segments",
    )
    handoff_parser.add_argument(
        "--chapters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include chapters.json and embed chapters in FLAC/Opus masters when sections exist [on]",
    )
    handoff_parser.add_argument(
        "--subtitles",
        default=None,
        metavar="FORMATS",
        help="comma-separated subtitle formats from srt,vtt,ass,json or 'none' [srt]",
    )
    handoff_parser.add_argument(
        "--subtitle-style",
        choices=subtitles_mod.SUBTITLE_STYLES,
        default=subtitles_mod.DEFAULT_STYLE,
        help=f"subtitle cue style [{subtitles_mod.DEFAULT_STYLE}]",
    )
    handoff_parser.add_argument(
        "--speakers",
        action="store_true",
        default=False,
        help="label non-narrator speakers in generated subtitles",
    )
    handoff_parser.add_argument(
        "--include-cues",
        action="store_true",
        default=False,
        help="include non-pause SDH cues such as [laugh] in generated subtitles",
    )
    handoff_parser.add_argument(
        "--lipsync",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="include fari.lipsync/1 output as lipsync.json [off]",
    )
    handoff_parser.add_argument(
        "--viseme-set",
        choices=lipsync_mod.VISEME_SETS,
        default=lipsync_mod.DEFAULT_VISEME_SET,
        help=f"viseme naming set when --lipsync is enabled [{lipsync_mod.DEFAULT_VISEME_SET}]",
    )
    handoff_parser.add_argument(
        "--timing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include fari.timing/1 copy as timing.json [on]",
    )
    handoff_parser.add_argument(
        "--recompute-timing",
        action="store_true",
        default=False,
        help="recompute timing.jsonl even if it already exists",
    )
    handoff_parser.add_argument(
        "--timing-method",
        choices=timing_mod.TIMING_METHODS,
        default="auto",
        help="alignment method when computing timing.jsonl [auto]",
    )
    handoff_parser.add_argument(
        "--loudness",
        default=None,
        metavar="PRESET|LUFS",
        help="programme-wide loudness target: streaming/video (-14), podcast (-16), broadcast (-23), or LUFS",
    )
    handoff_parser.add_argument(
        "--true-peak",
        type=float,
        default=None,
        metavar="DBTP",
        help=f"true-peak ceiling in dBTP when --loudness is set [{export_mod.DEFAULT_TRUE_PEAK_DBTP:g}]",
    )
    handoff_parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        metavar="HZ",
        help="output sample rate in Hz (for example 48000, 44100, 24000, or 16000)",
    )
    handoff_parser.add_argument(
        "--bit-depth",
        type=int,
        default=None,
        metavar="BITS",
        help="output PCM bit depth for WAV or FLAC (16 or 24)",
    )
    handoff_parser.add_argument(
        "--trim-silence",
        action="store_true",
        default=False,
        help="trim leading and trailing silence using shared master bounds",
    )
    handoff_parser.add_argument(
        "--pad-ms",
        type=float,
        default=0.0,
        metavar="MS",
        help="head and tail padding in ms retained when trimming silence [0]",
    )
    handoff_parser.add_argument(
        "--fade-ms",
        type=float,
        default=None,
        metavar="MS",
        help=(
            "raised-cosine micro-fade in ms at trimmed edges "
            f"[{export_mod.DEFAULT_TRIM_FADE_MS:g} with --trim-silence, 0 otherwise]"
        ),
    )
    handoff_parser.add_argument(
        "--fps",
        default=None,
        metavar="FPS",
        help="quantize subtitle and lip-sync cues to FPS (integer, decimal, or N/D fraction)",
    )
    handoff_parser.add_argument(
        "--embed-provenance",
        action="store_true",
        default=False,
        help="embed AI disclosure and provenance tags into exported audio metadata",
    )
    handoff_parser.add_argument(
        "--include-text",
        action="store_true",
        default=False,
        help="include source text inside manifest provenance.source",
    )
    handoff_parser.add_argument(
        "--manifest-only",
        action="store_true",
        default=False,
        help="build manifest.json without exporting audio, clips, stems, subtitles, or lip-sync files",
    )
    handoff_parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="overwrite existing files or directories inside the handoff bundle",
    )
    handoff_parser.add_argument(
        "--root",
        dest="root",
        default=argparse.SUPPRESS,
        metavar="DIR",
        help="project root directory",
    )
    handoff_parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit fari.manifest/1 payload inside a fari.result/1 envelope",
    )
    handoff_parser.set_defaults(handler=handoff_cmd, **_speech_defaults())

    script_parser = subcommands.add_parser(
        "script",
        help="inspect, edit, and re-render versioned reading scripts",
        description=(
            "Show, edit, and re-render a reading's performance script using the "
            "plain-text fari-script/1 format."
        ),
        formatter_class=Help,
    )
    script_sub = script_parser.add_subparsers(dest="script_action", required=True)

    s_show = script_sub.add_parser(
        "show",
        help="print the plain-text form of a reading's script",
        description="Print the fari-script/1 text of the reading's current script.",
        formatter_class=Help,
    )
    s_show.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, a unique prefix of its random part, or a path [latest]",
    )
    s_show.add_argument(
        "--script",
        default=None,
        metavar="SCRIPT_ID",
        help="select a specific script version from the reading",
    )
    s_show.add_argument("--json", action="store_true", help="emit script text in a fari.result/1 envelope")
    s_show.set_defaults(handler=script_show_cmd, **_speech_defaults())

    s_edit = script_sub.add_parser(
        "edit",
        help="edit a reading's script in $VISUAL/$EDITOR and save a new version",
        description=(
            "Open a reading's script in $VISUAL (else $EDITOR, else vi) and save "
            "changes as a new immutable script version."
        ),
        epilog=_epilog(config_path),
        formatter_class=Help,
    )
    s_edit.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, a unique prefix of its random part, or a path [latest]",
    )
    s_edit.add_argument(
        "--script",
        default=None,
        metavar="SCRIPT_ID",
        help="select a specific script version to edit",
    )
    s_edit.add_argument(
        "--render",
        action="store_true",
        help="render the new script version into a new take immediately after saving",
    )
    s_edit.add_argument(
        "--no-pack",
        dest="no_pack",
        action="store_true",
        default=None,
        help="disable multi-speaker batch packing when rendering",
    )
    s_edit.add_argument("--json", action="store_true", help="emit one fari.result/1 JSON envelope")
    s_edit.add_argument("--status-fd", type=int, default=None, help=argparse.SUPPRESS)
    s_edit.add_argument("--pcm-fd", type=int, default=None, help=argparse.SUPPRESS)
    s_edit.add_argument("--surface", choices=("cli", "overlay", "region"), default=None, help=argparse.SUPPRESS)
    add_speech_options(s_edit, settings)
    s_edit.set_defaults(handler=script_edit_cmd)

    s_render = script_sub.add_parser(
        "render",
        help="render a reading's script into a new take without running prep",
        description=(
            "Create a new take in the same reading from a script version, reusing "
            "cached audio for unchanged groups."
        ),
        epilog=_epilog(config_path),
        formatter_class=Help,
    )
    s_render.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, a unique prefix of its random part, or a path [latest]",
    )
    s_render.add_argument(
        "--script",
        default=None,
        metavar="SCRIPT_ID",
        help="select a specific script version from the reading [newest]",
    )
    s_render.add_argument(
        "--no-pack",
        dest="no_pack",
        action="store_true",
        default=None,
        help="disable multi-speaker batch packing so every segment gets exact synthesis boundaries",
    )
    s_render.add_argument("--json", action="store_true", help="emit one fari.result/1 JSON envelope")
    s_render.add_argument("--status-fd", type=int, default=None, help=argparse.SUPPRESS)
    s_render.add_argument("--pcm-fd", type=int, default=None, help=argparse.SUPPRESS)
    s_render.add_argument("--surface", choices=("cli", "overlay", "region"), default=None, help=argparse.SUPPRESS)
    add_speech_options(s_render, settings)
    s_render.set_defaults(handler=script_render_cmd)

    s_vary = script_sub.add_parser(
        "vary",
        help="generate alternate cached variations for a single script line",
        description="Synthesize N alternate variations for one line by line_id, alias, or segment_id.",
        formatter_class=Help,
    )
    s_vary.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, a unique prefix of its random part, or a path [latest]",
    )
    s_vary.add_argument(
        "--script",
        default=None,
        metavar="SCRIPT_ID",
        help="select a specific script version from the reading [newest]",
    )
    s_vary.add_argument(
        "--line",
        required=True,
        metavar="LINE_REF",
        help="target line_id, alias, or segment_id",
    )
    s_vary.add_argument(
        "--count",
        type=int,
        default=2,
        metavar="N",
        help="number of new variations to generate [2]",
    )
    s_vary.add_argument(
        "--out-dir",
        default=None,
        metavar="DIR",
        help="optional directory to export preview WAV files for each variation",
    )
    s_vary.add_argument(
        "--play",
        action="store_true",
        default=False,
        help="play each generated variation immediately",
    )
    s_vary.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    s_vary.add_argument("--json", action="store_true", help="emit fari.variations/1 in a fari.result/1 envelope")
    add_speech_options(s_vary, settings)
    s_vary.set_defaults(handler=script_vary_cmd)

    s_pick = script_sub.add_parser(
        "pick",
        help="record the chosen variation for a single script line",
        description="Select variant 0 (original) or a recorded variation N for one script line.",
        formatter_class=Help,
    )
    s_pick.add_argument(
        "ref",
        nargs="?",
        default="latest",
        metavar="REF",
        help="latest, a reading or take TypeID, a unique prefix of its random part, or a path [latest]",
    )
    s_pick.add_argument(
        "--script",
        default=None,
        metavar="SCRIPT_ID",
        help="select a specific script version from the reading [newest]",
    )
    s_pick.add_argument(
        "--line",
        required=True,
        metavar="LINE_REF",
        help="target line_id, alias, or segment_id",
    )
    s_pick.add_argument(
        "--variant",
        type=int,
        required=True,
        metavar="N",
        help="variation number to pick (0 for original take)",
    )
    s_pick.add_argument(
        "--render",
        action="store_true",
        default=False,
        help="re-render a new take immediately after recording the pick",
    )
    s_pick.add_argument(
        "--no-pack",
        dest="no_pack",
        action="store_true",
        default=None,
        help="disable multi-speaker batch packing when --render is used",
    )
    s_pick.add_argument("--root", dest="root", default=argparse.SUPPRESS, metavar="DIR", help="project root directory")
    s_pick.add_argument("--json", action="store_true", help="emit pick result in a fari.result/1 envelope")
    add_speech_options(s_pick, settings)
    s_pick.set_defaults(handler=script_pick_cmd)

    receipts = subcommands.add_parser(
        "usage",
        help="summarize recorded synthesis and preparation usage receipts",
        description=(
            "Summarize content-free usage receipts from the standalone ledger, "
            "including ephemeral and embedded runs."
        ),
        formatter_class=Help,
    )
    receipts.add_argument("--json", action="store_true", help="emit usage summary as JSON")
    receipts.set_defaults(handler=usage_cmd, **_speech_defaults())

    logs_parser = subcommands.add_parser(
        "logs",
        help="inspect recent content-free run telemetry",
        description=(
            "Print recent run telemetry from $XDG_STATE_HOME/fari/telemetry.jsonl, "
            "including preflight refusals and cloud errors."
        ),
        formatter_class=Help,
    )
    logs_parser.add_argument(
        "--since",
        metavar="DURATION",
        help="only show events within DURATION (e.g. 30m, 2h, 7d)",
    )
    logs_parser.add_argument(
        "--failures",
        action="store_true",
        help="only show refused, failed, or interrupted runs",
    )
    logs_parser.add_argument("--json", action="store_true", help="emit matching events as JSON")
    logs_parser.set_defaults(handler=logs_cmd, **_speech_defaults())

    models_parser = subcommands.add_parser(
        "models",
        help="list synthesis routes ranked by standard rate",
        formatter_class=Help,
    )
    models_parser.add_argument("--json", action="store_true", help="emit routes as JSON")
    models_parser.add_argument("--zdr", action="store_true", help="show only ZDR routes")
    models_parser.add_argument("--all", action="store_true", help="include fixture test routes")
    models_parser.add_argument("--tag", metavar="TAG", help="filter by subjective tag")
    models_parser.set_defaults(handler=models_cmd, **_speech_defaults())

    voices_parser = subcommands.add_parser(
        "voices",
        help="list voices for a route, preview one, or keep, avoid and allow one",
        description=(
            "List the voices of a route, preview one (preview <family> <voice>), save one as the "
            "family's own (keep VOICE), or decide whether it may be drawn (avoid VOICE, allow VOICE)."
        ),
        formatter_class=Help,
    )
    voices_parser.add_argument(
        "voice_args",
        nargs="*",
        metavar="ARG",
        help="'preview <family> <voice>', 'keep VOICE', 'avoid VOICE' or 'allow VOICE'",
    )
    voices_parser.add_argument("--route", metavar="ROUTE", help="catalog route id")
    voices_parser.add_argument(
        "--accent",
        dest="voice_accent",
        metavar="ACCENT",
        help="also list the voices that natively have this accent",
    )
    voices_parser.add_argument("--live", action="store_true", help="query live provider model metadata")
    voices_parser.add_argument("--no-play", action="store_true", help="synthesize preview without playing")
    voices_parser.add_argument("--zdr", action=argparse.BooleanOptionalAction, default=None, help="require zero data retention")
    voices_parser.add_argument("--max-cost", type=float, metavar="USD", help="maximum USD spend ceiling")
    voices_parser.add_argument("--allow-training", action="store_true", help="allow routes permitting provider training")
    voices_parser.add_argument("--public-preview", action="store_true", help="allow built-in preview line without strict privacy")
    voices_parser.add_argument("--json", action="store_true", help="emit voice metadata as JSON")
    voices_parser.set_defaults(handler=voices_cmd, **_speech_defaults())

    batch_parser = subcommands.add_parser(
        "batch",
        help="submit, inspect, fetch, resume, or cancel durable batch synthesis jobs",
        formatter_class=Help,
    )
    batch_sub = batch_parser.add_subparsers(dest="batch_action", required=True)

    b_submit = batch_sub.add_parser("submit", help="submit a durable batch synthesis job", formatter_class=Help)
    b_submit.add_argument("words", nargs="*", help="text to submit directly")
    b_submit.add_argument("-i", "--input", default="-", help="input file or '-' for stdin")
    b_submit.add_argument(
        "--ref", default=None, metavar="REF", help="submit the prepared script of a chapter or reading, line by line"
    )
    b_submit.add_argument("--script", default=None, metavar="SCRIPT_ID", help="script version with --ref [newest]")
    b_submit.add_argument("--source", default="batch", help="label for manifest source")
    b_submit.add_argument("--setup", help="named [setups.<name>] bundle")
    b_submit.add_argument("--route", help="batch-capable catalog route")
    b_submit.add_argument("--style", help="delivery style instruction")
    b_submit.add_argument("--gen-voice", help="voice name")
    b_submit.add_argument("--max-cost", type=float, help="maximum USD ceiling for this batch job")
    b_submit.add_argument(
        "--allow-batch-retention",
        action="store_true",
        help="acknowledge provider batch input retention (still requires training_claim == none)",
    )
    b_submit.add_argument(
        "--keep",
        choices=config.KEEP_LEVELS,
        metavar="LEVEL",
        help="retention level (batch jobs require everything)",
    )
    b_submit.add_argument("--opus-bitrate", type=int, help="Opus bitrate in kbps")
    b_submit.add_argument("--verify-hook", default="none", help="optional post-assembly verify stage hook")
    b_submit.add_argument("--json", action="store_true", help="emit job record as JSON")
    b_submit.set_defaults(handler=batch_submit_cmd, **_speech_defaults())

    b_status = batch_sub.add_parser("status", help="list batch jobs or inspect one job", formatter_class=Help)
    b_status.add_argument("job", nargs="?", help="job id, prefix, latest, or run directory")
    b_status.add_argument("--json", action="store_true", help="emit JSON")
    b_status.set_defaults(handler=batch_status_cmd, **_speech_defaults())

    b_fetch = batch_sub.add_parser("fetch", help="poll provider and assemble verified segments", formatter_class=Help)
    b_fetch.add_argument("job", nargs="?", default="latest", help="job id, prefix, latest, or run directory")
    b_fetch.add_argument("--json", action="store_true", help="emit JSON")
    b_fetch.set_defaults(handler=batch_fetch_cmd, **_speech_defaults())

    b_resume = batch_sub.add_parser("resume", help="resubmit only failed or expired segments", formatter_class=Help)
    b_resume.add_argument("job", nargs="?", default="latest", help="job id, prefix, latest, or run directory")
    b_resume.add_argument("--allow-batch-retention", action="store_true", help="acknowledge batch retention")
    b_resume.add_argument("--max-cost", type=float, help="override ceiling for remaining segments")
    b_resume.add_argument(
        "--realtime-fallback",
        action="store_true",
        help="explicitly reroute failed/expired segments to realtime synthesis",
    )
    b_resume.add_argument("--zdr", action=argparse.BooleanOptionalAction, default=None)
    b_resume.add_argument("--json", action="store_true", help="emit JSON")
    b_resume.set_defaults(handler=batch_resume_cmd, **_speech_defaults())

    b_cancel = batch_sub.add_parser("cancel", help="cancel an active batch job", formatter_class=Help)
    b_cancel.add_argument("job", nargs="?", default="latest", help="job id, prefix, latest, or run directory")
    b_cancel.add_argument("--json", action="store_true", help="emit JSON")
    b_cancel.set_defaults(handler=batch_cancel_cmd, **_speech_defaults())

    control_parser = subcommands.add_parser(
        "control",
        help="control the active playback session over IPC",
        formatter_class=Help,
    )
    control_parser.add_argument(
        "verb",
        choices=("pause", "resume", "toggle", "seek", "speed", "replay", "stop", "status"),
        help="playback control verb",
    )
    control_parser.add_argument("arg", nargs="?", help="optional verb argument (seconds for seek, rate for speed)")
    control_parser.add_argument("--json", action="store_true", help="emit JSON response")
    control_parser.set_defaults(handler=control_cmd, **_speech_defaults())

    region_parser = subcommands.add_parser(
        "region",
        help="capture screen text via rotulus/scrollshot, OCR strips, and read aloud",
        description="Read text from the screen aloud. Without an action, `read` is meant.",
        formatter_class=Help,
    )
    region_parser.implied_command = "read"
    region_sub = region_parser.add_subparsers(dest="region_action", required=True)
    for rname, rhelp in (
        ("read", "select a region and read it at once, or finish the active scroll capture"),
        ("single", "capture one selected region and speak its text"),
        ("scroll", "start a scrolling region capture, or finish the active one"),
        ("ingest", "ingest a rotulus/capture-1 JSON file or stdin (-) and speak its text"),
        ("open", "read a picture file (PNG or JPEG XL) in the overlay, like a capture"),
        ("status", "show active scrolling region capture"),
        ("cancel", "cancel active scrolling region capture"),
        ("reader", "show which text reader captures are read with"),
        ("doctor", "check region capture and OCR dependencies"),
    ):
        rp = region_sub.add_parser(rname, help=rhelp, formatter_class=Help)
        if rname == "ingest":
            rp.add_argument(
                "capture_source",
                metavar="CAPTURE_JSON",
                help="path to a rotulus/capture-1 JSON file, or - for stdin",
            )
            rp.add_argument("--json", action="store_true", help="emit one fari.result/1 JSON envelope")
        elif rname == "open":
            rp.add_argument("picture", metavar="FILE", help="path to the picture, which is copied at once")
            rp.add_argument("--json", action="store_true", help="emit one fari.result/1 JSON envelope")
        elif rname == "reader":
            rp.add_argument("--json", action="store_true", help="emit one fari.result/1 JSON envelope")
        else:
            rp.add_argument("--geometry", help='logical Wayland region "X,Y WxH"')
        if rname in {"read", "scroll"}:
            rp.add_argument(
                "--to-text",
                action="store_true",
                help="print the recognized text in paragraphs instead of reading it, and keep no reading",
            )
        if rname == "read":
            rp.add_argument("--capture", metavar="ID", dest="held_capture", default=None, help=argparse.SUPPRESS)
        if rname == "scroll":
            rp.add_argument(
                "--replaces",
                metavar="READING_ID",
                help="earlier reading of the same region to set aside if the page still holds its text",
            )
        rp.add_argument("--ocr", choices=recognize.BACKENDS, help="what recognizes the text (default: region.ocr)")
        rp.add_argument("--reader", metavar="ID/VARIANT", help="rotulus text reader, as `rotulus text --providers` lists")
        rp.add_argument("--languages", metavar="TAGS", help="languages of the text, like en,pt")
        rp.add_argument("--language", help="Tesseract language, like eng+por")
        rp.add_argument("--psm", type=int, help="Tesseract page segmentation mode")
        rp.add_argument("--image-format", choices=("png", "jxl"), help="captured image format")
        rp.add_argument("--overlay", action=argparse.BooleanOptionalAction, default=None)
        rp.add_argument("--refuse-gaps", action="store_true", help="refuse capture if tracking gaps occurred")
        rp.add_argument("--route", dest="region_route", help="explicit synthesis route override for region")
        rp.add_argument(
            "--fallback-route",
            dest="fallback_route",
            metavar="ROUTE",
            help="optional cloud fallback route tried on availability failures before local Kokoro",
        )
        rp.add_argument(
            "--local-fallback",
            dest="local_fallback",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="fall back to local Kokoro on availability failures or mid-reading cost ceilings",
        )
        rp.add_argument(
            "--steer",
            dest="region_steer",
            metavar="TEXT",
            help="one instruction for this reading, as in fari speak --steer",
        )
        rp.add_argument(
            "--accent", dest="accent", metavar="ACCENT", help="accent for this reading (natural to clear)"
        )
        rp.add_argument(
            "--voice-variety",
            choices=config.VOICE_VARIETY_MODES,
            metavar="MODE",
            help="how this reading picks its voice, as in fari speak --voice-variety",
        )
        rp.add_argument(
            "--voice-gender",
            choices=config.VOICE_GENDERS,
            metavar="GENDER",
            help="gender of the voice for this reading (female or male)",
        )
        rp.add_argument("--setup", dest="region_setup", help="explicit named setup override for region")
        rp.add_argument(
            "--prep",
            dest="region_prep",
            type=prep.resolve_backend,
            choices=prep.BACKENDS,
            metavar="BACKEND",
            help="one-shot preparation backend override for region (e.g. none, gemini, groq)",
        )
        rp.add_argument(
            "--prep-model",
            dest="region_prep_model",
            metavar="NAME",
            help="model for the region preparation backend; unset uses its curated default",
        )
        rp.add_argument("--no-play", action="store_true", help="save audio without playing")
        rp.add_argument("--keep", choices=config.KEEP_LEVELS, metavar="LEVEL", help="retention level")
        rp.add_argument("--voice", dest="gen_voice", help="voice override")
        rp.add_argument("--speed", type=float, help="playback speed override")
        rp.add_argument(
            "--max-cost",
            type=float,
            default=None,
            metavar="USD",
            help="maximum USD spend ceiling including retry headroom",
        )
        rp.add_argument("--window", action=argparse.BooleanOptionalAction, default=None)
        rp.add_argument(
            "--allow-subscription-ocr",
            "--allow-subscription-prep",
            dest="allow_subscription_prep",
            action="store_true",
            help="allow subscription CLI OCR/prep (such as luna)",
        )
        if rname in {"read", "single", "scroll"}:
            rp.add_argument("--status-fd", type=int, default=None, help=argparse.SUPPRESS)
            rp.add_argument("--pcm-fd", type=int, default=None, help=argparse.SUPPRESS)
            rp.add_argument("--capture-ack-fd", type=int, default=None, help=argparse.SUPPRESS)
            rp.add_argument("--surface", choices=("cli", "overlay", "region"), default=None, help=argparse.SUPPRESS)
        rp.set_defaults(handler=region_cmd, **_speech_defaults())

    prep_parser = subcommands.add_parser(
        "prep",
        help="inspect text-preparation entries, OpenRouter ZDR providers, and provider pins",
        formatter_class=Help,
    )
    prep_sub = prep_parser.add_subparsers(dest="prep_action", required=True)
    p_entries = prep_sub.add_parser(
        "entries",
        help="list curated and custom preparation entries with availability, flags, and pins",
        formatter_class=Help,
    )
    p_entries.add_argument("--json", action="store_true", help="emit preparation entries as JSON")
    p_entries.set_defaults(handler=prep_cmd, **_speech_defaults())

    p_providers = prep_sub.add_parser(
        "providers",
        help="list ZDR-eligible OpenRouter endpoints sorted by estimated prep call time",
        formatter_class=Help,
    )
    p_providers.add_argument(
        "model",
        nargs="?",
        metavar="MODEL",
        help="OpenRouter model id (defaults to the selected entry's OpenRouter model)",
    )
    p_providers.add_argument("--json", action="store_true", help="emit endpoints as JSON")
    p_providers.set_defaults(handler=prep_cmd, **_speech_defaults())

    p_pin = prep_sub.add_parser(
        "pin",
        help="pin an OpenRouter preparation entry to one ZDR provider tag",
        formatter_class=Help,
    )
    p_pin.add_argument("entry_id", metavar="ENTRY_ID", help="OpenRouter entry id (e.g. openrouter:<model>)")
    p_pin.add_argument("tag", metavar="TAG", help="ZDR provider endpoint tag (e.g. modal/fast)")
    p_pin.add_argument("--json", action="store_true", help="emit pin details as JSON")
    p_pin.set_defaults(handler=prep_cmd, **_speech_defaults())

    p_unpin = prep_sub.add_parser(
        "unpin",
        help="remove an OpenRouter provider pin from a preparation entry",
        formatter_class=Help,
    )
    p_unpin.add_argument("entry_id", metavar="ENTRY_ID", help="OpenRouter entry id")
    p_unpin.add_argument("--json", action="store_true", help="emit unpin result as JSON")
    p_unpin.set_defaults(handler=prep_cmd, **_speech_defaults())

    keys_parser = subcommands.add_parser(
        "keys",
        help="manage runtime API key pointers and secret backends (keys.json)",
        formatter_class=Help,
    )
    keys_sub = keys_parser.add_subparsers(dest="keys_action", required=True)

    k_list = keys_sub.add_parser(
        "list",
        help="list all API providers with active source, short fingerprint, and tier",
        formatter_class=Help,
    )
    k_list.add_argument("--json", action="store_true", help="emit key state as JSON")
    k_list.set_defaults(handler=keys_cmd, **_speech_defaults())

    k_browse = keys_sub.add_parser(
        "browse",
        help="list safe entry names or IDs from a secret backend without returning secrets",
        formatter_class=Help,
    )
    k_browse.add_argument(
        "backend",
        choices=("pass", "rbw", "keyring"),
        help="secret backend to inspect",
    )
    k_browse.add_argument("--json", action="store_true", help="emit backend entries as JSON")
    k_browse.set_defaults(handler=keys_cmd, **_speech_defaults())

    k_set = keys_sub.add_parser(
        "set",
        help="bind a provider to keyring, pass, or rbw in keys.json",
        formatter_class=Help,
    )
    k_set.add_argument("provider", metavar="PROVIDER", help="provider name or auth host")
    k_src = k_set.add_mutually_exclusive_group(required=True)
    k_src.add_argument("--pass", dest="pass_entry", metavar="ENTRY", help="bind to pass:<ENTRY>")
    k_src.add_argument("--rbw", metavar="ID", help="bind to rbw:<ID>")
    k_src.add_argument("--keyring", action="store_true", help="store secret in desktop keyring")
    k_set.add_argument(
        "--stdin",
        action="store_true",
        help="read the API key for --keyring from stdin instead of prompting",
    )
    k_set.add_argument(
        "--tier",
        choices=credentials.VALID_KEY_TIERS,
        default=None,
        help="declare key tier (paid/zdr_enterprise auto-pins active fingerprint)",
    )
    k_set.add_argument("--json", action="store_true", help="emit updated key pointer as JSON")
    k_set.set_defaults(handler=keys_cmd, **_speech_defaults())

    k_unset = keys_sub.add_parser(
        "unset",
        help="remove a provider binding from keys.json",
        formatter_class=Help,
    )
    k_unset.add_argument("provider", metavar="PROVIDER", help="provider name or auth host")
    k_unset.add_argument(
        "--delete-keyring",
        action="store_true",
        help="also clear the stored secret from the desktop keyring",
    )
    k_unset.add_argument("--json", action="store_true", help="emit removal result as JSON")
    k_unset.set_defaults(handler=keys_cmd, **_speech_defaults())

    k_tier = keys_sub.add_parser(
        "tier",
        help="update a provider's tier in keys.json (auto-pinning fingerprint for paid tiers)",
        formatter_class=Help,
    )
    k_tier.add_argument("provider", metavar="PROVIDER", help="provider name or auth host")
    k_tier.add_argument(
        "tier",
        choices=credentials.VALID_KEY_TIERS,
        help="tier classification",
    )
    k_tier.add_argument("--json", action="store_true", help="emit updated tier as JSON")
    k_tier.set_defaults(handler=keys_cmd, **_speech_defaults())

    k_test = keys_sub.add_parser(
        "test",
        help="resolve a provider key and report source, short fingerprint, tier, and warnings",
        formatter_class=Help,
    )
    k_test.add_argument("provider", metavar="PROVIDER", help="provider name or auth host")
    k_test.add_argument("--json", action="store_true", help="emit test result as JSON")
    k_test.set_defaults(handler=keys_cmd, **_speech_defaults())

    settings_parser = subcommands.add_parser(
        "settings",
        help="open the overlay Settings card, or inspect and edit settings.toml",
        description=(
            "Run `fari settings` with no subcommand to open the overlay Settings card. "
            "Use `set`, `unset`, `show`, or `snapshot` to inspect or update "
            "$XDG_STATE_HOME/fari/settings.toml (or $FARI_SETTINGS) from the terminal."
        ),
        formatter_class=Help,
    )
    settings_parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit launch or IPC response as JSON",
    )
    settings_parser.set_defaults(handler=settings_cmd, **_speech_defaults())
    settings_sub = settings_parser.add_subparsers(dest="settings_action", required=False)

    s_set = settings_sub.add_parser("set", help="set one <section.key> override", formatter_class=Help)
    s_set.add_argument("key", metavar="SECTION.KEY", help="setting name (e.g. prep.backend)")
    s_set.add_argument("value", metavar="VALUE", help="value coerced to the setting's type")
    s_set.set_defaults(handler=settings_cmd, **_speech_defaults())

    s_unset = settings_sub.add_parser(
        "unset",
        help="remove one <section.key> override so config.toml or default shows through",
        formatter_class=Help,
    )
    s_unset.add_argument("key", metavar="SECTION.KEY", help="setting name to remove")
    s_unset.set_defaults(handler=settings_cmd, **_speech_defaults())

    s_show = settings_sub.add_parser("show", help="show raw settings.toml content", formatter_class=Help)
    s_show.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="emit raw settings as JSON")
    s_show.set_defaults(handler=settings_cmd, **_speech_defaults())

    s_snapshot = settings_sub.add_parser(
        "snapshot",
        help="print the JSON route and settings catalog snapshot for the overlay",
        formatter_class=Help,
    )
    s_snapshot.set_defaults(handler=settings_cmd, **_speech_defaults())

    config_parser = subcommands.add_parser(
        "config",
        help="inspect resolved configuration and layer origins",
        formatter_class=Help,
    )
    config_sub = config_parser.add_subparsers(dest="config_action", required=True)
    c_explain = config_sub.add_parser(
        "explain",
        help="show every effective setting with its origin layer and config-layer value",
        epilog=_epilog(config_path),
        formatter_class=Help,
    )
    c_explain.add_argument("--json", action="store_true", help="emit explanation as JSON")
    add_speech_options(c_explain, settings)
    c_explain.set_defaults(handler=config_cmd)

    cache_parser = subcommands.add_parser(
        "cache",
        help="inspect or clear the audio and preparation caches",
        description=(
            "Inspect cache paths, entry counts, sizes, and configured caps, or "
            "clear cached audio and preparation entries."
        ),
        formatter_class=Help,
    )
    cache_sub = cache_parser.add_subparsers(dest="cache_action", required=True)
    cache_info_p = cache_sub.add_parser(
        "info",
        help="report audio and prep cache paths, entries, bytes, and caps",
        formatter_class=Help,
    )
    cache_info_p.add_argument("--json", action="store_true", help="emit cache info as JSON")
    cache_info_p.set_defaults(handler=cache_cmd, **_speech_defaults())

    cache_clear_p = cache_sub.add_parser(
        "clear",
        help="delete cached entries (both audio and prep when neither flag is given)",
        formatter_class=Help,
    )
    cache_scope = cache_clear_p.add_mutually_exclusive_group()
    cache_scope.add_argument("--audio", action="store_true", help="clear only the audio cache")
    cache_scope.add_argument("--prep", action="store_true", help="clear only the prep cache")
    cache_clear_p.add_argument("--json", action="store_true", help="emit clear summary as JSON")
    cache_clear_p.set_defaults(handler=cache_cmd, **_speech_defaults())

    sfx_parser = subcommands.add_parser(
        "sfx",
        help="generate one sound effect through ElevenLabs sound-generation",
        description=(
            "Generate a single sound effect via ElevenLabs /v1/sound-generation. "
            "Requires a configured ElevenLabs key declaring the 'sfx' capability."
        ),
        formatter_class=Help,
    )
    sfx_parser.add_argument("prompt", nargs="+", metavar="PROMPT", help="text description of the sound effect")
    sfx_parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        metavar="N",
        help="target duration in seconds (0.5 to 30.0); omit to let the model choose",
    )
    sfx_parser.add_argument(
        "--out",
        metavar="FILE",
        default=None,
        help="output path (.wav, .pcm, or .mp3); defaults to cache directory",
    )
    sfx_parser.add_argument("--json", action="store_true", help="emit output metadata as JSON")
    sfx_parser.set_defaults(handler=sfx_cmd, **_speech_defaults())

    diagnostics = subcommands.add_parser(
        "doctor",
        help="check the active configuration",
        description=(
            "Check what the configuration asks for: the synthesis interpreter, the "
            "player, the cover art, and the preparation backends."
        ),
        epilog=_epilog(config_path),
        formatter_class=Help,
    )
    diagnostics.set_defaults(handler=doctor, **_speech_defaults())
    return root


def _speech_defaults() -> dict[str, Any]:
    """Neutral values so shared override folding works for every subcommand."""
    return {
        "prep_enabled": None, "prep_backend": None, "prep_model": None, "unwrap": None,
        "chunk_chars": None, "first_chunk_chars": None, "prep_max_in_flight": None,
        "setup": None, "route": None, "fallback_route": None, "local_fallback": None, "expression": None, "style": None, "clip": None, "gen_voice": None,
        "voice_variety": None, "voice_gender": None, "accent": None, "text_language": None, "steer": None,
        "gen_speed": None, "gen_lang": None, "gen_device": None,
        "speed": None, "player": None, "linger": None, "window": None, "cover": None,
        "max_cost": None, "zdr": None, "allow_training": False,
        "allow_batch_retention": False,
        "allow_subscription_prep": False, "public_preview": False,
        "keep": None, "opus_bitrate": None,
        "no_play": False, "detach": False, "no_daemon": False,
        "request": None, "no_pack": None,
    }  # fmt: skip


def interrupt(signum: int, frame: object) -> None:
    """Treat a closed terminal or a polite kill like Ctrl-C, so runs record it."""
    raise KeyboardInterrupt


def _emit_cli_failure(
    error: BaseException,
    arguments: argparse.Namespace | None,
    configured: dict[str, Any] | None,
    emitter: status_mod.StatusEmitter | None,
) -> None:
    """Ensure pre-pipeline speak, replay, and script errors report over --status-fd and telemetry."""
    command = getattr(arguments, "command", None) if arguments is not None else None
    if command not in {"speak", "replay", "script", "region"}:
        return
    if command == "region" and isinstance(error, region.CaptureCancelled):
        return
    route = (
        str(getattr(arguments, "route", None) or (configured or {}).get("speech", {}).get("route", "local:kokoro"))
        or "local:kokoro"
    )
    prep_backend = prep.resolve_backend(
        str(getattr(arguments, "prep", None) or (configured or {}).get("prep", {}).get("backend", "none"))
    )
    outcome, exit_code, err_cls, err_msg = pipeline._classify_error(error, route)
    if emitter is not None and not emitter.terminal_emitted:
        event_name = "refused" if outcome == "refused" else "failed"
        emitter.emit(
            event_name,
            route=route,
            prep_backend=prep_backend,
            error_class=err_cls,
            reason=err_msg,
            message=err_msg,
            **pipeline._cost_limit_status_fields(error),
        )
    if command == "speak" and not getattr(error, "_fari_telemetry_recorded", False):
        surface = telemetry.infer_surface(
            str(getattr(arguments, "source", "text")),
            getattr(arguments, "surface", None),
        )
        pipeline._safe_record_telemetry(
            surface=surface,
            route=route,
            prep_backend=prep_backend,
            outcome=outcome,
            exit_code=exit_code,
            error_class=err_cls,
            error_message=err_msg,
            keep_logs=bool((configured or {}).get("logs", {}).get("keep", True)),
        )


def _hold_standard_streams() -> None:
    """Fill closed standard descriptors, so that no file or socket opened later gets the number of one."""
    for fd, flags in ((0, os.O_RDONLY), (1, os.O_WRONLY), (2, os.O_WRONLY)):
        try:
            os.fstat(fd)
        except OSError:
            os.open(os.devnull, flags)  # takes the lowest number that is free, which is this one
            os.set_inheritable(fd, True)
    if sys.stdout is None:
        sys.stdout = open(1, "w", encoding="utf-8", closefd=False)
    if sys.stderr is None:
        sys.stderr = open(2, "w", encoding="utf-8", closefd=False)


def main() -> None:
    _hold_standard_streams()
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    raw_argv = list(sys.argv[1:])
    want_json = _argv_wants_json(raw_argv)
    debug = "--debug" in raw_argv
    arguments: argparse.Namespace | None = None
    configured: dict[str, Any] | None = None
    emitter: status_mod.StatusEmitter | None = None
    in_config_load = False
    try:
        preliminary = Parser(add_help=False)
        preliminary.add_argument("--config", type=Path)
        preliminary.add_argument("--root", default=None)
        preliminary.add_argument("--debug", action="store_true", default=False)
        with _json_parse_errors(want_json):
            known, _ = preliminary.parse_known_args(raw_argv)
        debug = bool(known.debug)
        in_config_load = True
        configured, config_path = config.load(known.config)
        in_config_load = False
        with _json_parse_errors(want_json):
            arguments = build_parser(config_path, configured).parse_args(raw_argv)
        want_json = want_json or bool(getattr(arguments, "json", False))
        debug = debug or bool(getattr(arguments, "debug", False))
        if (
            getattr(arguments, "region_action", None) != "open"
            and getattr(arguments, "command", None)
            not in {
                None,
                "gui",
                "control",
                "settings",
                "keys",
                "config",
                "start",
                "stop",
                "status",
                "init",
                "project",
                "lexicon",
                "library",
                "readings",
                "cache",
                "storage",
                "export",
                "handoff",
                "fit",
                "dub",
                "timing",
                "lipsync",
                "subtitles",
                "cast",
                "estimate",
                "provenance",
            }
            and not (
                getattr(arguments, "command", None) == "script"
                and (
                    getattr(arguments, "script_action", None) == "show"
                    or (
                        getattr(arguments, "script_action", None) == "vary"
                        and not bool(getattr(arguments, "play", False))
                    )
                    or (
                        getattr(arguments, "script_action", None) == "pick"
                        and not bool(getattr(arguments, "render", False))
                    )
                )
            )
        ):
            playback_mod.refresh_ui_snapshot(configured)
        status_fd = getattr(arguments, "status_fd", None)
        if status_fd is not None:
            emitter = status_mod.StatusEmitter.from_fd(status_fd)
            arguments._status_emitter = emitter
        if getattr(arguments, "command", None) != "config" and getattr(arguments, "request", None) is None:
            apply_overrides(configured, arguments)
        raise SystemExit(arguments.handler(arguments, configured))
    except SystemExit:
        raise
    except BaseException as error:
        active_route = (
            str(
                getattr(arguments, "route", None)
                or (configured or {}).get("speech", {}).get("route", "")
            )
            or None
        )
        fari_err = errors.from_exception(
            error,
            route=active_route,
            config_context=in_config_load,
        )
        _emit_cli_failure(error, arguments, configured, emitter)
        if want_json:
            cli_output.emit_error(fari_err)
        elif isinstance(error, KeyboardInterrupt):
            pass
        elif debug:
            traceback.print_exc(file=sys.stderr)
        elif isinstance(error, (protocol.SynthesisError, policy.PrepayExhaustedError, policy.PlausibilityError)):
            print(f"fari: synthesis failed: {fari_err.message}", file=sys.stderr)
        else:
            print(f"fari: {fari_err.message}", file=sys.stderr)
        raise SystemExit(fari_err.exit_code) from None
    finally:
        if emitter is not None:
            emitter.close()


if __name__ == "__main__":
    main()
