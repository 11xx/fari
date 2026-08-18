"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import audio, config, pipeline, prep, synth


def read_input(source: str) -> str:
    if source == "-":
        return sys.stdin.read()
    return Path(source).expanduser().read_text(encoding="utf-8")


def apply_overrides(configured: dict[str, dict[str, Any]], args: argparse.Namespace) -> None:
    """Fold command-line options into the loaded configuration."""
    overrides = {
        "prep": {
            "backend": args.prep,
            "model": args.prep_model,
            "unwrap": args.unwrap,
            "max_edit_ratio": args.max_edit_ratio,
            "chunk_chars": args.chunk_chars,
            "first_chunk_chars": args.first_chunk_chars,
        },
        "speech": {
            "voice": args.voice,
            "speed": args.speed,
            "lang": args.lang,
            "device": args.device,
            "window": args.window,
            "cover": args.cover,
            "play": None if args.no_play is False else False,
            "wait": None if args.detach is False else False,
        },
        "artifacts": {
            "retain": None if args.no_retain is False else False,
            "audio_format": args.audio_format,
            "opus_bitrate": args.opus_bitrate,
        },
        "daemon": {"enabled": None if args.no_daemon is False else False},
    }
    for section, values in overrides.items():
        for key, value in values.items():
            if value is not None:
                configured[section][key] = value


def speak(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    source_text = " ".join(args.words) if args.words else read_input(args.input)
    result = pipeline.speak(source_text, configured, source=args.source)
    for message in result.fallbacks:
        print(f"tts: preparation fell back: {message}", file=sys.stderr)
    if args.json:
        print(
            json.dumps(
                {
                    "run": str(result.run_path) if result.run_path else None,
                    "synthesis": result.synth_source,
                    "audio_seconds": round(result.audio_seconds, 3),
                    **result.timings.report(),
                },
                indent=2,
            )
        )
    elif result.run_path is not None:
        print(result.run_path)
    return 0


def daemon(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    path = synth.socket_path()
    if args.action == "status":
        synthesizer = synth.build(configured["speech"], configured["daemon"])
        listening = synth.connect(path) is not None
        print(
            json.dumps(
                {
                    "socket": str(path),
                    "listening": listening,
                    "interpreter": str(synthesizer.python),
                    "log": str(synth.runtime_root() / "synthd.log"),
                },
                indent=2,
            )
        )
        return 0 if listening else 1
    if args.action == "start":
        synthesizer = synth.build(configured["speech"], configured["daemon"])
        if synthesizer.ping():
            print(f"listening on {path}")
            return 0
        print("tts: the synthesis daemon did not start", file=sys.stderr)
        return 1
    if not synth.stop():
        print("no synthesis daemon is listening")
        return 1
    print("stopped the synthesis daemon")
    return 0


def doctor(args: argparse.Namespace, configured: dict[str, dict[str, Any]]) -> int:
    prep_config = configured["prep"]
    backend = str(prep_config["backend"])
    fallback = str(prep_config["fallback_backend"])
    interpreter = synth.interpreter(str(configured["daemon"]["python"]))
    cover = _cover(str(configured["speech"]["cover"]))
    checks = [
        ("synthesis interpreter", interpreter is not None, True),
        ("mpv", shutil.which("mpv") is not None, bool(configured["speech"]["play"])),
        (
            f"cover art: {cover}",
            cover is not None,
            bool(configured["speech"]["play"] and configured["speech"]["window"]),
        ),
        (
            "ffmpeg",
            shutil.which("ffmpeg") is not None,
            configured["artifacts"]["audio_format"] == "opus",
        ),
        (f"prep backend: {backend}", prep.available(backend), backend != "none"),
        (
            f"prep fallback: {fallback}",
            prep.available(fallback),
            backend != "none" and fallback != "none",
        ),
    ]
    print(f"config: {args.config_path}")
    print(f"interpreter: {interpreter or 'not found'}")
    print(f"socket: {synth.socket_path()}")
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


def add_speech_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prep", choices=prep.BACKENDS)
    parser.add_argument("--prep-model")
    parser.add_argument("--unwrap", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-edit-ratio", type=float)
    parser.add_argument("--chunk-chars", type=int, help="characters per prepared chunk")
    parser.add_argument(
        "--first-chunk-chars",
        type=int,
        help="characters in the opening chunk, which sets time to first audio",
    )
    parser.add_argument("--voice")
    parser.add_argument("--speed", type=float)
    parser.add_argument("--lang")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
    parser.add_argument(
        "--window",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="play in an mpv window showing the cover art and its controls",
    )
    parser.add_argument("--cover", metavar="IMAGE", help="image the window displays")
    parser.add_argument("--audio-format", choices=("wav", "opus"))
    parser.add_argument("--opus-bitrate", type=int, metavar="KBPS")
    parser.add_argument("--no-play", action="store_true", help="synthesize without playing")
    parser.add_argument("--detach", action="store_true", help="return before playback ends")
    parser.add_argument("--no-retain", action="store_true", help="keep no run directory")
    parser.add_argument("--no-daemon", action="store_true", help="synthesize in a one-shot process")


def build_parser(config_path: Path) -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="tts", description="Speak text with low latency")
    root.add_argument("--config", type=Path, default=config_path, dest="config_path")
    subcommands = root.add_subparsers(dest="command", required=True)

    say = subcommands.add_parser("speak", help="speak text from arguments, a file, or stdin")
    say.add_argument("words", nargs="*", help="text to speak; omit to read --input")
    say.add_argument("-i", "--input", default="-", metavar="FILE")
    say.add_argument("--source", default="text", help="label recorded in the manifest")
    say.add_argument("--json", action="store_true", help="report timings as JSON")
    add_speech_options(say)
    say.set_defaults(handler=speak)

    service = subcommands.add_parser("daemon", help="inspect or control the synthesis daemon")
    service.add_argument("action", choices=("status", "start", "stop"))
    service.set_defaults(handler=daemon, **_speech_defaults())

    diagnostics = subcommands.add_parser("doctor", help="check the active configuration")
    diagnostics.set_defaults(handler=doctor, **_speech_defaults())
    return root


def _speech_defaults() -> dict[str, Any]:
    """Neutral values so shared override folding works for every subcommand."""
    return {
        "prep": None, "prep_model": None, "unwrap": None, "max_edit_ratio": None,
        "chunk_chars": None, "first_chunk_chars": None, "voice": None, "speed": None,
        "lang": None, "device": None, "window": None, "cover": None,
        "audio_format": None, "opus_bitrate": None,
        "no_play": False, "detach": False, "no_retain": False, "no_daemon": False,
    }  # fmt: skip


def main() -> None:
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config", type=Path)
    known, _ = preliminary.parse_known_args()
    try:
        configured, config_path = config.load(known.config)
        arguments = build_parser(config_path).parse_args()
        apply_overrides(configured, arguments)
        raise SystemExit(arguments.handler(arguments, configured))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode or 1) from None
    except (OSError, ValueError) as error:
        print(f"tts: {error}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
