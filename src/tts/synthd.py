"""Resident synthesis server.

A cold synthesis process spends over four seconds importing torch and building
the Kokoro pipeline before it can produce a syllable — longer than most of the
utterances it is asked for. This server pays that cost once and then answers in
the time synthesis actually takes.

It runs under whichever interpreter has Kokoro installed, which is usually not
the one running the client, so it holds no import-time dependency on the rest of
the package beyond the wire format.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import socket
import sys
import time
import warnings
from collections.abc import Iterator
from pathlib import Path

from .protocol import LENGTH, read_line, send_frame, send_trailer


class Voices:
    """Kokoro pipelines, built on demand and kept for the process lifetime."""

    def __init__(self) -> None:
        self._pipelines: dict[tuple[str, str], object] = {}

    def pipeline(self, lang: str, device: str) -> object:
        key = (lang, device)
        if key not in self._pipelines:
            from kokoro import KPipeline

            self._pipelines[key] = KPipeline(
                lang_code=lang,
                repo_id="hexgrad/Kokoro-82M",
                device=device,
            )
        return self._pipelines[key]

    def synthesize(self, request: dict) -> Iterator[bytes]:
        import numpy as np

        pipeline = self.pipeline(request["lang"], request["device"])
        generator = pipeline(
            request["text"],
            voice=request["voice"],
            speed=float(request["speed"]),
            split_pattern=r"\n+",
        )
        for _, _, audio in generator:
            values = audio.detach().cpu().numpy() if hasattr(audio, "detach") else audio
            pcm = (np.clip(np.asarray(values), -1.0, 1.0) * 32767).astype("<i2")
            yield pcm.tobytes()


def quiet() -> None:
    warnings.filterwarnings("ignore")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


def serve(path: Path, idle_timeout: float, warm: dict | None) -> int:
    """Bind ``path`` and answer requests until idle for ``idle_timeout``.

    A lock file makes the instance exclusive, so several clients racing to start
    a daemon leave exactly one server and the losers simply connect to it.
    """
    quiet()
    lock_path = path.with_suffix(".lock")
    lock = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("tts-synthd: another server holds the socket", file=sys.stderr)
        return 0

    path.unlink(missing_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    path.chmod(0o600)
    server.listen(8)
    server.settimeout(idle_timeout)

    voices = Voices()
    if warm:
        started = time.monotonic()
        for _ in voices.synthesize(warm):
            pass
        print(f"tts-synthd: warm in {time.monotonic() - started:.2f}s", file=sys.stderr)

    try:
        while True:
            try:
                connection, _ = server.accept()
            except TimeoutError:
                return 0
            with connection, connection.makefile("rb") as source:
                try:
                    request = read_line(source)
                except (ConnectionError, ValueError):
                    continue
                command = request.get("command")
                if command == "ping":
                    send_trailer(connection, None)
                    continue
                if command == "stop":
                    send_trailer(connection, None)
                    return 0
                error = None
                try:
                    for frame in voices.synthesize(request):
                        send_frame(connection, frame)
                except BrokenPipeError:
                    continue
                except Exception as failure:  # reported, never fatal to the server
                    error = f"{type(failure).__name__}: {failure}"
                try:
                    send_trailer(connection, error)
                except BrokenPipeError:
                    pass
    finally:
        server.close()
        path.unlink(missing_ok=True)
        os.close(lock)


def oneshot() -> int:
    """Answer a single request from stdin on stdout, in the same wire format.

    This is the path taken when no daemon can be kept — it pays the cold start,
    but every stage above it consumes frames identically either way.
    """
    quiet()
    request = read_line(sys.stdin.buffer)
    output = sys.stdout.buffer
    error = None
    voices = Voices()
    try:
        for frame in voices.synthesize(request):
            output.write(LENGTH.pack(len(frame)) + frame)
            output.flush()
    except Exception as failure:
        error = f"{type(failure).__name__}: {failure}"
    output.write(LENGTH.pack(0))
    trailer = {"ok": error is None} if error is None else {"ok": False, "error": error}
    output.write(json.dumps(trailer).encode("utf-8") + b"\n")
    output.flush()
    return 0 if error is None else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tts-synthd")
    parser.add_argument("--socket", type=Path)
    parser.add_argument(
        "--once",
        action="store_true",
        help="serve one stdin request on stdout instead of binding a socket",
    )
    parser.add_argument("--idle-timeout", type=float, default=900.0)
    parser.add_argument("--lang", default="a")
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-warm", action="store_true")
    args = parser.parse_args(argv)
    if args.once:
        return oneshot()
    if args.socket is None:
        parser.error("--socket is required unless --once is given")
    warm = (
        None
        if args.no_warm
        else {
            "text": "Ready.",
            "lang": args.lang,
            "voice": args.voice,
            "speed": 1.0,
            "device": args.device,
        }
    )
    return serve(args.socket, args.idle_timeout, warm)


if __name__ == "__main__":
    raise SystemExit(main())
