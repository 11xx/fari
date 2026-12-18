"""Resident synthesis server.

A synthesis process needs the model and pronunciation dictionaries to produce
audio. The server starts loading them when it is spawned, shares the loaded
engine across requests and releases its memory after a period of inactivity.

It runs in the synthesis environment, which is usually not the interpreter
running the client, so it holds no import-time dependency on the rest of the
package beyond the defaults and wire format.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import socket
import sys
import threading
import time
import warnings
from pathlib import Path

from .config import DEFAULT_IDLE_TIMEOUT
from .protocol import LENGTH, read_line, send_frame, send_trailer

SOCKET_CHECK_INTERVAL = 1.0


def quiet() -> None:
    warnings.filterwarnings("ignore")


def _socket_id(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _socket_intact(path: Path, expected: tuple[int, int]) -> bool:
    return _socket_id(path) == expected


def serve(
    path: Path,
    idle_timeout: float,
    preload: dict | None,
    *,
    check_interval: float = SOCKET_CHECK_INTERVAL,
) -> int:
    """Bind ``path`` and answer requests until idle for ``idle_timeout`` or ``path`` disappears.

    A lock file makes the instance exclusive, so several clients racing to start
    a daemon leave exactly one server and the losers simply connect to it. The
    socket is bound before anything loads, so a client connects at once and its
    first request waits only for whatever ``preload`` has not finished.

    A request whose loading fails is answered with the failure, and the server
    exits. Loading that failed in a process may never succeed in it, since a
    native module that did not initialize cannot be imported again, while a
    fresh process can initialize it again.
    """
    quiet()
    lock_path = path.with_suffix(".lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("fari-synthd: another server holds the socket", file=sys.stderr)
            return 0

        path.unlink(missing_ok=True)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(path))
            expected_id = _socket_id(path)
            try:
                path.chmod(0o600)
                server.listen(8)
                return _serve(
                    server,
                    preload,
                    idle_timeout=idle_timeout,
                    path=path,
                    socket_id=expected_id,
                    check_interval=check_interval,
                )
            finally:
                if expected_id is None or _socket_intact(path, expected_id):
                    path.unlink(missing_ok=True)


def _serve(
    server: socket.socket,
    preload: dict | None,
    *,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    path: Path | None = None,
    socket_id: tuple[int, int] | None = None,
    check_interval: float = SOCKET_CHECK_INTERVAL,
) -> int:
    engine = None
    if preload:
        from .engine import Engine

        engine = Engine()
        wait = engine.preload(preload["lang"], preload["voice"], preload["device"])
        threading.Thread(target=report_ready, args=(wait,), daemon=True).start()

    poll_step = max(0.01, min(check_interval, idle_timeout))
    deadline = time.monotonic() + idle_timeout

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return 0
        if path is not None and socket_id is not None and not _socket_intact(path, socket_id):
            print("fari-synthd: socket path disappeared, exiting", file=sys.stderr, flush=True)
            return 0
        server.settimeout(min(poll_step, remaining))
        try:
            connection, _ = server.accept()
        except TimeoutError:
            continue
        deadline = time.monotonic() + idle_timeout
        with connection, connection.makefile("rb") as source:
            try:
                # A client that connects without sending a request must not
                # pin the engine or hold every subsequent reader in the queue.
                connection.settimeout(min(5.0, idle_timeout))
                request = read_line(source)
                connection.settimeout(None)
            except (ConnectionError, TimeoutError, ValueError):
                continue
            if not isinstance(request, dict):
                continue
            command = request.get("command")
            if command in ("ping", "stop"):
                reply(connection, None)
                if command == "stop":
                    return 0
                continue
            try:
                if engine is None:
                    from .engine import Engine

                    engine = Engine()
                engine.preload(request["lang"], request["voice"], request["device"])()
            except Exception as failure:
                print(
                    f"fari-synthd: exiting after a failed load: {describe(failure)}",
                    file=sys.stderr,
                    flush=True,
                )
                reply(connection, describe(failure))
                return 1
            error = None
            try:
                for frame in engine.synthesize(request):
                    send_frame(connection, frame)
            except ConnectionError:
                deadline = time.monotonic() + idle_timeout
                continue
            except Exception as failure:  # reported, never fatal to the server
                error = describe(failure)
            reply(connection, error)
            deadline = time.monotonic() + idle_timeout


def reply(connection: socket.socket, error: str | None) -> None:
    try:
        send_trailer(connection, error)
    except ConnectionError:
        pass  # The client stopped listening.


def describe(failure: BaseException) -> str:
    return f"{type(failure).__name__}: {failure}"


def report_ready(wait) -> None:
    try:
        print(f"fari-synthd: ready in {wait():.2f}s", file=sys.stderr, flush=True)
    except Exception as failure:  # the request that needs it reports it too
        print(f"fari-synthd: loading failed: {failure}", file=sys.stderr, flush=True)


def oneshot() -> int:
    """Answer a single request from stdin on stdout, in the same wire format.

    This is the path taken when no daemon can be kept — it pays the cold start,
    but every stage above it consumes frames identically either way.
    """
    quiet()
    request = read_line(sys.stdin.buffer)
    output = sys.stdout.buffer
    error = None
    try:
        from .engine import Engine

        for frame in Engine().synthesize(request):
            output.write(LENGTH.pack(len(frame)) + frame)
            output.flush()
    except Exception as failure:
        error = describe(failure)
    output.write(LENGTH.pack(0))
    trailer = {"ok": error is None} if error is None else {"ok": False, "error": error}
    output.write(json.dumps(trailer).encode("utf-8") + b"\n")
    output.flush()
    return 0 if error is None else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fari-synthd")
    parser.add_argument("--socket", type=Path)
    parser.add_argument(
        "--once",
        action="store_true",
        help="serve one stdin request on stdout instead of binding a socket",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="download the model and --voice into the cache, then exit",
    )
    parser.add_argument("--idle-timeout", type=float, default=DEFAULT_IDLE_TIMEOUT)
    parser.add_argument("--lang", default="a")
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.fetch:
        from . import engine

        engine.fetch_model()
        for voice in args.voice.split(","):
            engine.fetch_voice(voice)
        print(f"fari-synthd: model in {engine.model_root()}")
        return 0
    if args.once:
        return oneshot()
    if args.socket is None:
        parser.error("--socket is required unless --once or --fetch is given")
    if not 0 < args.idle_timeout <= threading.TIMEOUT_MAX:
        parser.error("--idle-timeout must be a valid positive timeout in seconds")
    preload = {"lang": args.lang, "voice": args.voice, "device": args.device}
    return serve(args.socket, args.idle_timeout, preload)


if __name__ == "__main__":
    raise SystemExit(main())
