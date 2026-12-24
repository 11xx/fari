"""Client access to synthesis, through a resident daemon where possible."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_IDLE_TIMEOUT
from .protocol import read_frames, send_request

SOCKET_NAME = "synth.sock"


def runtime_root() -> Path:
    configured = os.environ.get("XDG_RUNTIME_DIR")
    path = (
        Path(configured) / "fari" if configured else Path(f"/tmp/fari-{os.getuid()}")
    )
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def socket_path() -> Path:
    return runtime_root() / SOCKET_NAME


def package_root() -> Path:
    """The directory to put on the daemon interpreter's import path."""
    return Path(__file__).resolve().parents[1]


def environment() -> Path:
    """Where `make synth` keeps the synthesis environment."""
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "fari" / "synth"


def interpreter(configured: str = "") -> Path | None:
    """Find an interpreter that can run the synthesis engine.

    The engine almost never runs under the caller's interpreter: onnxruntime,
    misaki and spacy are pinned, version-locked dependencies that a small
    command-line tool has no business carrying. The search prefers an explicit
    setting, then the environment `make synth` builds, then the current
    interpreter for installations that do carry the engine.
    """
    explicit = os.environ.get("FARI_SYNTH_PYTHON") or configured
    if explicit:
        candidate = Path(explicit).expanduser()
        return candidate if os.access(candidate, os.X_OK) else None
    managed = environment() / "bin" / "python"
    if os.access(managed, os.X_OK):
        return managed
    if all(importlib.util.find_spec(name) for name in ("onnxruntime", "misaki")):
        return Path(sys.executable)
    return None


@dataclass(frozen=True)
class Voice:
    voice: str
    speed: float
    lang: str
    device: str

    def request(
        self,
        text: str,
        *,
        voice: str | None = None,
        lang: str | None = None,
        speed: float | None = None,
        device: str | None = None,
        lead: bool = False,
    ) -> dict[str, object]:
        request: dict[str, object] = {
            "text": text,
            "voice": voice or self.voice,
            "speed": self.speed if speed is None else speed,
            "lang": lang or self.lang,
            "device": device or self.device,
        }
        if lead:
            request["lead"] = True
        return request


def connect(path: Path) -> socket.socket | None:
    if not path.exists():
        return None
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        # A full accept queue must not block startup indefinitely.
        connection.settimeout(1.0)
        connection.connect(str(path))
        connection.settimeout(None)
    except OSError:
        connection.close()
        return None
    return connection


def stop() -> bool:
    """Ask a running daemon to exit, and report whether one was there.

    The server owns its socket and removes it as it goes. Deleting the file
    from outside would leave the process running and holding its lock, with no
    way for a client either to reach it or to start a replacement.
    """
    connection = connect(socket_path())
    if connection is None:
        return False
    try:
        with connection, connection.makefile("rb") as stream:
            send_request(connection, {"command": "stop"})
            for _ in read_frames(stream):
                pass
    except (OSError, ValueError, RuntimeError):
        return False
    return True


def spawn(python: Path, path: Path, voice: Voice, idle_timeout: float) -> subprocess.Popen:
    log = runtime_root() / "synthd.log"
    environment = dict(os.environ, ORT_DISABLE_TELEMETRY="1")
    root = str(package_root())
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = f"{root}:{existing}" if existing else root
    with log.open("ab", buffering=0) as handle:
        return subprocess.Popen(
            [
                str(python),
                "-m",
                "fari.synthd",
                "--socket",
                str(path),
                "--idle-timeout",
                str(idle_timeout),
                "--lang",
                voice.lang,
                "--voice",
                voice.voice,
                "--device",
                voice.device,
            ],
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=environment,
        )


def _terminate(process: subprocess.Popen) -> None:
    """Reap a child whose response is no longer needed."""
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def ensure_daemon(
    voice: Voice,
    python: Path,
    idle_timeout: float,
    startup_timeout: float,
) -> socket.socket | None:
    """Return a connection to the daemon, starting one if none is listening.

    A server that exits with a failure before binding ends the wait at once. One
    that exits cleanly has deferred to a server another client started, so the
    wait goes on for that one's socket.
    """
    path = socket_path()
    connection = connect(path)
    if connection is not None:
        return connection
    if startup_timeout <= 0:
        return None
    process = spawn(python, path, voice, idle_timeout)
    deadline = time.monotonic() + startup_timeout
    delay = 0.01
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _terminate(process)
            return None
        time.sleep(min(delay, remaining))
        delay = min(0.1, delay * 2)
        connection = connect(path)
        if connection is not None:
            # A long-lived embedding client must also reap a daemon that
            # exits after the client has already consumed its audio.
            threading.Thread(target=process.wait, name="fari-reap", daemon=True).start()
            return connection
        if process.poll():
            return None


def _ended_early(process: subprocess.Popen, python: Path, error: OSError) -> ConnectionError:
    """Name the interpreter whose output stopped before the speech was complete."""
    try:
        status = process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        return ConnectionError(f"{error} (synthesis interpreter {python})")
    how = f"was stopped by signal {-status}" if status < 0 else f"exited with status {status}"
    return ConnectionError(
        f"the synthesis interpreter {python} {how} before finishing; run `fari doctor`"
    )


def _oneshot_frames(process: subprocess.Popen, python: Path) -> Iterator[bytes]:
    assert process.stdout is not None
    try:
        yield from read_frames(process.stdout)
    except ConnectionError as error:
        raise _ended_early(process, python, error) from error


@contextmanager
def _oneshot(
    python: Path,
    request: dict[str, object],
    on_closer: Callable[[Callable[[], None]], None] | None = None,
) -> Iterator[Iterator[bytes]]:
    process = subprocess.Popen(
        [str(python), "-m", "fari.synthd", "--once"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": str(package_root()), "ORT_DISABLE_TELEMETRY": "1"},
    )
    assert process.stdin is not None and process.stdout is not None
    if on_closer is not None:
        on_closer(lambda: _terminate(process))
    try:
        try:
            with process.stdin:
                process.stdin.write(json.dumps(request).encode("utf-8") + b"\n")
        except BrokenPipeError as error:
            raise _ended_early(process, python, error) from error
        yield _oneshot_frames(process, python)
    finally:
        process.stdout.close()
        try:
            process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            _terminate(process)


@dataclass
class Synthesizer:
    """Produce PCM frames for text, preferring a warm daemon."""

    voice: Voice
    python: Path
    use_daemon: bool = True
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT
    startup_timeout: float = 60.0
    source: str = "unstarted"

    def __post_init__(self) -> None:
        for key in ("idle_timeout", "startup_timeout"):
            seconds = getattr(self, key)
            if not math.isfinite(seconds) or not 0 <= seconds <= threading.TIMEOUT_MAX:
                raise ValueError(f"daemon.{key} must be a valid nonnegative timeout in seconds")
        if not self.idle_timeout:
            self.use_daemon = False

    def ping(self) -> bool:
        """Start and load the daemon without asking it for audio.

        Callers use this to overlap the daemon's cold start with work they have
        to do anyway. It reports whether a daemon is now serving; a false answer
        is not an error, only a signal that synthesis will take the one-shot
        path and pay the loading cost inline.
        """
        if not self.use_daemon:
            return False
        try:
            connection = ensure_daemon(
                self.voice, self.python, self.idle_timeout, self.startup_timeout
            )
            if connection is None:
                return False
            with connection, connection.makefile("rb") as stream:
                connection.settimeout(self.startup_timeout or 1.0)
                send_request(connection, {"command": "ping"})
                for _ in read_frames(stream):
                    pass
        except (OSError, ValueError, RuntimeError):
            return False
        return True

    @contextmanager
    def frames(
        self,
        text: str,
        on_closer: Callable[[Callable[[], None]], None] | None = None,
        *,
        voice: str | None = None,
        lang: str | None = None,
        speed: float | None = None,
        device: str | None = None,
        lead: bool = False,
    ) -> Iterator[Iterator[bytes]]:
        request = self.voice.request(
            text, voice=voice, lang=lang, speed=speed, device=device, lead=lead
        )
        if self.use_daemon:
            try:
                connection = ensure_daemon(
                    self.voice, self.python, self.idle_timeout, self.startup_timeout
                )
            except OSError:
                connection = None
            if connection is not None:
                self.source = "daemon"
                if on_closer is not None:
                    on_closer(lambda: connection.shutdown(socket.SHUT_RDWR))
                with connection, connection.makefile("rb") as stream:
                    send_request(connection, request)
                    yield read_frames(stream)
                return
        self.use_daemon = False
        self.source = "oneshot"
        with _oneshot(self.python, request, on_closer=on_closer) as stream:
            yield stream


def build(speech: dict, daemon: dict) -> Synthesizer:
    python = interpreter(str(daemon["python"]))
    if python is None:
        raise FileNotFoundError(
            "no synthesis environment was found; `make synth` builds one, or set "
            "daemon.python or FARI_SYNTH_PYTHON to an interpreter with onnxruntime and misaki"
        )
    return Synthesizer(
        voice=Voice(
            voice=str(speech["gen_voice"]),
            speed=float(speech["gen_speed"]),
            lang=str(speech["gen_lang"]),
            device=str(speech["gen_device"]),
        ),
        python=python,
        use_daemon=bool(daemon["enabled"]),
        idle_timeout=float(daemon["idle_timeout"]),
        startup_timeout=float(daemon["startup_timeout"]),
    )
