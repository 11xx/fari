"""Playback and retention sinks for PCM streams with published IPC contracts."""

from __future__ import annotations

import os
import secrets
import shlex
import shutil
import subprocess
import time
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from . import playback as playback_mod
from . import status as status_mod
from .protocol import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH


class Sink(Protocol):
    def write(self, chunk: bytes) -> None: ...

    def close(self) -> None: ...


class WaveSink:
    def __init__(self, path: Path, sample_rate: int = SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self.output = wave.open(str(path), "wb")
        self.output.setnchannels(CHANNELS)
        self.output.setsampwidth(SAMPLE_WIDTH)
        self.output.setframerate(sample_rate)

    def write(self, chunk: bytes) -> None:
        self.output.writeframesraw(chunk)

    def close(self) -> None:
        self.output.close()


def opus_command(source: list[str], target: Path, bitrate: int) -> list[str]:
    """The ffmpeg command that encodes ``source`` input as Opus at ``target``."""
    if bitrate <= 0:
        raise ValueError("opus bitrate must be greater than zero")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg is required for Opus artifacts")
    return [
        ffmpeg, "-v", "error", *source,
        "-c:a", "libopus", "-b:a", f"{bitrate}k",
        "-vbr", "on", "-application", "audio", "-compression_level", "10",
        "-f", "opus", "-y", str(target),
    ]  # fmt: skip


class OpusSink:
    """Encode Opus straight from the PCM stream, resampling non-Opus rates cleanly."""

    def __init__(self, path: Path, bitrate: int, sample_rate: int = SAMPLE_RATE) -> None:
        self.source_rate = sample_rate
        self.target_rate = playback_mod.opus_safe_rate(sample_rate)
        self.command = opus_command(
            ["-f", "s16le", "-ar", str(self.target_rate), "-ac", str(CHANNELS), "-i", "pipe:0"],
            path,
            bitrate,
        )
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE)

    def write(self, chunk: bytes) -> None:
        if self.process.stdin is None:
            raise BrokenPipeError("Opus encoder input is closed")
        data = (
            playback_mod.resample_s16le_mono(chunk, self.source_rate, self.target_rate)
            if self.source_rate != self.target_rate
            else chunk
        )
        if data:
            self.process.stdin.write(data)

    def close(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        result = self.process.wait()
        if result:
            raise subprocess.CalledProcessError(result, self.command)


class FlacSink:
    """Encode lossless FLAC straight from the PCM stream."""

    def __init__(self, path: Path, sample_rate: int = SAMPLE_RATE) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise FileNotFoundError("ffmpeg is required for FLAC artifacts")
        self.sample_rate = sample_rate
        self.path = path
        self.command = [
            ffmpeg, "-v", "error",
            "-f", "s16le", "-ar", str(sample_rate), "-ac", str(CHANNELS), "-i", "pipe:0",
            "-c:a", "flac", "-f", "flac", "-y", str(path),
        ]
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE)

    def write(self, chunk: bytes) -> None:
        if self.process.stdin is None:
            raise BrokenPipeError("FLAC encoder input is closed")
        if chunk:
            self.process.stdin.write(chunk)

    def close(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        result = self.process.wait()
        if result:
            raise subprocess.CalledProcessError(result, self.command)


class MultiSink:
    """Fan out PCM writes across multiple sinks and close every sink."""

    def __init__(self, *sinks: Sink) -> None:
        self.sinks = tuple(sinks)

    def write(self, chunk: bytes) -> None:
        for sink in self.sinks:
            sink.write(chunk)

    def close(self) -> None:
        first_err: BaseException | None = None
        for sink in self.sinks:
            try:
                sink.close()
            except BaseException as err:
                if first_err is None:
                    first_err = err
        if first_err is not None:
            raise first_err


def encode_opus(source: Path, target: Path, bitrate: int) -> None:
    subprocess.run(opus_command(["-i", str(source)], target, bitrate), check=True)


def decode(path: Path, block: int = 1 << 16, sample_rate: int = SAMPLE_RATE) -> Iterator[bytes]:
    """A retained recording as the PCM stream it was made from."""
    if path.suffix == ".wav":
        with wave.open(str(path), "rb") as recording:
            src_rate = recording.getframerate()
            while frames := recording.readframes(block // SAMPLE_WIDTH):
                yield (
                    playback_mod.resample_s16le_mono(frames, src_rate, sample_rate)
                    if src_rate != sample_rate
                    else frames
                )
        return
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError(f"ffmpeg is required to decode {path.name}")
    command = [
        ffmpeg, "-v", "error", "-i", str(path),
        "-f", "s16le", "-ar", str(sample_rate), "-ac", str(CHANNELS), "pipe:1",
    ]  # fmt: skip
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    assert process.stdout is not None
    try:
        while chunk := process.stdout.read(block):
            yield chunk
    finally:
        process.stdout.close()
        process.kill()
        process.wait()


def fari_ui_command(
    *,
    window: bool,
    speed: float,
    explicit_speed: bool,
    control_socket: Path,
    route: str,
    setup: str,
    linger: float | None,
    catalog_json: Path | None = None,
    status_fd: int | None = None,
    audio_device: str | None = None,
) -> list[str]:
    exe = playback_mod.fari_ui_binary()
    if not exe:
        raise FileNotFoundError(
            "fari-ui executable not found; install it with `make install-gui` or set FARI_UI_BIN"
        )
    cmd = [
        exe,
        "--mode",
        "playback",
        "--control-socket",
        str(control_socket),
        "--route",
        route or "local:kokoro",
    ]
    if setup:
        cmd.extend(["--setup", setup])
    if catalog_json is not None:
        cmd.extend(["--catalog-json", str(catalog_json)])
    if status_fd is not None:
        cmd.extend(["--status-fd", str(status_fd)])
    dev = audio_device or os.environ.get("FARI_UI_AUDIO_DEVICE", "").strip()
    if dev:
        cmd.extend(["--audio-device", dev])
    if window:
        cmd.append("--overlay")
    else:
        cmd.append("--no-window")
    if explicit_speed:
        cmd.extend(["--speed", str(speed)])
    if linger is None:
        cmd.extend(["--linger", "never"])
    else:
        cmd.extend(["--linger", str(int(round(linger)))])
    return cmd


class FdPlayer:
    """Write framed FARIPCM1 audio directly to an inherited pipe fd owned by `fari-ui`.

    The 20-byte header is emitted lazily on the first non-empty PCM chunk so a
    refused or failed run closes the pipe cleanly with zero bytes instead of
    waking the overlay's audio player prematurely.
    """

    def __init__(self, fd: int, *, sample_rate: int = SAMPLE_RATE) -> None:
        if fd < 0:
            raise ValueError(f"invalid pcm file descriptor: {fd}")
        self._fd: int | None = fd
        self.sample_rate = sample_rate
        self.stopped = False
        self._header_sent = False
        self._eof_sent = False

    def _write_all(self, data: bytes) -> None:
        if self._fd is None or self.stopped:
            return
        view = memoryview(data)
        written = 0
        try:
            while written < len(data):
                n = os.write(self._fd, view[written:])
                if n <= 0:
                    self.stopped = True
                    break
                written += n
        except OSError:
            self.stopped = True
            self._close_fd()

    def _close_fd(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def write(self, chunk: bytes) -> None:
        if not chunk or self.stopped or self._fd is None:
            return
        if not self._header_sent:
            self._header_sent = True
            header = playback_mod.encode_pcm_header(sample_rate=self.sample_rate)
            self._write_all(header + playback_mod.encode_pcm_frame(chunk))
            return
        self._write_all(playback_mod.encode_pcm_frame(chunk))

    def close(self) -> None:
        if self._fd is not None:
            if self._header_sent and not self._eof_sent and not self.stopped:
                self._eof_sent = True
                self._write_all(playback_mod.encode_pcm_eof())
            self._close_fd()

    def playhead_seconds(self) -> float | None:
        return None

    def wait(self) -> int:
        return 0


class Player:
    """Feed PCM to a player implementing the published Phase 1d contracts."""

    def __init__(
        self,
        command: str = "",
        window: bool = False,
        cover: Path | None = None,
        speed: float = 1.0,
        *,
        sample_rate: int = SAMPLE_RATE,
        linger: float | None = 600.0,
        route: str = "local:kokoro",
        setup: str = "",
        run_path: Path | None = None,
        timeline_path: Path | None = None,
        explicit_speed: bool = False,
        preempt: bool = True,
        catalog_json: Path | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.window = window
        self.linger = linger
        self.route = route
        self.setup = setup
        self.run_path = run_path
        self.timeline_path = timeline_path
        self.control_socket: Path | None = None
        self.framed_pcm = False
        self.status_emitter: status_mod.StatusEmitter | None = None

        kind, _ = playback_mod.resolve_player_kind(command, window=window)
        self.player_kind = kind

        if preempt and kind in {"mpv", "fari-ui"}:
            playback_mod.preempt_active_player()

        should_linger = bool(window and (linger is None or linger > 0.0))
        self.should_linger = should_linger

        if kind in {"mpv", "fari-ui"}:
            self.control_socket = (
                playback_mod.runtime_dir() / f"player-{os.getpid()}-{secrets.token_hex(3)}.sock"
            )
            self.control_socket.unlink(missing_ok=True)

        status_r: int | None = None
        status_w: int | None = None
        pass_fds: tuple[int, ...] = ()

        if kind == "custom":
            self.command = shlex_split(command)
        elif kind == "fari-ui":
            assert self.control_socket is not None
            self.framed_pcm = True
            status_r, status_w = os.pipe()
            os.set_inheritable(status_r, True)
            pass_fds = (status_r,)
            self.command = fari_ui_command(
                window=window,
                speed=speed,
                explicit_speed=explicit_speed,
                control_socket=self.control_socket,
                route=route,
                setup=setup,
                linger=linger,
                catalog_json=catalog_json,
                status_fd=status_r,
            )
        else:
            self.command = default_player(
                window,
                cover,
                speed,
                sample_rate=sample_rate,
                linger=linger,
                ipc_socket=self.control_socket,
            )

        try:
            self.process = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                start_new_session=should_linger,
                pass_fds=pass_fds,
            )
        except Exception:
            if status_w is not None:
                try:
                    os.close(status_w)
                except OSError:
                    pass
            raise
        finally:
            if status_r is not None:
                try:
                    os.close(status_r)
                except OSError:
                    pass

        if status_w is not None:
            self.status_emitter = status_mod.StatusEmitter.from_fd(status_w, close_fd=True)
        self.stopped = False
        self._eof_sent = False

        if self.control_socket is not None:
            playback_mod.write_session(
                {
                    "pid": self.process.pid,
                    "player_kind": self.player_kind,
                    "route": self.route,
                    "setup": self.setup,
                    "run_path": str(self.run_path) if self.run_path is not None else None,
                    "sample_rate": self.sample_rate,
                    "control_socket": str(self.control_socket),
                    "timeline_path": str(self.timeline_path) if self.timeline_path is not None else None,
                    "linger_seconds": self.linger,
                }
            )
        if self.framed_pcm:
            self._write_raw(playback_mod.encode_pcm_header(sample_rate=self.sample_rate))

    def _write_raw(self, data: bytes) -> None:
        stdin = self.process.stdin
        if stdin is None or stdin.closed:
            return
        try:
            stdin.write(data)
            stdin.flush()
        except BrokenPipeError:
            self.stopped = True
            stdin.close()

    def write(self, chunk: bytes) -> None:
        if not chunk:
            return
        if self.framed_pcm:
            self._write_raw(playback_mod.encode_pcm_frame(chunk))
        else:
            self._write_raw(chunk)

    def close(self) -> None:
        if self.status_emitter is not None:
            self.status_emitter.close()
        stdin = self.process.stdin
        if stdin is not None and not stdin.closed:
            try:
                if self.framed_pcm and not self._eof_sent and not self.stopped:
                    stdin.write(playback_mod.encode_pcm_eof())
                    stdin.flush()
                    self._eof_sent = True
                stdin.close()
            except BrokenPipeError:
                self.stopped = True

    def playhead_seconds(self) -> float | None:
        """Query current playback position over IPC for horizon throttling."""
        if self.control_socket is None or not self.control_socket.exists():
            return None
        if self.process.poll() is not None:
            self.stopped = True
            return None
        try:
            if self.player_kind == "mpv":
                pos = playback_mod.MpvIpcClient(self.control_socket).get_property("time-pos", timeout=0.25)
                return float(pos) if pos is not None else None
            resp = playback_mod._ipc_exchange(self.control_socket, {"verb": "status"}, timeout=0.25)
            pos = resp.get("time_pos")
            return float(pos) if pos is not None else None
        except Exception:
            return None

    def wait(self) -> int:
        """Wait for playback EOF over IPC (or process exit when not lingering)."""
        if not self.should_linger or self.control_socket is None:
            rc = self.process.wait()
            playback_mod.clear_session(self.process.pid)
            return rc

        # Wait for IPC EOF while allowing the lingering GUI window to stay open.
        while self.process.poll() is None:
            if self.control_socket.exists():
                try:
                    if self.player_kind == "mpv":
                        eof = playback_mod.MpvIpcClient(self.control_socket).get_property("eof-reached", timeout=0.4)
                    else:
                        eof = playback_mod._ipc_exchange(
                            self.control_socket, {"verb": "status"}, timeout=0.4
                        ).get("eof_reached")
                    if eof is True:
                        if self.linger is not None and self.linger > 0:
                            playback_mod.spawn_linger_watchdog(
                                self.process.pid, self.linger, self.control_socket
                            )
                        return 0
                except Exception:
                    pass
            time.sleep(0.1)
        rc = self.process.wait()
        playback_mod.clear_session(self.process.pid)
        return rc


def shlex_split(command: str) -> list[str]:
    parts = shlex.split(command)
    if not parts:
        raise ValueError("player command is empty")
    return parts


def bundled_cover() -> Path:
    return Path(__file__).resolve().parent / "assets" / "cover.png"


def cover_path(configured: str) -> Path:
    """The image a window displays, falling back to the bundled artwork."""
    if not configured:
        return bundled_cover()
    path = Path(configured).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"speech.cover is not a file: {path}")
    return path


def raw_input_options(sample_rate: int = SAMPLE_RATE) -> list[str]:
    """Tell the player what the unframed PCM on its standard input is."""
    return [
        "--demuxer=rawaudio",
        "--demuxer-rawaudio-channels=" + str(CHANNELS),
        "--demuxer-rawaudio-format=s16le",
        "--demuxer-rawaudio-rate=" + str(sample_rate),
    ]


def window_options(cover: Path, *, keep_open: bool = True) -> list[str]:
    """Show mpv's own interface over a still image with isolated config and scrubbing cache."""
    return [
        "--force-window=immediate",
        "--keep-open=" + ("yes" if keep_open else "no"),
        "--idle=no",
        "--external-file=" + str(cover),
        "--vid=1",
        "--image-display-duration=inf",
        "--keepaspect",
        "--target-colorspace-hint=no",
        "--autofit=480x480",
        "--title=fari",
        "--force-media-title=fari",
        "--osd-level=2",
        "--osd-duration=1500",
        "--osd-bar",
        "--osc=yes",
    ]


def default_player(
    window: bool = False,
    cover: Path | None = None,
    speed: float = 1.0,
    *,
    sample_rate: int = SAMPLE_RATE,
    linger: float | None = 600.0,
    ipc_socket: Path | None = None,
) -> list[str]:
    """The plain mpv fallback command implementing Phase 1d cache, config, and IPC contracts."""
    mpv = shutil.which("mpv")
    if not mpv:
        raise FileNotFoundError("mpv is required to play speech; set speech.player")
    if speed <= 0:
        raise ValueError("playback speed must be greater than zero")
    keep_open = bool(window and (linger is None or linger > 0.0))
    presentation = (
        window_options(cover or bundled_cover(), keep_open=keep_open)
        if window
        else ["--force-window=no", "--video=no", "--audio-display=no", "--keep-open=no"]
    )
    ipc_args = [f"--input-ipc-server={ipc_socket}"] if ipc_socket is not None else []
    return [
        mpv,
        "--no-terminal",
        "--no-input-terminal",
        f"--config-dir={playback_mod.mpv_config_dir()}",
        "--cache=yes",
        "--demuxer-max-bytes=256MiB",
        "--demuxer-max-back-bytes=256MiB",
        f"--speed={speed}",
        "--audio-pitch-correction=yes",
        *ipc_args,
        *presentation,
        *raw_input_options(sample_rate),
        "-",
    ]


def open_sink(
    path: Path | None,
    audio_format: str,
    opus_bitrate: int,
    sample_rate: int = SAMPLE_RATE,
) -> Sink | None:
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    if audio_format == "wav":
        return WaveSink(path, sample_rate=sample_rate)
    if audio_format == "opus":
        return OpusSink(path, opus_bitrate, sample_rate=sample_rate)
    if audio_format == "flac":
        return FlacSink(path, sample_rate=sample_rate)
    raise ValueError(f"unsupported audio format: {audio_format}")


def retained_format(requested: str) -> tuple[str, str | None]:
    """The format audio is kept in, and why it differs from the request."""
    if requested == "opus" and not shutil.which("ffmpeg"):
        return "wav", "ffmpeg was not found, so the audio was kept as WAV"
    return requested, None


def audio_filename(audio_format: str) -> str:
    if audio_format not in {"wav", "opus", "flac"}:
        raise ValueError(f"unsupported audio format: {audio_format}")
    return f"audio.{audio_format}"
