"""Playback and retention sinks for raw 24 kHz mono PCM."""

from __future__ import annotations

import shlex
import shutil
import subprocess
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from .protocol import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH


class Sink(Protocol):
    def write(self, chunk: bytes) -> None: ...

    def close(self) -> None: ...


class WaveSink:
    def __init__(self, path: Path) -> None:
        self.output = wave.open(str(path), "wb")
        self.output.setnchannels(CHANNELS)
        self.output.setsampwidth(SAMPLE_WIDTH)
        self.output.setframerate(SAMPLE_RATE)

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
    """Encode Opus straight from the PCM stream, with no intermediate WAV."""

    def __init__(self, path: Path, bitrate: int) -> None:
        self.command = opus_command(
            ["-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS), "-i", "pipe:0"],
            path,
            bitrate,
        )
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE)

    def write(self, chunk: bytes) -> None:
        if self.process.stdin is None:
            raise BrokenPipeError("Opus encoder input is closed")
        self.process.stdin.write(chunk)

    def close(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        result = self.process.wait()
        if result:
            raise subprocess.CalledProcessError(result, self.command)


def encode_opus(source: Path, target: Path, bitrate: int) -> None:
    subprocess.run(opus_command(["-i", str(source)], target, bitrate), check=True)


def decode(path: Path, block: int = 1 << 16) -> Iterator[bytes]:
    """A retained recording as the PCM stream it was made from."""
    if path.suffix == ".wav":
        with wave.open(str(path), "rb") as recording:
            while frames := recording.readframes(block // SAMPLE_WIDTH):
                yield frames
        return
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError(f"ffmpeg is required to decode {path.name}")
    command = [
        ffmpeg, "-v", "error", "-i", str(path),
        "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS), "pipe:1",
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


class Player:
    """Feed PCM to a player that starts speaking before synthesis finishes."""

    def __init__(
        self,
        command: str = "",
        window: bool = False,
        cover: Path | None = None,
        speed: float = 1.0,
    ) -> None:
        self.command = shlex_split(command) if command else default_player(window, cover, speed)
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE)
        # Set once the player has gone away mid-stream: the listener closed it.
        self.stopped = False

    def write(self, chunk: bytes) -> None:
        stdin = self.process.stdin
        if stdin is None or stdin.closed:
            return
        try:
            stdin.write(chunk)
            stdin.flush()
        except BrokenPipeError:
            self.stopped = True
            stdin.close()

    def close(self) -> None:
        stdin = self.process.stdin
        if stdin is not None and not stdin.closed:
            try:
                stdin.close()
            except BrokenPipeError:
                self.stopped = True

    def wait(self) -> int:
        return self.process.wait()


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


def raw_input_options() -> list[str]:
    """Tell the player what the unframed PCM on its standard input is."""
    return [
        "--demuxer=rawaudio",
        "--demuxer-rawaudio-channels=" + str(CHANNELS),
        "--demuxer-rawaudio-format=s16le",
        "--demuxer-rawaudio-rate=" + str(SAMPLE_RATE),
    ]


def window_options(cover: Path) -> list[str]:
    """Show mpv's own interface over a still image, rather than a black field.

    A PCM stream carries no video, so the artwork is attached as an external
    track and held for the whole utterance. The window opens before the first
    sample arrives, and mpv's on-screen controller and its permanent timer make
    it a playback surface the listener can pause and scrub the volume from.
    Color-space hinting is disabled because the cover is static sRGB artwork
    and Wayland compositors with color-management-v1 can terminate the surface
    when mpv reconfigures the window under Vulkan.
    """
    return [
        "--force-window=immediate", "--keep-open=no", "--idle=no",
        "--external-file=" + str(cover), "--vid=1",
        "--image-display-duration=inf", "--keepaspect",
        "--target-colorspace-hint=no",
        "--autofit=480x480", "--title=tts", "--force-media-title=tts",
        "--osd-level=2", "--osd-duration=1500", "--osd-bar", "--osc=yes",
    ]  # fmt: skip


def default_player(
    window: bool = False, cover: Path | None = None, speed: float = 1.0
) -> list[str]:
    """The mpv command that plays the stream.

    Playback speed belongs here rather than in synthesis: mpv time-stretches
    with pitch correction, leaving pronunciation and the retained recording as
    they were spoken, while Kokoro generating faster speech changes both.
    """
    mpv = shutil.which("mpv")
    if not mpv:
        raise FileNotFoundError("mpv is required to play speech; set speech.player")
    if speed <= 0:
        raise ValueError("playback speed must be greater than zero")
    presentation = (
        window_options(cover or bundled_cover())
        if window
        else ["--force-window=no", "--video=no", "--audio-display=no"]
    )
    return [
        mpv, "--no-terminal", "--no-input-terminal",
        f"--speed={speed}", "--audio-pitch-correction=yes",
        *presentation, *raw_input_options(), "-",
    ]  # fmt: skip


def open_sink(path: Path | None, audio_format: str, opus_bitrate: int) -> Sink | None:
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    if audio_format == "wav":
        return WaveSink(path)
    if audio_format == "opus":
        return OpusSink(path, opus_bitrate)
    raise ValueError(f"unsupported audio format: {audio_format}")


def retained_format(requested: str) -> tuple[str, str | None]:
    """The format audio is kept in, and why it differs from the request.

    Opus needs ffmpeg. Without it the recording is kept as WAV rather than
    lost, since a missing encoder is no reason to give up the speech.
    """
    if requested == "opus" and not shutil.which("ffmpeg"):
        return "wav", "ffmpeg was not found, so the audio was kept as WAV"
    return requested, None


def audio_filename(audio_format: str) -> str:
    if audio_format not in {"wav", "opus"}:
        raise ValueError(f"unsupported audio format: {audio_format}")
    return f"audio.{audio_format}"
