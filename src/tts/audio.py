"""Playback and retention sinks for raw 24 kHz mono PCM."""

from __future__ import annotations

import shlex
import shutil
import subprocess
import wave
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


class OpusSink:
    """Encode Opus straight from the PCM stream, with no intermediate WAV."""

    def __init__(self, path: Path, bitrate: int) -> None:
        if bitrate <= 0:
            raise ValueError("opus bitrate must be greater than zero")
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise FileNotFoundError("ffmpeg is required for Opus artifacts")
        self.command = [
            ffmpeg, "-v", "error",
            "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS), "-i", "pipe:0",
            "-c:a", "libopus", "-b:a", f"{bitrate}k",
            "-vbr", "on", "-application", "audio", "-compression_level", "10",
            "-y", str(path),
        ]  # fmt: skip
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


class Player:
    """Feed PCM to a player that starts speaking before synthesis finishes."""

    def __init__(self, command: str = "") -> None:
        self.command = shlex_split(command) if command else default_player()
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE)

    def write(self, chunk: bytes) -> None:
        stdin = self.process.stdin
        if stdin is None or stdin.closed:
            return
        try:
            stdin.write(chunk)
            stdin.flush()
        except BrokenPipeError:
            stdin.close()

    def close(self) -> None:
        stdin = self.process.stdin
        if stdin is not None and not stdin.closed:
            stdin.close()

    def wait(self) -> int:
        return self.process.wait()


def shlex_split(command: str) -> list[str]:
    parts = shlex.split(command)
    if not parts:
        raise ValueError("player command is empty")
    return parts


def default_player() -> list[str]:
    mpv = shutil.which("mpv")
    if not mpv:
        raise FileNotFoundError("mpv is required to play speech; set speech.player")
    return [
        mpv,
        "--no-terminal", "--no-input-terminal", "--force-window=no",
        "--video=no", "--audio-display=no",
        "--demuxer=rawaudio",
        "--demuxer-rawaudio-channels=" + str(CHANNELS),
        "--demuxer-rawaudio-format=s16le",
        "--demuxer-rawaudio-rate=" + str(SAMPLE_RATE),
        "-",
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


def audio_filename(audio_format: str) -> str:
    if audio_format not in {"wav", "opus"}:
        raise ValueError(f"unsupported audio format: {audio_format}")
    return f"audio.{audio_format}"
