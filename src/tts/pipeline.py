"""Turn text into speech that starts before the text has finished preparing.

The stages — chunking, preparation, synthesis, playback — run concurrently over
a stream of ordered chunks rather than in sequence over the whole document. The
listener waits only for the first chunk; everything after it is produced while
earlier audio is still playing.
"""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import artifacts, audio, engine, prep, synth, text as textlib
from .protocol import SAMPLE_RATE, SAMPLE_WIDTH


@dataclass
class Timings:
    """Wall-clock marks relative to the start of the run, in seconds."""

    started: float
    first_prepared: float | None = None
    first_audio: float | None = None
    completed: float | None = None

    def mark(self) -> float:
        return time.monotonic() - self.started

    def report(self) -> dict[str, float | None]:
        return {
            "first_prepared_seconds": _round(self.first_prepared),
            "first_audio_seconds": _round(self.first_audio),
            "total_seconds": _round(self.completed),
        }


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


@dataclass
class Result:
    speech: str
    run_path: Path | None
    timings: Timings
    synth_source: str
    preparations: list[prep.Preparation] = field(default_factory=list)
    audio_seconds: float = 0.0
    notices: list[str] = field(default_factory=list)
    stopped: bool = False

    @property
    def fallbacks(self) -> list[str]:
        return [p.error for p in self.preparations if p.error]

    def report(self) -> dict[str, Any]:
        """The run's outcome, shaped for an embedding program's manifest."""
        return {
            "timings": self.timings.report(),
            "audio_seconds": round(self.audio_seconds, 3),
            "synthesis": self.synth_source,
            "notices": list(self.notices),
            "preparation": preparation_report(self.preparations),
        }


def preparation_report(results: list[prep.Preparation]) -> list[dict[str, Any]]:
    return [
        {
            "requested_backend": p.requested_backend,
            "applied_backend": p.applied_backend,
            "accepted": p.accepted,
            "edit_ratio": round(p.edit_ratio, 5),
            "error": p.error,
        }
        for p in results
    ]


def _prepared(configuration: dict[str, Any], chunks: list[str]):
    prep_config = configuration["prep"]
    return prep.prepare_stream(
        chunks,
        str(prep_config["backend"]),
        str(prep_config["model"]),
        concurrency=int(prep_config["concurrency"]),
        should_unwrap=bool(prep_config["unwrap"]),
        max_edit_ratio=float(prep_config["max_edit_ratio"]),
        timeout=float(prep_config["timeout"]),
        fallback_backend=str(prep_config["fallback_backend"]),
        fallback_model=str(prep_config["fallback_model"]),
    )


def _place(
    run: artifacts.Run | artifacts.NullRun,
    directory: Path | None,
    name: str,
    filename: str,
) -> Path | None:
    """Register an artifact with the run and return where to write it."""
    run.artifact(name, filename)
    return None if directory is None else directory / filename


def speak(
    source_text: str,
    configuration: dict[str, Any],
    source: str = "text",
    play: bool | None = None,
    destination: Path | None = None,
    retain_source: bool = True,
) -> Result:
    """Speak ``source_text``, returning once synthesis is complete.

    ``destination`` lets an embedding program own the run directory: artifacts
    are written there and reported back, and no separate run is recorded. Such a
    caller often already keeps the input under a name of its own, and clears
    ``retain_source`` rather than have the same text stored twice.
    """
    if not source_text.strip():
        raise ValueError("no text to speak")

    timings = Timings(started=time.monotonic())
    daemon = configuration["daemon"]
    synthesizer = synth.build(configuration["speech"], daemon)
    # Start before chunking and file setup. Exactly one startup attempt can
    # be in flight when the first prepared chunk asks for audio.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-prewarm") as pool:
        warming = None
        if daemon["enabled"] and float(daemon["idle_timeout"]) > 0:
            warming = pool.submit(synthesizer.ping)
        return _speak(
            source_text, configuration, source, play, destination, retain_source,
            synthesizer, warming, timings,
        )


def _speak(
    source_text: str,
    configuration: dict[str, Any],
    source: str,
    play: bool | None,
    destination: Path | None,
    retain_source: bool,
    synthesizer: synth.Synthesizer,
    warming: Future[bool] | None,
    timings: Timings,
) -> Result:
    prep_config = configuration["prep"]
    artifact_config = configuration["artifacts"]
    should_play = configuration["speech"]["play"] if play is None else play

    units = textlib.chunks(source_text, int(prep_config["chunk_chars"]))
    parts = textlib.ramp(
        units,
        int(prep_config["first_chunk_chars"]),
        int(prep_config["chunk_chars"]),
    )

    audio_format, downgrade = audio.retained_format(str(artifact_config["audio_format"]))
    run: artifacts.Run | artifacts.NullRun
    if destination is not None:
        # An embedding caller keeps its own record of the run, so this one
        # writes its files into the caller's directory and claims no manifest.
        destination.mkdir(parents=True, exist_ok=True)
        run = artifacts.NullRun()
        directory: Path | None = destination
    elif artifact_config["retain"]:
        run = artifacts.Run.create(
            source,
            _settings(configuration, len(parts)),
            title=artifacts.title(source_text),
            synthesizer=_identity(synthesizer.voice),
            audio=_audio(audio_format, int(artifact_config["opus_bitrate"])),
        )
        directory = run.path
    else:
        run = artifacts.NullRun()
        directory = None

    notices = [downgrade] if downgrade and directory is not None else []
    if retain_source:
        source_path = _place(run, directory, "source", "source.txt")
        if source_path is not None:
            source_path.write_text(source_text, encoding="utf-8")
    audio_path = _place(run, directory, "audio", audio.audio_filename(audio_format))
    speech_path = _place(run, directory, "speech", "speech.txt")

    player = None
    spoken: list[str] = []
    results: list[prep.Preparation] = []
    frames_written = 0
    try:
        with ExitStack() as stack:
            run.phase("speaking")
            speech_file = None
            if speech_path is not None:
                speech_file = stack.enter_context(speech_path.open("w", encoding="utf-8"))
            prepared_stream = _prepared(configuration, parts)
            stack.callback(prepared_stream.close)
            if speech_file is not None:
                stack.callback(lambda: speech_file.write("\n") if any(spoken) else None)
            # Started before the first chunk exists so its own startup overlaps
            # preparation rather than delaying the first audible sample.
            player = audio.Player(**playback(configuration["speech"])) if should_play else None
            if player is not None:
                stack.callback(player.close)
            sink = audio.open_sink(audio_path, audio_format, int(artifact_config["opus_bitrate"]))
            if sink is not None:
                stack.callback(sink.close)

            for prepared in prepared_stream:
                if timings.first_prepared is None:
                    timings.first_prepared = timings.mark()
                    if warming is not None and not warming.result():
                        synthesizer.use_daemon = False
                results.append(prepared)
                text = prepared.text.strip()
                if text and speech_file is not None:
                    speech_file.write(("\n\n" if any(spoken) else "") + text)
                    speech_file.flush()
                spoken.append(text)
                with synthesizer.frames(prepared.text) as stream:
                    for frame in stream:
                        if timings.first_audio is None:
                            timings.first_audio = timings.mark()
                        frames_written += len(frame)
                        if player is not None:
                            player.write(frame)
                        if sink is not None:
                            sink.write(frame)
                        if player is not None and player.stopped:
                            break
                # Closing the player is how a listener says stop; synthesizing the
                # rest would only spend time on audio nobody asked to hear.
                if player is not None and player.stopped:
                    break
    except KeyboardInterrupt:
        run.phase("interrupted", audio_seconds=_seconds(frames_written))
        raise
    except BaseException as error:
        run.fail(error)
        raise
    if warming is not None and synthesizer.source == "oneshot":
        notices.append(
            "the synthesis daemon was unavailable. Using a fresh process can delay speech. "
            "Check `tts daemon status` for the log location."
        )
    speech = "\n\n".join(part for part in spoken if part) + "\n"
    stopped = player is not None and player.stopped
    timings.completed = timings.mark()
    seconds = _seconds(frames_written)
    run.phase(
        "stopped" if stopped else "complete",
        completed_at=datetime.now(UTC).isoformat(),
        timings=timings.report(),
        audio_seconds=round(seconds, 3),
        synthesis=synthesizer.source,
        preparation=preparation_report(results),
    )
    result = Result(
        speech=speech,
        run_path=directory,
        timings=timings,
        synth_source=synthesizer.source,
        preparations=results,
        audio_seconds=seconds,
        notices=notices,
        stopped=stopped,
    )
    # Synthesis outruns playback by roughly sevenfold, so the pipeline finishes
    # with most of the audio still unheard. Waiting keeps a foreground command
    # honest about when the speech is over; detaching returns to the caller.
    if player is not None and not stopped and configuration["speech"]["wait"]:
        player.wait()
    return result


def _seconds(frames_written: int) -> float:
    return frames_written / (SAMPLE_RATE * SAMPLE_WIDTH)


def _identity(voice: synth.Voice) -> dict[str, Any]:
    """What produced the audio, enough to tell whether it could again."""
    return {
        "engine": "kokoro-onnx",
        "model": f"{engine.REPOSITORY}@{engine.REVISION}",
        "voice": voice.voice,
        "lang": voice.lang,
        "gen_speed": voice.speed,
    }


def _audio(audio_format: str, bitrate: int) -> dict[str, Any]:
    described: dict[str, Any] = {"format": audio_format}
    if audio_format == "opus":
        described["bitrate"] = bitrate
    return described


def playback(speech: dict[str, Any]) -> dict[str, Any]:
    """How to start the player: the command, and what the window shows."""
    window = bool(speech["window"])
    return {
        "command": str(speech["player"]),
        "window": window,
        "cover": audio.cover_path(str(speech["cover"])) if window else None,
        "speed": float(speech["speed"]),
    }


def _settings(configuration: dict[str, Any], chunks: int) -> dict[str, Any]:
    return {
        "chunks": chunks,
        "prep": dict(configuration["prep"]),
        "speech": dict(configuration["speech"]),
        "artifacts": dict(configuration["artifacts"]),
    }
