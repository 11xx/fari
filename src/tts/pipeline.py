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

from . import adapters, artifacts, audio, prep, script, synth, text as textlib, usage
from .adapters.contract import Adapter, CancelToken, SynthesisRequest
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
    segments: list[script.Segment] = field(default_factory=list)
    timeline: list[script.TimelineEntry] = field(default_factory=list)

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


def _source_spans(source_text: str, parts: list[str]) -> list[tuple[int, int] | None]:
    """Locate each chunk's approximate character span inside ``source_text``."""
    spans: list[tuple[int, int] | None] = []
    cursor = 0
    for part in parts:
        probe = part.strip()[:48]
        if not probe:
            spans.append(None)
            continue
        start = source_text.find(probe, cursor)
        if start < 0:
            first_word = probe.split()[0] if probe.split() else ""
            start = source_text.find(first_word, cursor) if first_word else -1
        if start < 0:
            spans.append(None)
            continue
        end = min(len(source_text), start + len(part))
        spans.append((start, end))
        cursor = end
    return spans


def speak(
    source_text: str,
    configuration: dict[str, Any],
    source: str = "text",
    play: bool | None = None,
    destination: Path | None = None,
    retain_source: bool = True,
    cancel: CancelToken | None = None,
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
    adapter = adapters.resolve(configuration, kokoro_builder=synth.build)
    # Start before chunking and file setup. Only routes backed by a resident
    # local daemon incur pre-warming; cloud and fixture routes never touch it.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-prewarm") as pool:
        warming = None
        if adapter.use_daemon and daemon["enabled"] and float(daemon["idle_timeout"]) > 0:
            warming = pool.submit(adapter.ping)
        return _speak(
            source_text, configuration, source, play, destination, retain_source,
            adapter, warming, timings, cancel or CancelToken(),
        )


def _speak(
    source_text: str,
    configuration: dict[str, Any],
    source: str,
    play: bool | None,
    destination: Path | None,
    retain_source: bool,
    adapter: Adapter,
    warming: Future[bool] | None,
    timings: Timings,
    cancel: CancelToken,
) -> Result:
    prep_config = configuration["prep"]
    speech_config = configuration["speech"]
    artifact_config = configuration["artifacts"]
    should_play = speech_config["play"] if play is None else play

    units = textlib.chunks(source_text, int(prep_config["chunk_chars"]))
    parts = textlib.ramp(
        units,
        int(prep_config["first_chunk_chars"]),
        int(prep_config["chunk_chars"]),
    )
    spans = _source_spans(source_text, parts)

    audio_format, downgrade = audio.retained_format(str(artifact_config["audio_format"]))
    run: artifacts.Run | artifacts.NullRun
    identity = adapter.identity()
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
            synthesizer=identity,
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
    script_path = _place(run, directory, "script", "script.json") if directory is not None else None
    timeline_path = (
        _place(run, directory, "timeline", "timeline.jsonl") if directory is not None else None
    )

    player = None
    spoken: list[str] = []
    results: list[prep.Preparation] = []
    segments: list[script.Segment] = []
    timeline_writer = script.TimelineWriter(timeline_path)
    frames_written = 0
    sample_rate = adapter.sample_rate
    model_id = str(identity.get("model", adapter.route))
    model_revision = model_id.partition("@")[2]
    voice_name = str(identity.get("voice", speech_config["gen_voice"]))
    lang_code = str(identity.get("lang", speech_config["gen_lang"]))
    gen_speed = float(identity.get("gen_speed", speech_config["gen_speed"]))
    gen_device = str(speech_config["gen_device"])
    render_params = adapter.render_params()
    outcome = "complete"
    try:
        with ExitStack() as stack:
            stack.callback(timeline_writer.close)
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
            player = audio.Player(**playback(speech_config)) if should_play else None
            if player is not None:
                stack.callback(player.close)
            sink = audio.open_sink(audio_path, audio_format, int(artifact_config["opus_bitrate"]))
            if sink is not None:
                stack.callback(sink.close)

            for index, prepared in enumerate(prepared_stream, start=1):
                if cancel.is_cancelled:
                    break
                if timings.first_prepared is None:
                    timings.first_prepared = timings.mark()
                    if warming is not None and not warming.result():
                        adapter.use_daemon = False
                results.append(prepared)
                text = prepared.text.strip()
                if text and speech_file is not None:
                    speech_file.write(("\n\n" if any(spoken) else "") + text)
                    speech_file.flush()
                spoken.append(text)

                span = spans[index - 1] if index - 1 < len(spans) else None
                segment = script.Segment(
                    id=f"seg-{index:04d}",
                    render_key=script.render_key(
                        route=adapter.route,
                        model=model_id,
                        model_revision=model_revision,
                        sample_rate=sample_rate,
                        lang=lang_code,
                        voice_spec=voice_name,
                        render_params=render_params,
                        style="",
                        cues=(),
                        text=prepared.text,
                    ),
                    text=prepared.text,
                    speaker="narrator",
                    lang=lang_code,
                    style="",
                    cues=(),
                    kind=script.DEFAULT_KIND,
                    source_span=span,
                )
                segments.append(segment)
                if script_path is not None:
                    script.write_script(script_path, segments)

                start_sample = frames_written // SAMPLE_WIDTH
                request = SynthesisRequest(
                    segments=(segment,),
                    voice=voice_name,
                    lang=lang_code,
                    speed=gen_speed,
                    device=gen_device,
                )
                with adapter.frames(request, cancel) as stream:
                    for frame in stream:
                        if timings.first_audio is None:
                            timings.first_audio = timings.mark()
                        frames_written += len(frame)
                        if player is not None:
                            player.write(frame)
                        if sink is not None:
                            sink.write(frame)
                        if player is not None and player.stopped:
                            cancel.cancel()
                            break
                        if cancel.is_cancelled:
                            break
                end_sample = frames_written // SAMPLE_WIDTH
                if end_sample > start_sample:
                    timeline_writer.append(
                        script.TimelineEntry(
                            segment_id=segment.id,
                            render_key=segment.render_key,
                            sample_rate=sample_rate,
                            start_sample=start_sample,
                            end_sample=end_sample,
                            speaker=segment.speaker,
                            kind=segment.kind,
                            source_span=segment.source_span,
                        )
                    )
                # Closing the player is how a listener says stop; synthesizing the
                # rest would only spend time on audio nobody asked to hear.
                if (player is not None and player.stopped) or cancel.is_cancelled:
                    break
        if (player is not None and player.stopped) or cancel.is_cancelled:
            outcome = "stopped"
    except KeyboardInterrupt:
        outcome = "interrupted"
        cancel.cancel()
        run.phase("interrupted", audio_seconds=_seconds(frames_written, sample_rate))
        raise
    except BaseException as error:
        outcome = "failed"
        cancel.cancel()
        run.fail(error)
        raise
    finally:
        seconds_so_far = _seconds(frames_written, sample_rate)
        receipt = usage.Receipt(
            stage="synth",
            route=adapter.route,
            model=model_id,
            declared_tier=adapter.declared_tier(),
            privacy_claims=adapter.privacy_claims(),
            policy_satisfied="local" if adapter.declared_tier() == "local" else "zdr",
            cost_basis=adapter.cost_basis(),
            estimated_units={"chars": len(source_text)},
            actual_units={
                "chars": sum(len(s.text) for s in segments),
                "audio_seconds": round(seconds_so_far, 3),
            },
            estimated_usd=0.0,
            actual_usd=0.0,
            run_id=run.manifest.get("id") if isinstance(run, artifacts.Run) else None,
            ephemeral=directory is None,
            outcome=outcome,
        )
        try:
            usage.record(receipt)
        except OSError as ledger_error:
            if adapter.cost_basis() == "metered":
                if outcome in {"complete", "stopped"}:
                    raise
            else:
                notices.append(f"could not record usage receipt: {ledger_error}")
    if warming is not None and adapter.source == "oneshot":
        notices.append(
            "the synthesis daemon was unavailable. Using a fresh process can delay speech. "
            "Check `tts daemon status` for the log location."
        )
    speech = "\n\n".join(part for part in spoken if part) + "\n"
    stopped = outcome == "stopped"
    timings.completed = timings.mark()
    seconds = _seconds(frames_written, sample_rate)
    run.phase(
        "stopped" if stopped else "complete",
        completed_at=datetime.now(UTC).isoformat(),
        timings=timings.report(),
        audio_seconds=round(seconds, 3),
        synthesis=adapter.source,
        preparation=preparation_report(results),
    )
    result = Result(
        speech=speech,
        run_path=directory,
        timings=timings,
        synth_source=adapter.source,
        preparations=results,
        audio_seconds=seconds,
        notices=notices,
        stopped=stopped,
        segments=segments,
        timeline=list(timeline_writer.entries),
    )
    # Synthesis outruns playback by roughly sevenfold, so the pipeline finishes
    # with most of the audio still unheard. Waiting keeps a foreground command
    # honest about when the speech is over; detaching returns to the caller.
    if player is not None and not stopped and speech_config["wait"]:
        player.wait()
    return result


def _seconds(frames_written: int, sample_rate: int = SAMPLE_RATE) -> float:
    return frames_written / (sample_rate * SAMPLE_WIDTH)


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
