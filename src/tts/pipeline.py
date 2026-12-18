"""Turn text into speech that starts before the text has finished preparing.

The stages — chunking, preparation, synthesis, playback — run concurrently over
a stream of ordered chunks rather than in sequence over the whole document. The
listener waits only for the first chunk; everything after it is produced while
earlier audio is still playing.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Iterable, Iterator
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


def _prepared(configuration: dict[str, Any], chunks: Iterable[str]):
    prep_config = configuration["prep"]
    return prep.prepare_stream(
        chunks,
        str(prep_config["backend"]),
        str(prep_config["model"]),
        concurrency=int(prep_config["concurrency"]),
        max_in_flight=int(prep_config["max_in_flight"]),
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


def _peek_stream(source: Iterable[str]) -> tuple[str, Iterator[str]]:
    """Consume until the first non-empty piece so empty streams fail upfront."""
    it = iter(source)
    for piece in it:
        if piece and piece.strip():
            return piece, itertools.chain((piece,), it)
    raise ValueError("no text to speak")


def _tee_source(
    source: Iterator[str],
    source_path: Path | None,
    counter: list[int],
) -> Iterator[str]:
    """Stream incoming text pieces while recording them to ``source.txt``."""
    handle = source_path.open("w", encoding="utf-8") if source_path is not None else None
    try:
        for piece in source:
            if piece:
                counter[0] += len(piece)
                if handle is not None:
                    handle.write(piece)
                    handle.flush()
                yield piece
    finally:
        if handle is not None:
            handle.close()


def _record_prep_receipts(
    results: list[prep.Preparation],
    *,
    run_id: str | None,
    ephemeral: bool,
    outcome: str,
    notices: list[str],
) -> None:
    grouped: dict[tuple[str, str], dict[str, int]] = {}
    for item in results:
        if item.requested_backend in {"none", "deterministic"}:
            continue
        applied = item.applied_backend
        if applied == "deterministic" and not item.usage_units:
            continue
        backend = item.requested_backend if applied == "deterministic" else applied
        key = (backend, item.model)
        acc = grouped.setdefault(key, {"chunks": 0, "input_chars": 0, "output_chars": 0})
        acc["chunks"] += 1
        acc["input_chars"] += int(item.usage_units.get("input_chars", 0))
        acc["output_chars"] += int(item.usage_units.get("output_chars", 0))
    for (backend, model), units in grouped.items():
        cost_basis = prep.backend_cost_basis(backend)
        receipt = usage.Receipt(
            stage="prep",
            route=f"prep:{backend}",
            model=model or backend,
            declared_tier="subscription" if cost_basis == "subscription" else "unknown",
            privacy_claims=prep.backend_privacy_claims(backend),
            policy_satisfied="local" if cost_basis == "local" else "unverified",
            cost_basis=cost_basis,
            estimated_units={"chunks": units["chunks"], "chars": units["input_chars"]},
            actual_units=units,
            estimated_usd=0.0,
            actual_usd=0.0,
            run_id=run_id,
            ephemeral=ephemeral,
            outcome=outcome,
        )
        try:
            usage.record(receipt)
        except OSError as error:
            notices.append(f"could not record prep receipt: {error}")


def speak(
    source_text: str | Iterable[str],
    configuration: dict[str, Any],
    source: str = "text",
    play: bool | None = None,
    destination: Path | None = None,
    retain_source: bool = True,
    cancel: CancelToken | None = None,
) -> Result:
    """Speak ``source_text`` (string or stream), returning once synthesis completes.

    ``destination`` lets an embedding program own the run directory: artifacts
    are written there and reported back, and no separate run is recorded. Such a
    caller often already keeps the input under a name of its own, and clears
    ``retain_source`` rather than have the same text stored twice.
    """
    clip = textlib.parse_clip(str(configuration["speech"].get("clip", "")))
    if isinstance(source_text, str):
        if not source_text.strip():
            raise ValueError("no text to speak")
        opening = source_text
        stream_source: str | Iterator[str] = source_text
    else:
        opening, stream_source = _peek_stream(source_text)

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
            stream_source,
            opening,
            configuration,
            source,
            play,
            destination,
            retain_source,
            adapter,
            warming,
            timings,
            cancel or CancelToken(),
            clip,
        )


def _speak(
    stream_source: str | Iterator[str],
    opening_text: str,
    configuration: dict[str, Any],
    source: str,
    play: bool | None,
    destination: Path | None,
    retain_source: bool,
    adapter: Adapter,
    warming: Future[bool] | None,
    timings: Timings,
    cancel: CancelToken,
    clip: tuple[str, float] | None,
) -> Result:
    prep_config = configuration["prep"]
    speech_config = configuration["speech"]
    artifact_config = configuration["artifacts"]
    should_play = speech_config["play"] if play is None else play
    is_streaming = not isinstance(stream_source, str)
    source_chars = [len(stream_source) if isinstance(stream_source, str) else 0]

    chunk_limit = int(prep_config["chunk_chars"])
    first_limit = int(prep_config["first_chunk_chars"])

    spans: list[tuple[int, int] | None] = []
    if not is_streaming:
        assert isinstance(stream_source, str)
        units = textlib.chunks(stream_source, chunk_limit)
        if clip is not None and clip[0] == "chars":
            units = list(textlib.clip_chars(units, int(clip[1])))
        parts_list = textlib.ramp(units, first_limit, chunk_limit)
        spans = _source_spans(stream_source, parts_list)
        parts_iter: Iterable[str] = parts_list
        initial_chunk_count: int | None = len(parts_list)
    else:
        initial_chunk_count = None

    sample_rate = adapter.sample_rate
    max_audio_bytes: int | None = None
    if clip is not None and clip[0] == "seconds":
        max_samples = int(round(clip[1] * sample_rate))
        if max_samples < 1:
            raise ValueError(f"clip duration {clip[1]}s is shorter than one audio sample at {sample_rate} Hz")
        max_audio_bytes = max_samples * SAMPLE_WIDTH

    run_cancel = CancelToken()
    caller_cancel = cancel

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
            _settings(configuration, initial_chunk_count),
            title=artifacts.title(opening_text),
            synthesizer=identity,
            audio=_audio(audio_format, int(artifact_config["opus_bitrate"])),
        )
        directory = run.path
    else:
        run = artifacts.NullRun()
        directory = None

    notices = [downgrade] if downgrade and directory is not None else []
    source_path: Path | None = None
    if retain_source:
        source_path = _place(run, directory, "source", "source.txt")
        if source_path is not None and not is_streaming:
            assert isinstance(stream_source, str)
            source_path.write_text(stream_source, encoding="utf-8")

    if is_streaming:
        assert not isinstance(stream_source, str)
        teed = _tee_source(stream_source, source_path if retain_source else None, source_chars)
        unit_stream = textlib.iter_chunks(teed, chunk_limit)
        if clip is not None and clip[0] == "chars":
            unit_stream = textlib.clip_chars(unit_stream, int(clip[1]))
        parts_iter = textlib.iter_ramp(unit_stream, first_limit, chunk_limit)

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
    clip_hit = False
    model_id = str(identity.get("model", adapter.route))
    model_revision = model_id.partition("@")[2]
    voice_name = str(identity.get("voice", speech_config["gen_voice"]))
    lang_code = str(identity.get("lang", speech_config["gen_lang"]))
    gen_speed = float(identity.get("gen_speed", speech_config["gen_speed"]))
    gen_device = str(speech_config["gen_device"])
    render_params = adapter.render_params()
    outcome = "complete"
    try:
        caller_cancel.register_closer(run_cancel.cancel)
        with ExitStack() as stack:
            stack.callback(caller_cancel.unregister_closer, run_cancel.cancel)
            stack.callback(timeline_writer.close)
            run.phase("speaking")
            speech_file = None
            if speech_path is not None:
                speech_file = stack.enter_context(speech_path.open("w", encoding="utf-8"))
            prepared_stream = _prepared(configuration, parts_iter)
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
                if run_cancel.is_cancelled:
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
                with adapter.frames(request, run_cancel) as stream:
                    for frame in stream:
                        if max_audio_bytes is not None:
                            remaining_bytes = max_audio_bytes - frames_written
                            if remaining_bytes <= 0:
                                clip_hit = True
                                run_cancel.cancel()
                                break
                            if len(frame) >= remaining_bytes:
                                frame = frame[: remaining_bytes - (remaining_bytes % SAMPLE_WIDTH)]
                                clip_hit = True
                        if frame:
                            if timings.first_audio is None:
                                timings.first_audio = timings.mark()
                            frames_written += len(frame)
                            if player is not None:
                                player.write(frame)
                            if sink is not None:
                                sink.write(frame)
                        if clip_hit:
                            run_cancel.cancel()
                            break
                        if player is not None and player.stopped:
                            run_cancel.cancel()
                            break
                        if run_cancel.is_cancelled:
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
                if clip_hit or (player is not None and player.stopped) or run_cancel.is_cancelled:
                    break
        if not clip_hit and ((player is not None and player.stopped) or run_cancel.is_cancelled):
            outcome = "stopped"
    except KeyboardInterrupt:
        outcome = "interrupted"
        run_cancel.cancel()
        run.phase("interrupted", audio_seconds=_seconds(frames_written, sample_rate))
        raise
    except BaseException as error:
        outcome = "failed"
        run_cancel.cancel()
        run.fail(error)
        raise
    finally:
        run_id = run.manifest.get("id") if isinstance(run, artifacts.Run) else None
        seconds_so_far = _seconds(frames_written, sample_rate)
        receipt = usage.Receipt(
            stage="synth",
            route=adapter.route,
            model=model_id,
            declared_tier=adapter.declared_tier(),
            privacy_claims=adapter.privacy_claims(),
            policy_satisfied="local" if adapter.declared_tier() == "local" else "zdr",
            cost_basis=adapter.cost_basis(),
            estimated_units={"chars": source_chars[0]},
            actual_units={
                "chars": sum(len(s.text) for s in segments),
                "audio_seconds": round(seconds_so_far, 3),
            },
            estimated_usd=0.0,
            actual_usd=0.0,
            run_id=run_id,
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
        _record_prep_receipts(
            results,
            run_id=run_id,
            ephemeral=directory is None,
            outcome=outcome,
            notices=notices,
        )
    if warming is not None and adapter.source == "oneshot":
        notices.append(
            "the synthesis daemon was unavailable. Using a fresh process can delay speech. "
            "Check `tts daemon status` for the log location."
        )
    speech = "\n\n".join(part for part in spoken if part) + "\n"
    stopped = outcome == "stopped"
    timings.completed = timings.mark()
    seconds = _seconds(frames_written, sample_rate)
    if isinstance(run, artifacts.Run) and run.manifest["settings"].get("chunks") is None:
        run.manifest["settings"]["chunks"] = len(segments)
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


def _settings(configuration: dict[str, Any], chunks: int | None) -> dict[str, Any]:
    return {
        "chunks": chunks,
        "prep": dict(configuration["prep"]),
        "speech": dict(configuration["speech"]),
        "artifacts": dict(configuration["artifacts"]),
    }
