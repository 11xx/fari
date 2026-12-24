"""Local Kokoro ONNX adapter wrapping the resident synthesis daemon."""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .. import engine, script, synth
from ..protocol import SAMPLE_RATE, SAMPLE_WIDTH
from .contract import CancelToken, SynthesisRequest

PAUSE_SECONDS = 0.300


def _split_pause_parts(
    text: str,
    cues: tuple[script.PointCue, ...],
) -> list[tuple[str, str | float]]:
    """Split ``text`` at ``pause`` point cues, dropping all non-pause cues."""
    pause_offsets = sorted(
        max(0, min(len(text), int(c.at)))
        for c in cues
        if str(c.cue).strip().lower() == "pause"
    )
    if not pause_offsets:
        return [("text", text)] if text.strip() else []
    parts: list[tuple[str, str | float]] = []
    cursor = 0
    for offset in pause_offsets:
        if offset > cursor:
            piece = text[cursor:offset].strip()
            if piece:
                parts.append(("text", piece))
        parts.append(("pause", PAUSE_SECONDS))
        cursor = offset
    if cursor < len(text):
        tail = text[cursor:].strip()
        if tail:
            parts.append(("text", tail))
    return parts


class LocalKokoroAdapter:
    """Adapter for local Kokoro-82M synthesis over ``synthd`` or one-shot."""

    route = "local:kokoro"
    sample_rate = SAMPLE_RATE

    def __init__(self, synthesizer: synth.Synthesizer) -> None:
        self._synthesizer = synthesizer

    @property
    def source(self) -> str:
        return self._synthesizer.source

    @property
    def use_daemon(self) -> bool:
        return bool(getattr(self._synthesizer, "use_daemon", True))

    @use_daemon.setter
    def use_daemon(self, value: bool) -> None:
        self._synthesizer.use_daemon = value

    def identity(self) -> dict[str, Any]:
        voice = self._synthesizer.voice
        return {
            "engine": "kokoro-onnx",
            "route": self.route,
            "model": f"{engine.REPOSITORY}@{engine.REVISION}",
            "voice": voice.voice,
            "lang": voice.lang,
            "gen_speed": voice.speed,
        }

    def privacy_claims(self) -> dict[str, Any]:
        return {"training": "none", "retention": "zero"}

    def declared_tier(self) -> str:
        return "local"

    def cost_basis(self) -> str:
        return "local"

    def render_params(self) -> dict[str, Any]:
        return {"gen_speed": self._synthesizer.voice.speed}

    def ping(self) -> bool:
        return self._synthesizer.ping()

    def _synth_kwargs(self, request: SynthesisRequest) -> dict[str, Any]:
        try:
            params = inspect.signature(self._synthesizer.frames).parameters
        except (TypeError, ValueError):
            return {}
        kwargs: dict[str, Any] = {}
        if "voice" in params and request.voice:
            kwargs["voice"] = request.voice
        if "lang" in params and request.lang:
            kwargs["lang"] = request.lang
        if "speed" in params and request.speed:
            kwargs["speed"] = request.speed
        if "device" in params and request.device:
            kwargs["device"] = request.device
        if "lead" in params and request.lead:
            kwargs["lead"] = True
        return kwargs

    @contextmanager
    def frames(
        self,
        request: SynthesisRequest,
        cancel: CancelToken | None = None,
    ) -> Iterator[Iterator[bytes]]:
        if cancel is not None and cancel.is_cancelled:
            yield iter(())
            return

        has_pauses = any(
            str(c.cue).strip().lower() == "pause"
            for seg in request.segments
            for c in seg.cues
        )
        synth_kwargs = self._synth_kwargs(request)
        registered: list[Any] = []

        def _attach(closer: Any) -> None:
            if cancel is not None:
                registered.append(closer)
                cancel.register_closer(closer)

        if not has_pauses:
            text = request.text
            try:
                with self._synthesizer.frames(text, on_closer=_attach, **synth_kwargs) as stream:
                    def _iter() -> Iterator[bytes]:
                        try:
                            for frame in stream:
                                if cancel is not None and cancel.is_cancelled:
                                    break
                                yield frame
                        except OSError:
                            if cancel is not None and cancel.is_cancelled:
                                return
                            raise

                    yield _iter()
            finally:
                if cancel is not None:
                    for closer in registered:
                        cancel.unregister_closer(closer)
            return

        plan: list[tuple[str, str | float]] = []
        for seg in request.segments:
            plan.extend(_split_pause_parts(seg.text, seg.cues))

        def _iter_with_pauses() -> Iterator[bytes]:
            try:
                for kind, payload in plan:
                    if cancel is not None and cancel.is_cancelled:
                        break
                    if kind == "pause":
                        samples = int(round(float(payload) * self.sample_rate))
                        if samples > 0:
                            yield b"\x00" * (samples * SAMPLE_WIDTH)
                        continue
                    piece = str(payload)
                    with self._synthesizer.frames(piece, on_closer=_attach, **synth_kwargs) as stream:
                        try:
                            for frame in stream:
                                if cancel is not None and cancel.is_cancelled:
                                    break
                                yield frame
                        except OSError:
                            if cancel is not None and cancel.is_cancelled:
                                return
                            raise
            finally:
                if cancel is not None:
                    for closer in registered:
                        cancel.unregister_closer(closer)

        yield _iter_with_pauses()
