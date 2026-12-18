"""Local Kokoro ONNX adapter wrapping the resident synthesis daemon."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .. import engine, synth
from ..protocol import SAMPLE_RATE
from .contract import CancelToken, SynthesisRequest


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

    @contextmanager
    def frames(
        self,
        request: SynthesisRequest,
        cancel: CancelToken | None = None,
    ) -> Iterator[Iterator[bytes]]:
        text = request.text
        if cancel is not None and cancel.is_cancelled:
            yield iter(())
            return
        registered: list[Any] = []

        def _attach(closer: Any) -> None:
            if cancel is not None:
                registered.append(closer)
                cancel.register_closer(closer)

        ctx = (
            self._synthesizer.frames(text, on_closer=_attach)
            if isinstance(self._synthesizer, synth.Synthesizer)
            else self._synthesizer.frames(text)
        )
        try:
            with ctx as stream:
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
