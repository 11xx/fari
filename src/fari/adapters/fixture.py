"""Zero-cost deterministic fixture adapter for offline testing without Kokoro."""

from __future__ import annotations

import math
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from ..protocol import SAMPLE_RATE, SAMPLE_WIDTH
from .contract import CancelToken, SynthesisRequest


class FixtureAdapter:
    """Produces deterministic PCM without touching ``synthd`` or any model files."""

    sample_rate = SAMPLE_RATE

    def __init__(
        self,
        route: str = "fixture:silence",
        voice: str = "fixture",
        lang: str = "a",
        speed: float = 1.0,
        chars_per_second: float = 15.0,
    ) -> None:
        if route not in {"fixture:silence", "fixture:tone"}:
            raise ValueError(f"unknown fixture route: {route}")
        self.route = route
        self._voice = voice
        self._lang = lang
        self._speed = speed
        self._chars_per_second = max(1.0, chars_per_second)
        self.source = "fixture"
        self.use_daemon = False

    def identity(self) -> dict[str, Any]:
        return {
            "engine": "fixture",
            "route": self.route,
            "model": self.route,
            "voice": self._voice,
            "lang": self._lang,
            "gen_speed": self._speed,
        }

    def privacy_claims(self) -> dict[str, Any]:
        return {"training": "none", "retention": "zero"}

    def declared_tier(self) -> str:
        return "local"

    def cost_basis(self) -> str:
        return "fixture"

    def render_params(self) -> dict[str, Any]:
        return {"gen_speed": self._speed, "chars_per_second": self._chars_per_second}

    def ping(self) -> bool:
        return False

    def _synthesize_pcm(self, text: str, *, seed: int | None = None) -> bytes:
        duration = max(0.05, len(text.strip()) / self._chars_per_second / max(0.25, self._speed))
        samples = max(1, int(round(duration * self.sample_rate)))
        if self.route == "fixture:silence":
            return b"\x00" * (samples * SAMPLE_WIDTH)
        # The whole 31-bit seed sets the pitch, so different seeds never share a tone.
        freq = 440.0 if seed is None else 440.0 + int(seed) / 2**31 * 220.0
        amp = 4000
        return b"".join(
            struct.pack("<h", int(amp * math.sin(2.0 * math.pi * freq * i / self.sample_rate)))
            for i in range(samples)
        )

    @contextmanager
    def frames(
        self,
        request: SynthesisRequest,
        cancel: CancelToken | None = None,
    ) -> Iterator[Iterator[bytes]]:
        pcm = self._synthesize_pcm(request.text, seed=request.seed)
        chunk_bytes = self.sample_rate * SAMPLE_WIDTH // 10  # 100 ms frames

        def _iter() -> Iterator[bytes]:
            for offset in range(0, len(pcm), chunk_bytes):
                if cancel is not None and cancel.is_cancelled:
                    break
                yield pcm[offset : offset + chunk_bytes]

        yield _iter()
