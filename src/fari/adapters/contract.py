"""Synthesizer adapter protocol and thread-safe cancellation primitive."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol

from ..script import Segment


class CancelToken:
    """Cooperative cancellation token with optional socket/stream closer hooks.

    Adapters that block on network reads register a closer (such as socket
    shutdown) so cancellation from the playback loop unblocks the read promptly.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._closers: list[Callable[[], None]] = []

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def register_closer(self, closer: Callable[[], None]) -> None:
        run_now = False
        with self._lock:
            if self._event.is_set():
                run_now = True
            else:
                self._closers.append(closer)
        if run_now:
            try:
                closer()
            except Exception:
                pass

    def unregister_closer(self, closer: Callable[[], None]) -> None:
        with self._lock:
            try:
                self._closers.remove(closer)
            except ValueError:
                pass

    def cancel(self) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._event.set()
            closers = list(self._closers)
            self._closers.clear()
        for closer in closers:
            try:
                closer()
            except Exception:
                pass


@dataclass(frozen=True)
class SynthesisRequest:
    """Segment-shaped synthesis request passed to every adapter."""

    segments: tuple[Segment, ...]
    voice: str
    lang: str
    speed: float = 1.0
    device: str = "cpu"
    style: str = ""
    previous_text: str = ""
    next_text: str = ""
    speaker_voices: tuple[tuple[str, str], ...] = ()
    lexicon: tuple[tuple[str, str], ...] = ()
    seed: int | None = None
    # Set on the opening request of a reading someone is waiting to hear.
    lead: bool = False
    # BCP-47 code for engines that take one beside the direction, or empty.
    language_code: str = ""

    @property
    def text(self) -> str:
        return "\n\n".join(segment.text for segment in self.segments if segment.text)


class Adapter(Protocol):
    """Uniform streaming PCM contract implemented by local and cloud engines."""

    route: str
    sample_rate: int
    source: str
    use_daemon: bool

    def identity(self) -> dict[str, Any]: ...

    def privacy_claims(self) -> dict[str, Any]: ...

    def declared_tier(self) -> str: ...

    def cost_basis(self) -> str: ...

    def render_params(self) -> dict[str, Any]: ...

    def ping(self) -> bool: ...

    def frames(
        self,
        request: SynthesisRequest,
        cancel: CancelToken | None = None,
    ) -> AbstractContextManager[Iterator[bytes]]: ...
