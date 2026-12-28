"""Synthesizer adapter protocol and thread-safe cancellation primitive."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol

from .. import direction
from ..dialects import DialectProfile, render_segment_text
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
    # Send no baseline style, not even the one the adapter was built with.
    no_style: bool = False

    def baseline_style(self, own: str) -> str:
        """Return the style under every segment, given the adapter's ``own``."""
        return "" if self.no_style else (self.style or own).strip()

    @property
    def text(self) -> str:
        return "\n\n".join(segment.text for segment in self.segments if segment.text)


def merge_directions(pieces: Iterable[str]) -> str:
    """Join directions in order, leaving out any that another one already states.

    An accent worded to lead comes first whatever style surrounds it.
    """
    stated = list(dict.fromkeys(piece.strip() for piece in pieces if piece.strip()))
    return direction.join(
        piece
        for piece in stated
        if not any(
            len(other) > len(piece)
            and re.search(rf"(?:^|;\s*){re.escape(piece)}(?:\s*;|$)", other, re.IGNORECASE)
            for other in stated
        )
    )


def render_passage(segments: Sequence[Segment], dialect: DialectProfile) -> str:
    """Render one voice's segments as paragraphs, tagging a direction only where it changes.

    An inline direction holds until another replaces it, so repeating it on the
    next paragraph would direct the same words twice.
    """
    rendered = []
    standing = ""
    for segment in segments:
        style = segment.style.strip()
        rendered.append(render_segment_text(segment, dialect, include_delivery=style != standing))
        standing = style
    return "\n\n".join(rendered)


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
