"""Minimum pauses between independent mono PCM requests."""

from __future__ import annotations

import re

from .export import find_trim_bounds
from .jobs import JobSegment
from .script import Segment


def pause_ms(previous: Segment | JobSegment | None, current: Segment | JobSegment, source: str = "") -> int:
    """Classify the boundary, using original whitespace when spans are available."""
    if previous is None:
        return 0
    separator = ""
    if source and previous.source_span and current.source_span:
        separator = source[previous.source_span[1]:current.source_span[0]]
    if re.search(r"(?m)^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*\r?$", separator):
        return 850
    if "heading" in {previous.kind, current.kind}:
        return 600
    if previous.speaker.casefold() != current.speaker.casefold():
        return 450
    if separator.strip() == "" and separator and "\n\n" not in separator.replace("\r", ""):
        return 300
    return 600


class RequestPauses:
    """Count existing silence on both sides before emitting any missing gap.

    Quiet leading frames are held only until the target is met or sound starts.
    Gap samples stay separate from the original frames for accounting and caching.
    """

    def __init__(self, rate: int) -> None:
        self.rate = rate
        self.trailing = 0
        self.pending = bytearray()
        self.inserted = 0
        self.needed = 0

    def begin(self, milliseconds: int) -> None:
        self.needed = max(0, round(milliseconds * self.rate / 1000) - self.trailing)
        self.inserted = 0
        self.pending.clear()

    def feed(self, pcm: bytes) -> tuple[int, bytes]:
        """Return the prefix gap in samples and any ready original PCM."""
        if not pcm:
            return 0, b""
        bounds = find_trim_bounds(pcm, self.rate, threshold_db=-40)
        if bounds.all_silent:
            self.trailing += bounds.total_samples
            self.needed = max(0, self.needed - bounds.total_samples)
            if self.needed:
                self.pending.extend(pcm)
                return 0, b""
        else:
            self.trailing = bounds.trimmed_tail_samples
        gap = max(0, self.needed - bounds.trimmed_head_samples)
        self.needed = 0
        self.inserted += gap
        if self.pending:
            pcm = self.finish() + pcm
        return gap, pcm

    def finish(self) -> bytes:
        """Release any remaining all-quiet request without extending it."""
        pcm = bytes(self.pending)
        self.pending.clear()
        return pcm
