"""Deterministic text shaping shared by preparation and synthesis."""

from __future__ import annotations

import re

# Sentence-shaped runs: everything up to terminal punctuation with its trailing
# quotes or brackets, or the remaining tail when a paragraph ends unpunctuated.
SENTENCE = re.compile(r".+?(?:[.!?]+[\"')\]]*(?=\s|$)|$)", re.DOTALL)


def clean(text: str) -> str:
    """Normalize line endings and strip leading, trailing, and right-edge blanks."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + ("\n" if lines else "")


def unwrap(text: str) -> str:
    """Join visual line wraps while keeping blank-line paragraph boundaries."""
    paragraphs = []
    for paragraph in text.replace("\r\n", "\n").strip().split("\n\n"):
        lines = [" ".join(line.split()) for line in paragraph.splitlines()]
        joined = " ".join(line for line in lines if line)
        if joined:
            paragraphs.append(joined)
    return "\n\n".join(paragraphs) + ("\n" if paragraphs else "")


def sentences(paragraph: str) -> list[str]:
    return [match.group().strip() for match in SENTENCE.finditer(paragraph.strip()) if match.group().strip()]


def chunks(text: str, limit: int) -> list[str]:
    """Split text into ordered units of at most ``limit`` characters.

    Paragraphs are the preferred boundary because both preparation and speech
    keep their meaning intact. A paragraph longer than the limit is divided at
    sentence ends, and a sentence longer still is emitted whole rather than cut
    mid-clause. Chunk size is a latency control: the first chunk determines when
    audio can start, so it bounds how long a listener waits.
    """
    if limit <= 0:
        raise ValueError("chunk limit must be positive")
    units: list[str] = []
    for paragraph in unwrap(text).strip().split("\n\n"):
        if not paragraph:
            continue
        if len(paragraph) <= limit:
            units.append(paragraph)
            continue
        current = ""
        for sentence in sentences(paragraph):
            if current and len(current) + 1 + len(sentence) > limit:
                units.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}" if current else sentence
        if current:
            units.append(current)
    return units


def ramp(units: list[str], first: int, limit: int) -> list[str]:
    """Regroup ordered units so the first chunk is small and later ones are full.

    Audio starts once the first chunk is prepared and synthesized, so a short
    opening chunk buys a fast start. Once playback is running the pipeline is
    ahead of the listener, and larger chunks give the preparation model more
    context per request and cost fewer round trips.
    """
    if not units:
        return []
    grouped: list[str] = []
    budget = first
    current = ""
    for unit in units:
        if current and len(current) + 2 + len(unit) > budget:
            grouped.append(current)
            current = unit
            budget = limit
        else:
            current = f"{current}\n\n{unit}" if current else unit
    if current:
        grouped.append(current)
    return grouped
