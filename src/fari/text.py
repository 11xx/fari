"""Deterministic text shaping shared by preparation and synthesis."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

# Sentence-shaped runs: everything up to terminal punctuation with its trailing
# quotes or brackets, or the remaining tail when a paragraph ends unpunctuated.
SENTENCE = re.compile(r".+?(?:[.!?]+[\"')\]]*(?=\s|$)|$)", re.DOTALL)
SENTENCE_BOUNDARY = re.compile(r"[.!?]+[\"')\]]*(?=[ \t\r\n])")
CLIP_SPEC = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smc])\s*$", re.IGNORECASE)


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


def _split_paragraph(paragraph: str, limit: int) -> Iterator[str]:
    if not paragraph:
        return
    if len(paragraph) <= limit:
        yield paragraph
        return
    current = ""
    for sentence in sentences(paragraph):
        if current and len(current) + 1 + len(sentence) > limit:
            yield current
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    if current:
        yield current


def iter_chunks(source: str | Iterable[str], limit: int) -> Iterator[str]:
    """Yield ordered units of at most ``limit`` characters from text or a stream.

    When ``source`` is a string, behaves identically to ``chunks``. When
    ``source`` is an iterable of text pieces, yields units as paragraphs close
    (or as each piece arrives) so downstream synthesis can begin before the
    upstream stream finishes.
    """
    if limit <= 0:
        raise ValueError("chunk limit must be positive")
    if isinstance(source, str):
        for paragraph in unwrap(source).strip().split("\n\n"):
            yield from _split_paragraph(paragraph, limit)
        return
    current_chunk = ""
    tail = ""
    scan_pos = 0
    para_scan = 0

    def push_sentence(sentence: str) -> Iterator[str]:
        nonlocal current_chunk
        if not sentence:
            return
        if current_chunk and len(current_chunk) + 1 + len(sentence) > limit:
            yield current_chunk
            current_chunk = sentence
        else:
            current_chunk = f"{current_chunk} {sentence}" if current_chunk else sentence
        if len(current_chunk) >= limit:
            yield current_chunk
            current_chunk = ""

    def flush_paragraph(raw: str) -> Iterator[str]:
        nonlocal current_chunk
        cleaned = unwrap(raw).strip()
        if cleaned:
            for sentence in sentences(cleaned):
                yield from push_sentence(sentence)
        if current_chunk:
            yield current_chunk
            current_chunk = ""

    for piece in source:
        if not piece:
            continue
        normalized = piece.replace("\r\n", "\n")
        prev_len = len(tail)
        if tail.endswith("\r") and normalized.startswith("\n"):
            tail = tail[:-1] + "\n" + normalized[1:]
            scan_pos = min(scan_pos, max(0, prev_len - 1))
            para_scan = min(para_scan, max(0, prev_len - 2))
        else:
            tail += normalized
            para_scan = max(0, prev_len - 1)

        while True:
            split_at = tail.find("\n\n", para_scan)
            if split_at < 0:
                para_scan = max(0, len(tail) - 1)
                break
            before = tail[:split_at]
            tail = tail[split_at + 2 :]
            yield from flush_paragraph(before)
            scan_pos = 0
            para_scan = 0

        if len(current_chunk) + len(tail) >= limit:
            consumed = 0
            search_from = scan_pos
            for match in SENTENCE_BOUNDARY.finditer(tail, search_from):
                end = match.end()
                raw_sentence = tail[consumed:end]
                cleaned = unwrap(raw_sentence).strip()
                if cleaned:
                    for sentence in sentences(cleaned):
                        yield from push_sentence(sentence)
                consumed = end
            if consumed:
                tail = tail[consumed:]
                scan_pos = 0
                para_scan = max(0, len(tail) - 1)
            # Keep trailing punctuation/quotes in the next scan window in case
            # whitespace arrives on the next piece.
            scan_pos = len(tail)
            while scan_pos > 0 and tail[scan_pos - 1] in ".!?\"')]":
                scan_pos -= 1

    if tail.strip() or current_chunk:
        for raw in tail.replace("\r", "").split("\n\n"):
            yield from flush_paragraph(raw)


def chunks(text: str, limit: int) -> list[str]:
    """Split text into ordered units of at most ``limit`` characters.

    Paragraphs are the preferred boundary because both preparation and speech
    keep their meaning intact. A paragraph longer than the limit is divided at
    sentence ends, and a sentence longer still is emitted whole rather than cut
    mid-clause. Chunk size is a latency control: the first chunk determines when
    audio can start, so it bounds how long a listener waits.
    """
    return list(iter_chunks(text, limit))


def iter_ramp(units: Iterable[str], first: int, limit: int) -> Iterator[str]:
    """Regroup ordered units lazily so the first chunk is small and later ones are full.

    Audio starts once the first chunk is prepared and synthesized, so a short
    opening chunk buys a fast start. Once playback is running the pipeline is
    ahead of the listener, and larger chunks give the preparation model more
    context per request and cost fewer round trips.
    """
    budget = first
    current = ""
    for unit in units:
        if current and len(current) + 2 + len(unit) > budget:
            yield current
            current = unit
            budget = limit
        else:
            current = f"{current}\n\n{unit}" if current else unit
        if len(current) >= budget:
            yield current
            current = ""
            budget = limit
    if current:
        yield current


def ramp(units: list[str], first: int, limit: int) -> list[str]:
    """Eager form of ``iter_ramp``."""
    return list(iter_ramp(units, first, limit))


def parse_clip(spec: str) -> tuple[str, float] | None:
    """Parse ``--clip`` values like ``60s``, ``1.5m``, or ``800c``."""
    stripped = spec.strip()
    if not stripped:
        return None
    match = CLIP_SPEC.match(stripped)
    if not match:
        raise ValueError(
            f"invalid clip spec {spec!r}; use a positive duration or char count such as 60s, 1.5m, or 800c"
        )
    amount = float(match.group(1))
    unit = match.group(2).lower()
    if amount <= 0:
        raise ValueError(f"clip spec must be positive, not {spec!r}")
    if unit == "s":
        return ("seconds", amount)
    if unit == "m":
        return ("seconds", amount * 60.0)
    if amount != int(amount) or int(amount) < 1:
        raise ValueError(f"character clip must be a positive integer, not {spec!r}")
    return ("chars", float(int(amount)))


def clip_chars(units: Iterable[str], max_chars: int) -> Iterator[str]:
    """Yield text from ``units`` up to ``max_chars``, cutting at a word boundary."""
    remaining = max(0, int(max_chars))
    for unit in units:
        if remaining <= 0:
            break
        if len(unit) <= remaining:
            yield unit
            remaining -= len(unit)
            continue
        cut = unit.rfind(" ", 0, remaining + 1)
        trimmed = unit[: cut if cut > 0 else remaining].rstrip()
        if trimmed:
            yield trimmed
        break
