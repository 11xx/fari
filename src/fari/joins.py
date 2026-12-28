"""Measure what a listener hears where two rendered lines meet."""

from __future__ import annotations

import array
import math
import sys
from collections.abc import Mapping
from typing import Any

from . import export, library
from .protocol import SAMPLE_WIDTH

MIN_SILENCE_MS = 100
MAX_SILENCE_MS = 2500
MAX_LEVEL_JUMP_DB = 6.0
# Speech that is louder than this in the outermost milliseconds was cut mid-sound.
CLIPPED_EDGE_DB = -35.0
EDGE_MS = 5
LEVEL_WINDOW_S = 2.0
SILENCE_DB = -40.0


def _is_loud(pcm: bytes) -> bool:
    level = _level_db(pcm)
    return level is not None and level > CLIPPED_EDGE_DB


def _level_db(pcm: bytes) -> float | None:
    """RMS level of the audible samples, or ``None`` when nothing is audible."""
    samples = array.array("h", pcm[: len(pcm) - len(pcm) % SAMPLE_WIDTH])
    if sys.byteorder == "big":
        samples.byteswap()
    floor = 32768 * 10 ** (SILENCE_DB / 20)
    audible = [s * s for s in samples if abs(s) > floor]
    if not audible:
        return None
    return 10 * math.log10(sum(audible) / len(audible) / 32768**2)


def _take_pcm(take: library.Take, rate: int) -> bytes:
    pcm = export.assemble_lossless_pcm(take, rate)
    if pcm is not None:
        return pcm
    source = take.lossless_audio or take.audio
    if source is None:
        raise FileNotFoundError(f"take {take.id} kept no audio")
    return export.decode_pcm(source, rate)


def check_take(take: library.Take) -> list[dict[str, Any]]:
    """Report silence, cut-off edges and level change at every join of ``take``.

    Lines that share one request have no exact boundary. Their joins are
    listed with ``measured`` false instead of being judged by an estimate.
    """
    timeline = export.read_timeline(take)
    if len(timeline) < 2:
        return []
    rate = export.take_sample_rate(take, timeline)
    pcm = _take_pcm(take, rate)

    def line(entry: Mapping[str, Any]) -> bytes:
        return pcm[int(entry["start_sample"]) * SAMPLE_WIDTH : int(entry["end_sample"]) * SAMPLE_WIDTH]

    window = int(LEVEL_WINDOW_S * rate) * SAMPLE_WIDTH
    edge = max(1, rate * EDGE_MS // 1000) * SAMPLE_WIDTH
    report: list[dict[str, Any]] = []
    for left, right in zip(timeline, timeline[1:]):
        join: dict[str, Any] = {
            "before": left.get("alias") or left["segment_id"],
            "after": right.get("alias") or right["segment_id"],
            "at_seconds": round(int(right["start_sample"]) / rate, 3),
            "measured": True,
            "issues": [],
        }
        report.append(join)
        if left.get("extent") == "estimated" and right.get("extent") == "estimated" and (
            left["end_sample"] == right["start_sample"]
        ):
            join["measured"] = False
            continue
        tail, head = line(left)[-window:], line(right)[:window]
        ending = export.find_trim_bounds(tail, rate, threshold_db=SILENCE_DB)
        opening = export.find_trim_bounds(head, rate, threshold_db=SILENCE_DB)
        quiet_tail = ending.total_samples if ending.all_silent else ending.trimmed_tail_samples
        quiet_head = opening.total_samples if opening.all_silent else opening.trimmed_head_samples
        gap = int(right["start_sample"]) - int(left["end_sample"])
        silence_ms = round((quiet_tail + gap + quiet_head) * 1000 / rate)
        join["silence_ms"] = silence_ms
        if silence_ms < MIN_SILENCE_MS:
            join["issues"].append("too_little_silence")
        elif silence_ms > MAX_SILENCE_MS:
            join["issues"].append("too_much_silence")
        if _is_loud(tail[-edge:]):
            join["issues"].append("clipped_end")
        if _is_loud(head[:edge]):
            join["issues"].append("clipped_start")
        levels = _level_db(tail), _level_db(head)
        if levels[0] is not None and levels[1] is not None:
            join["level_jump_db"] = round(levels[1] - levels[0], 1)
            if abs(join["level_jump_db"]) > MAX_LEVEL_JUMP_DB:
                join["issues"].append("level_jump")
    return report
