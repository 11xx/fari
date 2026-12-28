"""Replay request latencies through a model of the render window, without a network.

Time is simulated, so equal inputs always give equal results. Source chunks and
requests come from the real chunker and grouping policy. The model covers one
prepared reading on a streaming cloud route: preparation runs in order, a bounded
window of requests runs at once, only the head request streams to the player, and
the horizon holds back requests that would run too far ahead of the playhead.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fari import packing, text as textlib

STEP = 0.05
SENTENCE = "The harbour lights came on one by one while the last boats turned for home. "


@dataclass(frozen=True)
class Conditions:
    """Latencies are cycled, so a short list describes a long reading."""

    prep: Sequence[float] = (1.5, 3.0, 2.0, 2.5)
    first_byte: Sequence[float] = (2.0,)
    rate: Sequence[float] = (3.0, 5.0, 4.0)
    chars_per_second: float = 15.0
    in_flight: int = 3
    horizon: float = 90.0
    speed: float = 1.0
    # Whether the player waits while the window blocks on preparation.
    prep_blocks_audio: bool = True


@dataclass
class _Request:
    audio: float
    first_byte_at: float
    rate: float
    emitted: float = 0.0

    def received(self, now: float) -> float:
        return min(self.audio, max(0.0, now - self.first_byte_at) * self.rate)


@dataclass(frozen=True)
class Outcome:
    requests: int
    first_audio: float
    # Least listening time left in the player when a later request began.
    headroom: float
    underruns: int
    silence: float


def reading(chars: int, paragraph: int = 400) -> str:
    block = (SENTENCE * (paragraph // len(SENTENCE) + 1))[:paragraph].rsplit(" ", 1)[0].rstrip(".") + "."
    return "\n\n".join([block] * max(1, chars // paragraph))


def requests_for(text: str, ramp: tuple[int, int], policy: packing.PackingPolicy) -> list[list[int]]:
    """Return the characters of each request, listed per source chunk."""
    first, later = ramp
    parts = textlib.ramp(textlib.chunks(text, later), first, later)
    chunks = []
    for part in parts:
        units = [packing.Unit("narrator", len(p)) for p in part.split("\n\n")]
        sizes, start = [], 0
        for count in packing.plan(policy, units):
            sizes.append(sum(u.chars for u in units[start : start + count]))
            start += count
        chunks.append(sizes)
    return chunks


def simulate(chunks: Sequence[Sequence[int]], given: Conditions) -> Outcome:
    now = written = playhead = stalled = 0.0
    first_audio: float | None = None
    margins: list[float] = []
    underruns = 0
    pulled = submitted = 0
    prep_ready = given.prep[0]
    pending: list[int] = []
    window: list[_Request] = []
    total = sum(map(sum, chunks)) / given.chars_per_second

    def play_until(moment: float) -> None:
        nonlocal now, playhead, stalled
        if first_audio is not None:
            wanted = playhead + (moment - now) * given.speed
            stalled += max(0.0, wanted - written) / given.speed
            playhead = min(wanted, written)
        now = moment

    def write(request: _Request) -> None:
        nonlocal written, first_audio, stalled, underruns, silence
        fresh = request.received(now) - request.emitted
        if fresh <= 1e-9:
            return
        if first_audio is None:
            first_audio = now
        elif request.emitted == 0.0:
            margins.append((written - playhead) / given.speed - stalled)
        if stalled > 1e-6:
            underruns += 1
            silence += stalled
        stalled = 0.0
        request.emitted += fresh
        written += fresh

    def emit() -> None:
        while window:
            write(window[0])
            if window[0].emitted < window[0].audio - 1e-9:
                return
            window.pop(0)

    silence = 0.0
    while written < total - 1e-6:
        while len(window) < given.in_flight and (pending or pulled < len(chunks)):
            if not pending:
                if not given.prep_blocks_audio and window and prep_ready > now:
                    break
                play_until(max(now, prep_ready))
                pending = list(chunks[pulled])
                pulled += 1
                # A chunk carries the cast of the one before it, so it starts when that is taken.
                prep_ready = now + given.prep[pulled % len(given.prep)]
            audio = pending[0] / given.chars_per_second
            ahead = written - playhead + sum(r.audio - r.emitted for r in window)
            caught_up = not window and written <= playhead + 1e-9
            if (
                first_audio is not None
                and not caught_up
                and not packing.within_horizon(ahead, audio, given.horizon)
            ):
                break
            pending.pop(0)
            window.append(
                _Request(
                    audio,
                    now + given.first_byte[submitted % len(given.first_byte)],
                    given.rate[submitted % len(given.rate)],
                )
            )
            submitted += 1
        emit()
        play_until(now + STEP)
    return Outcome(
        requests=sum(map(len, chunks)),
        first_audio=round(first_audio or 0.0, 2),
        headroom=round(min(margins, default=0.0), 2),
        underruns=underruns,
        silence=round(silence, 2),
    )


def main() -> None:
    numbers = lambda raw: tuple(float(part) for part in raw.split(","))  # noqa: E731
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chars", type=int, default=24000)
    parser.add_argument("--prep", type=numbers, default=Conditions.prep, help="seconds per chunk, cycled")
    parser.add_argument("--first-byte", type=numbers, default=Conditions.first_byte, help="seconds per request, cycled")
    parser.add_argument("--rate", type=numbers, default=Conditions.rate, help="audio seconds per second, cycled")
    parser.add_argument("--in-flight", type=int, default=Conditions.in_flight)
    parser.add_argument("--horizon", type=float, default=Conditions.horizon)
    parser.add_argument("--prep-overlaps-audio", action="store_true", help="model a window that never blocks on preparation")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    given = Conditions(
        args.prep, args.first_byte, args.rate, in_flight=args.in_flight, horizon=args.horizon,
        prep_blocks_audio=not args.prep_overlaps_audio,
    )
    policy = packing.PackingPolicy(True, 2, 4000, 6)
    text = reading(args.chars)
    rows = []
    for name, ramp in {"300 then 2400": (300, 2400), "300": (300, 300), "1000": (1000, 1000), "2400": (2400, 2400)}.items():
        for speed in (1.0, 1.5, 2.0):
            outcome = simulate(requests_for(text, ramp, policy), replace(given, speed=speed))
            rows.append({"chunks": name, "speed": speed, **vars(outcome)})
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print("| chunks | speed | requests | first audio | least headroom | underruns | added silence |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print("| {chunks} | {speed}x | {requests} | {first_audio} s | {headroom} s | {underruns} | {silence} s |".format(**row))


if __name__ == "__main__":
    main()
