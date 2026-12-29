"""The one decision of which prepared segments share a synthesis request."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from . import breaks, config as configlib

if TYPE_CHECKING:
    from .catalog import RouteSpec

# Text-to-dialogue refuses a request whose inputs total more than this.
DIALOGUE_MAX_CHARS = 2000
# A turn this short is an aside or an immediate reply, not a passage of its own.
SHORT_TURN_CHARS = 160


@dataclass(frozen=True)
class Unit:
    """The properties of one segment that grouping depends on."""

    speaker: str
    chars: int
    group: int = 0
    delivery: str = ""
    heading: bool = False
    question: bool = False
    # A segment that must be rendered alone, such as one take of a line variation.
    alone: bool = False
    # A request carries one language code, which a voice native to its accent can do without.
    language_code: str = ""
    native_accent: bool = False
    # Baseline style sent in place of the configured one, or None where it is sent as it is.
    style: str | None = None


@dataclass(frozen=True)
class PackingPolicy:
    """Request limits for one route. A policy without grouping sends every segment alone.

    A turn is an unbroken run of segments by one speaker, so a narrator reading
    an essay takes one turn however many paragraphs it has.
    """

    grouping: bool
    max_speakers: int = 1
    max_chars: int = 0
    # Zero means no limit.
    max_turns: int = 0
    # Set where one instruction directs the whole request.
    break_on_delivery: bool = False
    # Characters of source in the opening chunk and in each later one. Chunks are
    # what preparation sees, and a request never spans two of them.
    ramp: tuple[int, int] = (300, 2400)
    # Whether the opening request may hold more than its first segment.
    opening_grows: bool = True


def resolve(
    spec: RouteSpec,
    configuration: Mapping[str, Any],
    *,
    prepared: bool = False,
    no_pack: bool = False,
) -> PackingPolicy:
    """Return the request limits of ``spec``.

    Prepared text is chunked for the preparation model. Unprepared text goes
    straight to a cloud route in chunks of the size the route prefers.
    """
    # Imported here because dialects resolves routes through the catalog.
    from . import dialects

    speech, prep = configuration["speech"], configuration["prep"]
    override = int(speech.get("max_turns_per_request", -1))
    turns = spec.max_turns_per_request if override < 0 else override
    defaults = configlib.DEFAULTS["prep"]
    first, later = int(prep["first_chunk_chars"]), int(prep["chunk_chars"])
    if not prepared and not spec.is_local:
        if later == defaults["chunk_chars"]:
            later = spec.chunk_chars
        if first == defaults["first_chunk_chars"]:
            first = spec.first_chunk_chars
        later = min(later, spec.max_chars)
        first = min(first, later)
    ramp = (first, later)
    caps = spec.capabilities
    if not no_pack:
        if spec.adapter in {"gemini", "fixture"} and "multi_speaker_2" in caps:
            return PackingPolicy(True, 2, spec.max_chars, turns, ramp=ramp)
        if spec.adapter in {"elevenlabs", "fixture"} and "multi_speaker_10" in caps:
            return PackingPolicy(
                True, 10, min(spec.max_chars, DIALOGUE_MAX_CHARS), turns, ramp=ramp
            )
        if spec.adapter == "openai_speech":
            channel = dialects.dialect_for_route(spec.route, spec).delivery_channel
            return PackingPolicy(
                True,
                1,
                spec.max_chars,
                break_on_delivery=channel == "instructions",
                ramp=ramp,
                opening_grows=False,
            )
    # Local Kokoro stays alone: it speaks paragraphs separately either way, and
    # one segment per request keeps exact line timings and reusable audio.
    return PackingPolicy(False, 1, spec.max_chars, ramp=ramp)


def _turns(units: Sequence[Unit]) -> int:
    return sum(1 for i, unit in enumerate(units) if i == 0 or units[i - 1].speaker != unit.speaker)


def _compatible(policy: PackingPolicy, current: Sequence[Unit], following: Unit) -> bool:
    """Whether the two may share a request before its size is considered."""
    first = current[0]
    return (
        policy.grouping
        and not first.alone
        and not following.alone
        and following.group == first.group
        and len({unit.speaker for unit in current} | {following.speaker}) <= policy.max_speakers
        and not (policy.break_on_delivery and following.delivery != first.delivery)
        and following.style == first.style
        and (
            len({unit.language_code for unit in current} | {following.language_code}) == 1
            or all(unit.native_accent for unit in (*current, following))
        )
    )


def _fits(policy: PackingPolicy, units: Sequence[Unit]) -> bool:
    separators = 2 * (len(units) - 1) if len({unit.speaker for unit in units}) == 1 else 0
    return sum(unit.chars for unit in units) + separators <= policy.max_chars and (
        policy.max_turns <= 0 or _turns(units) <= policy.max_turns
    )


def joins(
    policy: PackingPolicy,
    current: Sequence[Unit],
    following: Unit,
    *,
    opening: bool = False,
) -> bool:
    """Whether ``following`` may be spoken by the same request as ``current``."""
    if opening and not policy.opening_grows and not current[-1].heading:
        return False
    return _compatible(policy, current, following) and _fits(policy, [*current, following])


def take(policy: PackingPolicy, upcoming: Iterable[Unit], *, opening: bool = False) -> int:
    """Return how many leading ``upcoming`` units the next request speaks.

    A run that fits is spoken whole. One that must be cut is cut where it hurts
    least: not after a heading or between a question and its short reply, not
    leaving a single short turn alone, and near an even share of the turns.
    """
    units = iter(upcoming)
    run = [next(units)]
    following: Unit | None = None
    chars = run[0].chars
    beyond = False
    for unit in units:
        if not _compatible(policy, run, unit):
            following = unit if unit.group == run[0].group else None
            break
        run.append(unit)
        chars += unit.chars
        # Text this far ahead cannot change the cut, so a long script is not read to its end.
        if chars > 2 * policy.max_chars or 0 < 3 * policy.max_turns < _turns(run):
            beyond = True
            break

    most = 1
    while most < len(run) and joins(policy, run[:most], run[most], opening=opening):
        most += 1
    if most == 1 or (most == len(run) and following is None):
        return most
    if opening and not policy.opening_grows:
        return most

    turns = _turns(run)
    crowded = 0 < policy.max_turns < turns
    share = 0
    if crowded:
        requests = -(-turns // policy.max_turns)
        share = policy.max_turns if beyond else -(-turns // requests)

    def cost(count: int) -> tuple[int, ...]:
        spoken, rest = run[:count], run[count:]
        last = spoken[-1]
        after = rest[0] if rest else following
        heading = bool(last.heading and rest and _fits(policy, [last, rest[0]]))
        reply = bool(
            last.question
            and after is not None
            and after.speaker != last.speaker
            and after.chars <= SHORT_TURN_CHARS
        )
        stranded = _short_turn(spoken) or (following is None and bool(rest) and _short_turn(rest))
        if not crowded:
            return heading, reply, stranded, -count
        left = -(-_turns(rest) // policy.max_turns)
        inside_turn = bool(rest) and rest[0].speaker == last.speaker
        return heading, reply, stranded, left, abs(_turns(spoken) - share), inside_turn, -count

    return min(range(1, most + 1), key=cost)


def _short_turn(units: Sequence[Unit]) -> bool:
    return _turns(units) == 1 and sum(unit.chars for unit in units) <= SHORT_TURN_CHARS


def plan(policy: PackingPolicy, units: Sequence[Unit]) -> list[int]:
    """Return the number of units in each request that speaks ``units`` in order."""
    counts: list[int] = []
    start = 0
    while start < len(units):
        counts.append(take(policy, units[start:], opening=start == 0))
        start += counts[-1]
    return counts


def within_horizon(ahead: float, audio: float, horizon: float) -> bool:
    """Whether a request for ``audio`` seconds may go out with ``ahead`` seconds unheard.

    A request counts for at most half the horizon. One that lasts longer than
    the horizon is then sent with half of it still to play, not into silence.
    """
    return ahead + min(audio, horizon / 2) <= horizon


def asks(text: str) -> bool:
    """Whether ``text`` ends on a question."""
    return text.rstrip(" \t\r\n" + breaks.CLOSERS).endswith(("?", "？", "؟"))
