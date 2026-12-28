"""The one decision of which prepared segments share a synthesis request."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .catalog import RouteSpec

# Text-to-dialogue refuses a request whose inputs total more than this.
DIALOGUE_MAX_CHARS = 2000


@dataclass(frozen=True)
class Unit:
    """The properties of one segment that grouping depends on."""

    speaker: str
    chars: int
    group: int = 0
    # A segment that must be rendered alone, such as one take of a line variation.
    alone: bool = False


@dataclass(frozen=True)
class PackingPolicy:
    """Request limits for one route. A policy without grouping sends every segment alone."""

    grouping: bool
    max_speakers: int = 1
    max_chars: int = 0


def resolve(spec: RouteSpec, *, no_pack: bool = False) -> PackingPolicy:
    """Return the request limits of ``spec``."""
    caps = spec.capabilities
    if not no_pack:
        if spec.adapter in {"gemini", "fixture"} and "multi_speaker_2" in caps:
            return PackingPolicy(True, 2, spec.max_chars)
        if spec.adapter in {"elevenlabs", "fixture"} and "multi_speaker_10" in caps:
            return PackingPolicy(True, 10, min(spec.max_chars, DIALOGUE_MAX_CHARS))
    return PackingPolicy(False, 1, spec.max_chars)


def joins(policy: PackingPolicy, current: Sequence[Unit], following: Unit) -> bool:
    """Whether ``following`` may be spoken by the same request as ``current``."""
    first = current[0]
    if not policy.grouping or first.alone or following.alone or following.group != first.group:
        return False
    speakers = {unit.speaker for unit in current} | {following.speaker}
    if len(speakers) > policy.max_speakers:
        return False
    separator = 2 if len(speakers) == 1 else 0
    return sum(unit.chars for unit in current) + separator + following.chars <= policy.max_chars


def take(policy: PackingPolicy, upcoming: Iterable[Unit]) -> int:
    """Return how many leading ``upcoming`` units the next request speaks."""
    units = iter(upcoming)
    current = [next(units)]
    for unit in units:
        if not joins(policy, current, unit):
            break
        current.append(unit)
    return len(current)
