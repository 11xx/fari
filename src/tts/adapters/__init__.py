"""Synthesizer adapter registry and route resolution."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .. import synth
from .contract import Adapter, CancelToken, SynthesisRequest
from .fixture import FixtureAdapter
from .local_kokoro import LocalKokoroAdapter

LOCAL_ROUTE = "local:kokoro"
FIXTURE_ROUTES = frozenset({"fixture:silence", "fixture:tone"})


def resolve(
    configuration: dict[str, Any],
    *,
    kokoro_builder: Callable[[dict[str, Any], dict[str, Any]], synth.Synthesizer] | None = None,
) -> Adapter:
    """Resolve and construct the synthesis adapter for ``configuration``.

    The route is checked before touching Kokoro so non-local and fixture routes
    never require ``make synth`` or pre-warm ``synthd``.
    """
    speech = configuration["speech"]
    route = str(speech.get("route", LOCAL_ROUTE)) or LOCAL_ROUTE
    if route == LOCAL_ROUTE:
        builder = synth.build if kokoro_builder is None else kokoro_builder
        return LocalKokoroAdapter(builder(speech, configuration["daemon"]))
    if route in FIXTURE_ROUTES:
        return FixtureAdapter(
            route=route,
            voice=str(speech["gen_voice"]),
            lang=str(speech["gen_lang"]),
            speed=float(speech["gen_speed"]),
        )
    raise ValueError(f"unknown synthesis route: {route}")


__all__ = [
    "Adapter",
    "CancelToken",
    "FIXTURE_ROUTES",
    "FixtureAdapter",
    "LOCAL_ROUTE",
    "LocalKokoroAdapter",
    "SynthesisRequest",
    "resolve",
]
