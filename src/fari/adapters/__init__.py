"""Synthesizer adapter registry and route resolution."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .. import catalog, credentials, synth
from .contract import Adapter, CancelToken, SynthesisRequest
from .fixture import FixtureAdapter
from .gemini import GeminiTTSAdapter
from .local_kokoro import LocalKokoroAdapter
from .openai_speech import OpenAISpeechAdapter

LOCAL_ROUTE = "local:kokoro"
FIXTURE_ROUTES = frozenset({"fixture:silence", "fixture:tone"})


def resolve(
    configuration: dict[str, Any],
    *,
    kokoro_builder: Callable[[dict[str, Any], dict[str, Any]], synth.Synthesizer] | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    zdr_fetcher: Callable[[str, str, dict[str, str] | None], Any] | None = None,
) -> Adapter:
    """Resolve and construct the synthesis adapter for ``configuration``.

    The route is checked before touching Kokoro so non-local and fixture routes
    never require ``make synth`` or pre-warm ``synthd``.
    """
    speech = configuration["speech"]
    routing = configuration.get("routing", {})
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
    spec = catalog.get_route(route, catalog=route_catalog)
    cred = credentials.resolve_credential(
        spec.provider,
        auth_host=spec.auth_host,
        env_vars=spec.env_vars,
        keys_config=configuration.get("keys", {}),
    )
    voice = str(speech.get("gen_voice") or "")
    if voice == "af_heart" and spec.default_voice and spec.provider != "local":
        voice = spec.default_voice
    style = str(speech.get("style", ""))
    zdr = bool(routing.get("zdr", True))
    allow_training = str(routing.get("training", "forbid")).strip().lower() == "allow"
    if spec.adapter == "openai_speech":
        return OpenAISpeechAdapter(
            spec,
            cred,
            zdr=zdr,
            allow_training=allow_training,
            voice=voice or spec.default_voice,
            style=style,
            zdr_fetcher=zdr_fetcher,
        )
    if spec.adapter == "gemini":
        return GeminiTTSAdapter(
            spec,
            cred,
            voice=voice or spec.default_voice,
            style=style,
            cast=configuration.get("cast", {}),
        )
    raise ValueError(f"unsupported adapter {spec.adapter!r} for route {route!r}")


__all__ = [
    "Adapter",
    "CancelToken",
    "FIXTURE_ROUTES",
    "FixtureAdapter",
    "GeminiTTSAdapter",
    "LOCAL_ROUTE",
    "LocalKokoroAdapter",
    "OpenAISpeechAdapter",
    "SynthesisRequest",
    "resolve",
]
