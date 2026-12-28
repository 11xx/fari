"""No adapter gives an engine the same direction twice."""

from __future__ import annotations

import json

import pytest

from fari import adapters, catalog, credentials, script
from fari.adapters.contract import SynthesisRequest, merge_directions
from fari.adapters.elevenlabs import ElevenLabsAdapter

CREDENTIAL = credentials.ResolvedCredential(
    provider="test", secret="k", declared_tier="paid", source="test", fingerprint="f"
)


def _segments(*styles, speakers=None):
    return tuple(
        script.Segment(
            id=f"s{i}", render_key="", text=f"Line number {i}.", style=style,
            speaker=speakers[i] if speakers else "narrator",
        )
        for i, style in enumerate(styles)
    )


def _payload(route, segments, style=""):
    spec = catalog.load_catalog()[route]
    request = SynthesisRequest(segments=segments, voice=spec.default_voice, lang="a", style=style)
    if spec.adapter == "elevenlabs":
        return ElevenLabsAdapter(spec, CREDENTIAL, caps_path=None).build_request(request)[1]
    kind = {"gemini": adapters.GeminiTTSAdapter, "openai_speech": adapters.OpenAISpeechAdapter}[spec.adapter]
    return kind(spec, CREDENTIAL, style=style).build_payload(request)


ROUTES = [r for r, s in catalog.load_catalog().items() if s.adapter in {"gemini", "openai_speech", "elevenlabs"}]


@pytest.mark.parametrize("route", ROUTES)
def test_one_voice_hears_a_direction_once(route):
    body = json.dumps(_payload(route, _segments("hushed; slow accent", "hushed; slow accent"), style="hushed"))
    assert body.count("hushed") <= 1


def test_inline_directions_mark_changes_only():
    text = _payload("elevenlabs:eleven-v4", _segments("hushed", "hushed", "bright", "hushed"))["text"]
    assert text.count("[hushed]") == 2 and text.count("[bright]") == 1


def test_each_dialogue_turn_keeps_its_own_direction():
    body = _payload("elevenlabs:eleven-v4", _segments("hushed", "hushed", speakers=("Ann", "Bo")))
    assert [part["text"].startswith("[hushed]") for part in body["inputs"]] == [True, True]


def test_merging_keeps_directions_that_only_share_words():
    assert merge_directions(["calm", "very calm", "", "calm"]) == "calm; very calm"
    assert merge_directions(["calm", "calm; quick"]) == "calm; quick"
