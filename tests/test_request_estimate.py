"""The estimate predicts the requests a reading really makes."""

from __future__ import annotations

import copy
import json
import re
from contextlib import contextmanager

import pytest

from fari import adapters, config, estimate, pipeline, prep

QUESTIONS = (
    "Where does the tide mill get its water?",
    "And how long does that last?",
    "Did anyone keep records of the output?",
    "Would you rebuild it today?",
)
ANSWERS = (
    "A long pond behind the dam fills on the rising tide, and a gate holds it there until the sea has dropped far "
    "enough for the wheel to turn.",
    "About five hours.",
    "The miller kept a slate by the door, and the parish copied it every quarter, so we know more about the grain "
    "than about the people who carried it.",
    "Yes, gladly.",
)
DIALOGUE = "A short visit to the tide mill.\n\n" + "\n\n".join(
    f"Iris: {QUESTIONS[i % 4]}\n\nTomas: {ANSWERS[i % 4]}" for i in range(16)
)
ESSAY = "\n\n".join(
    f"{'## ' + title if title else ''}\n\n{body}"
    for title in ("Salt and timber", "The gate", "What the slate says")
    for body in [
        "\n\n".join(
            f"Passage {n} about {title.lower()} says what the last one left out. "
            + "The pond fills slowly and the wheel waits for the ebb. " * (3 + n % 3)
            for n in range(6)
        )
    ]
)


class CountingAdapter:
    def __init__(self, spec):
        self.route, self.sample_rate = spec.route, spec.sample_rate
        self.source, self.use_daemon, self.last_cost_usd = "fake", False, 0.0
        self.requests = []

    def identity(self):
        return {"engine": "fake", "route": self.route, "model": "fake", "voice": "x", "sample_rate": self.sample_rate}

    def privacy_claims(self):
        return {"training": "none", "retention": "zero"}

    def declared_tier(self):
        return "paid"

    def cost_basis(self):
        return "metered"

    def render_params(self):
        return {}

    def ping(self):
        return True

    @contextmanager
    def frames(self, request, cancel=None):
        self.requests.append(request)
        # Long enough for the request to count as plausible speech.
        yield iter([b"\x10\x00" * int(len(request.text) / 15 * self.sample_rate)])


def _fake_prep(text, model, timeout, **_):
    segments = []
    text = text.rsplit("CHUNK:\n", 1)[-1]
    for paragraph in filter(None, (p.strip() for p in text.split("\n\n"))):
        turn = re.match(r"(Iris|Tomas):\s*", paragraph)
        spoken = paragraph[turn.end() :] if turn else paragraph
        heading = not turn and spoken[-1].isalnum()
        segments.append(
            {
                "speaker": turn.group(1) if turn else "narrator",
                "delivery": "",
                "kind": "dialogue" if turn else "heading" if heading else "prose",
                "text": spoken,
                "cues": [],
            }
        )
    cast = [{"name": name, "voice_hint": ""} for name in ("narrator", "Iris", "Tomas")]
    return prep.PrepOutput(text=json.dumps({"brief": {"narrator": "narrator", "cast": cast}, "segments": segments}))


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("text", [DIALOGUE, ESSAY], ids=["dialogue", "essay"])
@pytest.mark.parametrize(
    "route", ["gemini:gemini-3.8-flash-lite-tts", "openai:gpt-4o-mini-tts", "elevenlabs:eleven-v4", "fixture:tone"]
)
def test_estimated_requests_match_the_requests_made(monkeypatch, route, text, prepared):
    made = []

    def resolve(route_id, *args, **kwargs):
        made.append(CountingAdapter(estimate.catalog.get_route(route)))
        return made[-1]

    monkeypatch.setattr(adapters, "resolve", resolve)
    monkeypatch.setitem(prep.CORRECTORS, "openrouter", _fake_prep)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"].update(route=route, play=False)
    cfg["library"]["keep"] = "nothing"
    cfg["routing"]["max_cost_usd"] = 50.0
    cfg["prep"].update(enabled=prepared, backend="openrouter")

    predicted = estimate.estimate_text(text, cfg, declared_tier="paid")
    result = pipeline.speak(text, cfg)

    assert not prepared or all(part.accepted for part in result.preparations)
    sent = sum(len(adapter.requests) for adapter in made)
    assert predicted["requests"] == sent
    assert sent > 1
