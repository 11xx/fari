"""Which prepared segments share a synthesis request."""

from __future__ import annotations

import pytest

from fari import catalog, config, packing
from fari.packing import PackingPolicy, Unit

LITE = "gemini:gemini-3.8-flash-lite-tts"
DUO = PackingPolicy(True, 2, 4000, 6)
SOLO = PackingPolicy(True, 1, 4000, break_on_delivery=True, opening_grows=False)


def _policy(route, **speech):
    return packing.resolve(catalog.load_catalog()[route], {**config.DEFAULTS, "speech": speech})


def _dialogue(turns, chars=60, questions=()):
    return [Unit("ab"[i % 2], chars, question=i in questions) for i in range(turns)]


def test_policies_come_from_the_route_and_one_override():
    assert _policy(LITE).max_turns == 6
    assert _policy("gemini:gemini-3.8-flash-tts").max_turns == 6
    assert _policy(LITE, max_turns_per_request=3).max_turns == 3
    assert _policy(LITE, max_turns_per_request=0).max_turns == 0
    assert _policy("elevenlabs:eleven-v4").max_chars == 2000
    assert _policy("openai:gpt-4o-mini-tts").break_on_delivery
    assert not _policy("openrouter:eleven-v4").break_on_delivery
    assert not _policy("local:kokoro").grouping
    assert not packing.resolve(catalog.load_catalog()[LITE], config.DEFAULTS, no_pack=True).grouping


def test_the_turn_limit_reads_from_the_environment(tmp_path):
    loaded, _ = config.load(tmp_path / "none.toml", environ={"FARI_SPEECH_MAX_TURNS_PER_REQUEST": "4"})
    assert loaded["speech"]["max_turns_per_request"] == 4
    with pytest.raises(ValueError, match="max_turns_per_request"):
        config.load(tmp_path / "none.toml", environ={"FARI_SPEECH_MAX_TURNS_PER_REQUEST": "-2"})


@pytest.mark.parametrize("turns, expected", [(6, [6]), (7, [4, 3]), (11, [6, 5]), (13, [5, 4, 4]), (30, [6, 6, 6, 6, 6])])
def test_crowded_dialogue_splits_evenly(turns, expected):
    assert packing.plan(DUO, _dialogue(turns, chars=200)) == expected


def test_a_narrator_takes_one_turn_however_long_the_passage():
    assert packing.plan(DUO, [Unit("n", 200) for _ in range(15)]) == [15]


def test_a_cut_follows_the_answer_rather_than_the_question():
    # An even split of ten would cut after the fifth turn, which is a question.
    counts = packing.plan(DUO, _dialogue(10, questions={4}))
    assert 5 not in counts[:1] and sum(counts) == 10 and max(counts) <= 6


def test_a_third_voice_answering_takes_its_question_along():
    units = [Unit("a", 300), Unit("b", 90, question=True), Unit("c", 30), Unit("b", 300)]
    assert packing.plan(DUO, units) == [1, 3]


def test_a_size_cut_does_not_strand_one_short_turn():
    units = [Unit("a", 1500), Unit("b", 1500), Unit("a", 950), Unit("b", 90)]
    assert packing.plan(DUO, units) == [2, 2]


def test_hard_limits_always_hold():
    units = [Unit("abc"[(i * i) % 3], 100 + 137 * i % 900, question=i % 3 == 0) for i in range(60)]
    start = 0
    for count in packing.plan(DUO, units):
        request = units[start : start + count]
        start += count
        assert len({u.speaker for u in request}) <= 2
        assert sum(u.chars for u in request) <= 4000 or count == 1
        assert 1 + sum(a.speaker != b.speaker for a, b in zip(request, request[1:])) <= 6
    assert start == len(units)


def test_one_voice_routes_join_only_what_one_instruction_can_direct():
    units = [
        Unit("n", 200),
        Unit("n", 200),
        Unit("n", 200),
        Unit("n", 200, delivery="quiet"),
        Unit("m", 200, delivery="quiet"),
        Unit("m", 200, delivery="quiet"),
    ]
    assert packing.plan(SOLO, units) == [1, 2, 1, 2]


def test_no_request_ends_on_a_heading_whose_text_fits():
    heading = Unit("n", 30, heading=True)
    assert packing.plan(SOLO, [heading, Unit("n", 250), Unit("n", 200)]) == [2, 1]
    tight = PackingPolicy(True, 2, 1000)
    units = [Unit("n", 600), heading, Unit("n", 700)]
    assert packing.plan(tight, units) == [1, 2]
    assert packing.plan(tight, [Unit("n", 600), heading, Unit("n", 990)]) == [2, 1]


def test_groups_and_lone_takes_are_boundaries():
    units = [Unit("n", 50), Unit("n", 50, group=1), Unit("n", 50, group=1, alone=True), Unit("n", 50, group=1)]
    assert packing.plan(DUO, units) == [1, 1, 1, 1]
