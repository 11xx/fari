"""Preparation is written, cached, and refreshed for the route that will speak it."""

import json
from dataclasses import replace

from fari import cache, catalog, dialects, prep, prompts, script


def _seg(speaker, words, kind="prose"):
    return prep.PreparedSegment(speaker, "", kind, words)


def test_conversation_without_narrator_does_not_make_a_guest_the_narrator():
    brief = script.DocumentBrief()
    prep._ensure_brief_speakers(brief, [_seg("Maya", "Hi.", kind="prose"), _seg("David", "Hi.", kind="prose")])
    assert not brief.narrator
    prep._ensure_brief_speakers(brief, [_seg("narrator", "They left.")])
    assert brief.canonical_speaker("narrator") == "narrator"


def test_every_route_profile_agrees_with_its_catalog_entry():
    for route, spec in catalog.load_catalog().items():
        profile = dialects.capability_profile(route, spec)
        block = profile.prompt_block("directed")
        packs = next((int(c.rsplit("_", 1)[1]) for c in spec.capabilities if c.startswith("multi_speaker_")), 1)
        assert profile.max_speakers == packs, route
        assert profile.max_chars == spec.max_chars
        assert "no limit" in block and str(spec.max_chars) in block
        assert profile.voice_pool.startswith(str(len(spec.voices or (spec.default_voice,)))) or spec.is_local
        assert spec.route.startswith("fixture") or profile.label != "Plain"
        shown = [json.loads(line) for line in block.splitlines() if line.startswith("  {")]
        assert {c["cue"] for example in shown for c in example["cues"]} <= profile.allowed_cues("directed")


def test_identity_follows_capability_not_route_name():
    def identity(route):
        return dialects.capability_profile(route).identity()

    assert identity("gemini:gemini-3.8-flash-tts") == identity("gemini:gemini-3.8-flash-lite-tts")
    assert identity("gemini:gemini-3.8-flash-tts") != identity("openrouter:gemini-3.8-flash-tts")
    assert identity("openrouter:eleven-v4") != identity("elevenlabs:eleven-v4")
    profile = dialects.capability_profile("local:kokoro")
    for change in ({"max_chars": 1}, {"voice_pool": "2"}, {"honors_lexicon": True}, {"cues": ()}):
        assert replace(profile, **change).identity() != profile.identity()


def test_route_change_reaches_the_remaining_chunks_and_equal_routes_reuse_them(monkeypatch):
    seen = []

    def backend(user_text, model, timeout, instruction=None):
        chunk = user_text.rsplit("CHUNK:\n", 1)[1].strip()
        seen.append((chunk, instruction))
        return prep.PrepOutput(
            text=json.dumps(
                {"brief": {"narrator": "narrator"}, "segments": [{"speaker": "narrator", "text": chunk}]}
            )
        )

    monkeypatch.setitem(prep.CORRECTORS, "groq", backend)

    def read(first, then):
        route = [first]
        stream = prep.prepare_stream(
            ["One is here.", "Two is here.", "Three is here."],
            "groq",
            "m",
            concurrency=1,
            expression="directed",
            dialect=lambda: dialects.capability_profile(route[0]),
            cache_read=True,
            cache_write=True,
        )
        results = [next(stream)]
        route[0] = then
        return [*results, *stream]

    direct, twin, other = (
        "gemini:gemini-3.8-flash-tts",
        "gemini:gemini-3.8-flash-lite-tts",
        "openai:gpt-4o-mini-tts",
    )
    assert not any(r.cached for r in read(direct, direct))
    assert all(r.cached for r in read(direct, twin))
    seen.clear()
    assert [r.cached for r in read(direct, other)] == [True, False, False]
    assert all("(OpenAI)" in instruction for _, instruction in seen)


def test_capability_is_part_of_the_cache_key():
    common = dict(
        text="x", should_unwrap=True, backend="b", model="m", effort="low", entry_id="e",
        expression="directed", is_first=True, prompt_identity=prompts.prompt_identity(),
    )
    assert cache.prep_cache_key(capability="a", **common) != cache.prep_cache_key(capability="b", **common)
