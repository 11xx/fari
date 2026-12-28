"""Reading-level voice, direction, and request boundary invariants."""

from copy import deepcopy

import pytest

from fari import casting, catalog, cli, config, continuity, dialects, export, library, pipeline, region, script, validate


def test_accent_layers_and_family_voice_defaults():
    routes = catalog.load_catalog()
    direct = routes["gemini:gemini-3.8-flash-lite-tts"]
    routed = routes["openrouter:gemini-3.8-flash-lite-tts"]
    local = routes["local:kokoro"]
    config.set_setting("speech.accent", "UK")
    config.set_setting("speech.accents.gemini", "Irish")
    config.set_setting("speech.voices.gemini", "Fenrir")
    cfg, path = config.load()
    speech = cfg["speech"]
    for spec in (direct, routed):
        assert casting.scene_accent(speech, spec) == "irish"
        assert catalog.resolve_route_voice(spec, speech) == "Fenrir"
    assert casting.scene_accent(region.build_region_speech_config(cfg)["speech"], direct) == "irish"
    assert casting.scene_accent(speech, local) == "british"
    speech["voices"][direct.route] = "Kore"
    assert catalog.resolve_route_voice(direct, speech) == "Kore"
    for choice, expected in (("AU", "australian"), ("natural", "")):
        once = deepcopy(cfg)
        args = cli.build_parser(path, once).parse_args(["speak", "--accent", choice, "Morning"])
        cli.apply_overrides(once, args)
        for spec in (direct, routed, local):
            assert casting.scene_accent(once["speech"], spec) == expected
    assert casting.scene_accent(config.load()[0]["speech"], direct) == "irish"
    config.unset_setting("speech.accents.gemini")
    assert casting.scene_accent(config.load()[0]["speech"], direct) == "british"


def test_small_accent_pool_reuses_voices_without_crossing_languages():
    caster = casting.RunCaster(
        family="kokoro", narrator_voice="bf_emma", accent="british",
        roster=["bf_emma", "bm_george", "af_heart", "ff_siwis"],
    )
    assert caster.assign("A") == "bm_george"
    assert caster.assign("B") == "bm_george"
    assert not casting.voices_matching_accent(["ff_siwis"], "kokoro", "french")
    assert caster.assign("A") == "bm_george"


def test_document_delivery_is_limited_to_safe_directions():
    gemini = dialects.load_dialect("gemini")
    for register in ("quiet, measured", "use a male voice", "Irish accent", "warm", "a b c d e f"):
        assert not validate.register_delivery(register, expression="directed", dialect=gemini)
    assert not validate.register_delivery("calm, steady", expression="speakers", dialect=gemini)
    assert validate.register_delivery("calm, steady", expression="directed", dialect=gemini) == "calm, steady"


def test_fragmented_breath_and_silence_are_preserved():
    pauses = continuity.RequestPauses(1000)
    breath = b"\x00\x03" * 10
    pauses.begin(0)
    assert pauses.feed(breath + bytes(200)) == (0, breath + bytes(200))
    pauses.begin(600)
    assert pauses.feed(bytes(100)) == (0, b"")
    assert pauses.feed(bytes(100) + breath) == (400, bytes(200) + breath)
    pauses.begin(450)
    assert pauses.feed(bytes(1000) + breath) == (0, bytes(1000) + breath)
    pauses.begin(600)
    assert pauses.feed(bytes(200)) == (0, b"")
    assert pauses.finish() == bytes(200)


@pytest.mark.parametrize(("separator", "seconds"), [(" ", 0.30), ("\n\n", 0.60), ("\n\n---\n\n", 0.85)])
def test_request_gaps_match_cache_timeline_playback_and_export(separator, seconds):
    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"].update(route="fixture:tone", play=False)
    cfg["prep"].update(first_chunk_chars=18, chunk_chars=18)
    cfg["library"]["keep"] = "everything"
    text = "One short line." + separator + "Two short lines."
    events = []

    class Status:
        def identify(self, **fields):
            pass

        def name_cast(self, cast):
            pass

        def emit(self, event, **fields):
            if event == "text":
                events.append(fields["start_sample"])

    outputs = []
    for cached in (False, True):
        events.clear()
        result = pipeline.speak(text, cfg, status=Status())
        first, second = result.timeline
        assert bool(result.cached_segment_ids) == cached
        assert events == [0, second.start_sample]
        gap = second.start_sample - first.end_sample
        assert gap == pytest.approx(seconds * first.sample_rate, abs=12)
        take = library.Take.open_path(result.run_path)
        pcm = export.assemble_lossless_pcm(take, first.sample_rate)
        assert len(pcm) == second.end_sample * 2
        assert pcm[2 * first.end_sample:2 * second.start_sample] == bytes(2 * gap)
        assert result.audio_seconds == pytest.approx(second.end_sample / first.sample_rate, abs=0.001)
        outputs.append(pcm)
    assert outputs[0] == outputs[1]


def test_transcript_turns_survive_wrapping_and_prose_labels_are_accounted_for():
    from fari import text

    transcript = "Maya: Is this\na wrap?\nDavid: Yes.\nMaya: Thanks."
    cleaned = text.unwrap(transcript)
    assert cleaned.splitlines() == ["Maya: Is this a wrap?", "", "David: Yes.", "", "Maya: Thanks."]
    assert validate.extract_speaker_label_tokens(
        cleaned + "Warning: Be careful.", ["David", "Maya"]
    ) == {"maya": 2, "david": 1}
    brief = script.DocumentBrief(narrator="Maya")
    assert brief.canonical_speaker("narrator") == "Maya"


def test_clipping_in_added_pause_stops_at_exact_limit():
    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"].update(route="fixture:tone", play=False, clip="0.5s")
    cfg["prep"].update(first_chunk_chars=6, chunk_chars=6)
    result = pipeline.speak("Yes.\n\nYes.", cfg)
    assert result.audio_seconds == pytest.approx(0.5)
    assert len(result.timeline) == 1
    take = library.Take.open_path(result.run_path)
    assert all(b["start_sample"] <= b["end_sample"] for b in take.manifest["batches"])


def test_local_variety_stays_in_configured_language(monkeypatch, tmp_path):
    monkeypatch.setattr(
        casting, "available_roster", lambda spec, **kwargs: ["af_heart", "ff_siwis", "bf_emma"],
    )
    voice, _ = casting.select_narrator_voice(
        catalog.load_catalog()["local:kokoro"], variety_mode="rotate", accent="british",
        configured_voice="ff_siwis", state_path=tmp_path / "variety.json",
    )
    assert voice == "ff_siwis"


def test_transcript_short_label_only_matches_a_unique_guest():
    names = ["Maya", "David Morales"]
    transcript = "David: Yes.\nMaya: Sure?\nDavid: Sure.\nDavid: Indeed."
    assert validate.check_content_accounting(
        transcript, "Yes. Sure? Sure. Indeed.", speaker_names=names
    ) == (True, 0, 2)
    brief = script.DocumentBrief(cast=[script.CastMember(name=n) for n in names])
    caster = casting.RunCaster(
        family="gemini", narrator_voice="Kore", roster=["Kore", "Puck", "Fenrir"],
        pins={"David": {"voices": {"gemini": "Fenrir"}}},
    )
    assert brief.canonical_speaker("David") == "David Morales"
    assert caster.assign("David Morales", brief=brief) == "Fenrir"
    brief.ensure_speaker("David Chen")
    assert brief.canonical_speaker("David") == "David"
    assert caster.assign("David Chen", brief=brief) == "Puck"
    assert not validate.extract_speaker_label_tokens("David: Hello.", [*names, "David Chen"])
    assert not validate.extract_speaker_label_tokens("David Chen: Hello.", ["David"])
    assert not script.speaker_alias("Officer", ["Officer Chen"])
    assert not script.speaker_alias("John", ["John Jr."])
    assert not script.speaker_alias("John Smith", ["John Stone"])
