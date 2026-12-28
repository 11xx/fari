"""How a voice nobody chose is found, held and reported."""

from copy import deepcopy
from dataclasses import replace
import json

import pytest

from fari import (
    adapters, batch, casting, catalog, cli, config, direction, jobs, library, pipeline,
    playback, project_flow, region, script, status, steer, variations, voice_library,
)
from test_accents import CRED, FLASH, LITE, ROUTED, ROUTES, TEXT, codes, narrator_voices, reading, styles  # noqa: F401
from test_project_flow import project  # noqa: F401

GEMINI = ROUTES[LITE]


def pool(route=LITE, **traits):
    spec = ROUTES[route]
    return casting.voice_pool(casting.route_family(spec), spec.voices, library=spec.voice_library, **traits)


def cast_of(result):
    return json.loads((result.run_path / "take.json").read_text())["cast"]


def info(voice):
    return casting.describe_voice("gemini", voice)


def fresh(number):
    return TEXT.replace("still", f"still {number}")


# The pool


def test_the_matching_pool_is_every_voice_with_the_traits():
    found = pool(accent="british", gender="female")
    listed = voice_library.load("gemini").values()
    assert set(found.voices) == {v.id for v in listed if (v.accent_id, v.gender) == ("british", "female")}
    assert found.native and len(found.voices) > len(voice_library.NARRATORS["gemini"]["british"])


@pytest.mark.parametrize(
    ("route", "traits", "voices"),
    [
        ("openai:gpt-4o-mini-tts", {"accent": "british"}, {"fable"}),
        ("elevenlabs:eleven-v4", {"accent": "british", "gender": "male"}, {"George", "Daniel"}),
        ("elevenlabs:eleven-v4", {"accent": "british", "gender": "male", "avoided": ["george"]}, {"Daniel"}),
        ("openrouter:kokoro-82m", {"accent": "british", "gender": "male"}, None),
    ],
)
def test_every_provider_listing_goes_through_the_same_pool(route, traits, voices):
    found = pool(route, **traits)
    family = casting.route_family(ROUTES[route])
    described = [casting.describe_voice(family, v) for v in found.voices]
    assert described and {i.accent for i in described} == {"british"}
    assert voices is None or set(found.voices) == voices


def test_gender_gives_way_before_accent():
    found = pool("elevenlabs:eleven-v4", accent="australian", gender="female")
    assert (found.voices, found.gender_relaxed) == (("Charlie",), True)
    # A route that can only be asked for the accent keeps the gender.
    directed = pool(ROUTED, accent="british", gender="female")
    assert {info(v).gender for v in directed.voices} == {"female"} and not directed.native


def test_only_any_reaches_voices_made_for_other_languages():
    qwen = "openrouter:qwen3-tts"
    assert "sohee" not in pool(qwen).voices
    assert "sohee" in pool(qwen, everything=True).voices
    everything = pool(everything=True, avoided=["PUCK"]).voices
    assert len(everything) == len(casting.all_voices(GEMINI)) - 1 and "Puck" not in everything


# Drawing for a reading


def test_a_reading_draws_without_preparation_and_a_script_render_keeps_the_voice(reading):
    seen = set()
    for number in range(4):
        result = reading(fresh(number), interactive=True, prepared=False, accent="british")
        (voice,) = narrator_voices(reading.sent)
        seen.add(voice)
        assert cast_of(result)["narrator"]["drawn"] is True
    assert len(seen) > 1 and {info(v).accent for v in seen} == {"british"}
    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"].update(route=LITE, play=False, local_fallback=False, accent="british")
    cfg["routing"]["zdr"] = False
    again = pipeline.render_script(library.Reading.open(result.root, result.reading_id), result.script_id, cfg)
    assert cast_of(again)["narrator"]["voice"] == voice and cast_of(again)["narrator"]["drawn"] is True


def test_saved_gender_decides_the_narrator_and_hints_decide_characters(reading):
    reading.brief["cast"] = [
        {"name": "narrator", "voice_hint": "female"}, {"name": "Mara", "voice_hint": "young woman"},
    ]
    for number in range(4):
        result = reading(fresh(number), interactive=True, accent="british", voice_gender="male")
        cast = cast_of(result)
        narrator, mara = (info(cast[name]["voice"]) for name in ("narrator", "Mara"))
        assert (narrator.gender, mara.gender) == ("male", "female")
        assert narrator.accent == mara.accent == "british"
        assert cast["Mara"]["drawn"] is True


def test_fixed_voice_follows_the_gender_and_leaves_an_avoided_default():
    def fixed(**traits):
        return casting.select_narrator_voice(GEMINI, configured_voice="Kore", **traits)[0]

    assert fixed() == "" and fixed(avoided=["Puck"]) == ""
    assert info(fixed(gender="male")).gender == "male"
    assert fixed(avoided=["kore"]) not in {"", "Kore"}
    # An avoided voice elsewhere does not move a configured library voice.
    assert casting.select_narrator_voice(
        GEMINI, configured_voice="en-gb-tutor-13", avoided=["Puck"]
    )[0] == ""


def test_missing_gender_is_said_once(reading):
    spec = "elevenlabs:eleven-v4"
    voice, notices = casting.select_narrator_voice(
        ROUTES[spec], variety_mode="random", accent="australian", gender="female", text="Hello."
    )
    assert voice == "Charlie" and len(notices) == 1
    caster = casting.RunCaster(
        family="elevenlabs", narrator_voice="Sarah", roster=ROUTES[spec].voices, spec=ROUTES[spec], accent="australian"
    )
    for name in ("Ann", "Beth"):
        caster.assign(name, voice_hint="female")
    assert len(caster.notices) == 1


def test_avoided_voices_are_never_drawn_but_a_pin_wins(reading):
    first = cast_of(reading(TEXT, interactive=True, accent="british"))
    shunned = [entry["voice"] for entry in first.values()]
    second = reading(TEXT, interactive=True, accent="british", voices_avoided={"gemini": shunned})
    assert not {e["voice"] for e in cast_of(second).values()} & set(shunned)
    reading(TEXT, interactive=True, voices={"gemini": "Puck"}, voices_avoided={"gemini": ["Puck"]})
    assert narrator_voices(reading.sent) == {"Puck"}


def test_avoiding_a_voice_moves_only_the_texts_that_had_it():
    def draw(text, avoided=()):
        return casting.select_narrator_voice(
            GEMINI, variety_mode="random", accent="british", text=text, avoided=avoided
        )[0]

    before = {f"Text {n}": draw(f"Text {n}") for n in range(20)}
    gone = before["Text 0"]
    after = {text: draw(text, [gone]) for text in before}
    assert all((after[t] == before[t]) != (before[t] == gone) for t in before)


# Any


def test_any_draws_from_the_whole_listing_and_holds(reading):
    result = reading(TEXT, interactive=True, voice_variety="any", accent="british", voice_gender="female")
    cast = cast_of(result)
    assert len({entry["voice"] for entry in cast.values()}) == 2
    assert all("accent" not in entry for entry in cast.values())
    again = reading(TEXT, interactive=True, voice_variety="any", accent="british", voice_gender="female")
    assert cast_of(again) == cast and len(again.cached_segment_ids) == len(result.segments)
    # The stored script asks for the same requests, whatever the scene accent and mode are then.
    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"].update(route=LITE, play=False, local_fallback=False, accent="british")
    cfg["routing"]["zdr"] = False
    plan = pipeline.plan_script(result.segments, result.brief, cfg, root=result.root)
    assert [s.render_key for s in plan.segments] == [s.render_key for s in result.segments]
    assert plan.cast == cast


@pytest.mark.parametrize("prepared", [True, False])
def test_same_family_fallback_keeps_a_voice_drawn_from_any(reading, prepared):
    reading.failing.add(LITE)
    reading(TEXT * 4, interactive=True, prepared=prepared, voice_variety="any", fallback_route=FLASH)
    assert {route for route, _ in reading.sent} == {LITE, FLASH}
    assert len(narrator_voices(reading.sent)) == 1


def test_any_leaves_a_foreign_voice_to_itself(reading):
    languages = set()
    for number in range(12):
        reading(fresh(number), interactive=True, prepared=False, voice_variety="any", accent="irish")
        (voice,) = narrator_voices(reading.sent)
        languages.add(info(voice).language)
        if info(voice).language not in {"", "en"}:
            assert set(codes(reading.sent)) == {None}
        assert not any("accent" in s for _, p in reading.sent for s in styles(p))
    assert len(languages) > 2


def test_a_chosen_foreign_voice_gets_no_english_code():
    foreign = "pt-br-advisor-5"
    assert casting.language_code(GEMINI, "british", foreign) == ""
    assert casting.accent_support(GEMINI, "british", foreign) == "unavailable"
    assert casting.directed_style(GEMINI, "sober", "irish", foreign) == "sober"


def test_an_accent_asked_for_one_reading_narrows_any():
    config.set_setting("speech.voice_variety", "any")
    cfg, path = config.load()
    parser = cli.build_parser(path, cfg)
    for flags, mode in (([], "any"), (["--accent", "irish"], "random"), (["--voice-gender", "male"], "random")):
        once = deepcopy(cfg)
        cli.apply_overrides(once, parser.parse_args(["speak", *flags, "Hi"]))
        assert once["speech"]["voice_variety"] == mode
    steered = deepcopy(cfg)
    steer.apply(steered, steer.plan("British accent"))
    assert steered["speech"]["voice_variety"] == "random"


@pytest.mark.parametrize("flags, saved, mode", [
    ([], True, "off"),
    (["--accent", "irish"], True, "off"),
    (["--voice-variety", "off"], True, "off"),
    (["--voice-gender", "male"], False, "off"),
    (["--voice-variety", "any"], False, "any"),
])
def test_one_reading_puts_a_saved_voice_aside_only_when_it_asks_for_another(flags, saved, mode):
    config.set_setting("speech.voices.gemini", "Kore")
    config.set_setting("speech.voice_variety", "off")
    cfg, path = config.load()
    once = deepcopy(cfg)
    cli.apply_overrides(once, cli.build_parser(path, cfg).parse_args(["speak", *flags, "Hi"]))
    speech = once["speech"]
    assert (speech["voices"] == {"gemini": "Kore"}, speech["voice_variety"]) == (saved, mode)
    assert config.load()[0]["speech"]["voices"] == {"gemini": "Kore"}


def test_a_voice_named_for_one_reading_wins_over_its_other_wishes():
    cfg, path = config.load()
    args = cli.build_parser(path, cfg).parse_args(
        ["speak", "--route", GEMINI.route, "--voice", "Puck", "--voice-gender", "female", "Hi"]
    )
    cli.apply_overrides(cfg, args)
    assert catalog.saved_voice(GEMINI, cfg["speech"])[0] == "Puck"


def test_characters_in_any_keep_their_hinted_gender_without_collisions():
    caster = casting.RunCaster(
        family="gemini", narrator_voice="Kore", roster=GEMINI.voices, spec=GEMINI, everything=True, seed="s"
    )
    voices = [caster.assign(f"Woman {n}", voice_hint="an old woman") for n in range(30)]
    assert len(set(voices)) == 30 and {info(v).gender for v in voices} == {"female"}
    assert len({info(v).language for v in voices}) > 3


# Projects


def test_a_project_draws_its_cast_once_and_keeps_it(project):
    project.prepare("one.md")
    pins = library.load_project_cast(project.root)
    assert set(pins) == {"narrator", "Mara", "Torin"}
    assert len({entry["voices"]["fixture"] for entry in pins.values()}) == 3
    project.cfg["speech"]["voice_gender"] = "male"
    project.prepare("one.md", "two.md", force=True)
    assert library.load_project_cast(project.root) == pins
    project.render()
    heard = {r.segments[0].speaker: r.voice for r in project.requests}
    assert heard == {name: entry["voices"]["fixture"] for name, entry in pins.items()}


def test_a_project_keeps_a_chosen_narrator_and_existing_pins(project):
    project.cfg["speech"]["voices"] = {"fixture": "Fenrir"}
    library.save_project_cast(project.root, {"Mara": {"voices": {"fixture": "Puck"}, "style": "warm"}})
    project.prepare("one.md")
    pins = library.load_project_cast(project.root)
    assert "narrator" not in pins
    assert pins["Mara"] == {"voices": {"fixture": "Puck"}, "style": "warm"}
    assert pins["Torin"]["voices"]["fixture"] not in {"Puck", "Fenrir"}


def test_a_project_drawn_from_any_leaves_voices_to_their_own_accent(project):
    project.cfg["speech"].update(voice_variety="any", accent="british")
    project.prepare("one.md")
    pins = library.load_project_cast(project.root)
    assert {entry["accent"] for entry in pins.values()} == {"natural"}
    project.cfg["speech"]["voice_variety"] = ""
    plans, _ = project_flow.plan_render(project.root, project.cfg)
    assert all("accent" not in entry for entry in plans[0].script.cast.values())


def test_audition_offers_voices_from_the_pool(project):
    project.prepare("one.md")
    project.cfg["speech"]["voices_avoided"] = {"fixture": ["Charon"]}
    tried = project_flow.audition(project.root, project.cfg, "Torin", count=9)
    offered = {item["voice"] for item in tried["voices"]}
    assert offered - {library.load_project_cast(project.root)["Torin"]["voices"]["fixture"]} <= {"Kore", "Puck", "Fenrir"}
    assert len(offered) >= 3


# Commands, settings and status


def test_keep_avoid_and_allow_edit_the_family(capsys):
    def run(*argv):
        cfg, path = config.load()
        args = cli.build_parser(path, cfg).parse_args(["voices", *argv, "--route", LITE, "--json"])
        args.config_path = path
        assert cli.voices_cmd(args, cfg) == 0
        return json.loads(capsys.readouterr().out)["result"]

    assert run("avoid", "puck")["avoided"] == ["Puck"]
    assert run("avoid", "Puck")["avoided"] == ["Puck"]
    assert run("avoid", "en-gb-tutor-13")["avoided"] == ["Puck", "en-gb-tutor-13"]
    assert run("allow", "Puck")["avoided"] == ["en-gb-tutor-13"]
    kept = run("keep", "en-gb-tutor-13")
    assert (kept["saved_voice"], kept["avoided"]) == ("en-gb-tutor-13", [])
    speech = config.load()[0]["speech"]
    assert speech["voices"] == {"gemini": "en-gb-tutor-13"} and speech["voices_avoided"] == {"gemini": []}
    config.set_setting(f"speech.voices.{LITE}", "Kore")
    run("keep", "Fenrir")
    assert catalog.saved_voice(GEMINI, config.load()[0]["speech"])[0] == "Fenrir"
    with pytest.raises(ValueError, match="not supported"):
        run("avoid", "nobody")


def test_new_settings_are_validated_and_reach_the_overlay_and_regions():
    config.set_setting("speech.voice_gender", "Female")
    config.set_setting("speech.voice_variety", "any")
    config.set_setting("speech.voices_avoided.gemini", "Puck, Kore")
    cfg, _ = config.load()
    settings = playback.build_ui_snapshot(cfg)["settings"]
    assert settings["speech.voice_gender"]["value"] == "female"
    assert settings["speech.voices_avoided"]["value"] == {"gemini": ["Puck", "Kore"]}
    speech = region.build_region_speech_config(cfg)["speech"]
    assert (speech["voice_gender"], speech["voices_avoided"]) == ("female", {"gemini": ["Puck", "Kore"]})
    with pytest.raises(ValueError):
        config.set_setting("speech.voice_gender", "robot")


def test_status_describes_a_drawn_voice():
    described = casting.described_cast(
        {
            "narrator": {"family": "gemini", "voice": "en-gb-tutor-17", "drawn": True},
            "Mara": {"family": "gemini", "voice": "Kore"},
        }
    )
    events = []
    emitter = status.StatusEmitter(sink=events.append)
    emitter.name_cast(described)
    emitter.emit("playing")
    narrator, mara = events[0]["cast"]
    assert narrator["about"] == "24-year-old professor from Newcastle"
    assert narrator["drawn"] is True and narrator["label"]
    assert mara == {"speaker": "Mara", "voice": "Kore", "label": "Kore"}
    assert voice_library.about("28-year-old Reality TV Star from the Gulf Coast. Speaks.").startswith("28-year-old reality TV star")


# Delivery words


def test_breaking_words_leave_with_their_phrase():
    def held(delivery, accent="british", model=GEMINI.model):
        return direction.hold_accent(delivery, accent, model)

    assert held("sober, deliberate") == ""
    assert held("warm, Sober and slow") == "warm and slow"
    assert held("deliberately slow") == "deliberately slow"
    for accent in ("", "american", "neutral"):
        assert held("sober, warm", accent) == "sober, warm"
    assert held("sober, warm", model="another") == "sober, warm"


@pytest.mark.parametrize("voices", [{"gemini": "Kore"}, {"gemini": "en-gb-podcaster-4"}])
@pytest.mark.parametrize("prepared", [True, False])
def test_no_breaking_word_is_sent_beside_an_accent(reading, voices, prepared):
    reading.brief["register"] = "sober, deliberate"
    first = reading(TEXT, accent="british", voices=voices, prepared=prepared)
    assert reading.sent and not any("sober" in s for _, p in reading.sent for s in styles(p))
    steered = reading(TEXT, accent="british", voices=voices, prepared=prepared, style="sober")
    assert not any("sober" in s for _, p in reading.sent for s in styles(p))
    if not prepared:
        # Nothing different is sent, so the audio is the same.
        assert {s.render_key for s in steered.segments} == {s.render_key for s in first.segments}
    reading(TEXT, accent="american", voices={"gemini": "Kore"}, prepared=prepared, style="sober")
    assert all("sober" in s for _, p in reading.sent for s in styles(p))


def test_a_variation_carries_the_key_of_the_style_really_sent(reading, monkeypatch):
    result = reading(TEXT, accent="british", voices={"gemini": "Kore"})
    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"].update(
        route=LITE, play=False, local_fallback=False, accent="british", voices={"gemini": "Kore"}, style="sober"
    )
    cfg["routing"]["zdr"] = False
    varied = variations.vary_line(
        library.Reading.open(result.root, result.reading_id), result.script_id, cfg,
        line_ref=result.segments[0].line_id, count=1,
    )
    assert not any("sober" in s for _, p in reading.sent[-1:] for s in styles(p))
    directory = library.Reading.open(result.root, result.reading_id).script_dir(varied["script_id"])
    segments = script.read_script(directory / "script.json")
    entry = segments[0].variations[0]
    picked = [replace(segments[0], variant=entry.variant), *segments[1:]]
    plan = pipeline.plan_script(picked, result.brief, cfg, root=result.root, no_pack=True)
    assert plan.segments[0].render_key == entry.render_key


def test_a_batch_line_withholds_the_style_its_accent_cannot_take():
    job = jobs.JobRecord.__new__(jobs.JobRecord)
    job.voice, job.style, job.script_id, job.lexicon = "Kore", "sober", "script_x", {}
    line = jobs.JobSegment(id="s", render_key="k", text="Hello.", language_code="en-GB", request_style="")
    line = jobs.JobSegment.from_dict(json.loads(json.dumps(line.to_dict())))
    adapter = adapters.gemini.GeminiTTSAdapter(GEMINI, CRED, voice="Kore", style="sober")
    assert styles(adapter.build_payload(batch.segment_request(job, line))) == [""]
    line.request_style = None
    assert styles(adapter.build_payload(batch.segment_request(job, line))) == ["sober"]
