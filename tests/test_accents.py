"""Accent support, narrator choice, and voice precedence across a reading."""

from contextlib import contextmanager
from copy import deepcopy
import json

import pytest

from fari import adapters, casting, catalog, cli, config, contract, credentials, direction, packing, pipeline, playback, prep, script, status, voice_library
from fari.adapters.gemini import GeminiTTSAdapter
from fari.adapters.http_transport import HttpRequestError

LITE = "gemini:gemini-3.8-flash-lite-tts"
FLASH = "gemini:gemini-3.8-flash-tts"
ROUTED = "openrouter:gemini-3.8-flash-lite-tts"
ROUTES = catalog.load_catalog()
CRED = credentials.ResolvedCredential(
    provider="gemini", secret="k", source="env:GEMINI_API_KEY", fingerprint="sha256:t", declared_tier="paid"
)


@pytest.fixture
def reading(monkeypatch):
    """Read text through fake Gemini adapters, collecting ``(route, payload)`` per request."""
    sent = []
    failing = set()
    brief = {"narrator": "narrator", "cast": [{"name": "narrator", "voice_hint": ""}]}

    class Fake(GeminiTTSAdapter):
        @contextmanager
        def frames(self, request, cancel=None):
            if self.route in failing and any(r == self.route for r, _ in sent):
                raise HttpRequestError(503, "unavailable")
            sent.append((self.route, self.build_payload(request)))
            yield iter([b"\x01\x00" * (24000 // 15) * len(request.text)])

    def resolve(cfg, **kwargs):
        spec = ROUTES[cfg["speech"]["route"]]
        return Fake(spec, CRED, voice=catalog.resolve_route_voice(spec, cfg["speech"]))

    def prepare(text, model, timeout, **kwargs):
        body = text.split("CHUNK:")[-1].strip() if "CHUNK:" in text else text.strip()
        segments = []
        for paragraph in filter(None, (p.strip() for p in body.split("\n\n"))):
            mara = paragraph.startswith("Yes")
            segments.append(
                {
                    "speaker": "Mara" if mara else brief["narrator"],
                    "delivery": "bright" if mara else ("" if len(segments) % 2 else "calm, clear"),
                    "kind": "dialogue" if mara else "prose",
                    "text": paragraph,
                    "cues": [],
                }
            )
        return prep.PrepOutput(
            text=json.dumps({"title": "T", "brief": {"kind": "essay", "register": "", "lexicon": {}, **brief}, "segments": segments})
        )

    monkeypatch.setattr(adapters, "resolve", resolve)
    monkeypatch.setitem(prep.CORRECTORS, "openrouter", prepare)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")

    def run(text, *, interactive=False, route=LITE, prepared=True, **speech):
        sent.clear()
        cfg = deepcopy(config.DEFAULTS)
        cfg["speech"].update(route=route, play=False, local_fallback=False, max_in_flight=1, **speech)
        cfg["prep"].update(enabled=prepared, backend="openrouter", first_chunk_chars=80, chunk_chars=90)
        cfg["routing"]["zdr"] = False
        return pipeline.speak(text, cfg, interactive=interactive)

    run.sent, run.failing, run.brief = sent, failing, brief
    return run


TEXT = "\n\n".join(
    f"The harbour was still that morning, number {n}.\n\nYes, I heard it as well, number {n}." for n in range(4)
)


def styles(payload):
    parts = payload["contents"][0]["parts"]
    return [part.get("speechMetadata", {}).get("style", "") for part in parts]


def codes(sent):
    return [p["generationConfig"]["speechConfig"].get("languageCode") for _, p in sent]


def narrator_voices(sent):
    """Collect the narrator's voices, leaving out requests that hold only Mara's lines."""
    found = set()
    for _, payload in sent:
        speech = payload["generationConfig"]["speechConfig"]
        if "voiceConfig" in speech:
            if not payload["contents"][0]["parts"][0]["text"].startswith("The harbour"):
                continue
            found.add(speech["voiceConfig"]["voice"])
        else:
            found |= {
                c["voiceConfig"]["voice"]
                for c in speech["multiSpeakerVoiceConfig"]["speakerVoiceConfigs"]
                if c["speaker"] == "narrator"
            }
    return found


def test_every_request_carries_the_same_language_code_and_no_accent_words(reading):
    result = reading(TEXT, accent="british", voices={"gemini": "Kore"})
    assert len(reading.sent) > 2
    assert any("multiSpeakerVoiceConfig" in p["generationConfig"]["speechConfig"] for _, p in reading.sent)
    assert set(codes(reading.sent)) == {"en-GB"}
    assert not any("accent" in s for _, p in reading.sent for s in styles(p))
    assert {s.speaker for s in result.segments} == {"narrator", "Mara"}
    assert narrator_voices(reading.sent) == {"Kore"}
    plain = reading(TEXT)
    assert set(codes(reading.sent)) == {None}
    assert not {s.render_key for s in plain.segments} & {s.render_key for s in result.segments}


def test_an_accent_replaces_only_a_voice_nobody_chose(reading):
    native = set(voice_library.with_accent("gemini", "british"))
    result = reading(TEXT, accent="british")
    assert narrator_voices(reading.sent) <= set(voice_library.NARRATORS["gemini"]["british"])
    cast = json.loads((result.run_path / "take.json").read_text())["cast"]
    assert {entry["voice"] for entry in cast.values()} <= native
    assert set(codes(reading.sent)) == {"en-GB"}
    kept = reading(TEXT, accent="british", voices={"gemini": "Fenrir"})
    assert narrator_voices(reading.sent) == {"Fenrir"}
    assert set(codes(reading.sent)) == {"en-GB"}
    assert not any("accent" in notice for notice in kept.notices)


def test_every_segment_carries_identical_words_where_a_model_needs_them(reading):
    result = reading(TEXT, accent="welsh")
    phrase = direction.wording("welsh", ROUTES[LITE].model).phrase
    assert set(codes(reading.sent)) == {None}
    assert len(result.segments) == 8
    assert all(s.style == phrase or s.style.endswith("; " + phrase) for s in result.segments)
    assert all(s.count(phrase) == 1 for _, p in reading.sent for s in styles(p))


def test_wording_position_and_code_are_data(monkeypatch):
    monkeypatch.setitem(
        direction.MODEL_WORDINGS, "m", {"british": direction.Wording("British speaker", "lead", "en-GB")}
    )
    led = direction.compose("calm", "british", support="directed", model="m")
    assert led == "British speaker; calm"
    assert direction.compose(led, "british", support="directed", model="m") == led
    assert direction.join(["warm", led]) == "British speaker; warm; calm"
    trailing = direction.compose("calm", "british", support="unverified")
    assert trailing.startswith("calm; ") and direction.strip(trailing) == "calm"
    for support in ("native", "unavailable"):
        assert direction.compose("calm", "british", support=support) == "calm"


@pytest.mark.parametrize(
    ("route", "accent", "support"),
    [
        (LITE, "british", "native"), (LITE, "welsh", "unverified"), (ROUTED, "british", "unverified"),
        ("local:kokoro", "british", "native"), ("local:kokoro", "irish", "unavailable"),
    ],
)
def test_route_accent_support(route, accent, support):
    assert casting.accent_support(ROUTES[route], accent) == support


def test_voice_support_and_codes_follow_the_voice():
    spec = ROUTES[LITE]
    for accent in ("british", "australian", "indian"):
        assert casting.accent_support(spec, accent, "Kore") == "directed"
        assert casting.accent_notice(spec, accent, voice="Kore") == ""
    assert casting.accent_support(spec, "british", "en-au-podcaster-3") == "unverified"
    assert casting.accent_support(spec, "american", "Kore") == "native"
    assert casting.accent_support(spec, "irish", "Kore") == "unverified"
    assert casting.language_code(spec, "", "en-gb-tutor-13") == "en-GB"
    assert casting.language_code(spec, "irish", "en-ie-podcaster-1") == ""
    assert casting.language_code(ROUTES[ROUTED], "british", "Kore") == ""


def test_speakers_needing_different_codes_do_not_share_a_request():
    policy = packing.PackingPolicy(True, 2, 4000)

    def unit(speaker, code, native=False):
        return packing.Unit(speaker, 200, language_code=code, native_accent=native)

    assert packing.take(policy, [unit("a", "en-GB"), unit("b", "en-GB")]) == 2
    assert packing.take(policy, [unit("a", "en-GB"), unit("b", "en-AU")]) == 1
    assert packing.take(policy, [unit("a", "en-GB", True), unit("b", "", True)]) == 2


def test_a_plan_resolves_the_same_voices_and_codes_as_the_render(reading):
    result = reading(TEXT, accent="british", interactive=True)
    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"].update(route=LITE, play=False, local_fallback=False, accent="british")
    cfg["routing"]["zdr"] = False
    plan = pipeline.plan_script(result.segments, result.brief, cfg, root=result.root)
    assert {r.request.language_code for r in plan.requests} == {"en-GB"}
    assert [s.render_key for s in plan.segments] == [s.render_key for s in result.segments]


def test_snapshot_offers_the_whole_library_within_the_overlay_limit():
    snapshot = playback.build_ui_snapshot(config.load()[0])
    gemini = next(f for f in snapshot["cast"]["families"] if f["id"] == "gemini")
    assert {"irish", "british", "american"} <= {v["accent"] for v in gemini["voices"]}
    assert len(gemini["voices"]) > 2000
    assert len(json.dumps(snapshot, indent=2, ensure_ascii=False).encode()) < 1_200_000


def test_accent_without_a_code_takes_a_native_voice_and_says_so_once(reading):
    result = reading(TEXT, accent="irish")
    voices = narrator_voices(reading.sent)
    assert len(voices) == 1
    info = casting.describe_voice("gemini", voices.pop())
    assert (info.accent, info.gender) == ("irish", "female")
    assert sum("Irish" in n for n in result.notices) == 1
    assert not any("accent" in s for _, p in reading.sent for s in styles(p))


def test_chosen_voice_is_kept_and_a_native_one_is_named(reading):
    result = reading(TEXT, accent="irish", voices={"gemini": "Puck"})
    assert narrator_voices(reading.sent) == {"Puck"}
    assert [n for n in result.notices if "Irish" in n and "en-ie-" in n]


def test_unavailable_accent_names_a_route_that_has_it():
    notice = casting.accent_notice(ROUTES["local:kokoro"], "irish", voice="af_heart")
    assert any(r in notice for r in (LITE, FLASH))
    assert casting.accent_notice(ROUTES["local:kokoro"], "irish", voice="ff_siwis") == ""


def test_voice_and_accent_layers_clear_to_the_next_one():
    spec = ROUTES[LITE]
    speech = {"gen_voice": "Leda", "voices": {LITE: "Puck", "gemini": "Fenrir"}, "accent": "british", "accents": {"gemini": "irish"}}
    seen = []
    for key in (LITE, "gemini", None):
        seen.append(catalog.voice_preference(spec, speech))
        if key:
            speech["voices"][key] = ""
    speech["gen_voice"] = "af_heart"
    seen.append(catalog.voice_preference(spec, speech))
    assert seen == [("Puck", "route"), ("Fenrir", "family"), ("Leda", "general"), ("Kore", "catalog")]
    assert casting.scene_accent(speech, spec) == "irish"
    speech["accents"]["gemini"] = ""
    assert casting.scene_accent(speech, spec) == "british"


def test_family_voice_a_sibling_lacks_is_inherited_there():
    speech = {"voices": {"kokoro": "af"}}
    assert catalog.resolve_route_voice(ROUTES["local:kokoro"], speech) == "af"
    assert catalog.resolve_route_voice(ROUTES["openrouter:kokoro-82m"], speech) == "af_heart"


def test_one_reading_voice_wins_on_sibling_routes_without_being_saved():
    config.set_setting("speech.route", LITE)
    config.set_setting("speech.voices.gemini", "Fenrir")
    cfg, path = config.load()
    once = deepcopy(cfg)
    cli.apply_overrides(once, cli.build_parser(path, once).parse_args(["speak", "--voice", "Puck", "Hi"]))
    assert {catalog.resolve_route_voice(ROUTES[r], once["speech"]) for r in (LITE, FLASH, ROUTED)} == {"Puck"}
    assert catalog.resolve_route_voice(ROUTES[LITE], config.load()[0]["speech"]) == "Fenrir"


def test_interactive_variety_follows_the_brief_and_lasts_the_reading(reading):
    reading.brief["cast"] = [{"name": "narrator", "voice_hint": "male, dry"}]
    seen = []
    for number in range(8):
        result = reading(TEXT.replace("still", f"still {number}"), interactive=True)
        voices = narrator_voices(reading.sent)
        assert len(voices) == 1 and len(reading.sent) > 2
        seen.append(voices.pop())
        assert casting.describe_voice("gemini", seen[-1]).gender == "male"
        manifest = json.loads((result.run_path / "take.json").read_text())
        assert manifest["synthesizer"]["voice"] == manifest["cast"]["narrator"]["voice"] == seen[-1]
        assert casting.varied_narrator(result.brief, "gemini") == seen[-1]
    assert len(set(seen)) > 1


def test_a_repeated_varied_reading_keeps_its_voice_and_audio(reading):
    first = reading(TEXT, interactive=True)
    voices = narrator_voices(reading.sent)
    reading("Something else is read in between.", interactive=True)
    again = reading(TEXT, interactive=True)
    assert len(voices) == 1
    assert len(again.cached_segment_ids) == len(first.segments)


def test_variety_draws_from_the_native_pool(reading):
    reading(TEXT, interactive=True, accent="british")
    assert casting.describe_voice("gemini", narrator_voices(reading.sent).pop()).accent == "british"


@pytest.mark.parametrize(
    "case",
    [
        {"interactive": False}, {"interactive": False, "prepared": False},
        {"interactive": True, "voice_variety": "off"},
        {"interactive": True, "voices": {"gemini": "Kore"}}, {"interactive": True, "voices": {LITE: "Kore"}},
    ],
)
def test_default_voice_is_kept_and_a_repeat_reuses_the_cache(reading, case):
    first = reading(TEXT, **case)
    assert narrator_voices(reading.sent) == {"Kore"}
    again = reading(TEXT, **case)
    assert not reading.sent
    assert len(again.cached_segment_ids) == len(first.segments)


def test_machine_request_keeps_the_default_voice(reading):
    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"].update(route=LITE, local_fallback=False)
    cfg["prep"].update(enabled=True, backend="openrouter")
    cfg["routing"]["zdr"] = False
    contract.execute_speak_request({"schema": "fari.speak-request/1", "text": TEXT, "play": False}, configuration=cfg)
    assert narrator_voices(reading.sent) == {"Kore"}


def test_fallback_in_the_same_family_keeps_the_varied_voice(reading):
    reading.failing.add(LITE)
    reading(TEXT, interactive=True, accent="british", fallback_route=FLASH)
    assert {r for r, _ in reading.sent} == {LITE, FLASH}
    assert len(narrator_voices(reading.sent)) == 1


def test_varied_narrator_survives_the_brief_round_trip():
    member = script.CastMember("narrator", is_narrator=True, voices={"gemini": "Puck"}, varied=True)
    stored = script.DocumentBrief.from_dict(script.DocumentBrief(cast=[member], narrator="narrator").to_dict())
    assert casting.varied_narrator(stored, "gemini") == "Puck"
    assert "varied" not in script.CastMember("narrator").to_dict()


def test_automatic_cast_leaves_pinned_voices_to_their_characters():
    spec = ROUTES[ROUTED]
    free = casting.RunCaster(family="gemini", narrator_voice="Kore", roster=spec.voices, spec=spec)
    wanted = free.assign("Tomas")
    caster = casting.RunCaster(
        family="gemini", narrator_voice="Kore", roster=spec.voices, spec=spec,
        pins={"Elena": {"voices": {"gemini": wanted}}},
    )
    assert caster.assign("Tomas") != wanted
    assert caster.assign("Elena") == wanted


def test_local_catalog_offers_only_voices_the_synthesizer_can_pronounce():
    assert all(casting.kokoro_speaks(v) for v in ROUTES["local:kokoro"].voices)
    info = casting.describe_voice("openrouter-qwen3", "ono_anna")
    assert (info.language, info.accent) == ("ja", "")


def test_voices_command_reports_accents(capsys):
    cfg, path = config.load()
    args = cli.build_parser(path, cfg).parse_args(["voices", "--route", LITE, "--accent", "irish", "--json"])
    assert cli.voices_cmd(args, cfg) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert {"id": "british", "label": "British", "support": "native"} in result["accents"]
    assert {v["accent"] for v in result["accent_voices"]} == {"irish"}


def test_status_names_the_cast_once_a_segment_is_cast():
    events = []
    emitter = status.MultiStatusEmitter(status.StatusEmitter(sink=events.append))
    emitter.emit("accepted", route=LITE)
    emitter.name_cast({"Mara": {"family": "gemini", "voice": "en-gb-tutor-13", "accent": "british"}, "narrator": {"voice": "Kore"}})
    emitter.emit("playing", route=LITE)
    assert "cast" not in events[0]
    assert events[1]["cast"] == [
        {"speaker": "Mara", "voice": "en-gb-tutor-13", "accent": "british"},
        {"speaker": "narrator", "voice": "Kore"},
    ]
