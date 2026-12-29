"""The language of a text: when it is told, and what speaks it."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import sys

import pytest

from fari import (
    batch, casting, catalog, cli, config, contract, dialects, engine, errors, language, library, pipeline, policy,
    prep, project_flow, prompts, provenance, script, status, steer, synth,
)  # fmt: skip
from language_samples import FOREIGN, NOT_FOREIGN
from test_accents import CRED, LITE, ROUTED, ROUTES, codes, reading, styles  # noqa: F401
from test_project_flow import project  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
KOKORO = "local:kokoro"
QWEN = "openrouter:qwen3-tts"
ELEVEN = "elevenlabs:eleven-v4"
PT = (
    "O barco saiu do porto ao amanhecer, quando a neblina ainda cobria a baía. Ninguém falava.\n\n"
    "O capitão olhava para o mapa e, de vez em quando, dizia que faltava pouco para chegar à ilha."
)
EN = "The boat left the harbour at dawn, when the mist still covered the bay, and nobody said a word."
SAMPLE = {tag: text for tag, text in reversed(FOREIGN)}


# Telling the language


@pytest.mark.parametrize(("tag", "text"), FOREIGN)
def test_a_text_in_another_language_is_recognized(tag, text):
    assert language.detect(text) == tag


@pytest.mark.parametrize("text", NOT_FOREIGN)
def test_english_and_unsure_text_is_never_called_foreign(text):
    assert language.detect(text) in {"", "en"}


def test_the_repository_reads_as_english():
    snippets = set()
    for path in [*REPO.glob("*.md"), *(REPO / "doc").glob("*.md"), *(REPO / "docs").glob("*.md")]:
        snippets.update(re.split(r"\n\s*\n|\n(?=[-*] )", path.read_text(encoding="utf-8")))
    for path in (REPO / "src/fari").glob("*.py"):
        if path.name != "language.py":
            snippets.update(re.findall(r'"""(.+?)"""', path.read_text(encoding="utf-8"), re.S))
    snippets = {s for s in snippets if len(s.split()) >= 4}
    assert len(snippets) > 1000
    assert {s: tag for s in snippets if (tag := language.detect(s)) not in {"", "en"}} == {}


def test_a_long_text_is_judged_beyond_its_opening():
    assert language.detect(f"{PT}\n\n" + f"{EN}\n\n" * 40) in {"", "en"}
    assert language.detect("CAPÍTULO 1\n\n" + f"{PT}\n\n" * 400) == "pt"


def test_settings_take_a_tag_or_a_name():
    given = ["", " Auto ", "pt", "PT_br", "Portuguese", "zh-hant"]
    assert [config.coerce("speech", "language", v, "auto") for v in given] == [
        "auto", "auto", "pt", "pt-BR", "pt", "zh-hant",
    ]  # fmt: skip
    with pytest.raises(ValueError, match="speech.language"):
        config.coerce("speech", "language", "klingon!", "auto")


# Choosing a voice


@pytest.fixture
def kokoro(monkeypatch):
    """Read through the local route with a synthesizer that records ``(voice, lang)`` per request."""
    asked = []

    class Synthesizer:
        source, use_daemon = "fake", False

        def __init__(self, speech, daemon):
            self.voice = synth.Voice(speech["gen_voice"], 1.0, speech["gen_lang"], "cpu")

        def ping(self):
            return False

        def frames(self, text, *, voice="", lang="", on_closer=None):
            from contextlib import nullcontext

            asked.append((voice, lang))
            return nullcontext(iter([b"\x01\x00" * 2400]))

    monkeypatch.setattr(synth, "build", Synthesizer)
    monkeypatch.setattr(casting, "installed_kokoro_voices", lambda voices, **_: list(voices))

    def run(text, *, interactive=False, **speech):
        asked.clear()
        cfg = deepcopy(config.DEFAULTS)
        cfg["speech"].update(play=False, **speech)
        cfg["cache"]["enabled"] = False
        return pipeline.speak(text, cfg, interactive=interactive)

    run.asked = asked
    return run


@pytest.mark.parametrize(
    ("tag", "female", "male"),
    [
        ("pt", {"pf_dora"}, {"pm_alex", "pm_santa"}), ("es", {"ef_dora"}, {"em_alex", "em_santa"}),
        ("it", {"if_sara"}, {"im_nicola"}), ("hi", {"hf_alpha", "hf_beta"}, {"hm_omega", "hm_psi"}),
        ("fr", {"ff_siwis"}, {"ff_siwis"}),
    ],
)  # fmt: skip
@pytest.mark.parametrize("interactive", [False, True])
def test_kokoro_reads_with_a_voice_and_sounds_of_the_language(kokoro, tag, female, male, interactive):
    for gender, voices in (("female", female), ("male", male)):
        result = kokoro(SAMPLE[tag], interactive=interactive, voice_gender=gender, accent="british")
        assert kokoro.asked and {v for v, _ in kokoro.asked} <= voices
        assert {engine.ESPEAK_LANGUAGES[code][:2] for _, code in kokoro.asked} == {tag}
        assert result.language == tag
        assert any("no male French voice" in n for n in result.notices) == ((tag, gender) == ("fr", "male"))
    # Without a preference the usual voice's gender is kept.
    kokoro(SAMPLE[tag], gen_voice="bm_george", gen_lang="b")
    assert {v for v, _ in kokoro.asked} <= male


def test_english_and_short_text_keep_the_usual_voice(kokoro):
    for text in (EN, "Bom dia!"):
        kokoro(text)
        assert set(kokoro.asked) == {("af_heart", "a")}


def test_what_the_user_chose_wins(kokoro):
    speech = {}
    catalog.set_reading_voice(speech, KOKORO, "bf_emma")
    named = kokoro(PT, **speech)
    assert {v for v, _ in kokoro.asked} == {"bf_emma"}
    assert any("bf_emma was chosen, but it speaks English" in n for n in named.notices)
    # A saved voice is a preference for any text, so it gives way.
    saved = kokoro(PT, voices={"kokoro": "bf_emma"}, accent="british")
    assert {v for v, _ in kokoro.asked} == {"pf_dora"}
    assert "The text is in Portuguese, so the British accent and voice bf_emma are left out." in saved.notices
    kokoro(PT, voices={"kokoro": "pm_alex"})
    assert {v for v, _ in kokoro.asked} == {"pm_alex"}
    kokoro(PT, language="en")
    assert set(kokoro.asked) == {("af_heart", "a")}
    kokoro("Bom dia!", language="pt-BR")
    assert set(kokoro.asked) == {("pf_dora", "p")}
    kokoro(PT, gen_lang="e")
    assert set(kokoro.asked) == {("af_heart", "e")}


@pytest.mark.parametrize("tag", ["ja", "zh", "ko", "de", "ru"])
def test_a_language_the_route_cannot_speak_is_refused_before_synthesis(kokoro, tag):
    events = []
    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"]["play"] = False
    with pytest.raises(policy.PolicyError) as refusal:
        pipeline.speak(SAMPLE[tag], cfg, status=status.StatusEmitter(sink=events.append))
    message = str(refusal.value)
    assert kokoro.asked == [] and language.label(tag) in message and "--language en" in message
    assert events[-1]["event"] == "refused"
    suggested = re.search(r"--route (\S+)", message).group(1)
    assert casting.speaks(ROUTES[suggested], tag)


def test_what_each_route_is_known_to_speak():
    assert casting.speaks(ROUTES[QWEN], "ja") and not casting.speaks(ROUTES[QWEN], "pl")
    assert casting.speaks(ROUTES["openrouter:kokoro-82m"], "ja")
    assert casting.speaks(ROUTES[ELEVEN], "pl") and casting.speaks(ROUTES[LITE], "pl")
    assert "such as" in casting.language_refusal(ROUTES[KOKORO], "ka", routes={ELEVEN: ROUTES[ELEVEN]})


@pytest.mark.parametrize("route", [LITE, ROUTED])
@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_a_multilingual_voice_stays_and_loses_the_english_accent(reading, route, interactive, prepared):
    result = reading(PT, route=route, interactive=interactive, prepared=prepared, accent="british")
    used = set(json.loads((result.run_path / "take.json").read_text())["cast"]["narrator"]["voice"].split())
    assert used <= set(ROUTES[route].voices) and (interactive or used == {ROUTES[route].default_voice})
    assert set(codes(reading.sent)) == {None}
    assert not any("accent" in s for _, p in reading.sent for s in styles(p))
    # The same settings still give English its accent.
    reading(EN, route=route, prepared=prepared, accent="british")
    assert set(codes(reading.sent)) == {"en-GB"} or any("british" in s for _, p in reading.sent for s in styles(p))


def test_a_saved_library_voice_gives_way_and_a_named_one_stays(reading):
    listed = ROUTES[LITE]
    reading(PT, prepared=False, voices={"gemini": "en-gb-tutor-13"})
    used = {p["generationConfig"]["speechConfig"]["voiceConfig"]["voice"] for _, p in reading.sent}
    assert used <= set(listed.voices)
    speech = {}
    catalog.set_reading_voice(speech, LITE, "en-gb-tutor-13")
    reading(PT, prepared=False, **speech)
    assert {p["generationConfig"]["speechConfig"]["voiceConfig"]["voice"] for _, p in reading.sent} == {"en-gb-tutor-13"}
    # A voice made for the language is what a saved choice was for.
    own = next(v for v in casting.all_voices(listed) if v.startswith("pt-br-"))
    reading(PT, prepared=False, voices={"gemini": own}, accent="british")
    assert {p["generationConfig"]["speechConfig"]["voiceConfig"]["voice"] for _, p in reading.sent} == {own}
    assert set(codes(reading.sent)) == {None}


def test_every_drawn_voice_speaks_the_language():
    for route, tag in ((KOKORO, "pt"), (LITE, "pt"), (LITE, "ja"), (QWEN, "ko")):
        spec = ROUTES[route]
        family = casting.route_family(spec)
        for everything in (False, True):
            pool = casting.voice_pool(
                family, spec.voices, library=spec.voice_library, everything=everything, text_language=tag
            )
            assert pool.voices
            assert {casting.describe_voice(family, v).language for v in pool.voices} <= {"", tag}


def test_characters_get_voices_of_the_language_and_lose_english_accents():
    spec = ROUTES[KOKORO]
    cfg = deepcopy(config.DEFAULTS)
    cfg["cast"] = {"Ana": {"accent": "irish", "style": "calm"}, "Rui": {"accent": "brazilian"}}
    casting.settle_language(cfg, PT, spec)
    assert cfg["cast"] == {"Ana": {"style": "calm"}, "Rui": {"accent": "brazilian"}}
    caster = casting.RunCaster(
        family="kokoro", narrator_voice="pf_dora", narrator_lang="p", roster=spec.voices, spec=spec, text_language="pt"
    )
    assert {caster.assign(n, voice_hint="male") for n in ("Ana", "Rui")} == {"pm_alex", "pm_santa"}


# Where the text comes from


def test_a_translation_is_read_in_its_own_language(kokoro, monkeypatch):
    replies = {"translate to Portuguese": PT, "translate to English": EN, "translate to Japanese": SAMPLE["ja"]}

    def change(text, selected, timeout, *, instruction=None, **_):
        if instruction != steer.CHANGE_INSTRUCTION:
            raise ValueError("chunk preparation is offline")
        request = next(k for k in replies if k in text)
        return prep.PrepOutput(text=json.dumps({"text": replies[request], "summary": "Translated."}))

    monkeypatch.setitem(prep.CORRECTORS, "groq", change)
    monkeypatch.setenv("GROQ_API_KEY", "test-key-groq-000")
    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"].update(play=False, accent="british")
    cfg["prep"].update(enabled=True, backend="groq", model="test-model")

    result = pipeline.speak(EN, cfg, steer="translate to Portuguese")
    assert set(kokoro.asked) == {("pf_dora", "p")} and result.language == "pt"
    kokoro.asked.clear()
    # The original may be in a language the route cannot speak.
    result = pipeline.speak(SAMPLE["ja"], cfg, steer="translate to English")
    assert {code for _, code in kokoro.asked} == {"b"} and result.language == "en"
    kokoro.asked.clear()
    with pytest.raises(policy.PolicyError, match="Japanese"):
        pipeline.speak(EN, cfg, steer="translate to Japanese")
    assert kokoro.asked == []


def test_a_stream_is_told_by_its_first_paragraph_without_reading_on(kokoro):
    pulled = []

    def source():
        for line in ["\n", *PT.replace("quando", "\nquando").splitlines(keepends=True)]:
            pulled.append(line)
            yield line

    first, rest = pipeline._peek_paragraph(source())
    assert "Ninguém falava" in first and "capitão" not in "".join(pulled)
    assert "".join(rest) == "\n" + PT.replace("quando", "\nquando")
    kokoro(iter([PT[:40], PT[40:]]))
    assert set(kokoro.asked) == {("pf_dora", "p")}


def test_a_pipe_gives_all_it_holds_as_the_opening_and_then_lines(monkeypatch):
    r_fd, w_fd = os.pipe()
    with os.fdopen(r_fd, "r", encoding="utf-8") as pipe_in, os.fdopen(w_fd, "wb") as pipe_out:
        monkeypatch.setattr(sys, "stdin", pipe_in)
        pipe_out.write("Título\r\n\r\nNão há".encode())
        pipe_out.flush()
        pieces = cli.stream_input("-")
        assert next(pieces) == "Título\n\n"
        pipe_out.write(" pão.\nUm\nfim".encode())
        pipe_out.close()
        assert list(pieces) == ["Não há pão.\n", "Um\n", "fim"]


def test_a_line_rendered_again_keeps_the_language(kokoro):
    result = kokoro(PT, accent="british")
    take = library.Take.open_path(result.run_path)
    brief = script.read_brief(take.script_path.parent / "brief.json")
    assert brief.language == "pt"
    line = script.read_script(take.script_path)[0]
    cfg = deepcopy(config.DEFAULTS)
    plan = pipeline.plan_script([replace(line, text="Bom dia!")], brief, cfg, root=take.root)
    assert [(p.request.voice, p.request.lang) for p in plan.requests] == [("pf_dora", "p")]


def test_a_project_draws_a_narrator_who_speaks_its_language(project):
    cfg = deepcopy(project.cfg)
    cfg["speech"].update(route=LITE, accent="british")
    entry, _ = project_flow._draw_narrator(project.root, cfg, "random", script.DocumentBrief(), PT, None)
    assert entry["voices"]["gemini"] in ROUTES[LITE].voices
    assert cfg["speech"]["accent"] == "british"


def test_a_batch_leaves_the_english_accent_out(monkeypatch):
    submitted = []

    class Fake:
        def submit(self, *args, **kwargs):
            submitted.append((args, kwargs))
            raise RuntimeError("stop here")

        def __getattr__(self, name):
            return lambda *a, **k: self.submit(*a, **k)

    monkeypatch.setattr(batch, "_resolve_batch_spec_and_cred", lambda cfg, route_catalog=None: (ROUTES[LITE], CRED))
    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"].update(route=LITE, accent="british")
    cfg["routing"].update(zdr=False, batch_retention="allow")
    with pytest.raises(RuntimeError, match="stop here"):
        batch.submit_job(PT, cfg, adapter_factory=lambda *a, **k: Fake())
    take = json.loads(next(Path(os.environ["XDG_DATA_HOME"]).rglob("take.json")).read_text())
    assert take["language"] == "pt"
    assert take["cast"]["narrator"] == {"family": "gemini", "voice": ROUTES[LITE].default_voice}


# What surfaces and programs see


def test_the_language_is_recorded_with_the_reading(kokoro):
    events = []
    cfg = deepcopy(config.DEFAULTS)
    cfg["speech"]["play"] = False
    result = pipeline.speak(PT, cfg, status=status.StatusEmitter(sink=events.append))
    take = library.Take.open_path(result.run_path)
    for document in (result.speak_result(), take.manifest, take.manifest["receipt"], events[-1],
                     provenance.build_take_provenance(take)):  # fmt: skip
        assert document["language"] == "pt"
    unsure = pipeline.speak("Bom dia!", cfg)
    assert "language" not in unsure.speak_result()
    assert "language" not in library.Take.open_path(unsure.run_path).manifest


def test_a_request_may_state_the_language(kokoro):
    request = {"schema": contract.SPEAK_REQUEST_SCHEMA, "text": "Bom dia!"}
    stated = contract.validate_speak_request({**request, "language": "Portuguese"})
    assert stated["language"] == "pt"
    plain = contract.compute_request_digest(contract.validate_speak_request(request), resolved_text="Bom dia!")
    assert contract.compute_request_digest(stated, resolved_text="Bom dia!") != plain
    assert contract.execute_speak_request(stated, configuration=config.DEFAULTS)["language"] == "pt"
    assert set(kokoro.asked) == {("pf_dora", "p")}
    for wrong in ("", 3, "not a tag!"):
        with pytest.raises(errors.FariError) as error:
            contract.validate_speak_request({**request, "language": wrong})
        assert error.value.code == errors.INVALID_REQUEST


def test_the_command_line_states_it_for_one_reading():
    parser = cli.build_parser(Path("config.toml"))
    args = parser.parse_args(["speak", "--language", "pt_br", "Bom dia"])
    configured = deepcopy(config.DEFAULTS)
    cli.apply_overrides(configured, args)
    assert configured["speech"]["language"] == "pt-BR"
    assert "--language" in cli._request_conflicts(args)
    with pytest.raises(SystemExit):
        parser.parse_args(["speak", "--language", "klingon!", "x"])
    # Kokoro's own code keeps its option.
    assert parser.parse_args(["speak", "--lang", "p", "x"]).gen_lang == "p"


# Preparation


def test_preparation_never_translates():
    composed = [prompts.INSTRUCTION, prompts.JSON_SHAPE]
    for expression in prompts.DIRECTION_RULES:
        for spec in ROUTES.values():
            dialect = dialects.dialect_for_route(spec.route, spec)
            composed += [prompts.build_expressive_instruction(expression, dialect, is_first=f) for f in (True, False)]
    for prompt in composed:
        assert "Keep every passage in the language it is written in; never translate it." in prompt
    assert "Keep the language of TEXT unless a request asks for a translation." in steer.CHANGE_INSTRUCTION
