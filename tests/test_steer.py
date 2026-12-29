"""One free-form instruction: what is delivery, what changes the text, and what each costs."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
import threading
import time
from copy import deepcopy

import pytest

from fari import (
    adapters, cli, config, contract, dialects, errors, estimate, library, pipeline, policy, prep, provenance, recognize, region,
    script, status, steer,
)  # fmt: skip

ARTICLE = """Coastal cities face a familiar dilemma.

## Rotterdam

Two steel arms close the waterway in a storm.

## Venice

Yellow caissons rise from the lagoon floor.

## Lessons

Gates buy decades rather than permanence.
"""
SUMMARY = "Rotterdam closes steel arms in a storm. Gates buy decades."


@pytest.fixture
def cfg():
    configured = deepcopy(config.DEFAULTS)
    configured["speech"].update(route="fixture:tone", play=False)
    configured["prep"].update(enabled=True, backend="groq", model="test-model")
    return configured


@pytest.fixture
def model(monkeypatch):
    """A fake preparation model: whole-text changes are scripted, chunks pass through."""

    class Model:
        changes: list[str] = []
        chunks: list[str] = []
        reply: object = json.dumps({"text": SUMMARY, "summary": "Summarized, without Venice."})

        def __call__(self, text, selected, timeout, *, api_key=None, effort="lowest", instruction=None,
                     max_output_tokens=None):  # fmt: skip
            if instruction == steer.CHANGE_INSTRUCTION:
                self.changes.append(text)
                if isinstance(self.reply, BaseException):
                    raise self.reply
                return prep.PrepOutput(text=self.reply() if callable(self.reply) else self.reply)
            self.chunks.append(text)
            raise ValueError("chunk preparation is offline")

    fake = Model()
    fake.changes, fake.chunks = [], []
    monkeypatch.setitem(prep.CORRECTORS, "groq", fake)
    monkeypatch.setenv("GROQ_API_KEY", "test-key-groq-000")
    return fake


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("slower, warm, British accent", {"direction": "warm", "pace": 0.85, "accent": "british"}),
        ("read this calmly", {"direction": "calmly"}),
        ("1.5x", {"pace": 1.5, "pace_absolute": True}),
        ("energetic but not too fast", {"direction": "energetic", "pace": 0.9}),
        ("gravelly, velvety", {"direction": "gravelly, velvety"}),
        ("New Jersey accent", {"accent": "new jersey"}),
        ("no accent", {"accent": "natural"}),
        ("shorten the pauses", {"direction": "shorten the pauses"}),
        ("without any emotion", {"direction": "without any emotion"}),
        ("don't summarize, just read it a bit faster", {"pace": 1.1}),
        ("summarize", {"change": "summarize"}),
        ("skip the part on Venice", {"change": "skip the part on Venice"}),
        ("translate to Spanish and speak slowly", {"change": "translate to Spanish", "pace": 0.85}),
        ("drop the links", {"change": "drop the links"}),
        ("skip charts, tables, and footnotes", {"change": "skip charts, tables, and footnotes"}),
        ("skip Venice and Rotterdam, gravelly", {"change": "skip Venice and Rotterdam", "direction": "gravelly"}),
        ("summarize this in a warm British accent",
         {"change": "summarize this", "direction": "warm", "accent": "british"}),
        ("skip the part about speaking slowly", {"change": "skip the part about speaking slowly"}),
        ("", {}),
    ],
)  # fmt: skip
def test_plan_separates_delivery_from_content(text, expected):
    planned = steer.plan(text)
    fields = {k: v for k, v in vars(planned).items() if v and k != "instruction"}
    assert fields == expected


@pytest.mark.parametrize("text", ["drop the energy", "funnier", "in French"])
def test_unclear_instructions_never_change_content_and_say_so(text):
    planned = steer.plan(text)
    assert not planned.change
    assert planned.direction or planned.accent
    assert planned.notice


def test_long_instructions_are_refused_and_markup_never_reaches_the_voice():
    with pytest.raises(ValueError):
        steer.plan("x" * (steer.MAX_INSTRUCTION_CHARS + 1))
    assert steer.plan("[laughs] <b>warm").direction == "laughs b warm"


def test_delivery_only_makes_no_model_call_for_steering(cfg, model, monkeypatch):
    monkeypatch.setattr(prep, "transform", lambda *a, **k: pytest.fail("delivery must stay local"))
    cfg["prep"]["enabled"] = False
    cfg["speech"].update(accents={"fixture": "irish"}, style="formal")
    monkeypatch.setattr(prep, "_call_corrector", lambda *a, **k: pytest.fail("no preparation is enabled"))
    result = pipeline.speak(ARTICLE, cfg, steer="slower, warm, British accent")
    take = library.Take.open_path(result.run_path)
    used = take.manifest["settings"]["speech"]
    assert (used["style"], used["speed"], used["accent"], used["accents"]) == ("warm", 0.85, "british", {})
    assert used["gen_speed"] == 1.0
    assert take.manifest["steer"] == "slower, warm, British accent"
    assert "altered" not in take.manifest and "altered" not in result.speak_result()
    assert cfg["speech"]["style"] == "formal"


def test_pace_is_relative_to_the_speed_the_player_remembers(cfg):
    state = config.state_dir()
    state.mkdir(parents=True)
    (state / "player.json").write_text('{"speed": 1.5}')
    steer.apply(cfg, steer.plan("faster"))
    assert cfg["speech"]["speed"] == 1.8
    steer.apply(cfg, steer.plan("1.25x"))
    assert cfg["speech"]["speed"] == 1.25


def test_the_player_is_told_to_use_a_requested_pace(cfg, monkeypatch):
    seen = {}

    class Player:
        stopped = False
        status_emitter = None

        def __init__(self, **options):
            seen.update(options)

        def __getattr__(self, name):
            return lambda *a, **k: None

    monkeypatch.setattr(pipeline.audio, "Player", Player)
    cfg["prep"]["enabled"] = False
    cfg["speech"].update(play=True, wait=False)
    pipeline.speak("Morning.", cfg)
    assert not seen["explicit_speed"]
    pipeline.speak("Morning.", cfg, steer="slower")
    assert seen["explicit_speed"] and seen["speed"] == 0.85


def test_explicit_flags_win_over_the_instruction(tmp_path):
    base = deepcopy(config.DEFAULTS)
    parser = cli.build_parser(tmp_path / "config.toml", base)
    args = parser.parse_args(
        ["speak", "--steer", "slower, warm, British accent", "--speed", "2", "--style", "dry", "--accent", "irish", "Hi"]
    )
    cli.apply_overrides(base, args)
    steer.apply(base, cli._steer_plan(args))
    assert (base["speech"]["speed"], base["speech"]["style"], base["speech"]["accent"]) == (2.0, "dry", "irish")
    assert cli._request_conflicts(args).count("--steer") == 1


def test_changed_text_is_read_and_kept_beside_the_original(cfg, model):
    events = []
    result = pipeline.speak(
        ARTICLE, cfg, steer="summarize and drop Venice, calm", status=status.StatusEmitter(sink=events.append)
    )
    assert len(model.changes) == 1 and ARTICLE in model.changes[0]
    assert "Venice" not in result.speech and "Rotterdam closes" in result.speech
    assert all("caissons" not in chunk for chunk in model.chunks)

    take = library.Take.open_path(result.run_path)
    assert take.reading.source_path.read_text() == ARTICLE
    assert (take.script_path.parent / "changed.txt").read_text().strip() == SUMMARY
    marked = {"altered": True, "change_summary": "Summarized, without Venice."}
    header = json.loads(take.script_path.read_text())
    record = provenance.build_take_provenance(take)
    for document in (header, record, take.manifest, take.manifest["receipt"], result.speak_result(), events[-1]):
        assert {key: document[key] for key in marked} == marked
    assert events[-1]["event"] == "complete"
    assert [e["event"] for e in events].count("accepted") == 1
    assert record["source"]["source_chars"] == len(ARTICLE)
    assert record["source"]["changed_chars"] == len(SUMMARY) + 1

    again = pipeline.render_script(take.reading, take.script_id, cfg)
    assert again.speak_result()["altered"] is True


@pytest.mark.parametrize("keep", ["text", "nothing"])
def test_changed_text_follows_retention(cfg, model, keep):
    pipeline.speak(ARTICLE, cfg, steer="summarize", keep=keep)
    kept = list(library.resolve_root(None).path.rglob("changed.txt"))
    assert len(kept) == (1 if keep == "text" else 0)


def test_piped_text_is_changed_whole(cfg, model):
    result = pipeline.speak(iter(ARTICLE.splitlines(keepends=True)), cfg, steer="summarize")
    assert len(model.changes) == 1 and ARTICLE in model.changes[0]
    assert library.Take.open_path(result.run_path).reading.source_path.read_text() == ARTICLE


def test_text_beyond_one_call_is_refused_before_spending(cfg, model):
    pulled = 0

    def endless():
        nonlocal pulled
        while True:
            pulled += 1
            yield "word " * 200

    limit = prep.whole_text_limit("groq")
    for source in ("word " * limit, endless()):
        with pytest.raises(errors.FariError) as refused:
            pipeline.speak(source, cfg, steer="summarize")
        assert refused.value.code == errors.INVALID_REQUEST
        assert f"{limit:,}" in str(refused.value)
    assert pulled <= limit // 1000 + 1
    assert not model.changes


def test_change_needs_a_preparation_model(cfg, model):
    cfg["prep"]["enabled"] = False
    with pytest.raises(errors.FariError) as refused:
        pipeline.speak(ARTICLE, cfg, steer="summarize")
    assert refused.value.code == errors.INVALID_REQUEST
    assert not model.changes


@pytest.mark.parametrize(
    "reply",
    [
        json.dumps({"text": "  ", "summary": "Removed everything."}),
        json.dumps({"text": SUMMARY, "summary": "Summarized."})[:40],
        json.dumps({"text": SUMMARY}),
        ValueError("request failed (500)"),
        TimeoutError("timed out"),
    ],
    ids=["empty", "cut-short", "no-summary", "provider-error", "timeout"],
)
def test_a_failed_change_reads_nothing(cfg, model, reply):
    model.reply = reply
    events = []
    with pytest.raises(errors.FariError) as failed:
        pipeline.speak(ARTICLE, cfg, steer="summarize", status=status.StatusEmitter(sink=events.append))
    assert failed.value.code == errors.PROVIDER_FAILED and failed.value.retryable
    assert not model.chunks
    assert [e["event"] for e in events][-1] == "failed"
    assert not list(library.resolve_root(None).path.rglob("take.json"))


def test_an_unusable_answer_is_still_accounted_for(cfg, model, monkeypatch):
    receipts = []
    monkeypatch.setattr(pipeline.usage, "record", receipts.append)
    model.reply = "{}"
    with pytest.raises(errors.FariError):
        pipeline.speak(ARTICLE, cfg, steer="summarize")
    assert [(r.stage, r.outcome) for r in receipts] == [("prep", "failed")]
    assert receipts[0].actual_usd > 0


def test_fallback_entry_takes_over_a_failed_change(cfg, model, monkeypatch):
    model.reply = ValueError("down")
    answered = []

    def other(text, selected, timeout, *, instruction=None):
        answered.append(text)
        return prep.PrepOutput(text=json.dumps({"text": SUMMARY, "summary": "Shorter."}))

    targets = [
        prep.PrepTarget(entry_id="", backend="groq", model="m"),
        prep.PrepTarget(entry_id="", backend="pi", model="m"),
    ]
    monkeypatch.setitem(prep.CORRECTORS, "pi", other)
    changed = steer.change_text(ARTICLE, "summarize", targets, timeout=1, api_keys={}, declared_tiers={})
    assert changed.summary == "Shorter." and len(model.changes) == len(answered) == 1


def test_unchanged_answer_is_not_reported_as_a_change(cfg, model):
    model.reply = json.dumps({"text": ARTICLE, "summary": "Nothing to remove."})
    result = pipeline.speak(ARTICLE, cfg, steer="drop the links")
    assert "altered" not in result.speak_result()
    assert any("unchanged" in notice for notice in result.notices)


def test_cancelling_during_the_change_reads_nothing(cfg, model):
    cancel = adapters.contract.CancelToken()

    def answer():
        cancel.cancel()
        return json.dumps({"text": SUMMARY, "summary": "Late."})

    model.reply = answer
    with pytest.raises(InterruptedError):
        pipeline.speak(ARTICLE, cfg, steer="summarize", cancel=cancel)
    assert not model.chunks


def test_cancelling_stops_a_running_command():
    cancel = adapters.contract.CancelToken()
    token = prep._ACTIVE_CANCEL.set(cancel)
    timer = threading.Timer(0.2, cancel.cancel)
    timer.start()
    started = time.monotonic()
    try:
        with pytest.raises(InterruptedError):
            prep._run_process([sys.executable, "-c", "import time; time.sleep(30)"], "", 30)
    finally:
        prep._ACTIVE_CANCEL.reset(token)
        timer.join()
    assert time.monotonic() - started < 10


def test_the_change_counts_toward_the_spend_ceiling_and_estimate(cfg, model):
    plain = estimate.estimate_text(ARTICLE, cfg)
    steered = estimate.estimate_text(ARTICLE, cfg, steer=steer.plan("summarize"))
    assert "estimated_change_usd" not in plain
    assert steered["estimated_change_usd"] > 0
    assert steered["estimated_prep_usd"] == pytest.approx(
        plain["estimated_prep_usd"] + steered["estimated_change_usd"], abs=2e-6
    )
    # A ceiling that preparation alone fits under is refused once the change is counted.
    cfg["routing"]["max_cost_usd"] = prep.estimate_prep_usd("groq", len(ARTICLE)) * 2.1
    pipeline.speak(ARTICLE, cfg)
    with pytest.raises(policy.CostLimitError):
        pipeline.speak(ARTICLE, cfg, steer="summarize")
    assert not model.changes


@pytest.mark.parametrize("backend", ["groq", "openai", "openrouter", "gemini"])
def test_whole_text_calls_have_their_own_budget_and_shape(backend, monkeypatch):
    sent = {}

    def post(url, body, headers, timeout):
        sent.update(body=body, timeout=timeout)
        reply = json.dumps({"text": "Short.", "summary": "Cut."})
        return {
            "choices": [{"message": {"content": reply}}],
            "candidates": [{"content": {"parts": [{"text": reply}]}}],
        }

    monkeypatch.setattr(prep, "_post", post)
    text = "word " * 4000
    target = prep.PrepTarget(entry_id="", backend=backend, model="m")
    changed = steer.change_text(text, "summarize", [target], timeout=60, api_keys={backend: "k"}, declared_tiers={})
    assert changed.text == "Short.\n"
    body = sent["body"]
    budget = body.get("max_tokens") or body.get("max_completion_tokens") or body["generationConfig"]["maxOutputTokens"]
    assert len(text) / 2 <= budget < len(text)
    assert sent["timeout"] > 60
    if backend == "gemini":
        assert set(body["generationConfig"]["responseSchema"]["properties"]) == {"text", "summary"}


def test_request_steer_is_digested_only_when_given(cfg, model):
    request = {"schema": contract.SPEAK_REQUEST_SCHEMA, "text": ARTICLE}

    def digest(**extra):
        return contract.compute_request_digest(contract.validate_speak_request({**request, **extra}), resolved_text=ARTICLE)

    # Fixed by the published canonical form for requests without `steer`.
    assert digest() == digest(steer="  ")
    canonical = {
        "schema": contract.SPEAK_REQUEST_SCHEMA, "prep": {"enabled": None, "entry": None}, "text": ARTICLE,
        **dict.fromkeys(("caller", "operation_key", "root", "keep", "route", "voice", "setup", "expression", "speed", "clip")),
    }  # fmt: skip
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    assert digest() == "sha256:" + hashlib.sha256(encoded).hexdigest()
    assert len({digest(), digest(steer="summarize"), digest(steer="warm")}) == 3
    for bad in (3, None, "x" * 1001):
        with pytest.raises(errors.FariError):
            digest(steer=bad)


def test_request_replays_a_changed_reading_without_a_second_call(cfg, model):
    request = {
        "schema": contract.SPEAK_REQUEST_SCHEMA, "text": ARTICLE, "steer": "summarize, slower", "speed": 1.4,
        "caller": "t", "operation_key": "k",
    }  # fmt: skip
    first = contract.execute_speak_request(request, configuration=cfg)
    second = contract.execute_speak_request(request, configuration=cfg)
    assert first["altered"] is second["altered"] is True
    assert second["replayed"] and len(model.changes) == 1
    take = library.Take.open_path(library.Path(first["take_path"]))
    assert take.manifest["settings"]["speech"]["speed"] == 1.4
    assert take.reading.source_path.read_text() == ARTICLE
    with pytest.raises(errors.FariError) as conflict:
        contract.execute_speak_request({**request, "steer": "summarize"}, configuration=cfg)
    assert conflict.value.code == errors.IDEMPOTENCY_CONFLICT


def test_a_failed_request_can_be_retried_with_the_same_key(cfg, model):
    good, model.reply = model.reply, "{}"
    request = {
        "schema": contract.SPEAK_REQUEST_SCHEMA, "text": ARTICLE, "steer": "summarize", "caller": "t", "operation_key": "k",
    }  # fmt: skip
    with pytest.raises(errors.FariError):
        contract.execute_speak_request(request, configuration=cfg)
    model.reply = good
    assert contract.execute_speak_request(request, configuration=cfg)["altered"] is True


def test_prepared_scripts_accept_delivery_only(cfg, model):
    request = {"schema": contract.SPEAK_REQUEST_SCHEMA, "script": "[narrator]\nMorning.\n"}
    assert contract.execute_speak_request({**request, "steer": "warm"}, configuration=cfg)["outcome"] == "complete"
    with pytest.raises(errors.FariError) as refused:
        contract.execute_speak_request({**request, "steer": "summarize"}, configuration=cfg)
    assert refused.value.code == errors.INVALID_REQUEST
    assert not model.changes


def test_edited_scripts_stay_marked(tmp_path):
    path = tmp_path / "script.json"
    segment = script.Segment(id="seg-0001", render_key="k", text="Hi")
    script.write_script(path, [segment])
    assert script.read_change_summary(path) is None and "altered" not in json.loads(path.read_text())
    script.write_script(path, [segment], change_summary="Shorter.")
    assert script.read_change_summary(path) == "Shorter."


def test_inline_dialects_use_the_baseline_only_where_a_segment_has_no_delivery(cfg, monkeypatch):
    monkeypatch.setattr(dialects, "dialect_for_route", lambda *a: dialects.load_dialect("elevenlabs"))
    monkeypatch.setenv("GROQ_API_KEY", "test-key-groq-000")
    text = "The door opened. Run now!"
    reply = {"segments": [
        {"speaker": "narrator", "delivery": "", "kind": "prose", "text": "The door opened.", "cues": []},
        {"speaker": "narrator", "delivery": "urgent, tense", "kind": "prose", "text": "Run now!", "cues": []},
    ]}  # fmt: skip
    monkeypatch.setitem(
        prep.CORRECTORS, "groq", lambda t, m, o, *, instruction=None: prep.PrepOutput(text=json.dumps(reply))
    )
    result = pipeline.speak(text, cfg, steer="warm")
    assert [segment.style for segment in result.segments] == ["warm", "urgent, tense"]


def test_a_summary_that_only_cuts_is_refused(monkeypatch):
    original = "\n\n".join(f"Paragraph {n} says something about the harbour and its gates." for n in range(20))
    replies = iter([original.replace("Paragraph 3", "Part 3"), "The harbour has gates."])
    sent = []

    def fake(message, *args, **kwargs):
        sent.append(message)
        return prep.PrepOutput(text=json.dumps({"text": next(replies), "summary": "Summarized."}))

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake)
    target = prep.PrepTarget(entry_id="", backend="openrouter", model="m")

    def change():
        return steer.change_text(original, "summarize, skip Venice", [target], timeout=5, api_keys={}, declared_tiers={})

    with pytest.raises(steer.ChangeFailed, match="not a summary"):
        change()
    assert change().text.strip() == "The harbour has gates."
    assert "- skip Venice" in sent[0]


def test_a_region_reading_takes_an_instruction_and_an_accent(monkeypatch):
    seen = {}

    def single(configured, **kwargs):
        seen.update(steer=configured["region"]["steer"], speech=configured["speech"])

    monkeypatch.setattr(region, "cmd_single", single)
    monkeypatch.setattr(
        sys, "argv",
        ["fari", "region", "single", "--geometry", "0,0 10x10", "--steer", "summarize, warm", "--accent", "irish"],
    )
    with pytest.raises(SystemExit) as done:
        cli.main()
    assert not done.value.code
    assert seen["steer"] == "summarize, warm"
    assert (seen["speech"]["accent"], seen["speech"]["accents"]) == ("irish", {})


@pytest.mark.parametrize("action", [[], ["read"], ["single"], ["scroll"]])
def test_a_region_reading_takes_voice_wishes_over_a_saved_voice(monkeypatch, action):
    seen = {}

    def run(configured, **kwargs):
        seen.update(configured["speech"])
        return 0

    for name in ("cmd_read", "cmd_single", "cmd_scroll_toggle"):
        monkeypatch.setattr(region, name, run)
    saved = deepcopy(config.DEFAULTS)
    saved["speech"]["voices"] = {"gemini": "Kore"}
    monkeypatch.setattr(config, "load", lambda path: (deepcopy(saved), Path("config.toml")))

    def ask(*options):
        monkeypatch.setattr(sys, "argv", ["fari", "region", *action, "--geometry", "0,0 10x10", *options])
        with pytest.raises(SystemExit) as done:
            cli.main()
        assert not done.value.code
        return seen["voice_gender"], seen["voice_variety"], seen["accent"], seen["voices"]

    assert ask("--voice-gender", "female", "--voice-variety", "any", "--accent", "irish") == (
        "female", "any", "irish", {},
    )
    assert ask("--accent", "irish")[3] == {"gemini": "Kore"}
    assert "af_heart" in ask("--voice-gender", "male", "--voice", "af_heart")[3].values()


def test_a_captured_text_is_read_as_the_pending_instruction_asks(monkeypatch, tmp_path):
    planned = {}

    def speak(text, configuration, **kwargs):
        planned["steer"] = kwargs["steer"]
        raise InterruptedError("enough")

    strip = tmp_path / "strip.png"
    strip.write_bytes(b"x")
    monkeypatch.setattr(region, "notify", lambda *a, **k: None)
    page = recognize.Recognition.of_text("Some text.", "tesseract")
    monkeypatch.setattr(region, "recognize_capture", lambda *a, **k: page)
    monkeypatch.setattr(region.pipeline, "speak", speak)
    cfg = deepcopy(config.DEFAULTS)
    cfg["region"]["steer"] = "slower, warm"
    record = {"strips": [{"index": 1, "path": str(strip), "cut_kind": "end"}], "gaps": []}
    with pytest.raises(InterruptedError):
        region.speak_captured_record(record, cfg, run_dir=None, mode="single", keep="nothing")
    assert planned["steer"].direction == "warm"
