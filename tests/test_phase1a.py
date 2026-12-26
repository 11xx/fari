import concurrent.futures
import copy
import json

import pytest

from fari import adapters, api, cli, config, library, pipeline, script, synth, usage


def test_fixture_route_never_touches_kokoro_or_synth_env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir()
    monkeypatch.setattr(synth, "interpreter", lambda configured="": None)
    monkeypatch.setattr(
        synth, "build", lambda *a, **k: pytest.fail("fixture route must not build Kokoro")
    )
    monkeypatch.setattr(
        pipeline.synth, "build", lambda *a, **k: pytest.fail("fixture route must not build Kokoro")
    )

    configured = copy.deepcopy(config.DEFAULTS)
    configured["speech"]["route"] = "fixture:silence"
    configured["speech"]["play"] = False

    result = pipeline.speak("Hello from fixture.", configured)
    assert result.synth_source == "fixture"
    assert result.audio_seconds > 0
    assert result.run_path is not None
    manifest = json.loads((result.run_path / "take.json").read_text())
    assert manifest["schema"] == library.TAKE_SCHEMA
    assert manifest["synthesizer"]["route"] == "fixture:silence"
    assert manifest["synthesizer"]["engine"] == "fixture"


def test_script_and_timeline_artifacts_and_render_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir()

    configured = copy.deepcopy(config.DEFAULTS)
    configured["speech"]["route"] = "fixture:tone"
    configured["speech"]["play"] = False
    configured["prep"]["first_chunk_chars"] = 6
    configured["prep"]["chunk_chars"] = 6

    result = pipeline.speak("Yes.\n\nYes.", configured)
    assert result.run_path is not None
    take = library.Take.open_path(result.run_path)
    assert take.script_path is not None
    script_data = json.loads(take.script_path.read_text())
    assert script_data["schema"] == script.SCRIPT_SCHEMA
    segs = script_data["segments"]
    assert len(segs) == 2
    assert segs[0]["id"] != segs[1]["id"]
    assert segs[0]["render_key"] == segs[1]["render_key"]
    assert segs[0]["kind"] == "prose"

    timeline_lines = [
        json.loads(line)
        for line in (result.run_path / "timeline.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(timeline_lines) == 2
    assert timeline_lines[0]["segment_id"] == segs[0]["id"]
    assert timeline_lines[1]["start_sample"] - timeline_lines[0]["end_sample"] == pytest.approx(14400, abs=2)
    assert timeline_lines[1]["end_sample"] > timeline_lines[1]["start_sample"]


def test_render_key_varies_on_all_synthesis_inputs_and_open_kind():
    base = dict(
        route="local:kokoro",
        model="kokoro",
        model_revision="rev1",
        sample_rate=24000,
        lang="b",
        voice_spec="bf_emma",
        render_params={"gen_speed": 1.0},
        style="",
        cues=(),
        text="Hello  world",
    )
    k0 = script.render_key(**base)
    assert k0 == script.render_key(**{**base, "text": "Hello world"})
    for field, alt in [
        ("model_revision", "rev2"),
        ("sample_rate", 48000),
        ("lang", "a"),
        ("render_params", {"gen_speed": 1.1}),
        ("style", "whispered"),
        ("cues", (script.PointCue(at=5, cue="sigh"),)),
    ]:
        assert script.render_key(**{**base, field: alt}) != k0
    assert script.render_key(
        **{**base, "cues": (script.PointCue(at=8, cue="pause"), script.PointCue(at=2, cue="sigh"))}
    ) == script.render_key(
        **{**base, "cues": ({"at": 2, "cue": "sigh"}, {"at": 8, "cue": "pause"})}
    )
    assert script.effective_kind("dialogue") == "dialogue"
    assert script.effective_kind("custom-stage-note") == "prose"


def test_ephemeral_run_records_content_free_receipt_only(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir()

    secret_phrase = "SuperSecretManuscriptSentence42"
    configured = copy.deepcopy(config.DEFAULTS)
    configured["speech"]["route"] = "fixture:silence"
    configured["speech"]["play"] = False
    configured["library"]["keep"] = "nothing"

    result = pipeline.speak(secret_phrase, configured)
    assert result.run_path is None
    assert not library.default_root().exists()
    assert len(result.timeline) == 1

    ledger = usage.ledger_path()
    assert ledger.is_file()
    raw = ledger.read_text(encoding="utf-8")
    assert secret_phrase not in raw
    entries = usage.read_all(ledger)
    assert len(entries) == 1
    assert entries[0]["ephemeral"] is True
    assert entries[0]["route"] == "fixture:silence"
    assert entries[0]["cost_basis"] == "fixture"


def test_cancel_token_invokes_closers_and_stops_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir()

    closed = []
    token = adapters.CancelToken()
    token.register_closer(lambda: closed.append("first"))
    token.cancel()
    assert closed == ["first"]
    token.register_closer(lambda: closed.append("late"))
    assert closed == ["first", "late"]

    configured = copy.deepcopy(config.DEFAULTS)
    configured["speech"]["route"] = "fixture:silence"
    configured["speech"]["play"] = False
    result = pipeline.speak("Should stop immediately.", configured, cancel=token)
    assert result.stopped is True
    assert result.audio_seconds == 0.0


def test_concurrent_receipt_appends_stay_valid_jsonl(tmp_path):
    ledger = tmp_path / "usage.jsonl"

    def write_one(index: int) -> None:
        usage.record(
            usage.Receipt(
                stage="synth",
                route=f"fixture:route-{index % 4}",
                model="fixture",
                declared_tier="local",
                privacy_claims={"training": "none", "retention": "zero"},
                policy_satisfied="local",
                cost_basis="fixture",
                actual_units={"chars": index, "audio_seconds": 0.5},
            ),
            path=ledger,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write_one, range(40)))

    entries = usage.read_all(ledger)
    assert len(entries) == 40
    summary = usage.summarize(entries)
    assert summary["calls"] == 40
    assert len(summary["groups"]) == 4


def test_public_api_and_cli_usage(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir()

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    res = api.speak("Public API check.", cfg)
    assert res.synth_source == "fixture"
    assert "none" in api.prep_backends()
    assert api.prep_available("none") is True
    assert api.usage_summary()["calls"] == 1

    args = cli.build_parser(config.default_path()).parse_args(["usage", "--json"])
    assert cli.usage_cmd(args, cfg) == 0
    out = json.loads(capsys.readouterr().out)["result"]
    assert out["calls"] == 1
    assert out["groups"][0]["route"] == "fixture:silence"


def test_unknown_route_is_refused():
    configured = copy.deepcopy(config.DEFAULTS)
    configured["speech"]["route"] = "cloud:nonexistent"
    with pytest.raises(ValueError, match="unknown synthesis route"):
        adapters.resolve(configured)


def test_reusing_destination_truncates_timeline(tmp_path):
    dest = tmp_path / "dest"
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False

    api.speak("First utterance.", cfg, destination=dest)
    api.speak("Second utterance.", cfg, destination=dest)

    script_data = json.loads((dest / "script.json").read_text())
    timeline_lines = [
        json.loads(line)
        for line in (dest / "timeline.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(script_data["segments"]) == 1
    assert len(timeline_lines) == 1
    assert timeline_lines[0]["render_key"] == script_data["segments"][0]["render_key"]


def test_failed_and_interrupted_runs_record_receipts(tmp_path, monkeypatch):
    from contextlib import contextmanager

    class FailingAdapter(adapters.FixtureAdapter):
        def __init__(self, exc):
            super().__init__("fixture:silence")
            self._exc = exc

        @contextmanager
        def frames(self, request, cancel=None):
            def _iter():
                yield b"\x00\x00" * 2400  # 0.1s
                raise self._exc

            yield _iter()

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False

    monkeypatch.setattr(adapters, "resolve", lambda c, kokoro_builder=None: FailingAdapter(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        pipeline.speak("Failing mid-stream.", cfg)

    monkeypatch.setattr(adapters, "resolve", lambda c, kokoro_builder=None: FailingAdapter(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        pipeline.speak("Interrupted mid-stream.", cfg)

    entries = usage.read_all()
    assert [e["outcome"] for e in entries] == ["failed", "interrupted"]
    assert all(e["actual_units"]["audio_seconds"] == pytest.approx(0.1, abs=0.01) for e in entries)


def test_ephemeral_local_run_tolerates_unwritable_data_dir(tmp_path, monkeypatch):
    readonly = tmp_path / "readonly"
    readonly.mkdir()
    readonly.chmod(0o500)
    monkeypatch.setenv("XDG_DATA_HOME", str(readonly))
    try:
        cfg = api.default_config()
        cfg["speech"]["route"] = "fixture:silence"
        cfg["speech"]["play"] = False
        cfg["library"]["keep"] = "nothing"
        result = pipeline.speak("Readonly ephemeral check.", cfg)
        assert result.audio_seconds > 0
        assert any("could not record usage receipt" in n for n in result.notices)
    finally:
        readonly.chmod(0o700)


def test_cancel_closer_non_oserror_does_not_skip_remaining_or_mask_failure(tmp_path, monkeypatch):
    ran = []
    token = adapters.CancelToken()
    token.register_closer(lambda: (_ for _ in ()).throw(RuntimeError("closer broke")))
    token.register_closer(lambda: ran.append("second"))
    token.cancel()
    assert ran == ["second"]

    from contextlib import contextmanager

    class FailingAdapter(adapters.FixtureAdapter):
        @contextmanager
        def frames(self, request, cancel=None):
            def _iter():
                if cancel is not None:
                    cancel.register_closer(lambda: (_ for _ in ()).throw(ValueError("bad closer")))
                raise RuntimeError("original failure")
                yield b""  # pragma: no cover

            yield _iter()

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    monkeypatch.setattr(adapters, "resolve", lambda c, kokoro_builder=None: FailingAdapter())
    with pytest.raises(RuntimeError, match="original failure"):
        pipeline.speak("Failure with bad closer.", cfg)
    latest = library.find_take_for_replay(library.default_root(), "latest")
    assert latest.manifest["phase"] == "failed"
    assert "original failure" in latest.manifest["error"]


def test_kokoro_adapter_registers_and_unregisters_closer(tmp_path, monkeypatch):
    class FakeConn:
        def __init__(self):
            self.shutdowns = 0

        def shutdown(self, how):
            self.shutdowns += 1

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def makefile(self, mode):
            import io
            return io.BytesIO()

    fake_conn = FakeConn()
    monkeypatch.setattr(synth, "ensure_daemon", lambda *a, **k: fake_conn)
    monkeypatch.setattr(synth, "send_request", lambda *a, **k: None)
    monkeypatch.setattr(synth, "read_frames", lambda *a, **k: iter([b"\x00\x00" * 10]))

    synthesizer = synth.Synthesizer(
        voice=synth.Voice("af_heart", 1.0, "a", "cpu"),
        python=tmp_path / "python",
        use_daemon=True,
    )
    adapter = adapters.LocalKokoroAdapter(synthesizer)
    token = adapters.CancelToken()
    seg = script.Segment(id="seg-0001", render_key="sha256:0", text="hi")
    req = adapters.SynthesisRequest(segments=(seg,), voice="af_heart", lang="a")
    with adapter.frames(req, cancel=token) as stream:
        assert len(token._closers) == 1
        token.cancel()
        assert fake_conn.shutdowns == 1
        list(stream)
    assert len(token._closers) == 0

