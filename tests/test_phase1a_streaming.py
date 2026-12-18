import copy
import io
import json
import threading

import pytest

from tts import adapters, api, config, pipeline, prep, script, synth, text as textlib, usage


def test_streaming_source_speaks_before_upstream_finishes():
    events = []
    release_second = threading.Event()

    def source_gen():
        events.append("yield-1")
        yield "First paragraph arrives early.\n\n"
        assert release_second.wait(5), "pipeline did not consume first paragraph lazily"
        events.append("yield-2")
        yield "Second paragraph arrives later.\n"

    orig_frames = adapters.FixtureAdapter.frames

    def spy_frames(self, request, cancel=None):
        events.append(f"synth:{request.text.strip()[:5]}")
        release_second.set()
        return orig_frames(self, request, cancel)

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["first_chunk_chars"] = 10
    cfg["prep"]["chunk_chars"] = 40

    orig = adapters.FixtureAdapter.frames
    adapters.FixtureAdapter.frames = spy_frames  # type: ignore[method-assign]
    try:
        result = pipeline.speak(source_gen(), cfg)
    finally:
        adapters.FixtureAdapter.frames = orig  # type: ignore[method-assign]

    assert events.index("synth:First") < events.index("yield-2")
    assert result.run_path is not None
    manifest = json.loads((result.run_path / "manifest.json").read_text())
    assert manifest["settings"]["chunks"] == len(result.segments) == 2
    assert "Second paragraph" in (result.run_path / "source.txt").read_text()


def test_empty_streaming_source_is_refused():
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    with pytest.raises(ValueError, match="no text to speak"):
        pipeline.speak(iter(["  ", "\n"]), cfg)


def test_bounded_prep_window_never_submits_unconsumed_chunks(monkeypatch):
    submitted = []

    def fake_groq(text, model, timeout):
        submitted.append(text.strip())
        return text

    monkeypatch.setitem(prep.CORRECTORS, "groq", fake_groq)
    chunks = [f"Paragraph {i} content." for i in range(10)]
    stream = prep.prepare_stream(chunks, "groq", "test-model", concurrency=4, max_in_flight=2)
    try:
        first = next(stream)
        assert "Paragraph 0" in first.text
    finally:
        stream.close()

    # With max_in_flight=2: chunks 0, 1 submitted initially, then chunk 2 filled when 0 finished.
    assert len(submitted) <= 3
    assert len(submitted) < len(chunks)


def test_prep_records_stage_prep_receipts(monkeypatch):
    monkeypatch.setitem(prep.CORRECTORS, "pi", lambda t, m, o: t)
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["backend"] = "pi"
    cfg["prep"]["fallback_backend"] = "none"

    pipeline.speak("Hello prepared world.", cfg)
    entries = usage.read_all()
    stages = {e["stage"]: e for e in entries}
    assert "synth" in stages
    assert "prep" in stages
    assert stages["prep"]["route"] == "prep:pi"
    assert stages["prep"]["cost_basis"] == "subscription"
    assert stages["prep"]["actual_units"]["chunks"] == 1


def test_clip_by_chars_and_seconds():
    assert textlib.parse_clip("") is None
    assert textlib.parse_clip("60s") == ("seconds", 60.0)
    assert textlib.parse_clip("1.5m") == ("seconds", 90.0)
    assert textlib.parse_clip("800c") == ("chars", 800.0)
    with pytest.raises(ValueError, match="invalid clip spec"):
        textlib.parse_clip("nonsense")

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["speech"]["clip"] = "25c"
    long_text = " ".join(f"word{i}" for i in range(50))
    res_chars = pipeline.speak(long_text, cfg)
    assert len(res_chars.speech.strip()) <= 25

    cfg2 = api.default_config()
    cfg2["speech"]["route"] = "fixture:silence"
    cfg2["speech"]["play"] = False
    cfg2["speech"]["clip"] = "0.25s"
    res_secs = pipeline.speak(long_text, cfg2)
    assert res_secs.audio_seconds == pytest.approx(0.25, abs=0.01)
    assert res_secs.stopped is False


def test_kokoro_adapter_unregisters_closer_on_normal_run(tmp_path, monkeypatch):
    class FakeConn:
        def shutdown(self, how):
            raise AssertionError("shutdown should not run on normal completion")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def makefile(self, mode):
            return io.BytesIO()

    monkeypatch.setattr(synth, "ensure_daemon", lambda *a, **k: FakeConn())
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
        assert len(list(stream)) == 1
    assert len(token._closers) == 0
    assert not token.is_cancelled
