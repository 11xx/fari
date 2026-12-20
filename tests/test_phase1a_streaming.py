import copy
import io
import json
import os
import sys
import threading
import time

import pytest

from fari import adapters, api, cli, config, library, pipeline, prep, script, synth, text as textlib, usage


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
    take = library.Take.open_path(result.run_path)
    manifest = json.loads((result.run_path / "take.json").read_text())
    assert manifest["settings"]["chunks"] == len(result.segments) == 2
    assert "Second paragraph" in take.reading.source_path.read_text()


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

    # With max_in_flight=2: only chunks 0 and 1 are submitted before the consumer asks for chunk 2.
    assert len(submitted) <= 2
    assert len(submitted) < len(chunks)


def test_streaming_source_with_prep_enabled_speaks_before_upstream_finishes(monkeypatch):
    events = []
    release_second = threading.Event()
    monkeypatch.setitem(prep.CORRECTORS, "groq", lambda text, model, timeout: text)

    def source_gen():
        events.append("yield-1")
        yield "First paragraph arrives early.\n\n"
        assert release_second.wait(3), "prep blocked first chunk waiting for upstream"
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
    cfg["prep"]["backend"] = "groq"
    cfg["prep"]["fallback_backend"] = "none"
    cfg["routing"]["zdr"] = False
    from fari import credentials

    monkeypatch.setenv("GROQ_API_KEY", "test-groq-stream")
    cfg["keys"] = {
        "groq": {"tier": "paid", "key_fingerprint": credentials.fingerprint("test-groq-stream")}
    }
    cfg["prep"]["max_in_flight"] = 2
    cfg["prep"]["first_chunk_chars"] = 10
    cfg["prep"]["chunk_chars"] = 40

    monkeypatch.setattr(adapters.FixtureAdapter, "frames", spy_frames)
    result = pipeline.speak(source_gen(), cfg)
    assert events.index("synth:First") < events.index("yield-2")
    assert len(result.segments) == 2


def test_iter_chunks_preserves_word_and_paragraph_boundaries_across_splits():
    sample = (
        "Alpha one starts here.\n"
        "Alpha two continues on line two.\n"
        "Alpha three ends the line.\n"
        "Alpha four wraps.\n\n"
        "Beta paragraph stays separate.\n"
    )
    expected = textlib.chunks(sample, 45)
    # Feed line by line.
    assert list(textlib.iter_chunks(sample.splitlines(keepends=True), 45)) == expected
    # Feed mid-word fragments (every 7 chars) and split CRLF across boundaries.
    crlf = sample.replace("\n", "\r\n")
    pieces = [crlf[i : i + 7] for i in range(0, len(crlf), 7)]
    assert list(textlib.iter_chunks(pieces, 45)) == expected
    # Explicit blank-line boundary right after an overflowing sentence.
    overflow_para = "One two three four five six.\nSeven eight nine.\n\nNext para."
    assert list(
        textlib.iter_chunks(["One two three four five six.\nSeven eight nine.\n", "\nNext para."], 25)
    ) == textlib.chunks(overflow_para, 25)


def test_cli_piped_stdin_streams_before_eof(monkeypatch):
    r_fd, w_fd = os.pipe()
    events = []
    release_second = threading.Event()

    def writer():
        with os.fdopen(w_fd, "w", encoding="utf-8", buffering=1) as out:
            out.write("First piped paragraph.\n\n")
            out.flush()
            if release_second.wait(3):
                events.append("wrote-2")
                out.write("Second piped paragraph.\n")
                out.flush()

    orig_frames = adapters.FixtureAdapter.frames

    def spy_frames(self, request, cancel=None):
        events.append(f"synth:{request.text.strip()[:5]}")
        release_second.set()
        return orig_frames(self, request, cancel)

    monkeypatch.setattr(adapters.FixtureAdapter, "frames", spy_frames)
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["first_chunk_chars"] = 10
    cfg["prep"]["chunk_chars"] = 40

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    try:
        with os.fdopen(r_fd, "r", encoding="utf-8") as fake_stdin:
            monkeypatch.setattr(sys, "stdin", fake_stdin)
            parser = cli.build_parser(None, cfg)
            args = parser.parse_args(
                ["speak", "--route", "fixture:silence", "--no-play", "--first-chunk-chars", "10"]
            )
            cli.apply_overrides(cfg, args)
            code = cli.speak(args, cfg)
    finally:
        t.join(timeout=3)
    assert code == 0
    assert "wrote-2" in events
    assert events.index("synth:First") < events.index("wrote-2")


def test_clip_rejects_tiny_values_and_preserves_caller_cancel_token():
    with pytest.raises(ValueError, match="positive integer"):
        textlib.parse_clip("0.5c")
    with pytest.raises(ValueError, match="positive"):
        textlib.parse_clip("0c")

    cfg_tiny = api.default_config()
    cfg_tiny["speech"]["route"] = "fixture:silence"
    cfg_tiny["speech"]["play"] = False
    cfg_tiny["speech"]["clip"] = "0.00001s"
    with pytest.raises(ValueError, match="shorter than one audio sample"):
        pipeline.speak("Some text here.", cfg_tiny)

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["speech"]["clip"] = "0.1s"
    caller_token = adapters.CancelToken()
    res = pipeline.speak(" ".join(f"word{i}" for i in range(40)), cfg, cancel=caller_token)
    assert res.audio_seconds == pytest.approx(0.1, abs=0.01)
    assert res.stopped is False
    assert not caller_token.is_cancelled
    assert len(caller_token._closers) == 0


def test_kokoro_oneshot_cancel_closer_terminates_child_and_unregisters(tmp_path):
    fake_py = tmp_path / "fake_python.sh"
    fake_py.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = \"-m\" ]; then\n"
        "  exec sleep 30\n"
        "fi\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    synthesizer = synth.Synthesizer(
        voice=synth.Voice("af_heart", 1.0, "a", "cpu"),
        python=fake_py,
        use_daemon=False,
    )
    adapter = adapters.LocalKokoroAdapter(synthesizer)
    token = adapters.CancelToken()
    seg = script.Segment(id="seg-0001", render_key="sha256:0", text="hi")
    req = adapters.SynthesisRequest(segments=(seg,), voice="af_heart", lang="a")

    def fire_cancel():
        time.sleep(0.15)
        token.cancel()

    t = threading.Thread(target=fire_cancel, daemon=True)
    t.start()
    start = time.monotonic()
    with adapter.frames(req, cancel=token) as stream:
        list(stream)
    elapsed = time.monotonic() - start
    t.join(timeout=2)
    assert elapsed < 3.0
    assert len(token._closers) == 0


def test_kokoro_oneshot_unregisters_closer_on_normal_completion(tmp_path):
    fake_py = tmp_path / "fake_ok.sh"
    fake_py.write_text(
        f"#!{sys.executable}\n"
        "import struct, sys\n"
        "sys.stdout.buffer.write(struct.pack('<I', 4) + b'\\x01\\x00\\x02\\x00' + struct.pack('<I', 0) + b'{\"ok\": true}\\n')\n"
        "sys.stdout.buffer.flush()\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    synthesizer = synth.Synthesizer(
        voice=synth.Voice("af_heart", 1.0, "a", "cpu"),
        python=fake_py,
        use_daemon=False,
    )
    adapter = adapters.LocalKokoroAdapter(synthesizer)
    token = adapters.CancelToken()
    seg = script.Segment(id="seg-0001", render_key="sha256:0", text="hi")
    req = adapters.SynthesisRequest(segments=(seg,), voice="af_heart", lang="a")
    with adapter.frames(req, cancel=token) as stream:
        assert len(token._closers) == 1
        data = b"".join(stream)
    assert data == b"\x01\x00\x02\x00"
    assert not token.is_cancelled
    assert len(token._closers) == 0


def test_prep_records_stage_prep_receipts(monkeypatch):
    monkeypatch.setitem(prep.CORRECTORS, "pi", lambda t, m, o: t)
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "clean"
    cfg["prep"]["enabled"] = True
    cfg["prep"]["backend"] = "pi"
    cfg["routing"]["allow_subscription_cli"] = True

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
