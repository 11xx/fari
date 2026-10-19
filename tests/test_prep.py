import json
import os
import sys
import time
from pathlib import Path

import pytest

from tts import prep

SAMPLE = "| went to the harbour.\n\nThe boats were still.\n"


def test_deterministic_backend_unwraps_and_accepts():
    result = prep.prepare("wrapped\nline\n", "none", "")
    assert result.text == "wrapped line\n"
    assert result.applied_backend == "deterministic"
    assert result.accepted


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="unknown preparation backend"):
        prep.prepare(SAMPLE, "oracle", "m")


def test_edit_ratio_ignores_whitespace_but_counts_words():
    assert prep.edit_ratio("a b c", "a\nb\nc") == 0.0
    assert prep.edit_ratio("hello", "hello world") > 0.0


def test_a_rewrite_beyond_the_limit_falls_back_to_exact_text(monkeypatch):
    monkeypatch.setitem(prep.CORRECTORS, "groq", lambda t, m, o: "something else entirely")
    result = prep.prepare(SAMPLE, "groq", "model", max_edit_ratio=0.02)
    assert result.text == prep.unwrap(SAMPLE)
    assert result.applied_backend == "deterministic"
    assert not result.accepted
    assert "exceeded" in result.error


def test_an_empty_reply_falls_back_to_exact_text(monkeypatch):
    monkeypatch.setitem(prep.CORRECTORS, "groq", lambda t, m, o: "   ")
    result = prep.prepare(SAMPLE, "groq", "model")
    assert result.text == prep.unwrap(SAMPLE)
    assert "empty" in result.error


def test_a_failed_primary_is_finished_by_the_fallback(monkeypatch):
    def refuse(text, model, timeout):
        raise ValueError("rate limited")

    monkeypatch.setitem(prep.CORRECTORS, "groq", refuse)
    corrected = "I went to the harbour.\n\nThe boats were still.\n"
    monkeypatch.setitem(prep.CORRECTORS, "gemini", lambda t, m, o: corrected)
    result = prep.prepare(
        SAMPLE,
        "groq",
        "model",
        fallback_backend="gemini",
        fallback_model="other",
        # One glyph in a two-line sample is a larger share of the text than the
        # same repair in a real chunk, which runs to hundreds of characters.
        max_edit_ratio=0.05,
    )
    assert result.text == corrected
    assert result.applied_backend == "gemini"
    assert result.accepted
    assert "rate limited" in result.error


def test_both_backends_failing_still_yields_exact_text(monkeypatch):
    def refuse(text, model, timeout):
        raise OSError("no network")

    monkeypatch.setitem(prep.CORRECTORS, "groq", refuse)
    monkeypatch.setitem(prep.CORRECTORS, "gemini", refuse)
    result = prep.prepare(SAMPLE, "groq", "m", fallback_backend="gemini")
    assert result.text == prep.unwrap(SAMPLE)
    assert result.applied_backend == "deterministic"
    assert result.error.count("no network") == 2


def test_prepare_stream_preserves_submission_order(monkeypatch):
    monkeypatch.setitem(prep.CORRECTORS, "groq", lambda t, m, o: t.upper())
    chunks = [f"chunk {n}" for n in range(6)]
    results = list(prep.prepare_stream(chunks, "groq", "m", concurrency=3, max_edit_ratio=1.0))
    assert [r.text.strip() for r in results] == [c.upper() for c in chunks]


def test_credential_takes_the_first_uncommented_entry(tmp_path, monkeypatch):
    authinfo = tmp_path / "authinfo"
    authinfo.write_text(
        "# machine api.groq.co login apikey password commented\n"
        "machine api.groq.co login apikey password real-key\n"
        "machine api.groq.co login apikey password later-key\n"
    )
    monkeypatch.setenv("AUTHINFO", str(authinfo))
    assert prep.credential("api.groq.co") == "real-key"


def test_credential_reports_a_missing_host(tmp_path, monkeypatch):
    authinfo = tmp_path / "authinfo"
    authinfo.write_text("machine elsewhere login apikey password k\n")
    monkeypatch.setenv("AUTHINFO", str(authinfo))
    with pytest.raises(FileNotFoundError, match="api.groq.co"):
        prep.credential("api.groq.co")


def test_groq_request_names_json_and_caps_reasoning(monkeypatch):
    """Groq rejects a JSON response format unless the prompt says "json", and a
    reasoning model with no effort cap spends the whole budget thinking and
    returns nothing."""
    sent = {}

    def capture(url, body, headers, timeout):
        sent.update(body)
        return {"choices": [{"message": {"content": json.dumps({"text": "ok\n"})}}]}

    monkeypatch.setattr(prep, "_post", capture)
    monkeypatch.setattr(prep, "credential", lambda host: "key")
    assert prep.groq("some text", "openai/gpt-oss-20b", 10.0) == "ok\n"
    assert "json" in sent["messages"][0]["content"].lower()
    assert sent["reasoning_effort"] == "low"
    assert sent["max_completion_tokens"] >= len("some text")


def test_gemini_schema_omits_additional_properties(monkeypatch):
    """Gemini accepts only the OpenAPI subset, which has no additionalProperties."""
    sent = {}

    def capture(url, body, headers, timeout):
        sent.update(body)
        return {
            "candidates": [
                {"content": {"parts": [{"text": json.dumps({"text": "ok\n"})}]}}
            ]
        }

    monkeypatch.setattr(prep, "_post", capture)
    monkeypatch.setattr(prep, "credential", lambda host: "key")
    assert prep.gemini("text", "gemini-3.5-flash-lite", 10.0) == "ok\n"
    schema = sent["generationConfig"]["responseSchema"]
    assert "additionalProperties" not in schema
    assert sent["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "low"


def test_available_reports_a_missing_credential(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTHINFO", str(tmp_path / "absent"))
    assert prep.available("none")
    assert not prep.available("groq")


@pytest.fixture
def pi_cli(tmp_path, monkeypatch):
    executable = tmp_path / "pi"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys, time\n"
        "text = sys.stdin.read()\n"
        "pathlib.Path(os.environ['TTS_TEST_PI_ARGS']).write_text(json.dumps(sys.argv[1:]))\n"
        "pathlib.Path(os.environ['TTS_TEST_PI_INPUT']).write_text(text)\n"
        "if os.environ.get('TTS_TEST_PI_FAIL'):\n"
        "    print('private provider diagnostic', file=sys.stderr)\n"
        "    sys.exit(7)\n"
        "if text.startswith('chunk 0'):\n"
        "    time.sleep(0.1)\n"
        "print(os.environ.get('TTS_TEST_PI_OUTPUT', text), end='')\n"
    )
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    arguments = tmp_path / "arguments.json"
    source = tmp_path / "input.txt"
    monkeypatch.setenv("TTS_TEST_PI_ARGS", str(arguments))
    monkeypatch.setenv("TTS_TEST_PI_INPUT", str(source))
    return arguments, source


def test_pi_requests_preparation_with_no_required_model(pi_cli):
    arguments, source = pi_cli
    result = prep.prepare(SAMPLE, "pi", "")
    assert result.accepted
    assert result.requested_backend == result.applied_backend == "pi"
    assert source.read_text() == prep.unwrap(SAMPLE)
    command = json.loads(arguments.read_text())
    for flag in (
        "--print", "--no-tools", "--no-context-files", "--no-skills",
        "--no-extensions", "--no-mcp", "--no-prompt-templates", "--no-session",
    ):
        assert flag in command
    assert command[command.index("--thinking") + 1] == "off"
    assert command[command.index("--system-prompt") + 1] == prep.HARNESS_SYSTEM_PROMPT
    assert command[-2:] == ["--", prep.INSTRUCTION]
    assert "--model" not in command


def test_pi_accepts_an_explicit_model_override(pi_cli):
    arguments, _ = pi_cli
    prep.prepare(SAMPLE, "pi", "provider/model")
    command = json.loads(arguments.read_text())
    assert command[command.index("--model") + 1] == "provider/model"


@pytest.mark.parametrize("candidate", ["", "a rewritten document"])
def test_pi_rejected_output_preserves_the_deterministic_text(pi_cli, monkeypatch, candidate):
    monkeypatch.setenv("TTS_TEST_PI_OUTPUT", candidate)
    result = prep.prepare(SAMPLE, "pi", "")
    assert result.text == prep.unwrap(SAMPLE)
    assert not result.accepted
    assert result.applied_backend == "deterministic"


def test_pi_failure_and_failed_fallback_preserve_text_without_stderr(pi_cli, monkeypatch):
    monkeypatch.setenv("TTS_TEST_PI_FAIL", "1")

    def refuse(*args):
        raise OSError("fallback unavailable")

    monkeypatch.setitem(prep.CORRECTORS, "gemini", refuse)
    result = prep.prepare(SAMPLE, "pi", "", fallback_backend="gemini")
    assert result.text == prep.unwrap(SAMPLE)
    assert result.applied_backend == "deterministic"
    assert "status 7" in result.error
    assert "fallback unavailable" in result.error
    assert "private provider diagnostic" not in result.error


def test_pi_stream_keeps_order_when_later_chunks_finish_first(pi_cli):
    chunks = [f"chunk {n}" for n in range(4)]
    results = list(prep.prepare_stream(chunks, "pi", "", concurrency=3))
    assert [r.text.strip() for r in results] == chunks
    assert all(r.applied_backend == "pi" for r in results)


def test_harness_availability_uses_only_command_discovery(monkeypatch):
    monkeypatch.setattr(prep.shutil, "which", lambda command: "/example/pi" if command == "pi" else None)
    assert prep.available("pi")
    assert not prep.available("luna")
    assert not prep.available("unknown")
    monkeypatch.setattr(prep.shutil, "which", lambda command: None)
    assert not prep.available("pi")


@pytest.mark.parametrize("backend, model", prep.DEFAULT_MODELS.items())
def test_api_backends_keep_their_defaults_when_model_is_unset(monkeypatch, backend, model):
    seen = []
    monkeypatch.setitem(prep.CORRECTORS, backend, lambda text, selected, timeout: seen.append(selected) or text)
    assert prep.prepare(SAMPLE, backend, "").accepted
    assert seen == [model]


def test_cli_timeout_terminates_child_processes(tmp_path, monkeypatch):
    executable = tmp_path / "provider"
    child = tmp_path / "child.pid"
    # The child holds none of the provider's pipes, so the timeout returns at
    # once and only the kill decides whether the child is still running.
    executable.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, subprocess, sys, time\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(30)'],\n"
        "    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
        ")\n"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\n"
        "time.sleep(30)\n"
    )
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(prep.subprocess.TimeoutExpired):
        prep.CLIProvider("provider", (str(child),)).prepare("text", 0.5)
    pid = int(child.read_text())
    # SIGKILL takes effect when the child next runs, which on a busy machine
    # can be well after the group was signalled.
    deadline = time.monotonic() + 5
    while (state := process_state(pid)) != "Z" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert state == "Z"


def process_state(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2]
    except FileNotFoundError:  # reaped already, which is as gone as it gets
        return "Z"


def test_stopping_the_stream_drops_chunks_not_yet_prepared(monkeypatch):
    """A listener who stops wants no more model calls, and no wait for them."""
    import time

    calls = []

    def slow(chunk, backend, model, **options):
        calls.append(chunk)
        time.sleep(0.3)
        return prep.Preparation(chunk, backend, backend, True, 0.0)

    monkeypatch.setattr(prep, "prepare", slow)
    started = time.monotonic()
    stream = prep.prepare_stream([f"chunk {n}" for n in range(8)], "groq", "", concurrency=1)
    next(stream)
    stream.close()
    assert time.monotonic() - started < 1.0
    assert len(calls) < 4
