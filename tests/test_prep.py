import json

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
