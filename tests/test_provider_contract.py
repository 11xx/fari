"""Contract tests for the fari CLI result envelope, error codes, speak requests, replay, API, and schemas."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from fari import api, cli, cli_output, config, contract, credentials, errors, export, library, pipeline, policy, protocol, region, usage
from fari.adapters.fixture import FixtureAdapter
from fari.adapters.http_transport import (
    HttpRequestError,
    MissingPermissionError,
    QuotaExhaustedError,
    RateLimitError,
)


def _isolated_env(tmp_path: Path, *, root: Path | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("FARI_"):
            env.pop(k, None)
    env["XDG_DATA_HOME"] = str(tmp_path / "xdg-data")
    env["XDG_CONFIG_HOME"] = str(tmp_path / "xdg-config")
    env["XDG_STATE_HOME"] = str(tmp_path / "xdg-state")
    env["XDG_CACHE_HOME"] = str(tmp_path / "xdg-cache")
    env["AUTHINFO"] = str(tmp_path / "authinfo-missing")
    if root is not None:
        env["FARI_ROOT"] = str(root)
    return env


def _run_fari(
    argv: list[str],
    env: dict[str, str],
    *,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "fari", *argv],
        input=stdin,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _parse_single_line_envelope(stdout: str) -> dict[str, Any]:
    lines = stdout.splitlines()
    assert len(lines) == 1, f"expected exactly 1 JSON line on stdout, got {len(lines)}: {stdout!r}"
    doc = json.loads(lines[0])
    assert isinstance(doc, dict)
    assert doc["schema"] == "fari.result/1"
    assert isinstance(doc["ok"], bool)
    if doc["ok"]:
        assert set(doc.keys()) == {"schema", "ok", "result"}
    else:
        assert set(doc.keys()) == {"schema", "ok", "error"}
        err = doc["error"]
        assert isinstance(err["code"], str) and err["code"] in errors.EXIT_CODES
        assert isinstance(err["message"], str)
        assert isinstance(err["retryable"], bool)
        assert err["scope"] in {"run", "item"}
    return doc


# ---------------------------------------------------------------------------
# 1. Envelope across representative CLI commands
# ---------------------------------------------------------------------------


def test_envelope_success_and_error_across_representative_commands(tmp_path):
    proj = tmp_path / "proj"
    env = _isolated_env(tmp_path)

    # init --json
    r_init = _run_fari(["init", str(proj), "--json"], env)
    assert r_init.returncode == 0, r_init.stderr
    d_init = _parse_single_line_envelope(r_init.stdout)
    assert d_init["ok"] is True
    assert d_init["result"]["root"] == str(proj)
    assert d_init["result"]["created"] is True

    # speak --json (without --request) -> returns speak-result/1 shape
    r_speak = _run_fari(
        ["--root", str(proj), "speak", "--route", "fixture:silence", "--no-play", "--json", "Hello world."],
        env,
    )
    assert r_speak.returncode == 0, r_speak.stderr
    d_speak = _parse_single_line_envelope(r_speak.stdout)
    assert d_speak["ok"] is True
    res = d_speak["result"]
    assert set(res.keys()) == contract.SPEAK_RESULT_FIELDS
    assert res["reading_id"].startswith("reading_")
    assert res["take_id"].startswith("take_")
    assert res["script_id"].startswith("script_")
    assert res["root"] == str(proj)
    assert res["audio_path"] is not None and Path(res["audio_path"]).is_file()
    assert res["outcome"] == "complete"
    assert res["route"] == "fixture:silence"
    assert res["replayed"] is False
    assert res["caller"] is None
    assert res["operation_key"] is None
    assert res["tags"] == {}
    assert res["request_digest"] is None

    # readings --json
    r_readings = _run_fari(["--root", str(proj), "readings", "--json"], env)
    assert r_readings.returncode == 0, r_readings.stderr
    d_readings = _parse_single_line_envelope(r_readings.stdout)
    assert d_readings["ok"] is True
    assert isinstance(d_readings["result"], list) and len(d_readings["result"]) == 1
    assert d_readings["result"][0]["caller"] is None
    assert d_readings["result"][0]["tags"] == {}

    # library info --json
    r_lib = _run_fari(["--root", str(proj), "library", "info", "--json"], env)
    assert r_lib.returncode == 0, r_lib.stderr
    d_lib = _parse_single_line_envelope(r_lib.stdout)
    assert d_lib["ok"] is True
    assert d_lib["result"]["readings"] == 1

    # cache info --json
    r_cache = _run_fari(["cache", "info", "--json"], env)
    assert r_cache.returncode == 0, r_cache.stderr
    d_cache = _parse_single_line_envelope(r_cache.stdout)
    assert d_cache["ok"] is True
    assert "audio" in d_cache["result"] and "prep" in d_cache["result"]

    # models --json
    r_models = _run_fari(["models", "--json"], env)
    assert r_models.returncode == 0, r_models.stderr
    d_models = _parse_single_line_envelope(r_models.stdout)
    assert d_models["ok"] is True
    assert isinstance(d_models["result"], list) and len(d_models["result"]) > 0

    # voices --route local:kokoro --json
    r_voices = _run_fari(["voices", "--route", "local:kokoro", "--json"], env)
    assert r_voices.returncode == 0, r_voices.stderr
    d_voices = _parse_single_line_envelope(r_voices.stdout)
    assert d_voices["ok"] is True
    assert d_voices["result"]["route"] == "local:kokoro"

    # status --json
    r_status = _run_fari(["status", "--json"], env)
    assert r_status.returncode == 0, r_status.stderr
    d_status = _parse_single_line_envelope(r_status.stdout)
    assert d_status["ok"] is True
    assert "resident" in d_status["result"] and "synth" in d_status["result"]

    # settings show --json
    r_settings = _run_fari(["settings", "show", "--json"], env)
    assert r_settings.returncode == 0, r_settings.stderr
    d_settings = _parse_single_line_envelope(r_settings.stdout)
    assert d_settings["ok"] is True
    assert isinstance(d_settings["result"], dict)

    # Error envelopes: invalid CLI argument under --json -> ok: false, exit 2
    r_bad_arg = _run_fari(["speak", "--json", "--not-a-real-flag"], env)
    assert r_bad_arg.returncode == 2
    d_bad_arg = _parse_single_line_envelope(r_bad_arg.stdout)
    assert d_bad_arg["ok"] is False
    assert d_bad_arg["error"]["code"] == errors.INVALID_REQUEST

    # Error envelope on subcommand validation failure -> ok: false, exit 2
    r_bad_voices = _run_fari(["voices", "--json"], env)
    assert r_bad_voices.returncode == 2
    d_bad_voices = _parse_single_line_envelope(r_bad_voices.stdout)
    assert d_bad_voices["ok"] is False
    assert d_bad_voices["error"]["code"] == errors.INVALID_REQUEST

    # Error envelope on uninitialized explicit --root -> ok: false, exit 2
    r_bad_root = _run_fari(["--root", str(tmp_path / "missing-root"), "library", "info", "--json"], env)
    assert r_bad_root.returncode == 2
    d_bad_root = _parse_single_line_envelope(r_bad_root.stdout)
    assert d_bad_root["ok"] is False
    assert d_bad_root["error"]["code"] == errors.INVALID_CONFIGURATION


# ---------------------------------------------------------------------------
# 2. Exit-code and retryable mapping for injected exceptions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "expected_exit", "expected_code", "expected_retryable"),
    [
        (credentials.MissingCredentialError("no key configured"), 3, errors.AUTHENTICATION, False),
        (MissingPermissionError("missing tts", permission="tts"), 3, errors.AUTHENTICATION, False),
        (HttpRequestError(401, "unauthorized"), 3, errors.AUTHENTICATION, False),
        (RateLimitError("slow down"), 3, errors.THROTTLED, True),
        (QuotaExhaustedError("quota depleted"), 3, errors.THROTTLED, True),
        (policy.CostLimitError("exceeds ceiling"), 6, errors.COST_LIMIT, False),
        (policy.PrepayExhaustedError("balance zero"), 6, errors.COST_LIMIT, False),
        (HttpRequestError(503, "upstream down", retriable=True), 4, errors.PROVIDER_FAILED, True),
        (protocol.SynthesisError("engine failed"), 4, errors.PROVIDER_FAILED, False),
        (errors.PartialAudioError("dropped mid-stream", retryable=True), 4, errors.PARTIAL, True),
        (KeyboardInterrupt(), 130, errors.CANCELLED, False),
        (OSError(errno.EACCES, "permission denied"), 6, errors.STORAGE, False),
        (OSError(errno.ENOSPC, "no space left on device"), 6, errors.STORAGE, True),
        (errors.DependencyError("ffmpeg is required"), 6, errors.DEPENDENCY, False),
        (errors.FariError(errors.IDEMPOTENCY_CONFLICT, "conflict"), 5, errors.IDEMPOTENCY_CONFLICT, False),
        (RuntimeError("unexpected boom"), 1, errors.INTERNAL, False),
    ],
)
def test_exit_code_mapping_via_cli_main(
    monkeypatch, capsys, exc, expected_exit, expected_code, expected_retryable
):
    def _boom(*_a, **_k):
        raise exc

    monkeypatch.setattr(pipeline, "speak", _boom)

    # With --json: one-line envelope on stdout and exact exit code.
    monkeypatch.setattr(sys, "argv", ["fari", "speak", "--no-play", "--json", "hello"])
    with pytest.raises(SystemExit) as exited:
        cli.main()
    assert exited.value.code == expected_exit
    captured = capsys.readouterr()
    env_doc = _parse_single_line_envelope(captured.out)
    assert env_doc["ok"] is False
    assert env_doc["error"]["code"] == expected_code
    assert env_doc["error"]["retryable"] is expected_retryable

    # Without --json: exact same exit code, no traceback unless --debug.
    monkeypatch.setattr(sys, "argv", ["fari", "speak", "--no-play", "hello"])
    with pytest.raises(SystemExit) as exited_human:
        cli.main()
    assert exited_human.value.code == expected_exit
    captured_human = capsys.readouterr()
    assert captured_human.out == ""
    assert "Traceback" not in captured_human.err


def test_partial_audio_produced_then_provider_failure_maps_to_partial(monkeypatch, tmp_path):
    proj = tmp_path / "proj"
    library.init_root(proj)

    orig_frames = FixtureAdapter.frames
    calls = {"n": 0}

    def _failing_second_chunk(self, request, cancel=None):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise HttpRequestError(503, "upstream dropped mid-reading", retriable=True, route=self.route)
        return orig_frames(self, request, cancel)

    monkeypatch.setattr(FixtureAdapter, "frames", _failing_second_chunk)

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["local_fallback"] = False
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = False
    cfg["prep"]["first_chunk_chars"] = 30
    cfg["prep"]["chunk_chars"] = 30

    long_text = "First sentence is long enough to fill chunk one. Second sentence triggers the failure."
    with pytest.raises(api.FariError) as exc_info:
        api.speak_request(
            {
                "schema": "fari.speak-request/1",
                "text": long_text,
                "root": str(proj),
                "route": "fixture:silence",
            },
            config=cfg,
        )
    err = exc_info.value
    assert err.code == errors.PARTIAL
    assert err.exit_code == 4
    assert err.retryable is True
    assert "take_id" in err.extra


# ---------------------------------------------------------------------------
# 3. Request validation & mixed CLI forms
# ---------------------------------------------------------------------------


def test_request_validation_refuses_invalid_inputs(tmp_path):
    base = {"schema": "fari.speak-request/1", "text": "Hello."}

    # Unknown top-level field
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "bogus": 123})
    assert exc.value.code == errors.INVALID_REQUEST

    # Unknown nested prep field
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "prep": {"enabled": False, "extra": True}})
    assert exc.value.code == errors.INVALID_REQUEST

    # Unsupported schema version
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({"schema": "fari.speak-request/99", "text": "Hello."})
    assert exc.value.code == errors.UNSUPPORTED_SCHEMA
    assert exc.value.exit_code == 2

    # Duplicate JSON key (top-level and nested)
    with pytest.raises(errors.FariError) as exc:
        contract.parse_speak_request_json('{"schema":"fari.speak-request/1","text":"a","text":"b"}')
    assert exc.value.code == errors.INVALID_REQUEST
    assert "duplicate" in exc.value.message.lower()

    with pytest.raises(errors.FariError) as exc:
        contract.parse_speak_request_json(
            '{"schema":"fari.speak-request/1","text":"a","tags":{"k":"1","k":"2"}}'
        )
    assert exc.value.code == errors.INVALID_REQUEST

    # Both text and text_file
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "text_file": "/tmp/foo.txt"})
    assert exc.value.code == errors.INVALID_REQUEST

    # Neither text nor text_file
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({"schema": "fari.speak-request/1"})
    assert exc.value.code == errors.INVALID_REQUEST

    # operation_key without caller
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "operation_key": "op-1"})
    assert exc.value.code == errors.INVALID_REQUEST

    # keep=nothing with operation_key
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request(
            {**base, "caller": "app", "operation_key": "op-1", "keep": "nothing"}
        )
    assert exc.value.code == errors.INVALID_REQUEST

    # Bad caller / bad operation_key
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "caller": "BAD_CALLER"})
    assert exc.value.code == errors.INVALID_REQUEST
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "caller": "app", "operation_key": "line1\nline2"})
    assert exc.value.code == errors.INVALID_REQUEST

    # Bad tags: uppercase key, too long value, >32 entries, non-string value
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "tags": {"BadKey": "v"}})
    assert exc.value.code == errors.INVALID_REQUEST
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "tags": {"ok": "x" * 257}})
    assert exc.value.code == errors.INVALID_REQUEST
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "tags": {f"k{i}": "v" for i in range(33)}})
    assert exc.value.code == errors.INVALID_REQUEST
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "tags": {"ok": 42}})
    assert exc.value.code == errors.INVALID_REQUEST

    # Wrong enum / type
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "keep": "forever"})
    assert exc.value.code == errors.INVALID_REQUEST
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "expression": "shouty"})
    assert exc.value.code == errors.INVALID_REQUEST
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "play": "false"})
    assert exc.value.code == errors.INVALID_REQUEST
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({**base, "speed": True})
    assert exc.value.code == errors.INVALID_REQUEST

    # Valid normalized request defaults play=False and tags={} and is idempotent
    norm = api.validate_speak_request(base)
    assert norm["play"] is False
    assert norm["tags"] == {}
    assert "caller" not in norm
    assert "operation_key" not in norm
    assert api.validate_speak_request(norm) == norm


def test_request_cli_mixed_forms_refused(tmp_path):
    env = _isolated_env(tmp_path)
    req_file = tmp_path / "req.json"
    req_file.write_text(
        json.dumps({"schema": "fari.speak-request/1", "text": "Hello.", "route": "fixture:silence"}),
        encoding="utf-8",
    )

    mixed_cases = [
        (["speak", "--request", str(req_file), "--json", "extra", "words"], "positional"),
        (["speak", "--request", str(req_file), "--json", "--file", str(req_file)], "--input"),
        (["speak", "--request", str(req_file), "--json", "-i", str(req_file)], "--input"),
        (["speak", "--request", str(req_file), "--json", "--route", "fixture:tone"], "--route"),
        (["speak", "--request", str(req_file), "--json", "--prep"], "--prep"),
        (["speak", "--request", str(req_file), "--json", "--no-play"], "--no-play"),
        (["speak", "--request", str(req_file), "--json", "--voice", "af_heart"], "--voice"),
    ]
    for argv, expected_mention in mixed_cases:
        proc = _run_fari(argv, env)
        assert proc.returncode == 2, f"argv={argv}: {proc.stdout} {proc.stderr}"
        doc = _parse_single_line_envelope(proc.stdout)
        assert doc["ok"] is False
        assert doc["error"]["code"] == errors.INVALID_REQUEST
        assert expected_mention in doc["error"]["message"]


def test_request_digest_normalizes_text_file_and_ignores_play_and_tags(tmp_path):
    text_path = tmp_path / "input.txt"
    text_path.write_text("Same spoken content.", encoding="utf-8")

    n1 = api.validate_speak_request(
        {
            "schema": "fari.speak-request/1",
            "text": "Same spoken content.",
            "caller": "reader",
            "operation_key": "k1",
            "route": "fixture:silence",
            "play": False,
            "tags": {"a": "1"},
        }
    )
    n2 = api.validate_speak_request(
        {
            "schema": "fari.speak-request/1",
            "text_file": str(text_path),
            "caller": "reader",
            "operation_key": "k1",
            "route": "fixture:silence",
            "play": True,
            "tags": {"b": "2", "c": "3"},
        }
    )
    d1 = contract.compute_request_digest(n1, resolved_text="Same spoken content.")
    d2 = contract.compute_request_digest(n2, resolved_text=text_path.read_text(encoding="utf-8"))
    assert d1 == d2
    assert d1.startswith("sha256:")


# ---------------------------------------------------------------------------
# 4. Caller tags, readings --caller, and operation-key replay
# ---------------------------------------------------------------------------


def test_caller_tags_persisted_and_filtered_by_readings_caller(tmp_path):
    proj = tmp_path / "proj"
    library.init_root(proj)
    env = _isolated_env(tmp_path, root=proj)

    req_a = {
        "schema": "fari.speak-request/1",
        "text": "Reading for alpha caller.",
        "caller": "alpha.app",
        "tags": {"doc": "ch1", "env": "test"},
        "route": "fixture:silence",
        "root": str(proj),
    }
    req_b = {
        "schema": "fari.speak-request/1",
        "text": "Reading for beta caller.",
        "caller": "beta-app",
        "tags": {"doc": "ch2"},
        "route": "fixture:silence",
        "root": str(proj),
    }

    r_a = _run_fari(["speak", "--request", "-", "--json"], env, stdin=json.dumps(req_a))
    assert r_a.returncode == 0, r_a.stderr
    res_a = _parse_single_line_envelope(r_a.stdout)["result"]

    r_b = _run_fari(["speak", "--request", "-", "--json"], env, stdin=json.dumps(req_b))
    assert r_b.returncode == 0, r_b.stderr
    res_b = _parse_single_line_envelope(r_b.stdout)["result"]

    # Check reading.json and take.json persist caller and tags.
    reading_doc = json.loads((proj / "readings" / res_a["reading_id"] / "reading.json").read_text("utf-8"))
    take_doc = json.loads((Path(res_a["take_path"]) / "take.json").read_text("utf-8"))
    assert reading_doc["caller"] == "alpha.app"
    assert reading_doc["tags"] == {"doc": "ch1", "env": "test"}
    assert take_doc["caller"] == "alpha.app"
    assert take_doc["tags"] == {"doc": "ch1", "env": "test"}

    # Filter via `fari readings --caller alpha.app --json`.
    filtered = _run_fari(["readings", "--caller", "alpha.app", "--json"], env)
    assert filtered.returncode == 0, filtered.stderr
    rows = _parse_single_line_envelope(filtered.stdout)["result"]
    assert len(rows) == 1
    assert rows[0]["id"] == res_a["reading_id"]
    assert rows[0]["caller"] == "alpha.app"
    assert rows[0]["tags"] == {"doc": "ch1", "env": "test"}

    # Delete SQLite index and verify rebuild preserves caller & tags filtering.
    (proj / "library.sqlite3").unlink()
    filtered2 = _run_fari(["readings", "--caller", "beta-app", "--json"], env)
    assert filtered2.returncode == 0, filtered2.stderr
    rows2 = _parse_single_line_envelope(filtered2.stdout)["result"]
    assert len(rows2) == 1
    assert rows2[0]["id"] == res_b["reading_id"]
    assert rows2[0]["caller"] == "beta-app"
    assert rows2[0]["tags"] == {"doc": "ch2"}


def test_operation_replay_conflict_retry_and_index_rebuild(monkeypatch, tmp_path):
    proj = tmp_path / "proj"
    library.init_root(proj)

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = False

    synth_calls = {"count": 0}
    orig_frames = FixtureAdapter.frames

    def _counting_frames(self, request, cancel=None):
        synth_calls["count"] += 1
        return orig_frames(self, request, cancel)

    monkeypatch.setattr(FixtureAdapter, "frames", _counting_frames)

    req = {
        "schema": "fari.speak-request/1",
        "text": "Deterministic replay test.",
        "caller": "client-one",
        "operation_key": "op-replay-1",
        "tags": {"batch": "1"},
        "root": str(proj),
        "route": "fixture:silence",
        "keep": "everything",
        "play": False,
    }

    # 1. First call synthesizes and writes one usage receipt.
    first = api.speak_request(req, config=cfg)
    assert first["replayed"] is False
    assert first["caller"] == "client-one"
    assert first["operation_key"] == "op-replay-1"
    assert first["request_digest"].startswith("sha256:")
    assert synth_calls["count"] == 1
    usage_after_first = usage.read_all()
    assert len(usage_after_first) == 1

    take_manifest = json.loads((Path(first["take_path"]) / "take.json").read_text("utf-8"))
    assert take_manifest["operation"] == {
        "caller": "client-one",
        "key": "op-replay-1",
        "request_digest": first["request_digest"],
    }
    assert take_manifest["receipt"] == first

    # 2. Identical request (even with play=True and changed tags) replays with 0 adapter calls & 0 new usage.
    replay_req = {**req, "play": True, "tags": {"batch": "2"}}
    second = api.speak_request(replay_req, config=cfg)
    assert second["replayed"] is True
    assert {k: v for k, v in second.items() if k != "replayed"} == {
        k: v for k, v in first.items() if k != "replayed"
    }
    assert synth_calls["count"] == 1
    assert len(usage.read_all()) == 1

    # 3. Deleting SQLite index between calls still replays from authoritative manifests.
    for suffix in ("", "-wal", "-shm"):
        Path(f"{proj / 'library.sqlite3'}{suffix}").unlink(missing_ok=True)
    third = api.speak_request(req, config=cfg)
    assert third["replayed"] is True
    assert third["take_id"] == first["take_id"]
    assert synth_calls["count"] == 1

    # 4. Changed text with same (caller, operation_key) gives idempotency_conflict (exit 5) naming bound take.
    conflict_req = {**req, "text": "Different text entirely."}
    with pytest.raises(api.FariError) as conflict_exc:
        api.speak_request(conflict_req, config=cfg)
    assert conflict_exc.value.code == errors.IDEMPOTENCY_CONFLICT
    assert conflict_exc.value.exit_code == 5
    assert conflict_exc.value.retryable is False
    assert conflict_exc.value.extra.get("take_id") == first["take_id"]
    assert first["take_id"] in conflict_exc.value.message

    # Also verify exit 5 via CLI with --json.
    env = _isolated_env(tmp_path, root=proj)
    proc_conflict = _run_fari(["speak", "--request", "-", "--json"], env, stdin=json.dumps(conflict_req))
    assert proc_conflict.returncode == 5
    doc_conflict = _parse_single_line_envelope(proc_conflict.stdout)
    assert doc_conflict["ok"] is False
    assert doc_conflict["error"]["code"] == errors.IDEMPOTENCY_CONFLICT
    assert doc_conflict["error"]["take_id"] == first["take_id"]


def test_operation_replay_retries_after_failed_attempt_in_same_reading(monkeypatch, tmp_path):
    proj = tmp_path / "proj"
    library.init_root(proj)

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["local_fallback"] = False
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = False

    attempts = {"n": 0}
    orig_frames = FixtureAdapter.frames

    def _fail_first(self, request, cancel=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise protocol.SynthesisError("transient failure on attempt 1")
        return orig_frames(self, request, cancel)

    monkeypatch.setattr(FixtureAdapter, "frames", _fail_first)

    req = {
        "schema": "fari.speak-request/1",
        "text": "Retry after failure.",
        "caller": "retrier",
        "operation_key": "op-retry-1",
        "root": str(proj),
        "route": "fixture:silence",
    }

    with pytest.raises(api.FariError) as err1:
        api.speak_request(req, config=cfg)
    assert err1.value.code == errors.PROVIDER_FAILED

    readings_after_fail = library.list_readings(proj)
    assert len(readings_after_fail) == 1
    failed_reading_id = readings_after_fail[0]["id"]
    failed_take_id = readings_after_fail[0]["latest_take_id"]
    assert readings_after_fail[0]["state"] == "failed"

    # Second attempt reuses the same reading, creates a new take, and moves binding.
    ok_res = api.speak_request(req, config=cfg)
    assert ok_res["replayed"] is False
    assert ok_res["reading_id"] == failed_reading_id
    assert ok_res["take_id"] != failed_take_id
    assert attempts["n"] == 2

    # Third call replays the succeeded take, even after reindex.
    library.reindex(proj)
    replayed = api.speak_request(req, config=cfg)
    assert replayed["replayed"] is True
    assert replayed["take_id"] == ok_res["take_id"]
    assert attempts["n"] == 2


def test_concurrent_identical_requests_yield_one_synthesis_and_one_in_progress(monkeypatch, tmp_path):
    proj = tmp_path / "proj"
    library.init_root(proj)

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = False

    entered = threading.Event()
    release = threading.Event()
    synth_calls = {"count": 0}
    orig_frames = FixtureAdapter.frames

    def _blocking_frames(self, request, cancel=None):
        synth_calls["count"] += 1
        entered.set()
        release.wait(timeout=5.0)
        return orig_frames(self, request, cancel)

    monkeypatch.setattr(FixtureAdapter, "frames", _blocking_frames)

    req = {
        "schema": "fari.speak-request/1",
        "text": "Concurrent operation request.",
        "caller": "conc-client",
        "operation_key": "op-conc-1",
        "root": str(proj),
        "route": "fixture:silence",
    }

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut1 = pool.submit(api.speak_request, req, config=cfg)
        assert entered.wait(timeout=5.0), "first request did not enter synthesis"

        # Second identical request arrives while first is still synthesizing.
        with pytest.raises(api.FariError) as exc_info:
            api.speak_request(req, config=cfg)

        release.set()
        res1 = fut1.result(timeout=5.0)

    conflict = exc_info.value
    assert conflict.code == errors.IDEMPOTENCY_CONFLICT
    assert conflict.exit_code == 5
    assert conflict.retryable is True
    assert conflict.extra.get("detail") == "in_progress"
    assert conflict.extra.get("take_id") == res1["take_id"]
    assert res1["replayed"] is False
    assert synth_calls["count"] == 1


# ---------------------------------------------------------------------------
# 5. Python API parity with CLI
# ---------------------------------------------------------------------------


def test_python_api_exports_and_matches_cli_result(tmp_path):
    assert api.API_STATUS == "stable"
    assert api.API_VERSION == 1
    api_doc = (api.__doc__ or "").lower()
    assert "stable" in api_doc
    assert "doc/contracts.md" in api_doc
    assert "experimental" not in api_doc
    assert api.FariError is errors.FariError
    for name in (
        "INVALID_REQUEST",
        "INVALID_CONFIGURATION",
        "UNSUPPORTED_SCHEMA",
        "AUTHENTICATION",
        "THROTTLED",
        "PROVIDER_FAILED",
        "PARTIAL",
        "IDEMPOTENCY_CONFLICT",
        "DEPENDENCY",
        "STORAGE",
        "COST_LIMIT",
        "CANCELLED",
        "INTERNAL",
    ):
        assert hasattr(api, name)
    assert api.speak is pipeline.speak

    proj = tmp_path / "proj"
    library.init_root(proj)
    env = _isolated_env(tmp_path, root=proj)

    req = {
        "schema": "fari.speak-request/1",
        "text": "API and CLI parity.",
        "caller": "parity-client",
        "operation_key": "op-parity-1",
        "tags": {"source": "unit"},
        "root": str(proj),
        "route": "fixture:silence",
        "keep": "text",
    }

    # Execute via CLI first.
    proc = _run_fari(["speak", "--request", "-", "--json"], env, stdin=json.dumps(req))
    assert proc.returncode == 0, proc.stderr
    cli_res = _parse_single_line_envelope(proc.stdout)["result"]
    assert cli_res["audio_path"] is None
    assert cli_res["keep"] == "text"
    assert cli_res["replayed"] is False

    # Replay via Python API: identical receipt modulo replayed=True.
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    api_res = api.speak_request(req, config=cfg)
    assert api_res["replayed"] is True
    assert {k: v for k, v in api_res.items() if k != "replayed"} == {
        k: v for k, v in cli_res.items() if k != "replayed"
    }

    # Fresh run via Python API has exact same keys and structure.
    req2 = {**req, "operation_key": "op-parity-2"}
    api_fresh = api.speak_request(req2, config=cfg)
    assert set(api_fresh.keys()) == set(cli_res.keys()) == contract.SPEAK_RESULT_FIELDS
    assert api_fresh["replayed"] is False


# ---------------------------------------------------------------------------
# 6. JSON Schema parity (no jsonschema dependency)
# ---------------------------------------------------------------------------


def test_schema_files_match_python_validator_and_errors():
    schemas_dir = Path(contract.__file__).resolve().parent / "schemas"
    result_schema = json.loads((schemas_dir / "result-1.json").read_text(encoding="utf-8"))
    req_schema = json.loads((schemas_dir / "speak-request-1.json").read_text(encoding="utf-8"))
    res_schema = json.loads((schemas_dir / "speak-result-1.json").read_text(encoding="utf-8"))

    # result-1.json parity
    assert len(result_schema["oneOf"]) == 2
    ok_branch, err_branch = result_schema["oneOf"]
    assert ok_branch["properties"]["schema"]["const"] == cli_output.RESULT_SCHEMA
    assert err_branch["properties"]["schema"]["const"] == cli_output.RESULT_SCHEMA
    err_props = err_branch["properties"]["error"]["properties"]
    assert set(err_props["code"]["enum"]) == set(errors.ERROR_CODES)
    assert set(err_props["scope"]["enum"]) == set(errors.SCOPES)
    required_err_keys = set(err_branch["properties"]["error"]["required"])
    assert required_err_keys == {"code", "message", "retryable", "scope"}
    assert set(err_props.keys()) - required_err_keys == errors.ERROR_EXTRA_KEYS

    # speak-request-1.json parity
    req_props = req_schema["properties"]
    assert set(req_props.keys()) == contract.SPEAK_REQUEST_FIELDS
    assert req_props["schema"]["const"] == contract.SPEAK_REQUEST_SCHEMA
    assert req_props["keep"]["enum"] == list(contract.KEEP_VALUES)
    assert req_props["expression"]["enum"] == list(contract.EXPRESSION_VALUES)
    assert set(req_props["prep"]["properties"].keys()) == contract.PREP_FIELDS
    assert req_props["caller"]["pattern"] == contract.CALLER_PATTERN
    assert req_props["operation_key"]["maxLength"] == contract.MAX_OPERATION_KEY_LEN
    assert req_props["tags"]["maxProperties"] == contract.MAX_TAGS
    assert list(req_props["tags"]["patternProperties"].keys()) == [contract.TAG_KEY_PATTERN]
    tag_val_schema = req_props["tags"]["patternProperties"][contract.TAG_KEY_PATTERN]
    assert tag_val_schema["maxLength"] == contract.MAX_TAG_VALUE_LEN

    # speak-result-1.json parity
    res_props = res_schema["properties"]
    assert set(res_props.keys()) == contract.SPEAK_RESULT_FIELDS | contract.SPEAK_RESULT_OPTIONAL_FIELDS
    assert set(res_schema["required"]) == contract.SPEAK_RESULT_FIELDS
    assert res_props["outcome"]["enum"] == list(contract.OUTCOME_VALUES)
    assert res_props["keep"]["enum"] == list(contract.KEEP_VALUES)
    assert set(res_props["usage"]["properties"].keys()) == contract.USAGE_FIELDS
    assert set(res_props["usage"]["required"]) == contract.USAGE_FIELDS


# ---------------------------------------------------------------------------
# 7. Version 1 freeze guard (permits additive growth; a breaking edit updates
#    this guard, the schema identifiers and API_VERSION together)
# ---------------------------------------------------------------------------


def test_v1_contract_freeze_guard():
    # Status and version constants
    assert api.API_STATUS == "stable"
    assert api.API_VERSION == 1

    # Schema identifiers
    assert cli_output.RESULT_SCHEMA == "fari.result/1"
    assert contract.SPEAK_REQUEST_SCHEMA == "fari.speak-request/1"
    assert export.STEMS_SCHEMA == "fari.stems/1"
    assert {"flac", "wav", "opus"} <= set(export.EXPORT_FORMATS)

    # Frozen v1 error-code to exit-status map (new codes must reuse an existing exit status)
    frozen_exit_codes: dict[str, int] = {
        "invalid_request": 2,
        "invalid_configuration": 2,
        "unsupported_schema": 2,
        "authentication": 3,
        "throttled": 3,
        "provider_failed": 4,
        "partial": 4,
        "idempotency_conflict": 5,
        "dependency": 6,
        "storage": 6,
        "cost_limit": 6,
        "cancelled": 130,
        "internal": 1,
    }
    frozen_exit_statuses = frozenset(frozen_exit_codes.values())

    for code, exit_status in frozen_exit_codes.items():
        assert errors.EXIT_CODES.get(code) == exit_status, f"v1 exit status changed for {code!r}"
        assert api.EXIT_CODES.get(code) == exit_status, f"api.EXIT_CODES changed for {code!r}"
        assert code in errors.ERROR_CODES, f"v1 error code removed from errors.ERROR_CODES: {code!r}"
        assert code in api.ERROR_CODES, f"v1 error code removed from api.ERROR_CODES: {code!r}"

    for code, exit_status in errors.EXIT_CODES.items():
        assert exit_status in frozen_exit_statuses, (
            f"error code {code!r} uses exit status {exit_status}, outside v1 exit statuses {sorted(frozen_exit_statuses)}"
        )

    # Frozen v1 JSON Schema files under src/fari/schemas/
    schemas_dir = Path(contract.__file__).resolve().parent / "schemas"
    present_files = {p.name for p in schemas_dir.glob("*.json")}
    assert {"result-1.json", "speak-request-1.json", "speak-result-1.json"} <= present_files

    result_schema = json.loads((schemas_dir / "result-1.json").read_text(encoding="utf-8"))
    req_schema = json.loads((schemas_dir / "speak-request-1.json").read_text(encoding="utf-8"))
    res_schema = json.loads((schemas_dir / "speak-result-1.json").read_text(encoding="utf-8"))

    for schema_doc in (result_schema, req_schema, res_schema):
        assert schema_doc["$schema"] == "https://json-schema.org/draft/2020-12/schema"

    # result-1.json
    branches = result_schema["oneOf"]
    ok_branch = next(b for b in branches if b["properties"]["ok"].get("const") is True)
    err_branch = next(b for b in branches if b["properties"]["ok"].get("const") is False)
    assert ok_branch["properties"]["schema"]["const"] == "fari.result/1"
    assert err_branch["properties"]["schema"]["const"] == "fari.result/1"
    assert {"schema", "ok", "result"} <= set(ok_branch["required"])
    assert {"schema", "ok", "result"} <= set(ok_branch["properties"])
    assert {"schema", "ok", "error"} <= set(err_branch["required"])
    assert {"schema", "ok", "error"} <= set(err_branch["properties"])

    err_obj = err_branch["properties"]["error"]
    assert {"code", "message", "retryable", "scope"} <= set(err_obj["required"])
    assert {
        "code",
        "message",
        "retryable",
        "scope",
        "resume",
        "operation",
        "take_id",
        "detail",
    } <= set(err_obj["properties"])
    assert set(frozen_exit_codes) <= set(err_obj["properties"]["code"]["enum"])
    assert {"run", "item"} <= set(err_obj["properties"]["scope"]["enum"])

    # speak-request-1.json: no new required request fields, no removed v1 properties
    assert set(req_schema["required"]) == {"schema"}
    assert req_schema["properties"]["schema"]["const"] == "fari.speak-request/1"
    one_of_required = [set(branch.get("required", [])) for branch in req_schema["oneOf"]]
    assert {"text"} in one_of_required and {"text_file"} in one_of_required
    frozen_request_props = frozenset(
        {
            "schema",
            "text",
            "text_file",
            "caller",
            "operation_key",
            "tags",
            "root",
            "keep",
            "route",
            "voice",
            "setup",
            "expression",
            "speed",
            "prep",
            "clip",
            "play",
        }
    )
    assert frozen_request_props <= set(req_schema["properties"])
    dep_req = req_schema.get("dependentRequired", {})
    assert dep_req.get("operation_key") == ["caller"]
    for prop in frozen_request_props - {"operation_key"}:
        assert prop not in dep_req, f"v1 request field {prop!r} gained a breaking dependentRequired"
    prep_schema = req_schema["properties"]["prep"]
    assert {"enabled", "entry"} <= set(prep_schema["properties"])
    assert set(prep_schema.get("required", [])) == set()
    assert {"everything", "text", "nothing"} <= set(req_schema["properties"]["keep"]["enum"])
    assert {"clean", "speakers", "directed"} <= set(req_schema["properties"]["expression"]["enum"])

    # speak-result-1.json: all v1 result keys remain required, additive keys permitted
    frozen_result_required = frozenset(
        {
            "reading_id",
            "take_id",
            "script_id",
            "root",
            "take_path",
            "audio_path",
            "audio_seconds",
            "outcome",
            "route",
            "fallbacks",
            "notices",
            "usage",
            "cached_segments",
            "keep",
            "caller",
            "operation_key",
            "tags",
            "request_digest",
            "replayed",
        }
    )
    assert frozen_result_required <= set(res_schema["required"])
    assert frozen_result_required <= set(res_schema["properties"])
    usage_schema = res_schema["properties"]["usage"]
    frozen_usage_required = frozenset({"synth_usd", "prep_usd", "total_usd", "chars"})
    assert frozen_usage_required <= set(usage_schema["required"])
    assert frozen_usage_required <= set(usage_schema["properties"])
    assert {"complete", "stopped"} <= set(res_schema["properties"]["outcome"]["enum"])
    assert {"everything", "text", "nothing"} <= set(res_schema["properties"]["keep"]["enum"])

    # Public fari.api exports (additive exports allowed; removals fail)
    frozen_contract_api_names = frozenset(
        {
            "API_STATUS",
            "API_VERSION",
            "AUTHENTICATION",
            "CANCELLED",
            "COST_LIMIT",
            "DEPENDENCY",
            "ERROR_CODES",
            "EXIT_CODES",
            "FariError",
            "IDEMPOTENCY_CONFLICT",
            "INTERNAL",
            "INVALID_CONFIGURATION",
            "INVALID_REQUEST",
            "PARTIAL",
            "PROVIDER_FAILED",
            "STORAGE",
            "THROTTLED",
            "UNSUPPORTED_SCHEMA",
            "speak",
            "speak_request",
            "validate_speak_request",
        }
    )
    frozen_api_names = frozen_contract_api_names
    exported = set(api.__all__)
    assert frozen_api_names <= exported, f"missing v1 fari.api exports: {sorted(frozen_api_names - exported)}"
    for name in frozen_api_names:
        assert hasattr(api, name), f"fari.api missing attribute {name!r}"


# ---------------------------------------------------------------------------
# 8. Additive rotulus/capture-1 support on fari.speak-request/1
# ---------------------------------------------------------------------------


def test_speak_request_capture_validation_and_mutual_exclusion(tmp_path):
    valid_capture = {
        "schema": "rotulus/capture-1",
        "path": None,
        "geometry": "0,0 100x100",
        "gaps": [],
        "strips": [{"index": 1, "path": "strip-0001.png", "cut_kind": "end"}],
    }

    # Inline capture validates cleanly and is idempotent.
    norm_cap = api.validate_speak_request({"schema": "fari.speak-request/1", "capture": valid_capture})
    assert norm_cap["capture"]["schema"] == "rotulus/capture-1"
    assert api.validate_speak_request(norm_cap) == norm_cap

    # capture_file validates cleanly.
    norm_file = api.validate_speak_request(
        {"schema": "fari.speak-request/1", "capture_file": "/tmp/cap.json"}
    )
    assert norm_file["capture_file"] == "/tmp/cap.json"

    # Mutual exclusion across text, text_file, capture, capture_file.
    for combo in (
        {"text": "hi", "capture": valid_capture},
        {"text_file": "/tmp/a.txt", "capture": valid_capture},
        {"text": "hi", "capture_file": "/tmp/cap.json"},
        {"text_file": "/tmp/a.txt", "capture_file": "/tmp/cap.json"},
        {"capture": valid_capture, "capture_file": "/tmp/cap.json"},
    ):
        with pytest.raises(errors.FariError) as exc:
            api.validate_speak_request({"schema": "fari.speak-request/1", **combo})
        assert exc.value.code == errors.INVALID_REQUEST

    # Wrong capture schema fails with unsupported_schema (exit 2).
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request(
            {"schema": "fari.speak-request/1", "capture": {"schema": "other/1", "strips": []}}
        )
    assert exc.value.code == errors.UNSUPPORTED_SCHEMA
    assert exc.value.exit_code == 2

    # Non-object capture fails with invalid_request.
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({"schema": "fari.speak-request/1", "capture": "not-an-object"})
    assert exc.value.code == errors.INVALID_REQUEST


def test_speak_request_capture_and_capture_file_execution_and_replay(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    library.init_root(proj)

    cap_dir = tmp_path / "cap"
    strips_dir = cap_dir / "strips"
    strips_dir.mkdir(parents=True)
    strip_file = strips_dir / "strip-0001.png"
    strip_file.write_bytes(b"PNG-STRIP")
    archive_file = cap_dir / "archive.png"
    archive_file.write_bytes(b"PNG-ARCHIVE")
    cap_json = cap_dir / "capture.json"
    cap_json.write_text(
        json.dumps(
            {
                "schema": "rotulus/capture-1",
                "path": "archive.png",
                "format": "png",
                "geometry": "10,20 300x400",
                "gaps": [],
                "strips": [{"index": 1, "path": "strips/strip-0001.png", "cut_kind": "end"}],
            }
        ),
        encoding="utf-8",
    )

    ocr_calls = {"count": 0}

    def _fake_tesseract(path: Path, language: str = "eng", psm: int = 6, *, tsv: bool = False) -> str:
        ocr_calls["count"] += 1
        return "Captured via speak request.\n"

    monkeypatch.setattr(region, "tesseract_strip", _fake_tesseract)

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = False

    req_file = {
        "schema": "fari.speak-request/1",
        "capture_file": str(cap_json),
        "caller": "rotulus-client",
        "operation_key": "cap-op-1",
        "tags": {"kind": "shot"},
        "root": str(proj),
        "route": "fixture:silence",
    }
    first = api.speak_request(req_file, config=cfg)
    assert first["replayed"] is False
    assert first["reading_id"].startswith("reading_")
    assert first["take_id"].startswith("take_")
    assert first["route"] == "fixture:silence"
    assert first["caller"] == "rotulus-client"
    assert first["operation_key"] == "cap-op-1"
    assert first["request_digest"].startswith("sha256:")
    assert ocr_calls["count"] == 1

    reading_dir = proj / "readings" / first["reading_id"]
    reading_doc = json.loads((reading_dir / "reading.json").read_text("utf-8"))
    assert reading_doc["kind"] == "region"
    assert reading_doc["source"] == "region-ingest"
    stored_cap = json.loads((reading_dir / "attachments" / "capture.json").read_text("utf-8"))
    assert stored_cap["path"] == str(reading_dir / "attachments" / "capture.png")
    assert Path(stored_cap["strips"][0]["path"]).is_file()

    # Inline capture with identical resolved paths produces same digest and replays without OCR.
    inline_req = {
        "schema": "fari.speak-request/1",
        "capture": {
            "schema": "rotulus/capture-1",
            "path": str(archive_file.resolve()),
            "format": "png",
            "geometry": "10,20 300x400",
            "gaps": [],
            "strips": [{"index": 1, "path": str(strip_file.resolve()), "cut_kind": "end"}],
        },
        "caller": "rotulus-client",
        "operation_key": "cap-op-1",
        "tags": {"kind": "replay"},
        "root": str(proj),
        "route": "fixture:silence",
        "play": True,
    }
    replayed = api.speak_request(inline_req, config=cfg)
    assert replayed["replayed"] is True
    assert replayed["take_id"] == first["take_id"]
    assert ocr_calls["count"] == 1

    # Different geometry with same operation_key conflicts (exit 5).
    conflict_req = {
        **inline_req,
        "capture": {**inline_req["capture"], "geometry": "99,99 300x400"},
    }
    with pytest.raises(api.FariError) as conflict:
        api.speak_request(conflict_req, config=cfg)
    assert conflict.value.code == errors.IDEMPOTENCY_CONFLICT
    assert conflict.value.exit_code == 5

    # Fresh inline capture request executes cleanly with caller and tags.
    fresh_inline = {**inline_req, "operation_key": "cap-op-2", "play": False}
    second = api.speak_request(fresh_inline, config=cfg)
    assert second["replayed"] is False
    assert second["reading_id"] != first["reading_id"]
    assert ocr_calls["count"] == 2


# ---------------------------------------------------------------------------
# 9. Additive structured script input (script / script_file) on speak-request/1
# ---------------------------------------------------------------------------


def test_speak_request_script_validation_and_mutual_exclusion(tmp_path):
    from fari import ids, script as script_mod

    line_id = ids.new_id("line")
    valid_script_obj = {
        "schema": "fari/script-2",
        "segments": [
            {
                "speaker": "Alice",
                "style": "warm",
                "kind": "dialogue",
                "group": 1,
                "group_title": "Scene One",
                "line_id": line_id,
                "alias": "alice-open",
                "text": "Hello there.",
                "cues": [{"at": 5, "cue": "pause"}],
            }
        ],
    }
    valid_script_text = "--- Scene One\n[Alice | warm | kind=dialogue] @alice-open #" + line_id + "\nHello{pause} there.\n"

    norm_obj = api.validate_speak_request(
        {"schema": "fari.speak-request/1", "script": valid_script_obj}
    )
    assert norm_obj["script"]["schema"] == script_mod.SCRIPT_SCHEMA
    assert norm_obj["script"]["segments"][0]["line_id"] == line_id
    assert norm_obj["script"]["segments"][0]["alias"] == "alice-open"
    assert norm_obj["script"]["segments"][0]["group_title"] == "Scene One"
    assert norm_obj["script"]["segments"][0]["cues"] == [{"at": 5, "cue": "pause"}]
    assert api.validate_speak_request(norm_obj) == norm_obj

    norm_text = api.validate_speak_request(
        {"schema": "fari.speak-request/1", "script": valid_script_text}
    )
    assert norm_text["script"] == norm_obj["script"]

    norm_file = api.validate_speak_request(
        {"schema": "fari.speak-request/1", "script_file": "/tmp/example.script"}
    )
    assert norm_file["script_file"] == "/tmp/example.script"

    # Mutual exclusion across all 6 input keys.
    valid_capture = {
        "schema": "rotulus/capture-1",
        "path": None,
        "geometry": "0,0 10x10",
        "gaps": [],
        "strips": [{"index": 1, "path": "s.png", "cut_kind": "end"}],
    }
    for combo in (
        {"text": "hi", "script": valid_script_obj},
        {"text_file": "/tmp/a.txt", "script": valid_script_obj},
        {"capture": valid_capture, "script": valid_script_obj},
        {"capture_file": "/tmp/c.json", "script": valid_script_obj},
        {"script": valid_script_obj, "script_file": "/tmp/s.txt"},
        {"text": "hi", "script_file": "/tmp/s.txt"},
    ):
        with pytest.raises(errors.FariError) as exc:
            api.validate_speak_request({"schema": "fari.speak-request/1", **combo})
        assert exc.value.code == errors.INVALID_REQUEST

    # Invalid fari-script/1 text fails with invalid_request.
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request({"schema": "fari.speak-request/1", "script": "not a header line"})
    assert exc.value.code == errors.INVALID_REQUEST

    # Wrong script schema fails with unsupported_schema (exit 2).
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request(
            {"schema": "fari.speak-request/1", "script": {"schema": "fari/script-99", "segments": []}}
        )
    assert exc.value.code == errors.UNSUPPORTED_SCHEMA
    assert exc.value.exit_code == 2

    # Out-of-bounds cue offset fails with invalid_request.
    with pytest.raises(errors.FariError) as exc:
        api.validate_speak_request(
            {
                "schema": "fari.speak-request/1",
                "script": {
                    "schema": "fari/script-2",
                    "segments": [{"text": "Hi", "cues": [{"at": 99, "cue": "pause"}]}],
                },
            }
        )
    assert exc.value.code == errors.INVALID_REQUEST


def test_speak_request_script_and_script_file_execution_and_replay(tmp_path, monkeypatch):
    from fari import dialects, ids, script as script_mod

    monkeypatch.setattr(
        dialects,
        "dialect_for_route",
        lambda _route, _spec=None: dialects.load_dialect("elevenlabs"),
    )

    proj = tmp_path / "proj"
    library.init_root(proj)

    lid1 = ids.new_id("line")
    lid2 = ids.new_id("line")
    script_obj = {
        "schema": "fari/script-2",
        "segments": [
            {
                "speaker": "Alice",
                "style": "bright",
                "kind": "dialogue",
                "group": 1,
                "group_title": "Opening",
                "line_id": lid1,
                "alias": "alice-01",
                "text": "Good morning.",
                "cues": [{"at": 4, "cue": "pause"}],
            },
            {
                "speaker": "Bob",
                "style": "dry",
                "kind": "dialogue",
                "group": 2,
                "group_title": "Reply",
                "line_id": lid2,
                "alias": "bob-01",
                "text": "Morning to you.",
                "cues": [{"at": 0, "cue": "sigh"}],
            },
        ],
    }
    script_txt = (
        "--- Opening\n"
        f"[Alice | bright | kind=dialogue] @alice-01 #{lid1}\n"
        "Good{pause} morning.\n\n"
        "--- Reply\n"
        f"[Bob | dry | kind=dialogue] @bob-01 #{lid2}\n"
        "{sigh}Morning to you.\n"
    )
    json_file = tmp_path / "dialogue.json"
    json_file.write_text(json.dumps(script_obj), encoding="utf-8")
    txt_file = tmp_path / "dialogue.script"
    txt_file.write_text(script_txt, encoding="utf-8")

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = False

    # Execute via inline fari/script-2 JSON object with operation_key.
    req_json_inline = {
        "schema": "fari.speak-request/1",
        "script": script_obj,
        "caller": "script-client",
        "operation_key": "script-op-1",
        "tags": {"scene": "one"},
        "root": str(proj),
        "route": "fixture:silence",
    }
    first = api.speak_request(req_json_inline, config=cfg)
    assert first["replayed"] is False
    assert first["request_digest"].startswith("sha256:")
    assert first["script_id"].startswith("script_")

    take = library.find_take_for_ref(proj, first["take_id"])
    assert take.script_path is not None and take.script_path.is_file()
    saved_segs = script_mod.read_script(take.script_path)
    assert len(saved_segs) == 2
    assert [s.line_id for s in saved_segs] == [lid1, lid2]
    assert [s.alias for s in saved_segs] == ["alice-01", "bob-01"]
    assert [s.group_title for s in saved_segs] == ["Opening", "Reply"]
    assert [s.speaker for s in saved_segs] == ["Alice", "Bob"]
    assert [s.style for s in saved_segs] == ["bright", "dry"]
    assert [c.cue for c in saved_segs[0].cues] == ["pause"]
    assert [c.cue for c in saved_segs[1].cues] == ["sigh"]

    # Equivalent inline fari-script/1 string replays cleanly without re-synthesizing.
    replay_txt = api.speak_request(
        {
            **req_json_inline,
            "script": script_txt,
            "tags": {"scene": "replay"},
            "play": True,
        },
        config=cfg,
    )
    assert replay_txt["replayed"] is True
    assert replay_txt["take_id"] == first["take_id"]

    # Equivalent JSON script_file and plain-text script_file also replay cleanly.
    for path in (json_file, txt_file):
        req_file = {
            "schema": "fari.speak-request/1",
            "script_file": str(path),
            "caller": "script-client",
            "operation_key": "script-op-1",
            "root": str(proj),
            "route": "fixture:silence",
        }
        replayed = api.speak_request(req_file, config=cfg)
        assert replayed["replayed"] is True
        assert replayed["take_id"] == first["take_id"]

    # Modifying a segment line conflicts (IDEMPOTENCY_CONFLICT, exit 5).
    altered_obj = {
        "schema": "fari/script-2",
        "segments": [
            {**script_obj["segments"][0], "text": "Good evening."},
            script_obj["segments"][1],
        ],
    }
    with pytest.raises(api.FariError) as conflict:
        api.speak_request({**req_json_inline, "script": altered_obj}, config=cfg)
    assert conflict.value.code == errors.IDEMPOTENCY_CONFLICT
    assert conflict.value.exit_code == 5

    # Fresh plain-text script_file request executes cleanly via CLI --request.
    env = _isolated_env(tmp_path, root=proj)
    cli_req = {
        "schema": "fari.speak-request/1",
        "script_file": str(txt_file),
        "caller": "script-client",
        "operation_key": "script-op-2",
        "root": str(proj),
        "route": "fixture:silence",
    }
    proc = _run_fari(["speak", "--request", "-", "--json"], env, stdin=json.dumps(cli_req))
    assert proc.returncode == 0, proc.stderr
    cli_res = _parse_single_line_envelope(proc.stdout)["result"]
    assert cli_res["replayed"] is False
    assert cli_res["take_id"] != first["take_id"]
