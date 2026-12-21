import json
import os
import sys
import time
from pathlib import Path

import pytest

from fari import prep

SAMPLE = "| went to the harbour.\n\nThe boats were still.\n"


def test_deterministic_backend_unwraps_and_accepts():
    result = prep.prepare("wrapped\nline\n", "none", "")
    assert result.text == "wrapped line\n"
    assert result.applied_backend == "deterministic"
    assert result.accepted


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="unknown preparation backend"):
        prep.prepare(SAMPLE, "oracle", "m")


def test_substantial_cleanup_is_accepted_without_edit_ratio_guard(monkeypatch):
    monkeypatch.setitem(
        prep.CORRECTORS,
        "groq",
        lambda t, m, o: "I went to the harbour.\n\nThe boats were completely still.\n",
    )
    result = prep.prepare(SAMPLE, "groq", "model")
    assert result.accepted
    assert result.applied_backend == "groq"
    assert result.text == "I went to the harbour.\n\nThe boats were completely still.\n"
    assert not hasattr(prep, "edit_ratio")


def test_an_empty_reply_falls_back_to_exact_text(monkeypatch):
    monkeypatch.setitem(prep.CORRECTORS, "groq", lambda t, m, o: "   ")
    result = prep.prepare(SAMPLE, "groq", "model")
    assert result.text == prep.unwrap(SAMPLE)
    assert result.applied_backend == "deterministic"
    assert not result.accepted
    assert "empty" in result.error


def test_single_pass_failure_degrades_directly_to_deterministic_text(monkeypatch):
    def refuse(text, model, timeout):
        raise OSError("rate limited")

    monkeypatch.setitem(prep.CORRECTORS, "groq", refuse)
    result = prep.prepare(SAMPLE, "groq", "model")
    assert result.text == prep.unwrap(SAMPLE)
    assert result.applied_backend == "deterministic"
    assert not result.accepted
    assert result.error == "rate limited"
    # Fallback chain parameters were removed.
    with pytest.raises(TypeError):
        prep.prepare(SAMPLE, "groq", "model", fallback_backend="gemini")  # type: ignore[call-arg]


def test_prepare_stream_preserves_submission_order(monkeypatch):
    monkeypatch.setitem(prep.CORRECTORS, "groq", lambda t, m, o: t.upper())
    chunks = [f"chunk {n}" for n in range(6)]
    results = list(prep.prepare_stream(chunks, "groq", "m", concurrency=3))
    assert [r.text.strip() for r in results] == [c.upper() for c in chunks]


def test_credential_takes_the_first_uncommented_entry(tmp_path, monkeypatch):
    authinfo = tmp_path / "authinfo"
    authinfo.write_text(
        "# machine api.groq.com login apikey password commented\n"
        "machine api.groq.com login apikey password real-key\n"
        "machine api.groq.com login apikey password later-key\n"
    )
    monkeypatch.setenv("AUTHINFO", str(authinfo))
    assert prep.credential("api.groq.com") == "real-key"


def test_credential_reports_a_missing_host(tmp_path, monkeypatch):
    authinfo = tmp_path / "authinfo"
    authinfo.write_text("machine elsewhere login apikey password k\n")
    monkeypatch.setenv("AUTHINFO", str(authinfo))
    with pytest.raises(FileNotFoundError, match="api.groq.com"):
        prep.credential("api.groq.com")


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
    assert prep.groq("some text", "qwen/qwen3.8-27b", 10.0) == "ok\n"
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
    assert prep.gemini("text", "gemini-helium", 10.0) == "ok\n"
    schema = sent["generationConfig"]["responseSchema"]
    assert "additionalProperties" not in schema
    assert sent["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "low"


def test_available_reports_a_missing_credential(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTHINFO", str(tmp_path / "absent"))
    assert prep.available("none")
    assert not prep.available("groq")


def test_available_is_passive_and_never_decrypts_secrets(tmp_path, monkeypatch):
    keys_state = tmp_path / "keys.json"
    keys_state.write_text(
        json.dumps(
            {
                "schema": "fari/keys-state-1",
                "keys": {
                    "gemini": {"secret": "pass:api/gemini", "tier": "paid"},
                },
            }
        )
    )
    monkeypatch.setenv("FARI_KEYS_STATE", str(keys_state))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(
        prep.credentials,
        "resolve_credential",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not call resolve_credential")),
    )
    monkeypatch.setattr(
        prep.credentials,
        "pass_credential",
        lambda entry: (_ for _ in ()).throw(AssertionError("must not decrypt pass")),
    )
    assert prep.available("gemini") is True


@pytest.fixture
def pi_cli(tmp_path, monkeypatch):
    executable = tmp_path / "pi"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys, time\n"
        "text = sys.stdin.read()\n"
        "pathlib.Path(os.environ['FARI_TEST_PI_ARGS']).write_text(json.dumps(sys.argv[1:]))\n"
        "pathlib.Path(os.environ['FARI_TEST_PI_INPUT']).write_text(text)\n"
        "if os.environ.get('FARI_TEST_PI_FAIL'):\n"
        "    print('private provider diagnostic', file=sys.stderr)\n"
        "    sys.exit(7)\n"
        "if text.startswith('chunk 0'):\n"
        "    time.sleep(0.1)\n"
        "print(os.environ.get('FARI_TEST_PI_OUTPUT', text), end='')\n"
    )
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    arguments = tmp_path / "arguments.json"
    source = tmp_path / "input.txt"
    monkeypatch.setenv("FARI_TEST_PI_ARGS", str(arguments))
    monkeypatch.setenv("FARI_TEST_PI_INPUT", str(source))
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


def test_pi_empty_output_preserves_the_deterministic_text(pi_cli, monkeypatch):
    monkeypatch.setenv("FARI_TEST_PI_OUTPUT", "")
    result = prep.prepare(SAMPLE, "pi", "")
    assert result.text == prep.unwrap(SAMPLE)
    assert not result.accepted
    assert result.applied_backend == "deterministic"


def test_pi_failure_preserves_text_without_stderr(pi_cli, monkeypatch):
    monkeypatch.setenv("FARI_TEST_PI_FAIL", "1")
    result = prep.prepare(SAMPLE, "pi", "")
    assert result.text == prep.unwrap(SAMPLE)
    assert result.applied_backend == "deterministic"
    assert "status 7" in result.error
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
    assert not prep.available("antigravity")
    assert not prep.available("unknown")
    monkeypatch.setattr(prep.shutil, "which", lambda command: "/example/agy" if command == "agy" else None)
    assert prep.available("antigravity")
    assert prep.available("agy")
    assert not prep.available("pi")
    monkeypatch.setattr(prep.shutil, "which", lambda command: None)
    assert not prep.available("pi")
    assert not prep.available("antigravity")
    assert not prep.available("agy")


@pytest.fixture
def agy_cli(tmp_path, monkeypatch):
    executable = tmp_path / "agy"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys, time\n"
        "if len(sys.argv) >= 4 and sys.argv[1:3] == ['conversations', 'clean']:\n"
        "    with open(os.environ['FARI_TEST_AGY_CLEANED'], 'a', encoding='utf-8') as f:\n"
        "        f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "    sys.exit(0)\n"
        "raw = sys.stdin.read()\n"
        "event = json.loads(raw.strip())\n"
        "content = event['message']['content']\n"
        "chunk = content.split('\\n\\n', 2)[-1]\n"
        "pathlib.Path(os.environ['FARI_TEST_AGY_ARGS']).write_text(json.dumps(sys.argv[1:]))\n"
        "pathlib.Path(os.environ['FARI_TEST_AGY_INPUT']).write_text(raw)\n"
        "pathlib.Path(os.environ['FARI_TEST_AGY_CWD']).write_text(os.getcwd())\n"
        "pathlib.Path(os.environ['FARI_TEST_AGY_ENV']).write_text(json.dumps(dict(os.environ)))\n"
        "cid = os.environ.get('FARI_TEST_AGY_CID', 'conv-test-1234')\n"
        "print(json.dumps({'event': 'init', 'conversation_id': cid, 'init': {'cwd': os.getcwd()}}), flush=True)\n"
        "if os.environ.get('FARI_TEST_AGY_SLEEP'):\n"
        "    time.sleep(float(os.environ['FARI_TEST_AGY_SLEEP']))\n"
        "if os.environ.get('FARI_TEST_AGY_FAIL'):\n"
        "    print('private agy diagnostic', file=sys.stderr)\n"
        "    sys.exit(7)\n"
        "if chunk.startswith('chunk 0'):\n"
        "    time.sleep(0.1)\n"
        "status = os.environ.get('FARI_TEST_AGY_STATUS', 'SUCCESS')\n"
        "response = os.environ.get('FARI_TEST_AGY_OUTPUT', chunk)\n"
        "print(json.dumps({'event': 'result', 'result': {'conversation_id': cid, 'status': status, 'response': response}}), flush=True)\n"
    )
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    arguments = tmp_path / "agy-args.json"
    source = tmp_path / "agy-input.json"
    cwd_file = tmp_path / "agy-cwd.txt"
    env_file = tmp_path / "agy-env.json"
    cleaned = tmp_path / "agy-cleaned.jsonl"
    monkeypatch.setenv("FARI_TEST_AGY_ARGS", str(arguments))
    monkeypatch.setenv("FARI_TEST_AGY_INPUT", str(source))
    monkeypatch.setenv("FARI_TEST_AGY_CWD", str(cwd_file))
    monkeypatch.setenv("FARI_TEST_AGY_ENV", str(env_file))
    monkeypatch.setenv("FARI_TEST_AGY_CLEANED", str(cleaned))
    return arguments, source, cwd_file, env_file, cleaned


def test_antigravity_defaults_to_helium_low_and_persists_conversation_ref(agy_cli):
    arguments, source, cwd_file, env_file, cleaned = agy_cli
    result = prep.prepare(SAMPLE, "antigravity", "")
    assert result.accepted
    assert result.requested_backend == result.applied_backend == "antigravity"
    assert result.session_ref == "conv-test-1234"
    command = json.loads(arguments.read_text())
    assert command[command.index("--input-format") + 1] == "stream-json"
    assert command[command.index("--output-format") + 1] == "stream-json"
    assert "--disable-slash-commands" in command
    assert command[command.index("--model") + 1] == "gemini-helium-low"
    assert "--dangerously-skip-permissions" not in command
    settings = json.loads(command[command.index("--settings") + 1])
    assert settings["agentMode"] == ""
    assert settings["toolPermission"] == "strict"
    assert settings["notifications"] is False
    # Chunk text goes over stdin rather than process argv.
    assert "harbour" not in " ".join(command)
    payload = json.loads(source.read_text())
    assert payload["event"] == "user"
    assert prep.INSTRUCTION in payload["message"]["content"]
    assert prep.unwrap(SAMPLE) in payload["message"]["content"]
    # Runs in a fresh temporary working directory that is removed afterwards.
    workdir = Path(cwd_file.read_text())
    assert workdir.name.startswith("fari-agy-")
    assert not workdir.exists()
    child_env = json.loads(env_file.read_text())
    assert child_env["AGY_CLI_DISABLE_AUTO_UPDATE"] == "true"
    assert child_env["BROWSER"] == "false"
    # Conversations are no longer deleted after use.
    assert not cleaned.exists()


def test_antigravity_accepts_an_explicit_model_override(agy_cli):
    arguments, *_ = agy_cli
    prep.prepare(SAMPLE, "antigravity", "gemini-4-neon-medium")
    command = json.loads(arguments.read_text())
    assert command[command.index("--model") + 1] == "gemini-4-neon-medium"


def test_agy_aliases_antigravity_in_prepare(agy_cli):
    arguments, *_ = agy_cli
    result = prep.prepare(SAMPLE, "agy", "")
    assert result.accepted
    assert result.requested_backend == "antigravity"
    assert result.applied_backend == "antigravity"
    assert result.session_ref == "conv-test-1234"
    command = json.loads(arguments.read_text())
    assert command[command.index("--model") + 1] == "gemini-helium-low"


def test_antigravity_env_scrubs_outer_acp_profile_but_keeps_standalone_home():
    acp_env = prep._antigravity_env(
        {
            "PATH": "/usr/bin",
            "AGY_ACP_FORCE_FILE_STORAGE": "1",
            "ANTIGRAVITY_AGENT": "1",
            "ANTIGRAVITY_APP_DATA_DIR": "/t3/provider/antigravity-acp",
            "GEMINI_HOME": "/t3/provider",
            "SSH_CONNECTION": prep.LOOPBACK_SSH_CONNECTION,
            "BROWSER": "/usr/bin/node",
        }
    )
    assert "GEMINI_HOME" not in acp_env
    assert "AGY_ACP_FORCE_FILE_STORAGE" not in acp_env
    assert "SSH_CONNECTION" not in acp_env
    assert not any(key.startswith("ANTIGRAVITY_") for key in acp_env)
    assert acp_env["AGY_CLI_DISABLE_AUTO_UPDATE"] == "true"
    assert acp_env["BROWSER"] == "false"

    standalone_env = prep._antigravity_env(
        {
            "PATH": "/usr/bin",
            "GEMINI_HOME": "/custom/gemini",
            "SSH_CONNECTION": "10.0.0.2 51234 10.0.0.1 22",
        }
    )
    assert standalone_env["GEMINI_HOME"] == "/custom/gemini"
    assert standalone_env["SSH_CONNECTION"] == "10.0.0.2 51234 10.0.0.1 22"


def test_antigravity_empty_output_preserves_the_deterministic_text(agy_cli, monkeypatch):
    monkeypatch.setenv("FARI_TEST_AGY_OUTPUT", "")
    result = prep.prepare(SAMPLE, "antigravity", "")
    assert result.text == prep.unwrap(SAMPLE)
    assert not result.accepted
    assert result.applied_backend == "deterministic"
    assert result.session_ref == "conv-test-1234"


def test_antigravity_failure_preserves_conversation_ref_without_leaking_stderr(agy_cli, monkeypatch):
    *_, cleaned = agy_cli
    monkeypatch.setenv("FARI_TEST_AGY_FAIL", "1")
    result = prep.prepare(SAMPLE, "antigravity", "")
    assert result.text == prep.unwrap(SAMPLE)
    assert result.applied_backend == "deterministic"
    assert result.session_ref == "conv-test-1234"
    assert "status 7" in result.error
    assert "private agy diagnostic" not in result.error
    assert not cleaned.exists()


def test_antigravity_non_success_status_is_rejected(agy_cli, monkeypatch):
    monkeypatch.setenv("FARI_TEST_AGY_STATUS", "ERROR")
    result = prep.prepare(SAMPLE, "antigravity", "")
    assert result.text == prep.unwrap(SAMPLE)
    assert not result.accepted
    assert "status ERROR" in result.error


def test_antigravity_timeout_preserves_conversation_ref(agy_cli, monkeypatch):
    *_, cleaned = agy_cli
    monkeypatch.setenv("FARI_TEST_AGY_SLEEP", "5")
    result = prep.prepare(SAMPLE, "antigravity", "", timeout=0.3)
    assert result.text == prep.unwrap(SAMPLE)
    assert not result.accepted
    assert result.session_ref == "conv-test-1234"
    assert not cleaned.exists()


def test_antigravity_stream_keeps_order_when_later_chunks_finish_first(agy_cli):
    chunks = [f"chunk {n}" for n in range(4)]
    results = list(prep.prepare_stream(chunks, "antigravity", "", concurrency=3))
    assert [r.text.strip() for r in results] == chunks
    assert all(r.applied_backend == "antigravity" for r in results)


def test_codex_and_luna_alias_read_output_schema(tmp_path, monkeypatch):
    executable = tmp_path / "codex"
    recorded = tmp_path / "codex-args.json"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "text = sys.stdin.read()\n"
        "args = sys.argv[1:]\n"
        "pathlib.Path(os.environ['FARI_TEST_CODEX_ARGS']).write_text(json.dumps(args))\n"
        "if os.environ.get('FARI_TEST_CODEX_FAIL'):\n"
        "    print('private codex diagnostic', file=sys.stderr)\n"
        "    sys.exit(9)\n"
        "out = pathlib.Path(args[args.index('--output-last-message') + 1])\n"
        "out.write_text(json.dumps({'text': text}), encoding='utf-8')\n"
    )
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FARI_TEST_CODEX_ARGS", str(recorded))

    result = prep.prepare(SAMPLE, "luna", "")
    assert result.accepted
    assert result.requested_backend == "codex"
    assert result.applied_backend == "codex"
    args = json.loads(recorded.read_text())
    assert args[0] == "exec"
    assert args[args.index("-m") + 1] == "gpt-6-luna"
    assert 'model_reasoning_effort="minimal"' in args

    result_low = prep.prepare(SAMPLE, "codex", "", effort="low")
    assert result_low.accepted
    args_low = json.loads(recorded.read_text())
    assert 'model_reasoning_effort="low"' in args_low

    monkeypatch.setenv("FARI_TEST_CODEX_FAIL", "1")
    failed = prep.prepare(SAMPLE, "codex", "")
    assert not failed.accepted
    assert "status 9" in failed.error
    assert "private codex diagnostic" not in failed.error


def test_claude_openrouter_openai_backends_and_unified_contract(tmp_path, monkeypatch):
    # Every CLI and HTTP backend declares cost_basis, privacy claims, and credential source.
    for name in ("antigravity", "codex", "claude", "pi"):
        spec = prep.backend_spec(name)
        assert spec.kind == "cli"
        assert spec.cost_basis == "subscription"
        assert spec.credential_source.startswith("cli:")
        assert spec.privacy_claims() == {"training": "unknown", "retention": "unknown"}
    for name in ("gemini", "groq", "openrouter", "openai"):
        spec = prep.backend_spec(name)
        assert spec.kind == "http"
        assert spec.cost_basis == "metered"
        assert spec.effective_cost_basis("free") == "free-tier"
        assert "env:" in spec.credential_source and "authinfo:" in spec.credential_source
        assert spec.auth_host and spec.env_vars

    opencode_spec = prep.backend_spec("opencode")
    assert opencode_spec.kind == "cli"
    assert opencode_spec.cost_basis == "free"
    assert opencode_spec.credential_source == "cli:opencode"
    assert opencode_spec.command == "opencode"
    assert opencode_spec.usd_per_char == 0.0
    assert opencode_spec.privacy_claims() == {"training": "none", "retention": "zero"}
    assert opencode_spec.privacy_claims(model="opencode/other-model") == {
        "training": "unknown",
        "retention": "unknown",
    }

    # Claude CLI backend parses JSON result and session_id.
    claude_bin = tmp_path / "claude"
    claude_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "text = sys.stdin.read()\n"
        "print(json.dumps({'result': text, 'session_id': 'claude-sess-9', 'is_error': False}))\n"
    )
    claude_bin.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    res_claude = prep.prepare(SAMPLE, "claude", "")
    assert res_claude.accepted
    assert res_claude.applied_backend == "claude"
    assert res_claude.session_ref == "claude-sess-9"

    # OpenRouter and OpenAI HTTP backends resolve env-first then ~/.authinfo.
    seen: list[tuple[str, dict, dict]] = []

    def fake_post(url, body, headers, timeout):
        seen.append((url, body, headers))
        return {"choices": [{"message": {"content": json.dumps({"text": "Clean text.\n"})}}]}

    monkeypatch.setattr(prep, "_post", fake_post)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-env-key")
    monkeypatch.setenv("OPENAI_API_KEY", "oa-env-key")
    assert prep.openrouter("raw", "deepseek/deepseek-v4.1-flash-1214", 10.0) == "Clean text.\n"
    assert seen[-1][0] == prep.OPENROUTER_ENDPOINT
    assert seen[-1][1]["provider"] == {"zdr": True, "data_collection": "deny", "sort": "latency"}
    assert seen[-1][1]["reasoning"] == prep.openrouter_reasoning(seen[-1][1]["model"])
    assert seen[-1][2]["Authorization"] == "Bearer or-env-key"

    assert prep.openai("raw", "gpt-6-luna", 10.0) == "Clean text.\n"
    assert seen[-1][0] == prep.OPENAI_ENDPOINT
    assert seen[-1][2]["Authorization"] == "Bearer oa-env-key"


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
    except (FileNotFoundError, ProcessLookupError):  # reaped already, which is as gone as it gets
        return "Z"


def test_stopping_the_stream_drops_chunks_not_yet_prepared(monkeypatch):
    """A listener who stops wants no more model calls, and no wait for them."""
    import time

    calls = []

    def slow(chunk, backend, model, **options):
        calls.append(chunk)
        time.sleep(0.3)
        return prep.Preparation(chunk, backend, backend, True)

    monkeypatch.setattr(prep, "prepare", slow)
    started = time.monotonic()
    stream = prep.prepare_stream([f"chunk {n}" for n in range(8)], "groq", "", concurrency=1)
    next(stream)
    stream.close()
    assert time.monotonic() - started < 1.0
    assert len(calls) < 4


def test_json_backends_ask_for_a_title_and_return_it(monkeypatch):
    sent = {}

    def capture(url, body, headers, timeout):
        sent.update(body)
        reply = {"text": "ok\n", "title": "  The   quiet harbour "}
        return {"choices": [{"message": {"content": json.dumps(reply)}}]}

    monkeypatch.setattr(prep, "_post", capture)
    monkeypatch.setattr(prep, "credential", lambda host: "key")
    out = prep.groq("some text", "qwen/qwen3.8-27b", 10.0)
    assert out == prep.PrepOutput(text="ok\n", title="The quiet harbour")
    assert '"title"' in sent["messages"][0]["content"]


def test_prepare_carries_the_title_and_tolerates_its_absence(monkeypatch):
    monkeypatch.setitem(
        prep.CORRECTORS,
        "groq",
        lambda t, m, o: prep.PrepOutput(text="I went to the harbour.\n", title="Harbour"),
    )
    result = prep.prepare(SAMPLE, "groq", "model")
    assert result.accepted and result.title == "Harbour"
    assert result.text == "I went to the harbour.\n"

    monkeypatch.setitem(prep.CORRECTORS, "groq", lambda t, m, o: "I went to the harbour.\n")
    result = prep.prepare(SAMPLE, "groq", "model")
    assert result.accepted and result.title is None


def test_entry_ids_and_merging_curated_and_custom():
    assert prep.make_entry_id("openrouter", "deepseek/deepseek-v4.1-flash-1214") == (
        "openrouter:deepseek/deepseek-v4.1-flash-1214"
    )
    assert prep.make_entry_id("pi", "") == "pi:"
    assert prep.make_entry_id("claude", "claude-haiku-5-5", "medium") == "claude:claude-haiku-5-5#medium"
    assert prep.make_entry_id("claude", "claude-opus-5-5", "low") == "claude:claude-opus-5-5"

    assert prep.parse_entry_id("pi:") == ("pi", "", None)
    assert prep.parse_entry_id("openrouter:deepseek/deepseek-v4.1-flash-1214") == (
        "openrouter",
        "deepseek/deepseek-v4.1-flash-1214",
        None,
    )
    assert prep.parse_entry_id("claude:claude-haiku-5-5#high") == (
        "claude",
        "claude-haiku-5-5",
        "high",
    )
    with pytest.raises(ValueError, match="invalid prep entry id"):
        prep.parse_entry_id("no-colon")
    with pytest.raises(ValueError, match="unknown preparation backend"):
        prep.parse_entry_id("oracle:foo")
    with pytest.raises(ValueError, match="invalid effort suffix"):
        prep.parse_entry_id("claude:claude-haiku-5-5#turbo")

    configured = {
        "prep_entries": {
            "openrouter:deepseek/deepseek-v4.1-flash-1214": {"hidden": True, "enabled": False},
            "claude:claude-opus-5-5": {
                "backend": "claude",
                "model": "claude-opus-5-5",
                "effort": "low",
                "label": "Claude Opus 5.5",
                "short": "Opus 5.5",
                "enabled": True,
                "hidden": False,
            },
            "claude:claude-haiku-5-5#medium": {
                "backend": "claude",
                "model": "claude-haiku-5-5",
                "effort": "medium",
            },
        }
    }
    entries = {e.id: e for e in prep.list_entries(configured)}
    cur = entries["openrouter:deepseek/deepseek-v4.1-flash-1214"]
    assert cur.origin == "curated"
    assert cur.effort == "lowest"
    assert cur.hidden is True
    assert cur.enabled is False

    pi_entry = entries["pi:"]
    assert pi_entry.origin == "curated"
    assert pi_entry.model == ""
    assert pi_entry.enabled is True
    assert pi_entry.hidden is False

    custom = entries["claude:claude-opus-5-5"]
    assert custom.origin == "custom"
    assert custom.effort == "low"
    assert custom.label == "Claude Opus 5.5"
    assert custom.short == "Opus 5.5"

    haiku_med = entries["claude:claude-haiku-5-5#medium"]
    assert haiku_med.origin == "custom"
    assert haiku_med.effort == "medium"
    assert haiku_med.label == "Claude Haiku 5.5"


def test_effort_mapping_builders_across_all_backends():
    # Claude: --effort <low|medium|high>, lowest -> low
    for eff, expected in (("lowest", "low"), ("low", "low"), ("medium", "medium"), ("high", "high")):
        argv = prep.build_claude_argv("/bin/claude", "claude-opus-5-5", effort=eff)
        assert argv[argv.index("--effort") + 1] == expected
    assert prep.effort_supported("claude", "claude-opus-5-5") is True

    # Codex: -c model_reasoning_effort="<minimal|low|medium|high>", lowest -> minimal
    for eff, expected in (("lowest", "minimal"), ("low", "low"), ("medium", "medium"), ("high", "high")):
        argv = prep.build_codex_argv("/bin/codex", "gpt-6-luna", "s.json", "o.json", effort=eff)
        assert f'model_reasoning_effort="{expected}"' in argv
    assert prep.effort_supported("codex", "gpt-6-luna") is True

    # OpenRouter: lowest preserves per-model openrouter_reasoning; custom sets reasoning.effort
    or_low_ds = prep.build_openrouter_body("hi", "deepseek/deepseek-v4.1-flash-1214", effort="lowest")
    assert or_low_ds["reasoning"] == {"enabled": False}
    or_low_alias = prep.build_openrouter_body("hi", "~deepseek/deepseek-flash-latest", effort="lowest")
    assert or_low_alias["reasoning"] == {"enabled": False}
    or_low_gem = prep.build_openrouter_body("hi", "google/gemini-3.5-flash-lite", effort="lowest")
    assert "reasoning" not in or_low_gem
    or_low_custom = prep.build_openrouter_body("hi", "acme/custom-model", effort="lowest")
    assert "reasoning" not in or_low_custom
    or_med = prep.build_openrouter_body("hi", "deepseek/deepseek-v4.1-flash-1214", effort="medium")
    assert or_med["reasoning"] == {"effort": "medium"}
    assert prep.effort_supported("openrouter", "deepseek/deepseek-v4.1-flash-1214") is True

    # Antigravity: model suffix where family supports it, ignored otherwise
    assert prep.effort_supported("antigravity", "gemini-helium-low") is True
    assert prep.effort_supported("antigravity", "claude-opus-5-5") is True
    assert prep.effort_supported("antigravity", "gemini-pro-orchestrator") is False
    agy_hi = prep.build_antigravity_argv("/bin/agy", "gemini-helium-low", effort="high")
    assert agy_hi[agy_hi.index("--model") + 1] == "gemini-helium-high"
    agy_med = prep.build_antigravity_argv("/bin/agy", "claude-opus-5-5", effort="medium")
    assert agy_med[agy_med.index("--model") + 1] == "claude-opus-5-5-medium"
    agy_orch = prep.build_antigravity_argv("/bin/agy", "gemini-pro-orchestrator", effort="high")
    assert agy_orch[agy_orch.index("--model") + 1] == "gemini-pro-orchestrator"

    # Groq: reasoning_effort only on reasoning-capable models
    assert prep.effort_supported("groq", "qwen/qwen3.8-27b") is True
    assert prep.effort_supported("groq", "llama-3.3-70b-versatile") is False
    groq_med = prep.build_groq_body("hi", "qwen/qwen3.8-27b", effort="medium")
    assert groq_med["reasoning_effort"] == "medium"
    groq_llama = prep.build_groq_body("hi", "llama-3.3-70b-versatile", effort="high")
    assert "reasoning_effort" not in groq_llama

    # Gemini: thinkingConfig only on thinking-capable models
    assert prep.effort_supported("gemini", "gemini-helium") is True
    assert prep.effort_supported("gemini", "gemini-4-neon") is True
    assert prep.effort_supported("gemini", "gemini-2.0-flash") is False
    gem_hi = prep.build_gemini_body("hi", "gemini-helium", effort="high")
    assert gem_hi["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "high"}
    gem_neon = prep.build_gemini_body("hi", "gemini-4-neon", effort="low")
    assert gem_neon["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    gem_20 = prep.build_gemini_body("hi", "gemini-2.0-flash", effort="high")
    assert "thinkingConfig" not in gem_20["generationConfig"]

    # OpenAI: reasoning_effort only on reasoning models
    assert prep.effort_supported("openai", "gpt-4o-mini") is False
    assert prep.effort_supported("openai", "o4-mini") is True
    oa_4o = prep.build_openai_body("hi", "gpt-4o-mini", effort="high")
    assert "reasoning_effort" not in oa_4o
    oa_o4 = prep.build_openai_body("hi", "o4-mini", effort="medium")
    assert oa_o4["reasoning_effort"] == "medium"

    # Pi: --thinking <off|low|medium|high>
    for eff, expected in (("lowest", "off"), ("low", "low"), ("medium", "medium"), ("high", "high")):
        argv = prep.build_pi_argv("provider/model", effort=eff)
        assert argv[argv.index("--thinking") + 1] == expected


def test_prepare_fallback_runs_once_and_degrades_when_both_fail(monkeypatch):
    calls: list[tuple[str, str, str]] = []

    def fail_primary(text, model, timeout, *, effort="lowest"):
        calls.append(("groq", model, effort))
        raise OSError("groq down")

    def ok_fallback(text, model, timeout, *, effort="lowest"):
        calls.append(("openrouter", model, effort))
        return prep.PrepOutput(text="Cleaned by fallback.\n", title="Fallback Title")

    monkeypatch.setitem(prep.CORRECTORS, "groq", fail_primary)
    monkeypatch.setitem(prep.CORRECTORS, "openrouter", ok_fallback)

    fb = prep.PrepTarget(
        entry_id="openrouter:deepseek/deepseek-v4.1-flash-1214",
        backend="openrouter",
        model="deepseek/deepseek-v4.1-flash-1214",
        effort="lowest",
    )
    res = prep.prepare(
        SAMPLE,
        "groq",
        "qwen/qwen3.8-27b",
        entry_id="groq:qwen/qwen3.8-27b",
        fallback=fb,
    )
    assert res.accepted is True
    assert res.error is None
    assert res.requested_backend == "groq"
    assert res.applied_backend == "openrouter"
    assert res.prep_entry == "openrouter:deepseek/deepseek-v4.1-flash-1214"
    assert res.prep_fallback_used is True
    assert res.text == "Cleaned by fallback.\n"
    assert res.title == "Fallback Title"
    assert calls == [
        ("groq", "qwen/qwen3.8-27b", "lowest"),
        ("openrouter", "deepseek/deepseek-v4.1-flash-1214", "lowest"),
    ]

    # When both fail, degrade to deterministic text.
    monkeypatch.setitem(
        prep.CORRECTORS,
        "openrouter",
        lambda t, m, o, *, effort="lowest": (_ for _ in ()).throw(OSError("openrouter down")),
    )
    both_fail = prep.prepare(
        SAMPLE,
        "groq",
        "qwen/qwen3.8-27b",
        entry_id="groq:qwen/qwen3.8-27b",
        fallback=fb,
    )
    assert both_fail.accepted is False
    assert both_fail.applied_backend == "deterministic"
    assert both_fail.text == prep.unwrap(SAMPLE)
    assert both_fail.prep_entry == ""
    assert both_fail.prep_fallback_used is False
    assert "groq down" in (both_fail.error or "")
    assert "openrouter down" in (both_fail.error or "")

    # Same fallback as primary is not retried.
    calls.clear()
    same_fb = prep.PrepTarget(
        entry_id="groq:qwen/qwen3.8-27b",
        backend="groq",
        model="qwen/qwen3.8-27b",
        effort="lowest",
    )
    same_res = prep.prepare(
        SAMPLE,
        "groq",
        "qwen/qwen3.8-27b",
        entry_id="groq:qwen/qwen3.8-27b",
        fallback=same_fb,
    )
    assert same_res.accepted is False
    assert len(calls) == 1


def test_curated_catalog_cleanup_codex_astra_and_flash_latest_alias(tmp_path):
    entries = {e.id: e for e in prep.list_entries({})}

    # Favour current fast models and the flash-latest alias.
    assert "antigravity:gemini-helium-low" in entries
    assert "openrouter:deepseek/deepseek-v4.1-flash-1214" in entries
    assert "openrouter:~deepseek/deepseek-flash-latest" in entries
    assert "openrouter:anthropic/claude-haiku-5.5" in entries
    assert "claude:claude-haiku-5-5" in entries
    assert "groq:qwen/qwen3.8-27b" in entries
    assert "openai:gpt-6-luna" in entries

    # Large model at low effort on codex: build arguments only, never invoke codex.
    astra = entries["codex:gpt-6.3-astra"]
    assert astra.origin == "curated"
    assert astra.effort == "low"
    assert astra.label == "GPT-6.3 Astra, low effort"
    assert prep.make_entry_id("codex", "gpt-6.3-astra", "low") == "codex:gpt-6.3-astra"
    assert prep.make_entry_id("codex", "gpt-6.3-astra", "medium") == "codex:gpt-6.3-astra#medium"
    argv = prep.build_codex_argv(
        "/usr/bin/codex", astra.model, tmp_path / "schema.json", tmp_path / "out.json", effort=astra.effort
    )
    assert argv[argv.index("-m") + 1] == "gpt-6.3-astra"
    assert 'model_reasoning_effort="low"' in argv

    # Pruned models are absent from curated entries and defaults.
    for removed in (
        "openrouter:mistralai/mistral-small-3.2-24b-instruct",
        "openrouter:google/gemini-3.5-flash-lite",
        "openrouter:openrouter/free",
        "gemini:gemini-3.1-flash-lite",
        "gemini:gemini-3.5-flash-lite",
        "gemini:gemini-3.8-flash",
        "openai:gpt-4o-mini",
        "openai:gpt-4.1-mini",
    ):
        assert removed not in entries

    # Gemini 4 direct API entries start disabled by default; OpenCode free starts enabled.
    helium = entries["gemini:gemini-helium"]
    neon = entries["gemini:gemini-4-neon"]
    assert helium.enabled is False and helium.default_enabled is False
    assert neon.enabled is False and neon.default_enabled is False
    assert helium.note and neon.note
    assert prep.DEFAULT_MODELS["gemini"] == "gemini-helium"

    opencode_free = entries["opencode:opencode/deepseek-v4.1-flash-free"]
    assert opencode_free.enabled is True and opencode_free.default_enabled is True
    assert opencode_free.note
    assert prep.DEFAULT_MODELS["opencode"] == "opencode/deepseek-v4.1-flash-free"
    assert prep.prep_badge("opencode", opencode_free.model) == "ZDR"
    assert prep.prep_badge("opencode", "opencode/other-model") == ""

    # OpenRouter ~deepseek/deepseek-flash-latest resolves ZDR endpoints through alias_target.
    alias_model = "~deepseek/deepseek-flash-latest"
    target_model = "deepseek/deepseek-v4.1-flash-1214"

    def fake_get(url: str, headers: dict[str, str], timeout: float) -> dict[str, object]:
        if url.endswith("/models/~deepseek/deepseek-flash-latest/endpoints"):
            return {"data": {"id": alias_model, "endpoints": []}}
        if url.endswith("/models"):
            return {
                "data": [
                    {
                        "id": alias_model,
                        "alias_target": {"slug": target_model, "name": "DeepSeek V4.1 Flash 1214"},
                    }
                ]
            }
        if url.endswith(f"/models/{target_model}/endpoints"):
            return {
                "data": {
                    "endpoints": [
                        {
                            "tag": "modal/fast",
                            "provider_name": "Modal",
                            "pricing": {"prompt": "0.00000025", "completion": "0.000001"},
                            "latency_last_30m": {"p50": 320.0},
                            "throughput_last_30m": {"p50": 410.0},
                            "uptime_last_30m": 100.0,
                        }
                    ]
                }
            }
        if url.endswith("/endpoints/zdr"):
            return {"data": [{"model_id": target_model, "tag": "modal/fast"}]}
        raise AssertionError(f"unexpected URL: {url}")

    endpoints = prep.fetch_openrouter_endpoints(
        alias_model,
        api_key="test-key",
        fetcher=fake_get,
        write_cache=True,
        environ={"XDG_CACHE_HOME": str(tmp_path / "cache")},
    )
    assert len(endpoints) == 1
    assert endpoints[0].model == alias_model
    assert endpoints[0].tag == "modal/fast"
    assert endpoints[0].zdr is True

    pin = prep.PrepPin(
        tag="modal/fast",
        prompt_usd_per_mtok=0.25,
        completion_usd_per_mtok=1.0,
        discount=0.0,
        set_at="2026-12-20",
        state="active",
    )
    body = prep.build_openrouter_body("Hello.", alias_model, pin=pin)
    assert body["model"] == alias_model
    assert body["provider"] == {
        "zdr": True,
        "data_collection": "deny",
        "sort": "latency",
        "order": ["modal/fast"],
        "allow_fallbacks": True,
    }
    assert body["reasoning"] == {"enabled": False}
    assert body["usage"] == {"include": True}


@pytest.fixture
def opencode_cli(tmp_path, monkeypatch):
    executable = tmp_path / "opencode"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "prompt = sys.stdin.read()\n"
        "pathlib.Path(os.environ['FARI_TEST_OC_ARGS']).write_text(json.dumps(sys.argv[1:]))\n"
        "pathlib.Path(os.environ['FARI_TEST_OC_INPUT']).write_text(prompt)\n"
        "mode = os.environ.get('FARI_TEST_OC_MODE', 'jsonl')\n"
        "sid = os.environ.get('FARI_TEST_OC_SID', 'oc-sess-42')\n"
        "if mode == 'fail':\n"
        "    print(json.dumps({'type': 'step_start', 'sessionID': sid, 'part': {'type': 'step-start'}}))\n"
        "    print('private opencode diagnostic', file=sys.stderr)\n"
        "    sys.exit(5)\n"
        "if mode == 'error_event':\n"
        "    print(json.dumps({'type': 'error', 'sessionID': sid, 'error': {'message': 'quota reached'}}))\n"
        "    sys.exit(0)\n"
        "if mode == 'plain':\n"
        "    print('Plain fallback output.\\n', end='')\n"
        "    sys.exit(0)\n"
        "if mode == 'empty':\n"
        "    print(json.dumps({'type': 'step_start', 'sessionID': sid, 'part': {'type': 'step-start'}}))\n"
        "    print(json.dumps({'type': 'step_finish', 'sessionID': sid, 'part': {'type': 'step-finish'}}))\n"
        "    sys.exit(0)\n"
        "chunk = prompt.split('\\n\\n', 2)[-1]\n"
        "half = len(chunk) // 2\n"
        "print(json.dumps({'type': 'step_start', 'sessionID': sid, 'part': {'type': 'step-start'}}))\n"
        "print(json.dumps({'type': 'reasoning', 'sessionID': sid, 'part': {'type': 'reasoning', 'text': 'secret thought'}}))\n"
        "print(json.dumps({'type': 'text', 'sessionID': sid, 'part': {'type': 'text', 'text': chunk[:half]}}))\n"
        "print(json.dumps({'type': 'text', 'sessionID': sid, 'part': {'type': 'text', 'text': chunk[half:]}}))\n"
        "print(json.dumps({'type': 'step_finish', 'sessionID': sid, 'part': {'type': 'step-finish'}}))\n"
    )
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    arguments = tmp_path / "oc-args.json"
    source = tmp_path / "oc-input.txt"
    monkeypatch.setenv("FARI_TEST_OC_ARGS", str(arguments))
    monkeypatch.setenv("FARI_TEST_OC_INPUT", str(source))
    return arguments, source


def test_opencode_invocation_jsonl_parsing_and_error_modes(opencode_cli, monkeypatch):
    from datetime import date
    from fari import catalog, estimate, policy, pipeline, provenance

    arguments, source = opencode_cli
    assert prep.available("opencode") is True
    assert "opencode" in policy.SUBSCRIPTION_CLI_BACKENDS
    assert prep.backend_cost_basis("opencode") == "free"
    assert prep.estimate_prep_usd("opencode", 5000) == 0.0

    result = prep.prepare(SAMPLE, "opencode", "")
    assert result.accepted is True
    assert result.requested_backend == result.applied_backend == "opencode"
    assert result.model == "opencode/deepseek-v4.1-flash-free"
    assert result.text == prep.unwrap(SAMPLE)
    assert "secret thought" not in result.text
    assert result.session_ref == "oc-sess-42"

    command = json.loads(arguments.read_text())
    assert command == ["run", "-m", "opencode/deepseek-v4.1-flash-free", "--archived", "--format", "json"]
    assert "harbour" not in " ".join(command)
    prompt = source.read_text()
    assert prep.INSTRUCTION in prompt
    assert prep.unwrap(SAMPLE) in prompt

    monkeypatch.setenv("FARI_TEST_OC_MODE", "plain")
    plain = prep.prepare(SAMPLE, "opencode", "opencode/deepseek-v4.1-flash-free")
    assert plain.accepted is True
    assert plain.text == "Plain fallback output.\n"

    monkeypatch.setenv("FARI_TEST_OC_MODE", "error_event")
    erred = prep.prepare(SAMPLE, "opencode", "")
    assert erred.accepted is False
    assert erred.applied_backend == "deterministic"
    assert erred.session_ref == "oc-sess-42"
    assert "quota reached" in (erred.error or "")

    monkeypatch.setenv("FARI_TEST_OC_MODE", "empty")
    emptied = prep.prepare(SAMPLE, "opencode", "")
    assert emptied.accepted is False
    assert emptied.session_ref == "oc-sess-42"

    monkeypatch.setenv("FARI_TEST_OC_MODE", "fail")
    failed = prep.prepare(SAMPLE, "opencode", "")
    assert failed.accepted is False
    assert failed.session_ref == "oc-sess-42"
    assert "status 5" in (failed.error or "")
    assert "private opencode diagnostic" not in (failed.error or "")

    # Policy gates opencode under allow_subscription_cli like other CLI backends.
    with pytest.raises(policy.PolicyError, match="allow-subscription-prep"):
        policy.check_privacy(
            stage="prep",
            route_name="prep:opencode",
            claims=catalog.PrivacyClaims("none", "zero", observed_on=date.today()),
            policy=policy.PrivacyPolicy(zdr=True, allow_subscription_cli=False),
            is_subscription_cli=True,
        )

    # Cost basis in estimate and provenance stays "free" (not "subscription").
    local_spec = catalog.load_catalog()["local:kokoro"]
    assert (
        estimate._resolve_cost_basis(
            local_spec,
            synth_tier="local",
            prep_enabled=True,
            prep_backend="opencode",
            prep_tier="free",
        )
        == "free"
    )
    assert (
        provenance._resolve_cost_basis(
            local_spec,
            prep_enabled=True,
            prep_backend="opencode",
            synth_usd=0.0,
            prep_usd=0.0,
        )
        == "free"
    )

    # Pipeline privacy checks pass the selected model so non-default OpenCode models stay unknown.
    cfg_default = {
        "prep": {"enabled": True, "backend": "opencode", "model": "", "entry": ""},
        "prep_entries": {},
        "keys": {},
    }
    pol_default = pipeline._check_prep_policies(
        cfg_default,
        policy.PrivacyPolicy(zdr=True, allow_subscription_cli=True),
        "hello",
        date.today(),
    )
    assert pol_default["opencode"].declared_tier == "free"
    assert pol_default["opencode"].privacy_claims == {"training": "none", "retention": "zero"}

    cfg_custom = {
        "prep": {"enabled": True, "backend": "opencode", "model": "opencode/other-model", "entry": ""},
        "prep_entries": {},
        "keys": {},
    }
    pol_custom = pipeline._check_prep_policies(
        cfg_custom,
        policy.PrivacyPolicy(zdr=True, allow_subscription_cli=True),
        "hello",
        date.today(),
    )
    assert pol_custom["opencode"].privacy_claims == {"training": "unknown", "retention": "unknown"}


def test_openrouter_free_models_entry_ids_zdr_payloads_and_endpoints(tmp_path, monkeypatch):
    # Double-colon :free model ids and #effort suffixes round-trip cleanly.
    assert prep.parse_entry_id("openrouter:z-ai/glm-5.3:free") == (
        "openrouter",
        "z-ai/glm-5.3:free",
        None,
    )
    assert prep.parse_entry_id("openrouter:google/gemma-4-26b-a4b-it:free") == (
        "openrouter",
        "google/gemma-4-26b-a4b-it:free",
        None,
    )
    assert prep.parse_entry_id("openrouter:openrouter/free") == (
        "openrouter",
        "openrouter/free",
        None,
    )
    assert prep.parse_entry_id("openrouter:z-ai/glm-5.3:free#medium") == (
        "openrouter",
        "z-ai/glm-5.3:free",
        "medium",
    )
    assert prep.is_openrouter_free_model("z-ai/glm-5.3:free") is True
    assert prep.is_openrouter_free_model("openrouter/free") is True
    assert prep.is_openrouter_free_model("deepseek/deepseek-v4.1-flash-1214") is False

    # ZDR on keeps zdr=true and data_collection=deny; off relaxes retention and optionally training.
    body_zdr = prep.build_openrouter_body("hi", "z-ai/glm-5.3:free", zdr=True, allow_training=False)
    assert body_zdr["provider"] == {"zdr": True, "data_collection": "deny", "sort": "latency"}

    body_no_zdr = prep.build_openrouter_body("hi", "z-ai/glm-5.3:free", zdr=False, allow_training=False)
    assert body_no_zdr["provider"] == {"data_collection": "deny", "sort": "latency"}

    body_opt_in = prep.build_openrouter_body(
        "hi", "google/gemma-4-26b-a4b-it:free", zdr=False, allow_training=True
    )
    assert body_opt_in["provider"] == {"sort": "latency"}

    # Actionable error on 404 / data policy mismatch for non-ZDR :free models.
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")

    def fail_data_policy(url, body, headers, timeout):
        raise ValueError("request failed (404): No endpoints found matching your data policy")

    monkeypatch.setattr(prep, "_post", fail_data_policy)
    with pytest.raises(ValueError, match="--no-zdr"):
        prep.openrouter("hi", "google/gemma-4-26b-a4b-it:free", 10.0, zdr=True)
    with pytest.raises(ValueError, match="--allow-training"):
        prep.openrouter("hi", "google/gemma-4-26b-a4b-it:free", 10.0, zdr=False, allow_training=False)

    def fail_plain_404(url, body, headers, timeout):
        raise ValueError("request failed (404): Model not found")

    monkeypatch.setattr(prep, "_post", fail_plain_404)
    with pytest.raises(ValueError, match="Model not found") as exc_plain:
        prep.openrouter("hi", "acme/nonexistent-paid", 10.0, zdr=True)
    assert "--no-zdr" not in str(exc_plain.value)

    # prepare() forwards zdr and allow_training into openrouter().
    captured_bodies: list[dict[str, object]] = []

    def capture_post(url, body, headers, timeout):
        captured_bodies.append(body)
        return {"choices": [{"message": {"content": json.dumps({"text": "ok\n"})}}]}

    monkeypatch.setattr(prep, "_post", capture_post)
    res = prep.prepare(
        SAMPLE,
        "openrouter",
        "google/gemma-4-26b-a4b-it:free",
        zdr=False,
        allow_training=True,
    )
    assert res.accepted is True
    assert captured_bodies[-1]["provider"] == {"sort": "latency"}

    # fetch_openrouter_endpoints URL-encodes :free cleanly and caches under safe filename.
    seen_urls: list[str] = []

    def fake_get(url: str, headers: dict[str, str], timeout: float) -> dict[str, object]:
        seen_urls.append(url)
        if url.endswith("/models/z-ai/glm-5.3%3Afree/endpoints"):
            return {
                "data": {
                    "endpoints": [
                        {
                            "tag": "z-ai/free",
                            "provider_name": "Z.AI",
                            "pricing": {"prompt": "0", "completion": "0"},
                            "latency_last_30m": {"p50": 500.0},
                            "throughput_last_30m": {"p50": 80.0},
                        }
                    ]
                }
            }
        if url.endswith("/endpoints/zdr"):
            return {"data": [{"model_id": "z-ai/glm-5.3:free", "tag": "z-ai/free"}]}
        raise AssertionError(f"unexpected URL: {url}")

    endpoints = prep.fetch_openrouter_endpoints(
        "z-ai/glm-5.3:free",
        api_key="or-key",
        fetcher=fake_get,
        write_cache=True,
        environ={"XDG_CACHE_HOME": str(tmp_path / "cache")},
    )
    assert any(u.endswith("/models/z-ai/glm-5.3%3Afree/endpoints") for u in seen_urls)
    assert len(endpoints) == 1
    assert endpoints[0].model == "z-ai/glm-5.3:free"
    assert endpoints[0].tag == "z-ai/free"
    assert prep.endpoints_cache_path(
        "z-ai/glm-5.3:free", environ={"XDG_CACHE_HOME": str(tmp_path / "cache")}
    ).is_file()
