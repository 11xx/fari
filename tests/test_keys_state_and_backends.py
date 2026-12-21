"""Unit tests for runtime key state (keys.json), secret backends, fari keys CLI,
5-provider non-decrypting snapshots, doctor advisories, and usage receipt attribution."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from fari import api, batch, cli, credentials, jobs, pipeline, playback, usage


def _write_exec(bin_dir: Path, name: str, body: str) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / name
    script.write_text(body, encoding="utf-8")
    script.chmod(0o755)
    return script


def _write_stub_secret_tool(bin_dir: Path, state_file: Path, *, fail_store: bool = False) -> Path:
    """Create a stateful secret-tool stub that stores secrets in a JSON file and logs argv."""
    body = f"""#!{sys.executable}
import json, pathlib, sys

state_path = pathlib.Path({str(state_file)!r})
data = json.loads(state_path.read_text()) if state_path.exists() else {{"entries": {{}}, "calls": []}}
args = sys.argv[1:]
data["calls"].append(args)
cmd = args[0] if args else ""

def parse_attrs(tokens):
    attrs = {{}}
    i = 0
    while i < len(tokens):
        if tokens[i] == "--label" and i + 1 < len(tokens):
            i += 2
            continue
        if tokens[i].startswith("--"):
            i += 1
            continue
        if i + 1 < len(tokens):
            attrs[tokens[i]] = tokens[i + 1]
            i += 2
        else:
            i += 1
    return attrs

if cmd == "store":
    secret = sys.stdin.read()
    attrs = parse_attrs(args[1:])
    if {fail_store!r}:
        state_path.write_text(json.dumps(data))
        sys.stderr.write(f"store failed for {{secret}}\\n")
        sys.exit(2)
    prov = attrs.get("provider", "")
    data["entries"][prov] = secret
    state_path.write_text(json.dumps(data))
    sys.exit(0)
if cmd == "lookup":
    attrs = parse_attrs(args[1:])
    prov = attrs.get("provider", "")
    state_path.write_text(json.dumps(data))
    if prov not in data["entries"]:
        sys.stderr.write("not found\\n")
        sys.exit(1)
    sys.stdout.write(data["entries"][prov] + "\\n")
    sys.exit(0)
if cmd == "clear":
    attrs = parse_attrs(args[1:])
    prov = attrs.get("provider", "")
    data["entries"].pop(prov, None)
    state_path.write_text(json.dumps(data))
    sys.exit(0)
if cmd == "search":
    state_path.write_text(json.dumps(data))
    for prov, secret in sorted(data["entries"].items()):
        sys.stdout.write(f"[/org/freedesktop/secrets/collection/login/{{prov}}]\\n")
        sys.stdout.write(f"label = fari {{prov}} API key\\n")
        sys.stdout.write(f"secret = {{secret}}\\n")
        sys.stdout.write("attribute.application = fari\\n")
        sys.stdout.write(f"attribute.provider = {{prov}}\\n")
    sys.exit(0)
state_path.write_text(json.dumps(data))
sys.exit(1)
"""
    return _write_exec(bin_dir, "secret-tool", body)


def _write_stub_pass(bin_dir: Path, secrets_map: dict[str, str], log_file: Path | None = None) -> Path:
    log_path = repr(str(log_file)) if log_file is not None else "None"
    body = f"""#!{sys.executable}
import json, pathlib, sys
log_p = {log_path}
if log_p:
    p = pathlib.Path(log_p)
    calls = json.loads(p.read_text()) if p.exists() else []
    calls.append(sys.argv[1:])
    p.write_text(json.dumps(calls))
mapping = {secrets_map!r}
if len(sys.argv) >= 3 and sys.argv[1] == "show":
    entry = sys.argv[2]
    if entry in mapping:
        sys.stdout.write(mapping[entry] + "\\n")
        sys.exit(0)
sys.stderr.write("not in password store\\n")
sys.exit(1)
"""
    return _write_exec(bin_dir, "pass", body)


def _write_stub_rbw(
    bin_dir: Path,
    *,
    unlocked: bool,
    entries: list[tuple[str, str, str]],
    secrets_map: dict[str, str],
    log_file: Path | None = None,
) -> Path:
    log_path = repr(str(log_file)) if log_file is not None else "None"
    body = f"""#!{sys.executable}
import json, pathlib, sys
log_p = {log_path}
if log_p:
    p = pathlib.Path(log_p)
    calls = json.loads(p.read_text()) if p.exists() else []
    calls.append(sys.argv[1:])
    p.write_text(json.dumps(calls))
args = sys.argv[1:]
if args == ["unlocked"]:
    sys.exit(0 if {unlocked!r} else 1)
if args == ["list", "--fields", "id,name,folder"]:
    if not {unlocked!r}:
        sys.stderr.write("vault is locked\\n")
        sys.exit(1)
    for eid, name, folder in {entries!r}:
        sys.stdout.write(f"{{eid}}\\t{{name}}\\t{{folder}}\\n")
    sys.exit(0)
if len(args) == 2 and args[0] == "get":
    if not {unlocked!r}:
        sys.stderr.write("vault is locked\\n")
        sys.exit(1)
    val = {secrets_map!r}.get(args[1])
    if val is None:
        sys.stderr.write("entry not found\\n")
        sys.exit(1)
    sys.stdout.write(val + "\\n")
    sys.exit(0)
sys.exit(1)
"""
    return _write_exec(bin_dir, "rbw", body)


def test_keys_state_file_permissions_schema_and_safety(tmp_path, monkeypatch):
    state_file = tmp_path / "custom" / "keys.json"
    monkeypatch.setenv("FARI_KEYS_STATE", str(state_file))
    assert credentials.keys_state_path() == state_file

    fp = credentials.fingerprint("gm-secret-alpha")
    saved = credentials.set_key_state_entry(
        "gemini",
        secret="keyring:gemini",
        tier="paid",
        key_fingerprint=fp,
        capabilities=["tts"],
        known_balance_usd=4.5,
    )
    assert saved["secret"] == "keyring:gemini"
    assert saved["tier"] == "paid"
    assert saved["key_fingerprint"] == fp
    assert saved["capabilities"] == ["tts"]
    assert saved["known_balance_usd"] == 4.5
    assert "updated_at" in saved

    mode = stat.S_IMODE(state_file.stat().st_mode)
    assert mode == 0o600
    assert stat.S_IMODE(state_file.parent.stat().st_mode) == 0o700
    payload = json.loads(state_file.read_text(encoding="utf-8"))
    assert payload["schema"] == credentials.KEYS_STATE_SCHEMA

    # Reject raw secrets without echoing them.
    with pytest.raises(ValueError, match="keyring:<name>") as exc_info:
        credentials.set_key_state_entry("gemini", secret="sk_raw_never_persist_999")
    assert "sk_raw_never_persist_999" not in str(exc_info.value)

    with pytest.raises(ValueError, match="invalid key tier"):
        credentials.set_key_state_entry("gemini", tier="enterprise")

    with pytest.raises(ValueError, match="sha256"):
        credentials.set_key_state_entry("gemini", key_fingerprint="not-a-hash")

    # Alias cleanup consolidates host key under canonical provider name.
    credentials.set_key_state_entry(
        "api.groq.com",
        secret="pass:api/groq-old",
        tier="free",
    )
    credentials.set_key_state_entry(
        "groq",
        secret="pass:api/groq-new",
        aliases_to_remove=("api.groq.com",),
    )
    state = credentials.read_keys_state()
    assert "api.groq.com" not in state
    assert state["groq"]["secret"] == "pass:api/groq-new"
    assert state["groq"]["tier"] == "free"

    # Fresh entry without explicit tier defaults to unknown.
    credentials.set_key_state_entry("openai", secret="pass:api/openai")
    assert credentials.read_keys_state()["openai"]["tier"] == "unknown"

    # Corrupt file degrades gracefully.
    state_file.write_text("{bad json", encoding="utf-8")
    assert credentials.read_keys_state() == {}


def test_resolution_priority_and_tier_pin_precedence(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    keyring_state = tmp_path / "keyring-state.json"
    _write_stub_secret_tool(bin_dir, keyring_state)
    _write_stub_pass(bin_dir, {"api/gemini": "pass-secret-gem"})
    path_env = f"{bin_dir}:{os.environ.get('PATH', '')}"

    authinfo = tmp_path / "authinfo"
    authinfo.write_text(
        "machine generativelanguage.googleapis.com login apikey password authinfo-secret-gem\n",
        encoding="utf-8",
    )
    state_file = tmp_path / "keys.json"
    env_base = {
        "PATH": path_env,
        "FARI_KEYS_STATE": str(state_file),
        "AUTHINFO": str(authinfo),
    }

    # Seed keyring entry.
    credentials.keyring_store("gemini", "keyring-secret-gem", environ=env_base)

    # 4. authinfo fallback when nothing else exists.
    cred4 = credentials.resolve_credential(
        "gemini",
        auth_host="generativelanguage.googleapis.com",
        env_vars=("GEMINI_API_KEY",),
        keys_config={},
        environ=env_base,
    )
    assert cred4.source == "authinfo:generativelanguage.googleapis.com"
    assert cred4.secret == "authinfo-secret-gem"

    # 3. config.toml [keys.*] beats authinfo.
    cfg_keys = {
        "gemini": {
            "secret": "pass:api/gemini",
            "tier": "paid",
            "key_fingerprint": credentials.fingerprint("pass-secret-gem"),
        }
    }
    cred3 = credentials.resolve_credential(
        "gemini",
        auth_host="generativelanguage.googleapis.com",
        env_vars=("GEMINI_API_KEY",),
        keys_config=cfg_keys,
        environ=env_base,
    )
    assert cred3.source == "pass:api/gemini"
    assert cred3.declared_tier == "paid"

    # 2. keys.json beats config.toml and does NOT borrow config.toml's fingerprint for paid tier.
    credentials.set_key_state_entry(
        "gemini",
        secret="keyring:gemini",
        tier="paid",
        path=state_file,
    )
    cred2_unpinned = credentials.resolve_credential(
        "gemini",
        auth_host="generativelanguage.googleapis.com",
        env_vars=("GEMINI_API_KEY",),
        keys_config=cfg_keys,
        environ=env_base,
    )
    assert cred2_unpinned.source == "keyring:gemini"
    assert cred2_unpinned.declared_tier == "unknown"
    assert cred2_unpinned.tier_warning is not None
    assert "keys.json" in cred2_unpinned.tier_warning

    credentials.set_key_state_entry(
        "gemini",
        secret="keyring:gemini",
        tier="paid",
        key_fingerprint=credentials.fingerprint("keyring-secret-gem"),
        path=state_file,
    )
    cred2 = credentials.resolve_credential(
        "gemini",
        auth_host="generativelanguage.googleapis.com",
        env_vars=("GEMINI_API_KEY",),
        keys_config=cfg_keys,
        environ=env_base,
    )
    assert cred2.source == "keyring:gemini"
    assert cred2.declared_tier == "paid"
    assert cred2.tier_warning is None

    # 1. env var beats everything, and triggers pin mismatch warning against keys.json.
    cred1 = credentials.resolve_credential(
        "gemini",
        auth_host="generativelanguage.googleapis.com",
        env_vars=("GEMINI_API_KEY",),
        keys_config=cfg_keys,
        environ={**env_base, "GEMINI_API_KEY": "env-secret-gem"},
    )
    assert cred1.source == "env:GEMINI_API_KEY"
    assert cred1.secret == "env-secret-gem"
    assert cred1.declared_tier == "unknown"
    assert cred1.tier_warning is not None
    assert "mismatch" in cred1.tier_warning


def test_secret_backends_keyring_pass_and_rbw(tmp_path):
    bin_dir = tmp_path / "bin"
    kr_state = tmp_path / "kr.json"
    _write_stub_secret_tool(bin_dir, kr_state)
    secret = "sk-keyring-ultra-secret-value"
    env = {"PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}

    credentials.keyring_store("openai", secret, environ=env)
    credentials.keyring_store("gemini", "gm-other-secret", environ=env)
    state_dump = json.loads(kr_state.read_text(encoding="utf-8"))
    # Secret must never be placed on argv.
    assert not any(secret in arg for call in state_dump["calls"] for arg in call)
    assert credentials.keyring_credential("openai", environ=env) == secret
    listed = credentials.keyring_list(environ=env)
    assert listed == ["gemini", "openai"]
    assert secret not in json.dumps(listed)
    assert credentials.keyring_clear("openai", environ=env) is True
    with pytest.raises(credentials.MissingCredentialError):
        credentials.keyring_credential("openai", environ=env)

    # Failed keyring_store redacts secret echoed in stderr.
    fail_bin = tmp_path / "fail-bin"
    _write_stub_secret_tool(fail_bin, tmp_path / "kr-fail.json", fail_store=True)
    with pytest.raises(credentials.MissingCredentialError) as exc_info:
        credentials.keyring_store(
            "openai",
            secret,
            environ={"PATH": str(fail_bin)},
        )
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    # pass_list_entries skips hidden dirs/files and strips .gpg without calling pass/gpg.
    store = tmp_path / "pwstore"
    (store / ".git").mkdir(parents=True)
    (store / ".git" / "ignored.gpg").write_bytes(b"fake")
    (store / ".hidden.gpg").write_bytes(b"fake")
    (store / "api").mkdir(parents=True)
    (store / "api" / "openrouter.gpg").write_bytes(b"fake")
    (store / "api" / "gemini.gpg").write_bytes(b"fake")
    (store / "top.gpg").write_bytes(b"fake")
    (store / "notes.txt").write_text("not gpg", encoding="utf-8")
    assert credentials.pass_list_entries(store) == [
        "api/gemini",
        "api/openrouter",
        "top",
    ]
    assert credentials.pass_list_entries(tmp_path / "absent-store") == []

    # rbw absent.
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    assert credentials.rbw_status(environ={"PATH": str(empty_bin)}) == "absent"
    assert credentials.rbw_list_entries(environ={"PATH": str(empty_bin)}) == ("absent", [])

    # rbw locked: never invokes rbw get and raises crisp message.
    locked_bin = tmp_path / "rbw-locked"
    locked_log = tmp_path / "rbw-locked-calls.json"
    _write_stub_rbw(
        locked_bin,
        unlocked=False,
        entries=[("id-1", "OpenRouter", "AI")],
        secrets_map={"id-1": "sk-or-rbw-secret"},
        log_file=locked_log,
    )
    locked_env = {"PATH": str(locked_bin)}
    assert credentials.rbw_status(environ=locked_env) == "locked"
    assert credentials.rbw_list_entries(environ=locked_env) == ("locked", [])
    with pytest.raises(credentials.MissingCredentialError, match="locked.*rbw unlock"):
        credentials.rbw_credential("id-1", environ=locked_env)
    locked_calls = json.loads(locked_log.read_text(encoding="utf-8"))
    assert all(call[0] != "get" for call in locked_calls)

    # rbw unlocked: lists id/name/folder cleanly and fetches secret on demand.
    unlocked_bin = tmp_path / "rbw-unlocked"
    _write_stub_rbw(
        unlocked_bin,
        unlocked=True,
        entries=[
            ("id-2", "Groq", "Z-Folder"),
            ("id-1", "OpenRouter", "A-Folder"),
        ],
        secrets_map={"id-1": "sk-or-rbw-secret"},
    )
    unlocked_env = {"PATH": str(unlocked_bin)}
    status, rbw_entries = credentials.rbw_list_entries(environ=unlocked_env)
    assert status == "unlocked"
    assert rbw_entries == [
        {"id": "id-1", "name": "OpenRouter", "folder": "A-Folder"},
        {"id": "id-2", "name": "Groq", "folder": "Z-Folder"},
    ]
    assert "sk-or-rbw-secret" not in json.dumps(rbw_entries)
    assert credentials.rbw_credential("id-1", environ=unlocked_env) == "sk-or-rbw-secret"


def test_fari_keys_cli_end_to_end_never_mutates_config_or_leaks_secrets(
    tmp_path, monkeypatch, capsys
):
    bin_dir = tmp_path / "bin"
    kr_state = tmp_path / "kr.json"
    pass_log = tmp_path / "pass-calls.json"
    _write_stub_secret_tool(bin_dir, kr_state)
    _write_stub_pass(
        bin_dir,
        {"api/openai": "sk-openai-pass-secret-777", "api/gemini": "gm-pass-secret-888"},
        log_file=pass_log,
    )
    _write_stub_rbw(
        bin_dir,
        unlocked=True,
        entries=[("or-id", "OpenRouter", "API")],
        secrets_map={"or-id": "sk-or-rbw-secret-999"},
    )
    pw_store = tmp_path / "pwstore"
    (pw_store / "api").mkdir(parents=True)
    (pw_store / "api" / "openai.gpg").write_bytes(b"fake")
    (pw_store / "api" / "gemini.gpg").write_bytes(b"fake")

    cfg_path = tmp_path / "config.toml"
    original_cfg = '[speech]\nroute = "local:kokoro"\n'
    cfg_path.write_text(original_cfg, encoding="utf-8")
    state_file = tmp_path / "keys.json"

    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
    monkeypatch.setenv("PASSWORD_STORE_DIR", str(pw_store))
    monkeypatch.setenv("FARI_KEYS_STATE", str(state_file))
    for var in (
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "GROQ_API_KEY",
        "ELEVENLABS_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = api.default_config()
    parser = cli.build_parser(cfg_path, cfg)

    def run_cli(argv: list[str]) -> dict:
        args = parser.parse_args(argv)
        args.config_path = cfg_path
        rc = cli.keys_cmd(args, cfg)
        assert rc == 0
        raw = capsys.readouterr().out
        return json.loads(raw)

    # 1. Store into keyring via --stdin with --tier paid (auto-pins fingerprint).
    gem_secret_1 = "gm-keyring-secret-first-111"
    monkeypatch.setattr(sys, "stdin", __import__("io").StringIO(gem_secret_1 + "\n"))
    res = run_cli(["keys", "set", "gemini", "--keyring", "--stdin", "--tier", "paid", "--json"])
    assert res["ok"] is True
    assert res["result"]["provider"] == "gemini"
    assert res["result"]["source"] == "keyring:gemini"
    assert res["result"]["tier"] == "paid"
    assert res["result"]["fingerprint_short"] == credentials.fingerprint_short(
        credentials.fingerprint(gem_secret_1)
    )
    assert gem_secret_1 not in json.dumps(res)
    assert gem_secret_1 not in state_file.read_text(encoding="utf-8")
    assert cfg_path.read_text(encoding="utf-8") == original_cfg

    # 2. Replacing the keyring secret without --tier defaults Gemini to paid pinned to the new key.
    gem_secret_2 = "gm-keyring-secret-second-222"
    monkeypatch.setattr(sys, "stdin", __import__("io").StringIO(gem_secret_2 + "\n"))
    res_rot = run_cli(["keys", "set", "gemini", "--keyring", "--stdin", "--json"])
    assert res_rot["result"]["tier"] == "paid"
    assert res_rot["result"]["fingerprint_short"] == credentials.fingerprint_short(
        credentials.fingerprint(gem_secret_2)
    )
    assert credentials.read_keys_state()["gemini"]["key_fingerprint"] == credentials.fingerprint(
        gem_secret_2
    )

    # 3. fari keys tier re-pins paid to the rotated key.
    res_tier = run_cli(["keys", "tier", "gemini", "paid", "--json"])
    assert res_tier["result"]["pinned"] is True
    assert res_tier["result"]["tier"] == "paid"
    assert res_tier["result"]["fingerprint_short"] == res_rot["result"]["fingerprint_short"]

    # 4. Bind via --pass and --rbw; auth-host alias resolves to canonical provider.
    res_pass = run_cli(["keys", "set", "openai", "--pass", "api/openai", "--json"])
    assert res_pass["result"]["source"] == "pass:api/openai"
    assert "sk-openai-pass-secret-777" not in json.dumps(res_pass)

    res_rbw = run_cli(["keys", "set", "openrouter.ai", "--rbw", "or-id", "--json"])
    assert res_rbw["result"]["provider"] == "openrouter"
    assert res_rbw["result"]["source"] == "rbw:or-id"

    # 5. fari keys list --json must NOT invoke pass show or decrypt anything!
    calls_before_list = len(json.loads(pass_log.read_text(encoding="utf-8")))
    res_list = run_cli(["keys", "list", "--json"])
    calls_after_list = len(json.loads(pass_log.read_text(encoding="utf-8")))
    assert calls_after_list == calls_before_list
    items = res_list["result"]["keys"]
    assert [i["provider"] for i in items] == [
        "openrouter",
        "gemini",
        "openai",
        "groq",
        "elevenlabs",
    ]
    list_blob = json.dumps(res_list)
    for leak in (
        gem_secret_1,
        gem_secret_2,
        "sk-openai-pass-secret-777",
        "sk-or-rbw-secret-999",
        credentials.fingerprint(gem_secret_2),
    ):
        assert leak not in list_blob

    # 6. fari keys browse returns safe names/IDs only.
    b_pass = run_cli(["keys", "browse", "pass", "--json"])
    assert b_pass["result"]["status"] == "available"
    assert b_pass["result"]["entries"] == ["api/gemini", "api/openai"]

    b_rbw = run_cli(["keys", "browse", "rbw", "--json"])
    assert b_rbw["result"]["status"] == "unlocked"
    assert b_rbw["result"]["entries"] == [{"id": "or-id", "name": "OpenRouter", "folder": "API"}]

    b_kr = run_cli(["keys", "browse", "keyring", "--json"])
    assert b_kr["result"]["status"] == "available"
    assert b_kr["result"]["entries"] == ["gemini"]
    assert gem_secret_2 not in json.dumps(b_kr)

    # 7. fari keys test actively resolves without printing the secret.
    res_test = run_cli(["keys", "test", "gemini", "--json"])
    assert res_test["result"]["ok"] is True
    assert res_test["result"]["source"] == "keyring:gemini"
    assert res_test["result"]["tier"] == "paid"
    assert gem_secret_2 not in json.dumps(res_test)

    # 8. fari keys unset --delete-keyring removes pointer and keyring secret.
    res_unset = run_cli(["keys", "unset", "gemini", "--delete-keyring", "--json"])
    assert res_unset["result"]["removed"] is True
    assert res_unset["result"]["keyring_deleted"] is True
    assert "gemini" not in credentials.read_keys_state()
    assert credentials.keyring_list() == []

    # 9. --stdin with --pass is rejected.
    with pytest.raises(ValueError, match="--stdin"):
        args_bad = parser.parse_args(["keys", "set", "groq", "--pass", "api/groq", "--stdin"])
        args_bad.config_path = cfg_path
        cli.keys_cmd(args_bad, cfg)

    # config.toml was never mutated.
    assert cfg_path.read_text(encoding="utf-8") == original_cfg


def test_snapshot_keys_and_build_ui_snapshot_are_passive_and_five_providers(tmp_path, monkeypatch):
    trap_bin = tmp_path / "trap-bin"
    marker = tmp_path / "decrypt-called"
    for tool in ("pass", "rbw", "secret-tool"):
        _write_exec(
            trap_bin,
            tool,
            f"#!{sys.executable}\n"
            f"import pathlib, sys\n"
            f"pathlib.Path({str(marker)!r}).write_text({tool!r})\n"
            f"sys.exit(99)\n",
        )
    monkeypatch.setenv("PATH", f"{trap_bin}:{os.environ.get('PATH', '')}")
    for var in (
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "GROQ_API_KEY",
        "ELEVENLABS_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    state_file = tmp_path / "keys.json"
    monkeypatch.setenv("FARI_KEYS_STATE", str(state_file))
    gem_fp = credentials.fingerprint("gm-fake-never-decrypted")
    credentials.set_key_state_entry(
        "gemini",
        secret="pass:api/gemini",
        tier="paid",
        key_fingerprint=gem_fp,
        path=state_file,
    )
    cfg = api.default_config()
    cfg["keys"] = {"custom.example.com": {"secret": "rbw:custom-1", "tier": "free"}}

    snap = playback.build_ui_snapshot(cfg)
    assert not marker.exists(), "passive UI snapshot must never invoke pass/rbw/secret-tool"

    providers = [k["provider"] for k in snap["keys"]]
    assert providers[:5] == ["openrouter", "gemini", "openai", "groq", "elevenlabs"]
    assert "custom.example.com" in providers

    gem = next(k for k in snap["keys"] if k["provider"] == "gemini")
    assert gem["configured"] is True
    assert gem["source"] == "pass:api/gemini"
    assert gem["source_kind"] == "pass"
    assert gem["fingerprint_short"] == gem_fp[len("sha256:") :][:8]
    assert gem["tier"] == "paid"
    assert gem_fp not in json.dumps(snap)

    # Passive prep_entries / prep_items reflect keys.json without decrypting.
    gem_entry = next(e for e in snap["prep_entries"] if e["backend"] == "gemini")
    assert gem_entry["available"] is True
    groq_entry = next(e for e in snap["prep_entries"] if e["backend"] == "groq")
    assert groq_entry["available"] is False


def test_doctor_emits_gentle_authinfo_migration_notice(tmp_path, monkeypatch, capsys):
    authinfo = tmp_path / "authinfo"
    authinfo.write_text("machine api.groq.com login apikey password legacy-groq-key\n", encoding="utf-8")
    monkeypatch.setenv("AUTHINFO", str(authinfo))
    monkeypatch.setenv("FARI_KEYS_STATE", str(tmp_path / "keys.json"))
    for var in (
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "GROQ_API_KEY",
        "ELEVENLABS_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = api.default_config()
    cfg["speech"]["play"] = False
    cfg_path = tmp_path / "config.toml"
    parser = cli.build_parser(cfg_path, cfg)
    args = parser.parse_args(["doctor"])
    args.config_path = cfg_path
    monkeypatch.setattr(cli.synth, "interpreter", lambda _: "/usr/bin/python3")
    monkeypatch.setattr(cli.runtime, "inspect", lambda *a, **k: {"python": "3.12"})

    rc = cli.doctor(args, cfg)
    out = capsys.readouterr().out
    assert rc == 0
    assert "key api.groq.com:" in out
    assert "source=authinfo:api.groq.com" in out
    assert "fari keys set groq --keyring" in out
    assert "legacy-groq-key" not in out


def test_batch_and_prep_receipts_stamp_credential_source_and_fingerprint(tmp_path, monkeypatch):
    ledger = tmp_path / "usage.jsonl"
    monkeypatch.setattr(usage, "ledger_path", lambda: ledger)

    # Batch receipt preserves credential_source through JobRecord roundtrip.
    job = jobs.JobRecord(
        job_id="batch-1",
        run_path=str(tmp_path),
        route="gemini:gemini-2.5-flash-preview-tts",
        model="gemini-2.5-flash-preview-tts",
        voice="Kore",
        style="",
        sample_rate=24000,
        policy_satisfied="zdr",
        declared_tier="paid",
        key_fingerprint="sha256:0123456789abcdef",
        credential_source="keyring:gemini",
    )
    roundtripped = jobs.JobRecord.from_dict(job.to_dict())
    assert roundtripped.credential_source == "keyring:gemini"
    batch._settle_batch_receipt(roundtripped, outcome="complete", keep_logs=True)

    # Legacy job JSON lacking credential_source remains readable.
    legacy_dict = job.to_dict()
    legacy_dict.pop("credential_source", None)
    assert jobs.JobRecord.from_dict(legacy_dict).credential_source is None

    # Cloud prep receipt stamps both key_fingerprint and credential_source.
    from fari import prep

    fake_secret = "sk-openrouter-receipt-secret"
    fake_fp = credentials.fingerprint(fake_secret)
    prep_result = prep.Preparation(
        text="hello",
        accepted=True,
        requested_backend="openrouter",
        applied_backend="openrouter",
        model="deepseek/deepseek-v4.1-flash-1214",
        usage_units={"input_chars": 5, "output_chars": 5},
    )
    policy_entry = pipeline._PrepBackendPolicy(
        backend="openrouter",
        policy_label="zdr",
        declared_tier="paid",
        key_fingerprint=fake_fp,
        api_key=fake_secret,
        privacy_claims={"training": "none", "retention": "zero"},
        credential_source="pass:api/openrouter",
    )
    notices: list[str] = []
    pipeline._record_prep_receipts(
        [prep_result],
        run_id="run-1",
        ephemeral=False,
        outcome="complete",
        notices=notices,
        prep_policies={"openrouter": policy_entry},
        keep_logs=True,
    )

    entries = usage.read_all(ledger)
    assert len(entries) == 2
    assert entries[0]["credential_source"] == "keyring:gemini"
    assert entries[0]["key_fingerprint"] == "sha256:0123456789abcdef"
    assert entries[1]["stage"] == "prep"
    assert entries[1]["credential_source"] == "pass:api/openrouter"
    assert entries[1]["key_fingerprint"] == fake_fp
    assert fake_secret not in ledger.read_text(encoding="utf-8")


def test_provider_tier_metadata_and_snapshot_keys_fields(tmp_path, monkeypatch):
    assert credentials.PROVIDER_AVAILABLE_TIERS == {
        "gemini": ("free", "paid"),
        "elevenlabs": ("free", "paid"),
        "openrouter": (),
        "openai": (),
        "groq": (),
    }
    assert credentials.provider_available_tiers("gemini") == ("free", "paid")
    assert credentials.provider_available_tiers("ELEVENLABS") == ("free", "paid")
    assert credentials.provider_available_tiers("openrouter") == ()
    assert credentials.provider_available_tiers("openai") == ()
    assert credentials.provider_available_tiers("groq") == ()
    assert credentials.provider_available_tiers("custom.example.com") == ()

    assert credentials.provider_tier_applicable("gemini") is True
    assert credentials.provider_tier_applicable("elevenlabs") is True
    assert credentials.provider_tier_applicable("openrouter") is False
    assert credentials.provider_tier_applicable("openai") is False
    assert credentials.provider_tier_applicable("groq") is False

    monkeypatch.setenv("FARI_KEYS_STATE", str(tmp_path / "keys.json"))
    cfg = api.default_config()
    cfg["keys"] = {"custom.example.com": {"tier": "free"}}
    snaps = {item["provider"]: item for item in credentials.snapshot_keys(cfg)}
    for prov in ("gemini", "elevenlabs"):
        assert snaps[prov]["tier_applicable"] is True
        assert snaps[prov]["available_tiers"] == ["free", "paid"]
    for prov in ("openrouter", "openai", "groq", "custom.example.com"):
        assert snaps[prov]["tier_applicable"] is False
        assert snaps[prov]["available_tiers"] == []


def test_keys_set_smart_defaults_and_elevenlabs_autodetect(tmp_path, monkeypatch, capsys):
    bin_dir = tmp_path / "bin"
    kr_state = tmp_path / "kr.json"
    _write_stub_secret_tool(bin_dir, kr_state)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
    state_file = tmp_path / "keys.json"
    monkeypatch.setenv("FARI_KEYS_STATE", str(state_file))
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("", encoding="utf-8")
    cfg = api.default_config()
    parser = cli.build_parser(cfg_path, cfg)

    def run_set(argv: list[str], secret: str) -> dict:
        monkeypatch.setattr(sys, "stdin", __import__("io").StringIO(secret + "\n"))
        args = parser.parse_args(argv)
        args.config_path = cfg_path
        rc = cli.keys_cmd(args, cfg)
        assert rc == 0
        return json.loads(capsys.readouterr().out)["result"]

    # OpenRouter, OpenAI, and Groq default to unknown (no tier step needed).
    for prov, sec in (
        ("openrouter", "sk-or-smart-1"),
        ("openai", "sk-oa-smart-1"),
        ("groq", "gsk-smart-1"),
    ):
        res = run_set(["keys", "set", prov, "--keyring", "--stdin", "--json"], sec)
        assert res["tier"] == "unknown"

    # Gemini defaults to paid pinned, respects --tier free, and preserves explicit matching-fp tier.
    gem_sec = "gm-smart-1"
    res_gm = run_set(["keys", "set", "gemini", "--keyring", "--stdin", "--json"], gem_sec)
    assert res_gm["tier"] == "paid"
    assert credentials.read_keys_state()["gemini"]["key_fingerprint"] == credentials.fingerprint(gem_sec)

    res_gm_free = run_set(
        ["keys", "set", "gemini", "--keyring", "--stdin", "--tier", "free", "--json"],
        gem_sec,
    )
    assert res_gm_free["tier"] == "free"

    res_gm_keep = run_set(["keys", "set", "gemini", "--keyring", "--stdin", "--json"], gem_sec)
    assert res_gm_keep["tier"] == "free"

    # ElevenLabs auto-detects free vs paid, and falls back to paid on probe error or missing user_read.
    from fari.adapters import elevenlabs as elevenlabs_mod

    probe_timeouts: list[float] = []

    def fake_free(cred, **kwargs):
        probe_timeouts.append(kwargs.get("timeout"))
        return {"provider_tier": "free", "character_count": 0, "character_limit": 10000}, None

    monkeypatch.setattr(elevenlabs_mod, "fetch_subscription", fake_free)
    el_free_sec = "xi-free-1"
    res_el_free = run_set(
        ["keys", "set", "elevenlabs", "--keyring", "--stdin", "--json"], el_free_sec
    )
    assert res_el_free["tier"] == "free"
    assert probe_timeouts[-1] == 3.0
    assert credentials.read_keys_state()["elevenlabs"]["key_fingerprint"] == credentials.fingerprint(
        el_free_sec
    )

    def fake_paid(cred, **kwargs):
        return {"provider_tier": "creator", "character_count": 10, "character_limit": 100000}, None

    monkeypatch.setattr(elevenlabs_mod, "fetch_subscription", fake_paid)
    el_paid_sec = "xi-paid-1"
    res_el_paid = run_set(
        ["keys", "set", "elevenlabs", "--keyring", "--stdin", "--json"], el_paid_sec
    )
    assert res_el_paid["tier"] == "paid"
    assert credentials.read_keys_state()["elevenlabs"]["key_fingerprint"] == credentials.fingerprint(
        el_paid_sec
    )

    def fake_error(cred, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(elevenlabs_mod, "fetch_subscription", fake_error)
    el_err_sec = "xi-err-1"
    res_el_err = run_set(
        ["keys", "set", "elevenlabs", "--keyring", "--stdin", "--json"], el_err_sec
    )
    assert res_el_err["tier"] == "paid"
    assert credentials.read_keys_state()["elevenlabs"]["key_fingerprint"] == credentials.fingerprint(
        el_err_sec
    )

    def fake_no_user_read(cred, **kwargs):
        return None, "disabled user_read"

    monkeypatch.setattr(elevenlabs_mod, "fetch_subscription", fake_no_user_read)
    el_noperm_sec = "xi-noperm-1"
    res_el_noperm = run_set(
        ["keys", "set", "elevenlabs", "--keyring", "--stdin", "--json"], el_noperm_sec
    )
    assert res_el_noperm["tier"] == "paid"

    # CLI `fari keys tier` still allows zdr_enterprise for advanced users.
    args_ent = parser.parse_args(["keys", "tier", "elevenlabs", "zdr_enterprise", "--json"])
    args_ent.config_path = cfg_path
    assert cli.keys_cmd(args_ent, cfg) == 0
    res_ent = json.loads(capsys.readouterr().out)["result"]
    assert res_ent["tier"] == "zdr_enterprise"
    assert res_ent["pinned"] is True
