"""Optional single-pass text-preparation backends for speech.

Deterministic speech cleanup (Markdown, URLs, line endings) always runs first.
When preparation is enabled, one configured backend — either a local harness
CLI (``antigravity``/``agy``, ``codex``/``luna``, ``claude``, ``pi``) or an
HTTP API (``gemini``, ``groq``, ``openrouter``, ``openai``) — refines each
chunk behind a single backend contract. On failure, the chunk degrades to the
cleaned deterministic baseline and records an error notice.
"""

from __future__ import annotations

import concurrent.futures
import inspect
import json
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from . import credentials
from .text import clean, unwrap

INSTRUCTION = (
    "Prepare the text supplied for text-to-speech. Repair unambiguous "
    "transcription damage (such as a standalone | where grammar requires the "
    "pronoun I) and leave clean, natural spoken prose free of leftover markup. "
    "Preserve every name, unusual word, archaic or nonstandard spelling, "
    "number, capitalization choice, and punctuation mark. Never paraphrase, "
    "summarize, add, remove, censor, or modernize content. Reproduce the "
    "entire text; never omit or deduplicate repeated passages. Preserve "
    "paragraph boundaries. Return only the result."
)

# JSON-mode backends also name the passage, so a player can show a title instead of the
# opening words. Harness backends and Codex's strict schema return the text alone.
TITLE_INSTRUCTION = (
    " Also give the passage a short title of two to six words, in the passage's own "
    "language, as \"title\"."
)
JSON_SHAPE = f'{INSTRUCTION}{TITLE_INSTRUCTION} Return JSON of the form {{"text": ..., "title": ...}}.'

TEXT_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}

GEMINI_HOST = "generativelanguage.googleapis.com"
GROQ_HOST = "api.groq.com"
OPENROUTER_HOST = "openrouter.ai"
OPENAI_HOST = "api.openai.com"

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
OPENAI_ENDPOINT = "https://api.openai.com/v1/chat/completions"

# Groq sits behind a filter that rejects the default urllib agent outright.
USER_AGENT = "fari/0.1"

BACKENDS: tuple[str, ...] = (
    "none",
    "antigravity",
    "codex",
    "claude",
    "pi",
    "gemini",
    "groq",
    "openrouter",
    "openai",
)

BACKEND_ALIASES: dict[str, str] = {
    "agy": "antigravity",
    "luna": "codex",
}


def resolve_backend(backend: str) -> str:
    """Return the canonical backend name for ``backend``."""
    stripped = backend.strip()
    if not stripped:
        return ""
    return BACKEND_ALIASES.get(stripped, stripped)


def is_known_backend(backend: str) -> bool:
    """Report whether ``backend`` names a supported backend or alias."""
    canonical = resolve_backend(backend)
    return bool(canonical) and canonical in BACKENDS


def effective_backend(enabled: bool, backend: str) -> str:
    """Resolve active preparation backend from the ``enabled``/``backend`` split.

    Returns ``"none"`` when preparation is disabled, ``""`` when enabled with
    no backend configured, or the canonical backend name otherwise.
    """
    if not enabled:
        return "none"
    canonical = resolve_backend(backend)
    if not canonical or canonical == "none":
        return ""
    return canonical


DEFAULT_MODELS: dict[str, str] = {
    "groq": "openai/gpt-oss-20b",
    "gemini": "gemini-3.5-flash-lite",
    "openrouter": "deepseek/deepseek-v4.1-flash-1214",
    "openai": "gpt-4o-mini",
    "codex": "gpt-6-luna",
    "antigravity": "gemini-helium-low",
    "claude": "claude-haiku-5-5",
    "pi": "",
}

HARNESS_COMMANDS: dict[str, str] = {
    "antigravity": "agy",
    "codex": "codex",
    "claude": "claude",
    "pi": "pi",
}

HARNESS_SYSTEM_PROMPT = "You are a text transformation script. Output only the requested result."

# Loopback SSH value injected by ACP wrappers; clearing it keeps standalone
# `agy` from misdetecting a remote SSH session.
LOOPBACK_SSH_CONNECTION = "127.0.0.1 0 127.0.0.1 0"

# Session-only settings passed to `agy` so headless preparation never runs in
# auto-approval mode or emits interactive UI prompts and notifications.
ANTIGRAVITY_SETTINGS = json.dumps(
    {
        "agentMode": "",
        "toolPermission": "strict",
        "notifications": False,
        "showTips": False,
        "showFeedbackSurvey": False,
    },
    separators=(",", ":"),
)

RETRIABLE = (
    OSError,
    ValueError,
    json.JSONDecodeError,
    subprocess.SubprocessError,
)


class _PrepInvocationError(ValueError):
    """Backend failure that may still carry a persisted harness session reference."""

    def __init__(self, message: str, *, session_ref: str | None = None) -> None:
        super().__init__(message)
        self.session_ref = session_ref


@dataclass(frozen=True)
class PrepOutput:
    """Raw output from a single preparation backend invocation."""

    text: str
    session_ref: str | None = None
    usage_units: dict[str, int] = field(default_factory=dict)
    title: str | None = None


@dataclass(frozen=True)
class Preparation:
    """One chunk's outcome, in the order it was submitted."""

    text: str
    requested_backend: str
    applied_backend: str
    accepted: bool
    error: str | None = None
    model: str = ""
    usage_units: dict[str, int] = field(default_factory=dict)
    session_ref: str | None = None
    title: str | None = None


@dataclass(frozen=True)
class PrepBackendSpec:
    """Uniform contract implemented by every CLI and HTTP preparation backend."""

    name: str
    kind: str  # "cli" | "http"
    default_model: str
    cost_basis: str  # "subscription" | "metered"
    credential_source: str
    command: str = ""
    auth_host: str = ""
    env_vars: tuple[str, ...] = ()
    usd_per_char: float = 0.0
    privacy_for_tier: Callable[[str], dict[str, str]] = field(
        default=lambda _tier: {"training": "unknown", "retention": "unknown"}
    )

    @property
    def is_subscription_cli(self) -> bool:
        return self.kind == "cli"

    def effective_cost_basis(self, declared_tier: str = "unknown") -> str:
        if self.cost_basis == "metered" and declared_tier == "free":
            return "free-tier"
        return self.cost_basis

    def privacy_claims(self, declared_tier: str = "unknown") -> dict[str, str]:
        return dict(self.privacy_for_tier(declared_tier))


def _cli_privacy(_tier: str) -> dict[str, str]:
    return {"training": "unknown", "retention": "unknown"}


def _gemini_privacy(tier: str) -> dict[str, str]:
    if tier in {"paid", "zdr_enterprise"}:
        return {"training": "none", "retention": "limited"}
    if tier == "free":
        return {"training": "allowed", "retention": "retained"}
    return {"training": "unknown", "retention": "unknown"}


def _paid_limited_privacy(tier: str) -> dict[str, str]:
    if tier in {"paid", "zdr_enterprise"}:
        return {"training": "none", "retention": "limited"}
    return {"training": "unknown", "retention": "unknown"}


def _openrouter_privacy(_tier: str) -> dict[str, str]:
    # OpenRouter prep requests enforce provider.zdr=true and data_collection=deny.
    return {"training": "none", "retention": "zero"}


BACKEND_SPECS: dict[str, PrepBackendSpec] = {
    "antigravity": PrepBackendSpec(
        name="antigravity",
        kind="cli",
        default_model=DEFAULT_MODELS["antigravity"],
        cost_basis="subscription",
        credential_source="cli:agy",
        command="agy",
        privacy_for_tier=_cli_privacy,
    ),
    "codex": PrepBackendSpec(
        name="codex",
        kind="cli",
        default_model=DEFAULT_MODELS["codex"],
        cost_basis="subscription",
        credential_source="cli:codex",
        command="codex",
        privacy_for_tier=_cli_privacy,
    ),
    "claude": PrepBackendSpec(
        name="claude",
        kind="cli",
        default_model=DEFAULT_MODELS["claude"],
        cost_basis="subscription",
        credential_source="cli:claude",
        command="claude",
        privacy_for_tier=_cli_privacy,
    ),
    "pi": PrepBackendSpec(
        name="pi",
        kind="cli",
        default_model=DEFAULT_MODELS["pi"],
        cost_basis="subscription",
        credential_source="cli:pi",
        command="pi",
        privacy_for_tier=_cli_privacy,
    ),
    "gemini": PrepBackendSpec(
        name="gemini",
        kind="http",
        default_model=DEFAULT_MODELS["gemini"],
        cost_basis="metered",
        credential_source=f"env:GEMINI_API_KEY,GOOGLE_API_KEY|authinfo:{GEMINI_HOST}",
        auth_host=GEMINI_HOST,
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        usd_per_char=0.0000005,
        privacy_for_tier=_gemini_privacy,
    ),
    "groq": PrepBackendSpec(
        name="groq",
        kind="http",
        default_model=DEFAULT_MODELS["groq"],
        cost_basis="metered",
        credential_source=f"env:GROQ_API_KEY|authinfo:{GROQ_HOST}",
        auth_host=GROQ_HOST,
        env_vars=("GROQ_API_KEY",),
        usd_per_char=0.0000003,
        privacy_for_tier=_paid_limited_privacy,
    ),
    "openrouter": PrepBackendSpec(
        name="openrouter",
        kind="http",
        default_model=DEFAULT_MODELS["openrouter"],
        cost_basis="metered",
        credential_source=f"env:OPENROUTER_API_KEY|authinfo:{OPENROUTER_HOST}",
        auth_host=OPENROUTER_HOST,
        env_vars=("OPENROUTER_API_KEY",),
        usd_per_char=0.00000005,
        privacy_for_tier=_openrouter_privacy,
    ),
    "openai": PrepBackendSpec(
        name="openai",
        kind="http",
        default_model=DEFAULT_MODELS["openai"],
        cost_basis="metered",
        credential_source=f"env:OPENAI_API_KEY|authinfo:{OPENAI_HOST}",
        auth_host=OPENAI_HOST,
        env_vars=("OPENAI_API_KEY",),
        usd_per_char=0.0000006,
        privacy_for_tier=_paid_limited_privacy,
    ),
}

@dataclass(frozen=True)
class CuratedModel:
    """One model offered for a preparation backend, with names short enough for the overlay."""

    id: str
    name: str
    short: str
    # "off" disables reasoning; "low" asks for the least a model that cannot turn it off allows.
    reasoning: str = "off"


@dataclass(frozen=True)
class CuratedBackend:
    """A preparation backend as the overlay lists it: its best model first, then alternatives."""

    backend: str
    provider: str
    group: str
    models: tuple[CuratedModel, ...]


# Fast, cheap models that clean text well, best first. Every id was checked against the
# provider's model list. Prep always runs at the lowest effort a backend supports.
PREP_CATALOG: tuple[CuratedBackend, ...] = (
    CuratedBackend("openrouter", "OpenRouter", "API", (
        CuratedModel("deepseek/deepseek-v4.1-flash-1214", "DeepSeek V4.1 Flash", "DeepSeek Flash"),
        CuratedModel("openai/gpt-oss-120b", "GPT-OSS 120B", "GPT-OSS 120B", reasoning="low"),
        CuratedModel("openai/gpt-oss-20b", "GPT-OSS 20B", "GPT-OSS 20B", reasoning="low"),
        CuratedModel("mistralai/mistral-small-3.2-24b-instruct", "Mistral Small 3.2", "Mistral Small"),
        CuratedModel("google/gemini-3.5-flash-lite", "Gemini 3.5 Flash Lite", "Flash Lite", reasoning="low"),
    )),
    CuratedBackend("groq", "Groq", "API", (
        CuratedModel("openai/gpt-oss-20b", "GPT-OSS 20B", "GPT-OSS 20B"),
        CuratedModel("openai/gpt-oss-120b", "GPT-OSS 120B", "GPT-OSS 120B"),
        CuratedModel("qwen/qwen3.8-27b", "Qwen 3.8 27B", "Qwen 3.8"),
    )),
    CuratedBackend("gemini", "Gemini API", "API", (
        CuratedModel("gemini-3.5-flash-lite", "Gemini 3.5 Flash Lite", "Flash Lite"),
        CuratedModel("gemini-3.8-flash", "Gemini 3.8 Flash", "Gemini Flash"),
        CuratedModel("gemini-3.1-flash-lite", "Gemini 3.1 Flash Lite", "Flash Lite 3.1"),
    )),
    CuratedBackend("openai", "OpenAI", "API", (
        CuratedModel("gpt-4o-mini", "GPT-4o mini", "GPT-4o mini"),
        CuratedModel("gpt-4.1-mini", "GPT-4.1 mini", "GPT-4.1 mini"),
    )),
    CuratedBackend("antigravity", "Antigravity", "Subscription CLI", (
        CuratedModel("gemini-helium-low", "Gemini Helium", "Helium"),
        CuratedModel("gemini-4-neon-low", "Gemini Neon", "Neon"),
    )),
    CuratedBackend("codex", "Codex", "Subscription CLI", (
        CuratedModel("gpt-6-luna", "GPT-6 Luna", "Luna"),
    )),
    CuratedBackend("claude", "Claude Code", "Subscription CLI", (
        CuratedModel("claude-haiku-5-5", "Claude Haiku 5.5", "Haiku 5.5"),
    )),
    CuratedBackend("pi", "Pi", "Subscription CLI", (
        CuratedModel("", "Pi default model", "Pi"),
    )),
)


def openrouter_reasoning(model: str) -> dict[str, object] | None:
    """Reasoning setting for an OpenRouter prep request: off for curated models that allow it,
    low effort for those that require reasoning, and the provider default for any other model."""
    entry = curated_backend("openrouter")
    curated = next((m for m in entry.models if m.id == model), None) if entry else None
    if curated is None:
        return None
    return {"enabled": False} if curated.reasoning == "off" else {"effort": curated.reasoning}


def curated_backend(backend: str) -> CuratedBackend | None:
    """Return the curated entry for ``backend`` (resolving aliases), if any."""
    canonical = resolve_backend(backend)
    return next((entry for entry in PREP_CATALOG if entry.backend == canonical), None)


def unavailable_reason(backend: str) -> str:
    """Say what ``backend`` is missing, or return an empty string when it can run."""
    canonical = resolve_backend(backend)
    if available(canonical):
        return ""
    spec = BACKEND_SPECS.get(canonical)
    if spec is None:
        return "unknown backend"
    if spec.kind == "cli":
        return f"{spec.command} is not installed"
    entry = curated_backend(canonical)
    return f"needs a {entry.provider if entry else canonical} key"


PREP_USD_PER_CHAR: dict[str, float] = {
    name: spec.usd_per_char for name, spec in BACKEND_SPECS.items() if spec.usd_per_char > 0.0
}


def backend_spec(backend: str) -> PrepBackendSpec:
    """Look up the ``PrepBackendSpec`` for ``backend`` (resolving aliases)."""
    canonical = resolve_backend(backend)
    if canonical not in BACKEND_SPECS:
        raise ValueError(f"unknown preparation backend: {backend}")
    return BACKEND_SPECS[canonical]


def backend_cost_basis(backend: str, *, declared_tier: str = "unknown") -> str:
    """Return usage-ledger cost basis for a preparation backend."""
    canonical = resolve_backend(backend)
    if canonical in {"", "none", "deterministic"}:
        return "local"
    spec = BACKEND_SPECS.get(canonical)
    if spec is None:
        return "metered"
    return spec.effective_cost_basis(declared_tier)


def estimate_prep_usd(backend: str, chars: int, *, declared_tier: str = "unknown") -> float:
    """Conservative USD estimate for metered API preparation backends."""
    if declared_tier == "free":
        return 0.0
    canonical = resolve_backend(backend)
    spec = BACKEND_SPECS.get(canonical)
    rate = spec.usd_per_char if spec is not None else 0.0
    return max(0, chars) * rate


def backend_privacy_claims(backend: str, *, declared_tier: str = "unknown") -> dict[str, str]:
    """Return baseline privacy claims for a preparation backend."""
    canonical = resolve_backend(backend)
    if canonical in {"", "none", "deterministic"}:
        return {"training": "none", "retention": "zero"}
    spec = BACKEND_SPECS.get(canonical)
    if spec is None:
        return {"training": "unknown", "retention": "unknown"}
    return spec.privacy_claims(declared_tier)


def _run_process(
    command: list[str],
    text: str,
    timeout: float,
    *,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, str]:
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=env,
        start_new_session=True,
    ) as process:
        try:
            output, _ = process.communicate(text, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            partial, _ = process.communicate()
            error.output = partial
            raise
        return process.returncode, output


@dataclass(frozen=True)
class CLIProvider:
    """A text-transform CLI that receives a chunk on stdin and returns stdout."""

    command: str
    arguments: tuple[str, ...]

    def prepare(self, text: str, timeout: float) -> str:
        executable = shutil.which(self.command)
        if not executable:
            raise FileNotFoundError(f"{self.command} is required for preparation")
        returncode, output = _run_process([executable, *self.arguments], text, timeout)
        if returncode:
            raise ValueError(f"{self.command} preparation exited with status {returncode}")
        return clean(output)


def pi(text: str, model: str, timeout: float) -> PrepOutput:
    arguments = (
        "--print", "--no-tools", "--no-context-files", "--no-skills",
        "--no-extensions", "--no-mcp", "--no-prompt-templates", "--no-session",
        "--thinking", "off", "--system-prompt", HARNESS_SYSTEM_PROMPT,
    )
    if model:
        arguments += ("--model", model)
    return PrepOutput(text=CLIProvider("pi", (*arguments, "--", INSTRUCTION)).prepare(text, timeout))


def claude(text: str, model: str, timeout: float) -> PrepOutput:
    executable = shutil.which("claude")
    if not executable:
        raise FileNotFoundError("claude is required for preparation")
    arguments = [
        executable,
        "--print",
        "--output-format",
        "json",
        "--tools",
        "",
        "--strict-mcp-config",
        "--system-prompt",
        HARNESS_SYSTEM_PROMPT,
        "--effort",
        "low",
    ]
    if model:
        arguments.extend(["--model", model])
    arguments.extend(["--", INSTRUCTION])
    with tempfile.TemporaryDirectory(prefix="fari-claude-") as directory:
        returncode, output = _run_process(arguments, text, timeout, cwd=directory)
    if returncode:
        raise ValueError(f"claude preparation exited with status {returncode}")
    session_ref: str | None = None
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return PrepOutput(text=clean(output))
    if not isinstance(parsed, dict):
        raise ValueError("claude returned an unexpected response")
    sid = parsed.get("session_id")
    if isinstance(sid, str) and sid:
        session_ref = sid
    if parsed.get("is_error"):
        raise _PrepInvocationError("claude preparation reported an error", session_ref=session_ref)
    response = parsed.get("result")
    if not isinstance(response, str):
        raise _PrepInvocationError("claude returned an unexpected response", session_ref=session_ref)
    return PrepOutput(text=clean(response), session_ref=session_ref)


def _antigravity_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a child environment isolated from an outer Antigravity session.

    When invoked inside an ACP or foreign Antigravity profile, clear the
    profile's variables so standalone ``agy`` resolves its own home under
    ``~/.gemini/antigravity-cli``, while preserving an explicit standalone
    ``GEMINI_HOME``.
    """
    source = os.environ if environ is None else environ
    force_file_storage = bool(source.get("AGY_ACP_FORCE_FILE_STORAGE"))
    app_data_dir = source.get("ANTIGRAVITY_APP_DATA_DIR")
    gemini_home = source.get("GEMINI_HOME")
    foreign_app_data = bool(app_data_dir) and (
        not gemini_home or Path(app_data_dir) != Path(gemini_home) / "antigravity-cli"
    )
    isolated_profile = force_file_storage or foreign_app_data

    env = {
        key: value
        for key, value in source.items()
        if not key.startswith("ANTIGRAVITY_") and key != "AGY_ACP_FORCE_FILE_STORAGE"
    }
    if isolated_profile:
        env.pop("GEMINI_HOME", None)
    if env.get("SSH_CONNECTION") == LOOPBACK_SSH_CONNECTION:
        env.pop("SSH_CONNECTION", None)
    env["AGY_CLI_DISABLE_AUTO_UPDATE"] = "true"
    env["BROWSER"] = "false"
    return env


def _parse_antigravity_stream(output: str) -> tuple[str | None, dict[str, object] | None]:
    conversation_id: str | None = None
    result: dict[str, object] | None = None
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        cid = event.get("conversation_id")
        if isinstance(cid, str) and cid:
            conversation_id = cid
        if event.get("event") == "result" and isinstance(event.get("result"), dict):
            result = event["result"]
            rcid = result.get("conversation_id")
            if isinstance(rcid, str) and rcid:
                conversation_id = rcid
    return conversation_id, result


def antigravity(text: str, model: str, timeout: float) -> PrepOutput:
    executable = shutil.which("agy")
    if not executable:
        raise FileNotFoundError("agy is required for preparation")
    arguments = [
        executable,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--disable-slash-commands",
        "--settings",
        ANTIGRAVITY_SETTINGS,
    ]
    if model:
        arguments.extend(["--model", model])
    prompt = (
        f"{HARNESS_SYSTEM_PROMPT}\n\n"
        f"{INSTRUCTION}\n"
        "Do not call any tools, read any files, or explain your work.\n\n"
        f"{text}"
    )
    payload = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"
    env = _antigravity_env()
    conversation_id: str | None = None
    with tempfile.TemporaryDirectory(prefix="fari-agy-") as directory:
        try:
            returncode, output = _run_process(
                arguments,
                payload,
                timeout,
                cwd=directory,
                env=env,
            )
        except subprocess.TimeoutExpired as error:
            if isinstance(error.output, str):
                conversation_id, _ = _parse_antigravity_stream(error.output)
            raise _PrepInvocationError(str(error), session_ref=conversation_id) from error
    conversation_id, result = _parse_antigravity_stream(output)
    if returncode:
        raise _PrepInvocationError(
            f"agy preparation exited with status {returncode}",
            session_ref=conversation_id,
        )
    if result is None:
        raise _PrepInvocationError(
            "agy returned an unexpected response",
            session_ref=conversation_id,
        )
    status = result.get("status")
    if status != "SUCCESS":
        raise _PrepInvocationError(
            f"agy preparation ended with status {status or 'unknown'}",
            session_ref=conversation_id,
        )
    response = result.get("response")
    if not isinstance(response, str):
        raise _PrepInvocationError(
            "agy returned an unexpected response",
            session_ref=conversation_id,
        )
    return PrepOutput(text=clean(response), session_ref=conversation_id)


def codex(text: str, model: str, timeout: float) -> PrepOutput:
    executable = shutil.which("codex")
    if not executable:
        raise FileNotFoundError("codex is required for preparation")
    with tempfile.TemporaryDirectory(prefix="fari-prep-") as directory:
        root = Path(directory)
        schema_path = root / "schema.json"
        output_path = root / "output.json"
        schema_path.write_text(json.dumps(TEXT_SCHEMA), encoding="utf-8")
        command = [executable, "exec"]
        if model:
            command.extend(["-m", model])
        command.extend(
            [
                "-c",
                'model_reasoning_effort="low"',
                "--ephemeral",
                "--ignore-user-config",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--output-schema",
                str(schema_path),
                "--output-last-message",
                str(output_path),
                INSTRUCTION,
            ]
        )
        returncode, _ = _run_process(command, text, timeout)
        if returncode:
            raise ValueError(f"codex preparation exited with status {returncode}")
        try:
            result = json.loads(output_path.read_text(encoding="utf-8"))
            return PrepOutput(text=clean(result["text"]))
        except (KeyError, TypeError) as error:
            raise ValueError("Codex returned an unexpected response") from error


# Backwards-compatible alias for direct imports.
luna = codex


def credential(host: str) -> str:
    """Return the password for ``host`` from ~/.authinfo.

    The first uncommented entry wins, matching how GNU auth-source resolves
    credentials.
    """
    path = Path(os.environ.get("AUTHINFO", Path.home() / ".authinfo"))
    if not path.exists():
        raise FileNotFoundError(f"{path} is required for {host} preparation")
    found = credentials.authinfo_credential(host, authinfo_path=path)
    if not found:
        raise FileNotFoundError(f"no '{host}' entry in {path}")
    return found


def _resolve_http_key(backend: str, api_key: str | None) -> str:
    """Resolve an HTTP backend key env-first, then ~/.authinfo."""
    if api_key is not None:
        return api_key
    spec = BACKEND_SPECS[backend]
    for var in spec.env_vars:
        val = os.environ.get(var, "").strip()
        if val:
            return val
    return credential(spec.auth_host)


def _post(url: str, body: dict, headers: dict[str, str], timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            **headers,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raw_detail = error.read().decode("utf-8", errors="replace")
        detail = " ".join(raw_detail.split())[:200]
        raise ValueError(f"request failed ({error.code}): {detail}") from error


def _extract_json_text(content: str, label: str) -> str | PrepOutput:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} returned invalid JSON") from error
    if not isinstance(parsed, dict) or not isinstance(parsed.get("text"), str):
        raise ValueError(f"{label} returned an unexpected response")
    text = clean(parsed["text"])
    title = parsed.get("title")
    if isinstance(title, str) and " ".join(title.split()):
        return PrepOutput(text=text, title=" ".join(title.split())[:120])
    return text


def groq(text: str, model: str, timeout: float, *, api_key: str | None = None) -> str | PrepOutput:
    key = _resolve_http_key("groq", api_key)
    payload = _post(
        GROQ_ENDPOINT,
        {
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            # Reasoning models otherwise deliberate away the whole completion
            # budget and return an empty message. This is copy-editing: the
            # answer is the text, and there is nothing to think about.
            "reasoning_effort": "low",
            # Headroom for a chunk that grows under correction, so a long
            # passage is never truncated mid-sentence.
            "max_completion_tokens": max(1024, len(text)),
            "messages": [
                # Groq refuses a JSON response format unless the prompt itself
                # names JSON, so the instruction says the word literally.
                {
                    "role": "system",
                    "content": JSON_SHAPE,
                },
                {"role": "user", "content": text},
            ],
        },
        {"Authorization": f"Bearer {key}"},
        timeout,
    )
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Groq returned an unexpected response") from error
    return _extract_json_text(content, "Groq")


def gemini(text: str, model: str, timeout: float, *, api_key: str | None = None) -> str | PrepOutput:
    key = _resolve_http_key("gemini", api_key)
    payload = _post(
        f"https://{GEMINI_HOST}/v1beta/models/{model}:generateContent?key={key}",
        {
            "systemInstruction": {"parts": [{"text": INSTRUCTION + TITLE_INSTRUCTION}]},
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                # Gemini accepts the OpenAPI subset, which has no
                # additionalProperties, so it cannot reuse TEXT_SCHEMA verbatim.
                "responseSchema": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}, "title": {"type": "string"}},
                    "required": ["text"],
                },
                "thinkingConfig": {"thinkingLevel": "low"},
            },
        },
        {},
        timeout,
    )
    try:
        content = payload["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Gemini returned an unexpected response") from error
    return _extract_json_text(content, "Gemini")


def openrouter(text: str, model: str, timeout: float, *, api_key: str | None = None) -> str | PrepOutput:
    key = _resolve_http_key("openrouter", api_key)
    body: dict[str, object] = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        # Zero-retention endpoints only, fastest first.
        "provider": {"zdr": True, "data_collection": "deny", "sort": "latency"},
        "max_tokens": max(1024, len(text)),
        "messages": [
            {
                "role": "system",
                "content": JSON_SHAPE,
            },
            {"role": "user", "content": text},
        ],
    }
    reasoning = openrouter_reasoning(model)
    if reasoning is not None:
        body["reasoning"] = reasoning
    payload = _post(OPENROUTER_ENDPOINT, body, {"Authorization": f"Bearer {key}", "X-Title": "fari"}, timeout)
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("OpenRouter returned an unexpected response") from error
    return _extract_json_text(content, "OpenRouter")


def openai(text: str, model: str, timeout: float, *, api_key: str | None = None) -> str | PrepOutput:
    key = _resolve_http_key("openai", api_key)
    payload = _post(
        OPENAI_ENDPOINT,
        {
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "max_completion_tokens": max(1024, len(text)),
            "messages": [
                {
                    "role": "system",
                    "content": JSON_SHAPE,
                },
                {"role": "user", "content": text},
            ],
        },
        {"Authorization": f"Bearer {key}"},
        timeout,
    )
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("OpenAI returned an unexpected response") from error
    return _extract_json_text(content, "OpenAI")


CORRECTORS: dict[str, Callable[..., str | PrepOutput]] = {
    "antigravity": antigravity,
    "codex": codex,
    "claude": claude,
    "pi": pi,
    "gemini": gemini,
    "groq": groq,
    "openrouter": openrouter,
    "openai": openai,
}


def available(backend: str) -> bool:
    """Report whether ``backend`` has the credential or command it needs."""
    canonical = resolve_backend(backend)
    if canonical in {"", "none"}:
        return True
    spec = BACKEND_SPECS.get(canonical)
    if spec is None:
        return False
    if spec.kind == "cli":
        return shutil.which(spec.command) is not None
    try:
        credentials.resolve_credential(
            spec.name,
            auth_host=spec.auth_host,
            env_vars=spec.env_vars,
        )
        return True
    except (OSError, ValueError):
        return False


def _call_corrector(
    backend: str,
    baseline: str,
    resolved_model: str,
    timeout: float,
    api_key: str | None = None,
) -> PrepOutput:
    fn = CORRECTORS[backend]
    if api_key is not None and "api_key" in inspect.signature(fn).parameters:
        raw = fn(baseline, resolved_model, timeout, api_key=api_key)
    else:
        raw = fn(baseline, resolved_model, timeout)
    if isinstance(raw, PrepOutput):
        return raw
    return PrepOutput(text=str(raw))


def _correct(
    baseline: str,
    backend: str,
    model: str,
    timeout: float,
    *,
    api_key: str | None = None,
    declared_tier: str = "unknown",
    budget_hook: Callable[[str, int], Callable[[float], None]] | None = None,
) -> Preparation:
    resolved_model = model or DEFAULT_MODELS.get(backend, "")
    settle: Callable[[float], None] | None = None
    if budget_hook is not None:
        settle = budget_hook(backend, len(baseline))
    settled = False
    try:
        output = _call_corrector(backend, baseline, resolved_model, timeout, api_key=api_key)
        if settle is not None:
            settle(estimate_prep_usd(backend, len(baseline), declared_tier=declared_tier))
            settled = True
    finally:
        if settle is not None and not settled:
            settle(0.0)
    candidate = output.text
    if not candidate.strip():
        raise _PrepInvocationError(
            f"{backend} returned empty text",
            session_ref=output.session_ref,
        )
    units = {"input_chars": len(baseline), "output_chars": len(candidate), **output.usage_units}
    return Preparation(
        text=candidate,
        requested_backend=backend,
        applied_backend=backend,
        accepted=True,
        model=resolved_model,
        usage_units=units,
        session_ref=output.session_ref,
        title=output.title,
    )


def prepare(
    text: str,
    backend: str,
    model: str = "",
    should_unwrap: bool = True,
    timeout: float = 60.0,
    *,
    api_keys: dict[str, str] | None = None,
    declared_tiers: dict[str, str] | None = None,
    budget_hook: Callable[[str, int], Callable[[float], None]] | None = None,
) -> Preparation:
    """Prepare one chunk in a single pass, degrading to deterministic text on failure."""
    canonical = resolve_backend(backend)
    baseline = unwrap(text) if should_unwrap else clean(text)
    if not canonical or canonical == "none":
        return Preparation(baseline, "none", "deterministic", True)
    if canonical not in CORRECTORS:
        raise ValueError(f"unknown preparation backend: {backend}")
    keys = api_keys or {}
    tiers = declared_tiers or {}
    resolved_model = model or DEFAULT_MODELS.get(canonical, "")
    try:
        return _correct(
            baseline,
            canonical,
            model,
            timeout,
            api_key=keys.get(canonical),
            declared_tier=tiers.get(canonical, "unknown"),
            budget_hook=budget_hook,
        )
    except RETRIABLE as error:
        session_ref = getattr(error, "session_ref", None)
        return Preparation(
            text=baseline,
            requested_backend=canonical,
            applied_backend="deterministic",
            accepted=False,
            error=str(error),
            model=resolved_model,
            session_ref=session_ref if isinstance(session_ref, str) else None,
        )


def prepare_stream(
    chunks: Iterable[str],
    backend: str,
    model: str = "",
    concurrency: int = 3,
    max_in_flight: int | None = None,
    **options: object,
) -> Iterator[Preparation]:
    """Yield prepared chunks in order with a bounded in-flight window.

    Order is what a listener hears, so results are consumed sequentially.
    Bounding the in-flight window stops a long document from queueing every
    chunk up front: if the listener stops playback, unsubmitted chunks are
    never sent to a paid or rate-limited preparation backend.
    """
    source = iter(chunks)
    canonical = resolve_backend(backend)
    if not canonical or canonical == "none":
        for chunk in source:
            yield prepare(chunk, "none", model, **options)  # type: ignore[arg-type]
        return
    window = max(1, concurrency if max_in_flight is None else min(concurrency, max_in_flight))
    pool = concurrent.futures.ThreadPoolExecutor(window, "fari-prep")
    slots = threading.Semaphore(window)
    stop = threading.Event()
    ready: queue.Queue[tuple[str, object]] = queue.Queue()

    def produce() -> None:
        try:
            while True:
                slots.acquire()
                if stop.is_set():
                    break
                try:
                    chunk = next(source)
                except StopIteration:
                    ready.put(("done", None))
                    return
                if stop.is_set():
                    return
                future = pool.submit(prepare, chunk, canonical, model, **options)  # type: ignore[arg-type]
                ready.put(("future", future))
        except BaseException as exc:  # noqa: BLE001
            ready.put(("error", exc))

    producer = threading.Thread(target=produce, name="fari-prep-feed", daemon=True)
    producer.start()
    try:
        while True:
            kind, payload = ready.get()
            if kind == "done":
                break
            if kind == "error":
                assert isinstance(payload, BaseException)
                raise payload
            assert isinstance(payload, concurrent.futures.Future)
            result = payload.result()
            yield result
            slots.release()
    finally:
        # A listener who stops the speech wants nothing more prepared, so
        # chunks not yet sent to a model are dropped rather than waited for.
        stop.set()
        slots.release()
        pool.shutdown(wait=False, cancel_futures=True)
