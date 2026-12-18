"""Optional text-preparation capability providers for speech.

Preparation is conservative by construction. A backend may only repair
unambiguous transcription damage; every result is measured against the
deterministic baseline and discarded when it drifts further than the configured
edit ratio, so a talkative model degrades to exact text rather than to fiction.
Harness providers run their CLIs headlessly over stdin without interactive
permissions, project context, or retained sessions, and terminate their
process groups on timeout.
"""

from __future__ import annotations

import concurrent.futures
import difflib
import inspect
import json
import os
import queue
import re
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

from .text import clean, unwrap

INSTRUCTION = (
    "Prepare the text supplied for text-to-speech. Correct only unambiguous "
    "transcription damage, especially a standalone | where grammar requires the "
    "pronoun I. Preserve every name, unusual word, archaic or nonstandard "
    "spelling, number, capitalization choice, and punctuation mark. Never "
    "paraphrase, summarize, add, remove, censor, or modernize content. Reproduce "
    "the entire text; never omit or deduplicate repeated passages. Preserve "
    "paragraph boundaries. Return only the result."
)

TEXT_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}

GEMINI_HOST = "generativelanguage.googleapis.com"
GROQ_HOST = "api.groq.com"
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

# Groq sits behind a filter that rejects the default urllib agent outright.
USER_AGENT = "fari/0.1"

BACKENDS = ("none", "groq", "gemini", "luna", "pi", "antigravity")

BACKEND_ALIASES = {
    "agy": "antigravity",
}


def resolve_backend(backend: str) -> str:
    """Return the canonical backend name for ``backend``."""
    return BACKEND_ALIASES.get(backend, backend)

DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-20b",
    "gemini": "gemini-3.5-flash-lite",
    "luna": "gpt-6-luna",
    "antigravity": "gemini-4-neon-low",
}

HARNESS_COMMANDS = {
    "luna": "codex",
    "pi": "pi",
    "antigravity": "agy",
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

ANTIGRAVITY_CLEANUP_TIMEOUT = 5.0
_ANTIGRAVITY_CLEANUP_LOCK = threading.Lock()

RETRIABLE = (
    OSError,
    ValueError,
    json.JSONDecodeError,
    subprocess.SubprocessError,
)


@dataclass(frozen=True)
class Preparation:
    """One chunk's outcome, in the order it was submitted."""

    text: str
    requested_backend: str
    applied_backend: str
    accepted: bool
    edit_ratio: float
    error: str | None = None
    model: str = ""
    usage_units: dict[str, int] = field(default_factory=dict)


def backend_cost_basis(backend: str) -> str:
    """Return usage-ledger cost basis for a preparation backend."""
    canonical = resolve_backend(backend)
    if canonical in {"none", "deterministic"}:
        return "local"
    if canonical in HARNESS_COMMANDS:
        return "subscription"
    return "metered"


PREP_USD_PER_CHAR: dict[str, float] = {
    "gemini": 0.0000005,
    "groq": 0.0000003,
}


def estimate_prep_usd(backend: str, chars: int) -> float:
    """Conservative USD estimate for metered API preparation backends."""
    canonical = resolve_backend(backend)
    rate = PREP_USD_PER_CHAR.get(canonical, 0.0)
    return max(0, chars) * rate


def backend_privacy_claims(backend: str, *, declared_tier: str = "unknown") -> dict[str, str]:
    """Return baseline privacy claims for a preparation backend."""
    canonical = resolve_backend(backend)
    if canonical in {"none", "deterministic"}:
        return {"training": "none", "retention": "zero"}
    if canonical in HARNESS_COMMANDS:
        return {"training": "unknown", "retention": "unknown"}
    if canonical == "gemini":
        if declared_tier in {"paid", "zdr_enterprise"}:
            return {"training": "none", "retention": "limited"}
        if declared_tier == "free":
            return {"training": "allowed", "retention": "retained"}
        return {"training": "unknown", "retention": "unknown"}
    if canonical == "groq":
        if declared_tier in {"paid", "zdr_enterprise"}:
            return {"training": "none", "retention": "limited"}
        return {"training": "unknown", "retention": "unknown"}
    return {"training": "unknown", "retention": "unknown"}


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


def pi(text: str, model: str, timeout: float) -> str:
    arguments = (
        "--print", "--no-tools", "--no-context-files", "--no-skills",
        "--no-extensions", "--no-mcp", "--no-prompt-templates", "--no-session",
        "--thinking", "off", "--system-prompt", HARNESS_SYSTEM_PROMPT,
    )
    if model:
        arguments += ("--model", model)
    return CLIProvider("pi", (*arguments, "--", INSTRUCTION)).prepare(text, timeout)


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


def _cleanup_antigravity_conversation(
    executable: str,
    conversation_id: str,
    env: dict[str, str],
) -> None:
    """Best-effort removal of an ephemeral headless Antigravity conversation."""
    # Concurrent deletes race on agy's SQLite summary index, so serialize them.
    with _ANTIGRAVITY_CLEANUP_LOCK:
        try:
            with subprocess.Popen(
                [executable, "conversations", "clean", "--yes", conversation_id],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
            ) as process:
                try:
                    process.wait(timeout=ANTIGRAVITY_CLEANUP_TIMEOUT)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
        except (OSError, subprocess.SubprocessError):
            pass


def antigravity(text: str, model: str, timeout: float) -> str:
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
    try:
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
                raise
        conversation_id, result = _parse_antigravity_stream(output)
        if returncode:
            raise ValueError(f"agy preparation exited with status {returncode}")
        if result is None:
            raise ValueError("agy returned an unexpected response")
        status = result.get("status")
        if status != "SUCCESS":
            raise ValueError(f"agy preparation ended with status {status or 'unknown'}")
        response = result.get("response")
        if not isinstance(response, str):
            raise ValueError("agy returned an unexpected response")
        return clean(response)
    finally:
        if conversation_id:
            _cleanup_antigravity_conversation(executable, conversation_id, env)


def credential(host: str) -> str:
    """Return the password for ``host`` from ~/.authinfo.

    The first uncommented entry wins, matching how GNU auth-source resolves
    credentials.
    """
    path = Path(os.environ.get("AUTHINFO", Path.home() / ".authinfo"))
    if not path.exists():
        raise FileNotFoundError(f"{path} is required for {host} preparation")
    pattern = re.compile(
        rf"machine\s+{re.escape(host)}\s+login\s+\S+\s+password\s+(\S+)"
    )
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        match = pattern.search(stripped)
        if match:
            return match.group(1)
    raise FileNotFoundError(f"no '{host}' entry in {path}")


def edit_ratio(source: str, candidate: str) -> float:
    before = "".join(source.split())
    after = "".join(candidate.split())
    if not before:
        return 0.0 if not after else 1.0
    similarity = difflib.SequenceMatcher(None, before, after, autojunk=False).ratio()
    return 1.0 - similarity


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
        detail = error.read().decode("utf-8", errors="replace")[:200]
        raise ValueError(f"request failed ({error.code}): {detail}") from error


def groq(text: str, model: str, timeout: float, *, api_key: str | None = None) -> str:
    key = api_key if api_key is not None else (os.environ.get("GROQ_API_KEY", "").strip() or credential(GROQ_HOST))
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
                    "content": f'{INSTRUCTION} Return JSON of the form {{"text": ...}}.',
                },
                {"role": "user", "content": text},
            ],
        },
        {"Authorization": f"Bearer {key}"},
        timeout,
    )
    try:
        content = payload["choices"][0]["message"]["content"]
        return clean(json.loads(content)["text"])
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Groq returned an unexpected response") from error


def gemini(text: str, model: str, timeout: float, *, api_key: str | None = None) -> str:
    key = (
        api_key
        if api_key is not None
        else (
            os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
            or credential(GEMINI_HOST)
        )
    )
    payload = _post(
        f"https://{GEMINI_HOST}/v1beta/models/{model}:generateContent?key={key}",
        {
            "systemInstruction": {"parts": [{"text": INSTRUCTION}]},
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                # Gemini accepts the OpenAPI subset, which has no
                # additionalProperties, so it cannot reuse TEXT_SCHEMA verbatim.
                "responseSchema": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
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
        return clean(json.loads(content)["text"])
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Gemini returned an unexpected response") from error


def luna(text: str, model: str, timeout: float) -> str:
    codex = shutil.which("codex")
    if not codex:
        raise FileNotFoundError("codex is required for Luna preparation")
    with tempfile.TemporaryDirectory(prefix="fari-prep-") as directory:
        root = Path(directory)
        schema_path = root / "schema.json"
        output_path = root / "output.json"
        schema_path.write_text(json.dumps(TEXT_SCHEMA), encoding="utf-8")
        returncode, _ = _run_process(
            [
                codex,
                "exec",
                "-m",
                model,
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
            ],
            text,
            timeout,
        )
        if returncode:
            raise ValueError(f"codex preparation exited with status {returncode}")
        try:
            result = json.loads(output_path.read_text(encoding="utf-8"))
            return clean(result["text"])
        except (KeyError, TypeError) as error:
            raise ValueError("Codex returned an unexpected response") from error


CORRECTORS = {
    "groq": groq,
    "gemini": gemini,
    "luna": luna,
    "pi": pi,
    "antigravity": antigravity,
}


def available(backend: str) -> bool:
    """Report whether ``backend`` has the credential or command it needs."""
    backend = resolve_backend(backend)
    if backend == "none":
        return True
    command = HARNESS_COMMANDS.get(backend)
    if command is not None:
        return shutil.which(command) is not None
    if backend not in CORRECTORS:
        return False
    host = GROQ_HOST if backend == "groq" else GEMINI_HOST
    try:
        credential(host)
        return True
    except OSError:
        return False


def _call_corrector(
    backend: str,
    baseline: str,
    resolved_model: str,
    timeout: float,
    api_key: str | None = None,
) -> str:
    fn = CORRECTORS[backend]
    if api_key is not None and "api_key" in inspect.signature(fn).parameters:
        return fn(baseline, resolved_model, timeout, api_key=api_key)
    return fn(baseline, resolved_model, timeout)


def _correct(
    baseline: str,
    backend: str,
    model: str,
    max_edit_ratio: float,
    timeout: float,
    *,
    api_key: str | None = None,
    budget_hook: Callable[[str, int], Callable[[float], None]] | None = None,
) -> Preparation:
    resolved_model = model or DEFAULT_MODELS.get(backend, "")
    settle: Callable[[float], None] | None = None
    if budget_hook is not None:
        settle = budget_hook(backend, len(baseline))
    settled = False
    try:
        candidate = _call_corrector(backend, baseline, resolved_model, timeout, api_key=api_key)
        if settle is not None:
            settle(estimate_prep_usd(backend, len(baseline)))
            settled = True
    finally:
        if settle is not None and not settled:
            settle(0.0)
    if not candidate.strip():
        raise ValueError(f"{backend} returned empty text")
    ratio = edit_ratio(baseline, candidate)
    units = {"input_chars": len(baseline), "output_chars": len(candidate)}
    if ratio > max_edit_ratio:
        return Preparation(
            baseline,
            backend,
            "deterministic",
            False,
            ratio,
            f"{backend} edit ratio {ratio:.4f} exceeded {max_edit_ratio:.4f}",
            model=resolved_model,
            usage_units=units,
        )
    return Preparation(
        candidate,
        backend,
        backend,
        True,
        ratio,
        model=resolved_model,
        usage_units=units,
    )


def prepare(
    text: str,
    backend: str,
    model: str,
    should_unwrap: bool = True,
    max_edit_ratio: float = 0.02,
    timeout: float = 60.0,
    fallback_backend: str = "none",
    fallback_model: str = "",
    *,
    api_keys: dict[str, str] | None = None,
    budget_hook: Callable[[str, int], Callable[[float], None]] | None = None,
) -> Preparation:
    """Prepare one chunk, degrading through the fallback to exact text."""
    backend = resolve_backend(backend)
    fallback_backend = resolve_backend(fallback_backend)
    baseline = unwrap(text) if should_unwrap else clean(text)
    if backend == "none":
        return Preparation(baseline, backend, "deterministic", True, 0.0)
    if backend not in CORRECTORS:
        raise ValueError(f"unknown preparation backend: {backend}")
    keys = api_keys or {}
    try:
        return _correct(
            baseline,
            backend,
            model,
            max_edit_ratio,
            timeout,
            api_key=keys.get(backend),
            budget_hook=budget_hook,
        )
    except RETRIABLE as error:
        primary = str(error)
    if fallback_backend in CORRECTORS and fallback_backend != backend:
        try:
            result = _correct(
                baseline,
                fallback_backend,
                fallback_model,
                max_edit_ratio,
                timeout,
                api_key=keys.get(fallback_backend),
                budget_hook=budget_hook,
            )
        except RETRIABLE as error:
            return Preparation(
                baseline, backend, "deterministic", False, 0.0, f"{primary}; {error}"
            )
        return Preparation(
            result.text,
            backend,
            result.applied_backend,
            result.accepted,
            result.edit_ratio,
            primary,
            model=result.model,
            usage_units=result.usage_units,
        )
    return Preparation(baseline, backend, "deterministic", False, 0.0, primary)


def prepare_stream(
    chunks: Iterable[str],
    backend: str,
    model: str,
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
    backend = resolve_backend(backend)
    if backend == "none":
        for chunk in source:
            yield prepare(chunk, backend, model, **options)  # type: ignore[arg-type]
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
                future = pool.submit(prepare, chunk, backend, model, **options)  # type: ignore[arg-type]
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
