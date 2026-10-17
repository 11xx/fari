"""Optional text-preparation capability providers for speech.

Preparation is conservative by construction. A backend may only repair
unambiguous transcription damage; every result is measured against the
deterministic baseline and discarded when it drifts further than the configured
edit ratio, so a talkative model degrades to exact text rather than to fiction.
Harness providers use stdin and plain stdout, with a replacement system prompt
and tools, context discovery, extensions, and session storage disabled.
"""

from __future__ import annotations

import concurrent.futures
import difflib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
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
GROQ_HOST = "api.groq.co"
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

# Groq sits behind a filter that rejects the default urllib agent outright.
USER_AGENT = "tts/0.1"

BACKENDS = ("none", "groq", "gemini", "luna", "pi")

DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-20b",
    "gemini": "gemini-3.5-flash-lite",
    "luna": "luna",
}

HARNESS_SYSTEM_PROMPT = "You are a text transformation script. Output only the requested result."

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


@dataclass(frozen=True)
class CLIProvider:
    """A text-transform CLI that receives a chunk on stdin and returns stdout."""

    command: str
    arguments: tuple[str, ...]

    def prepare(self, text: str, timeout: float) -> str:
        executable = shutil.which(self.command)
        if not executable:
            raise FileNotFoundError(f"{self.command} is required for preparation")
        with subprocess.Popen(
            [executable, *self.arguments],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as process:
            try:
                output, _ = process.communicate(text, timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.communicate()
                raise
            if process.returncode:
                raise ValueError(f"{self.command} preparation exited with status {process.returncode}")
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


def groq(text: str, model: str, timeout: float) -> str:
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
        {"Authorization": f"Bearer {credential(GROQ_HOST)}"},
        timeout,
    )
    try:
        content = payload["choices"][0]["message"]["content"]
        return clean(json.loads(content)["text"])
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Groq returned an unexpected response") from error


def gemini(text: str, model: str, timeout: float) -> str:
    key = credential(GEMINI_HOST)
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
    with tempfile.TemporaryDirectory(prefix="tts-prep-") as directory:
        root = Path(directory)
        schema_path = root / "schema.json"
        output_path = root / "output.json"
        schema_path.write_text(json.dumps(TEXT_SCHEMA), encoding="utf-8")
        subprocess.run(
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
            input=text,
            text=True,
            check=True,
            timeout=timeout,
        )
        result = json.loads(output_path.read_text(encoding="utf-8"))
    return clean(result["text"])


CORRECTORS = {"groq": groq, "gemini": gemini, "luna": luna, "pi": pi}


def available(backend: str) -> bool:
    """Report whether ``backend`` has the credential or command it needs."""
    if backend == "none":
        return True
    if backend == "luna":
        return shutil.which("codex") is not None
    if backend == "pi":
        return shutil.which("pi") is not None
    if backend not in CORRECTORS:
        return False
    host = GROQ_HOST if backend == "groq" else GEMINI_HOST
    try:
        credential(host)
        return True
    except OSError:
        return False


def _correct(
    baseline: str,
    backend: str,
    model: str,
    max_edit_ratio: float,
    timeout: float,
) -> Preparation:
    candidate = CORRECTORS[backend](baseline, model or DEFAULT_MODELS.get(backend, ""), timeout)
    if not candidate.strip():
        raise ValueError(f"{backend} returned empty text")
    ratio = edit_ratio(baseline, candidate)
    if ratio > max_edit_ratio:
        return Preparation(
            baseline,
            backend,
            "deterministic",
            False,
            ratio,
            f"{backend} edit ratio {ratio:.4f} exceeded {max_edit_ratio:.4f}",
        )
    return Preparation(candidate, backend, backend, True, ratio)


def prepare(
    text: str,
    backend: str,
    model: str,
    should_unwrap: bool = True,
    max_edit_ratio: float = 0.02,
    timeout: float = 60.0,
    fallback_backend: str = "none",
    fallback_model: str = "",
) -> Preparation:
    """Prepare one chunk, degrading through the fallback to exact text."""
    baseline = unwrap(text) if should_unwrap else clean(text)
    if backend == "none":
        return Preparation(baseline, backend, "deterministic", True, 0.0)
    if backend not in CORRECTORS:
        raise ValueError(f"unknown preparation backend: {backend}")
    try:
        return _correct(baseline, backend, model, max_edit_ratio, timeout)
    except RETRIABLE as error:
        primary = str(error)
    if fallback_backend in CORRECTORS and fallback_backend != backend:
        try:
            result = _correct(
                baseline, fallback_backend, fallback_model, max_edit_ratio, timeout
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
        )
    return Preparation(baseline, backend, "deterministic", False, 0.0, primary)


def prepare_stream(
    chunks: list[str],
    backend: str,
    model: str,
    concurrency: int = 3,
    **options: object,
) -> Iterator[Preparation]:
    """Yield prepared chunks in order while later chunks are still in flight.

    Order is what a listener hears, so results are consumed sequentially; the
    concurrency only decides how far ahead of the speaker preparation may run.
    """
    if not chunks:
        return
    if backend == "none":
        for chunk in chunks:
            yield prepare(chunk, backend, model, **options)  # type: ignore[arg-type]
        return
    workers = max(1, min(concurrency, len(chunks)))
    pool = concurrent.futures.ThreadPoolExecutor(workers, "tts-prep")
    try:
        futures = [
            pool.submit(prepare, chunk, backend, model, **options)  # type: ignore[arg-type]
            for chunk in chunks
        ]
        for future in futures:
            yield future.result()
    finally:
        # A listener who stops the speech wants nothing more prepared, so
        # chunks not yet sent to a model are dropped rather than waited for.
        pool.shutdown(wait=False, cancel_futures=True)
