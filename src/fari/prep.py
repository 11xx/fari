"""Optional single-pass text-preparation backends for speech.

Deterministic speech cleanup (Markdown, URLs, line endings) always runs first.
When preparation is enabled, one configured backend, either a local harness
CLI (``antigravity``/``agy``, ``codex``/``luna``, ``claude``, ``pi``, ``opencode``)
or an HTTP API (``gemini``, ``groq``, ``openrouter``, ``openai``), refines each
chunk behind a single backend contract. On failure, the chunk degrades to the
cleaned deterministic baseline and records an error notice.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import http.client
import inspect
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from . import cache, credentials, dialects, script, telemetry, validate
from .text import clean, unwrap

if TYPE_CHECKING:
    from .adapters.http_transport import CancelToken, PersistentHttpPool, PersistentHttpsClient

PREP_PROMPT_VERSION = 2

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

OPENING_EXCERPT_CHARS = 2000

EXPRESSIVE_BASE_INSTRUCTION = (
    "Prepare the text supplied for text-to-speech. Repair unambiguous "
    "transcription damage (such as a standalone | where grammar requires the "
    "pronoun I) and leave clean, natural spoken prose free of leftover markup. "
    "Preserve every name, unusual word, archaic or nonstandard spelling, "
    "number, capitalization choice, and punctuation mark. Never paraphrase, "
    "summarize, add, remove, censor, or modernize content. Reproduce the "
    "entire text; never omit or deduplicate repeated passages. Preserve "
    "paragraph boundaries."
)

EXPRESSIVE_GEMINI_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "brief": {
            "type": "object",
            "properties": {
                "kind": {"type": "string"},
                "register": {"type": "string"},
                "narrator": {"type": "string"},
                "cast": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "voice_hint": {"type": "string"},
                        },
                        "required": ["name"],
                    },
                },
                "lexicon": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "word": {"type": "string"},
                            "respelling": {"type": "string"},
                        },
                        "required": ["word", "respelling"],
                    },
                },
            },
        },
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "speaker": {"type": "string"},
                    "delivery": {"type": "string"},
                    "kind": {"type": "string"},
                    "text": {"type": "string"},
                    "cues": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "at": {"type": "integer"},
                                "cue": {"type": "string"},
                            },
                            "required": ["at", "cue"],
                        },
                    },
                },
                "required": ["speaker", "delivery", "kind", "text", "cues"],
            },
        },
    },
    "required": ["segments"],
}

EXPRESSIVE_CODEX_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "brief": {
            "type": "object",
            "properties": {
                "kind": {"type": "string"},
                "register": {"type": "string"},
                "narrator": {"type": "string"},
                "cast": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "voice_hint": {"type": "string"},
                        },
                        "required": ["name", "voice_hint"],
                        "additionalProperties": False,
                    },
                },
                "lexicon": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "word": {"type": "string"},
                            "respelling": {"type": "string"},
                        },
                        "required": ["word", "respelling"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["kind", "register", "narrator", "cast", "lexicon"],
            "additionalProperties": False,
        },
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "speaker": {"type": "string"},
                    "delivery": {"type": "string"},
                    "kind": {"type": "string"},
                    "text": {"type": "string"},
                    "cues": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "at": {"type": "integer"},
                                "cue": {"type": "string"},
                            },
                            "required": ["at", "cue"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["speaker", "delivery", "kind", "text", "cues"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["title", "brief", "segments"],
    "additionalProperties": False,
}

GEMINI_HOST = "generativelanguage.googleapis.com"
GROQ_HOST = "api.groq.com"
OPENROUTER_HOST = "openrouter.ai"
OPENAI_HOST = "api.openai.com"

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
OPENROUTER_ENDPOINT = f"{OPENROUTER_API_BASE}/chat/completions"
OPENAI_ENDPOINT = "https://api.openai.com/v1/chat/completions"

TYPICAL_PREP_INPUT_TOKENS = 600
TYPICAL_PREP_OUTPUT_TOKENS = 550
ENDPOINT_CACHE_TTL_SECONDS = 86400.0
OPENROUTER_ENDPOINTS_CACHE_SCHEMA = "fari/openrouter-endpoints-1"

PIN_STATES: tuple[str, ...] = ("active", "ended")
PIN_FIELDS: tuple[str, ...] = (
    "pin_tag",
    "pin_prompt_usd_per_mtok",
    "pin_completion_usd_per_mtok",
    "pin_discount",
    "pin_set_at",
    "pin_state",
)
# Tolerance for rounding or minor billing variance when checking response cost against a pin.
PIN_PRICE_REL_TOLERANCE = 0.10
PIN_PRICE_ABS_TOLERANCE_USD = 1e-7
# Tolerance when comparing refreshed endpoint pricing against a pinned price.
PIN_REFRESH_PRICE_REL_TOLERANCE = 0.05

# Groq sits behind a filter that rejects the default urllib agent outright.
USER_AGENT = "fari/0.1"

BACKENDS: tuple[str, ...] = (
    "none",
    "antigravity",
    "codex",
    "claude",
    "pi",
    "opencode",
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
    "groq": "qwen/qwen3.8-27b",
    "gemini": "gemini-helium",
    "openrouter": "deepseek/deepseek-v4.1-flash-1214",
    "openai": "gpt-6-luna",
    "codex": "gpt-6-luna",
    "antigravity": "gemini-helium-low",
    "claude": "claude-haiku-5-5",
    "pi": "",
    "opencode": "opencode/deepseek-v4.1-flash-free",
}

HARNESS_COMMANDS: dict[str, str] = {
    "antigravity": "agy",
    "codex": "codex",
    "claude": "claude",
    "pi": "pi",
    "opencode": "opencode",
}

OPENCODE_ZDR_FREE_MODELS: frozenset[str] = frozenset(
    {"opencode/deepseek-v4.1-flash-free"}
)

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

Parsed = TypeVar("Parsed")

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
class PreparedSegment:
    """One prepared segment emitted by expressive preparation before casting."""

    speaker: str
    delivery: str
    kind: str
    text: str
    cues: tuple[script.PointCue, ...] = ()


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
    prep_entry: str = ""
    prep_fallback_used: bool = False
    segments: tuple[PreparedSegment, ...] = ()
    brief: script.DocumentBrief | None = None
    validation_notice: str | None = None
    cached: bool = False


EFFORTS: tuple[str, ...] = ("lowest", "low", "medium", "high")


def validate_pin_state(state: str) -> str:
    """Validate and normalize a provider pin state (``active``, ``ended``, or empty)."""
    norm = str(state).strip().lower()
    if not norm:
        return ""
    if norm not in PIN_STATES:
        allowed = ", ".join(PIN_STATES)
        raise ValueError(f"invalid pin_state {state!r}; expected one of: {allowed}")
    return norm


def validate_pin_date(raw: str) -> str:
    """Validate an ISO date string (YYYY-MM-DD) for ``pin_set_at``."""
    norm = str(raw).strip()
    if not norm:
        return ""
    try:
        parsed = date.fromisoformat(norm)
    except ValueError:
        raise ValueError(f"invalid pin_set_at date {raw!r}; expected ISO YYYY-MM-DD") from None
    return parsed.isoformat()


@dataclass(frozen=True)
class PrepPin:
    """An OpenRouter provider pin attached to a preparation entry."""

    tag: str
    prompt_usd_per_mtok: float
    completion_usd_per_mtok: float
    discount: float
    set_at: str
    state: str = "active"

    @property
    def active(self) -> bool:
        return bool(self.tag) and self.state == "active"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "prompt_usd_per_mtok": self.prompt_usd_per_mtok,
            "completion_usd_per_mtok": self.completion_usd_per_mtok,
            "discount": self.discount,
            "set_at": self.set_at,
            "state": self.state,
        }


@dataclass(frozen=True)
class OpenRouterEndpoint:
    """One ZDR-eligible OpenRouter model endpoint with pricing and speed stats."""

    model: str
    tag: str
    provider_name: str
    prompt_usd_per_mtok: float
    completion_usd_per_mtok: float
    discount: float = 0.0
    overrides: Any = None
    p50_latency_ms: float | None = None
    throughput_tps: float | None = None
    uptime_pct: float | None = None
    estimated_seconds: float | None = None
    estimated_cost_usd: float = 0.0
    zdr: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "tag": self.tag,
            "provider_name": self.provider_name,
            "zdr": self.zdr,
            "prompt_usd_per_mtok": round(self.prompt_usd_per_mtok, 6),
            "completion_usd_per_mtok": round(self.completion_usd_per_mtok, 6),
            "discount": self.discount,
            "overrides": self.overrides,
            "p50_latency_ms": self.p50_latency_ms,
            "throughput_tps": self.throughput_tps,
            "uptime_pct": self.uptime_pct,
            "estimated_seconds": (
                round(self.estimated_seconds, 3) if self.estimated_seconds is not None else None
            ),
            "estimated_cost_usd": round(self.estimated_cost_usd, 8),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OpenRouterEndpoint:
        return cls(
            model=str(data.get("model", "")).strip(),
            tag=str(data.get("tag", "")).strip(),
            provider_name=str(data.get("provider_name", "")).strip(),
            prompt_usd_per_mtok=float(data.get("prompt_usd_per_mtok", 0.0)),
            completion_usd_per_mtok=float(data.get("completion_usd_per_mtok", 0.0)),
            discount=float(data.get("discount", 0.0)),
            overrides=data.get("overrides"),
            p50_latency_ms=(
                float(data["p50_latency_ms"]) if data.get("p50_latency_ms") is not None else None
            ),
            throughput_tps=(
                float(data["throughput_tps"]) if data.get("throughput_tps") is not None else None
            ),
            uptime_pct=float(data["uptime_pct"]) if data.get("uptime_pct") is not None else None,
            estimated_seconds=(
                float(data["estimated_seconds"])
                if data.get("estimated_seconds") is not None
                else None
            ),
            estimated_cost_usd=float(data.get("estimated_cost_usd", 0.0)),
            zdr=bool(data.get("zdr", True)),
        )


@dataclass(frozen=True)
class PrepEntry:
    """One curated or custom preparation entry."""

    id: str
    backend: str
    model: str
    effort: str
    label: str
    short: str
    enabled: bool
    hidden: bool
    origin: str  # "curated" | "custom"
    pin: PrepPin | None = None
    default_enabled: bool = True
    note: str = ""


@dataclass(frozen=True)
class PrepTarget:
    """A resolved preparation invocation target (entry id, backend, model, effort)."""

    entry_id: str
    backend: str
    model: str
    effort: str = "lowest"
    pin: PrepPin | None = None


@dataclass(frozen=True)
class PrepBackendSpec:
    """Uniform contract implemented by every CLI and HTTP preparation backend."""

    name: str
    kind: str  # "cli" | "http"
    default_model: str
    cost_basis: str  # "subscription" | "metered" | "free"
    credential_source: str
    command: str = ""
    auth_host: str = ""
    env_vars: tuple[str, ...] = ()
    usd_per_char: float = 0.0
    privacy_for_tier: Callable[..., dict[str, str]] = field(
        default=lambda _tier: {"training": "unknown", "retention": "unknown"}
    )

    @property
    def is_subscription_cli(self) -> bool:
        return self.kind == "cli"

    def effective_cost_basis(self, declared_tier: str = "unknown") -> str:
        if self.cost_basis == "metered" and declared_tier == "free":
            return "free-tier"
        return self.cost_basis

    def privacy_claims(self, declared_tier: str = "unknown", model: str = "") -> dict[str, str]:
        if model and "model" in inspect.signature(self.privacy_for_tier).parameters:
            return dict(self.privacy_for_tier(declared_tier, model=model))
        return dict(self.privacy_for_tier(declared_tier))


def _cli_privacy(_tier: str) -> dict[str, str]:
    return {"training": "unknown", "retention": "unknown"}


def _opencode_privacy(_tier: str = "unknown", model: str = "") -> dict[str, str]:
    target = model.strip() or DEFAULT_MODELS["opencode"]
    if target in OPENCODE_ZDR_FREE_MODELS:
        return {"training": "none", "retention": "zero"}
    return {"training": "unknown", "retention": "unknown"}


def _gemini_privacy(tier: str) -> dict[str, str]:
    if tier in {"paid", "zdr_enterprise"}:
        return {"training": "none", "retention": "limited"}
    if tier == "free":
        return {"training": "allowed", "retention": "retained"}
    return {"training": "unknown", "retention": "unknown"}


def _paid_limited_privacy(tier: str) -> dict[str, str]:
    if tier in {"paid", "zdr_enterprise", "unknown"}:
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
    "opencode": PrepBackendSpec(
        name="opencode",
        kind="cli",
        default_model=DEFAULT_MODELS["opencode"],
        cost_basis="free",
        credential_source="cli:opencode",
        command="opencode",
        usd_per_char=0.0,
        privacy_for_tier=_opencode_privacy,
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
    effort: str = "lowest"
    default_enabled: bool = True
    note: str = ""


@dataclass(frozen=True)
class CuratedBackend:
    """A preparation backend as the overlay lists it: its best model first, then alternatives."""

    backend: str
    provider: str
    group: str
    models: tuple[CuratedModel, ...]


# Fast, cheap models that clean text well, best first. Every id was checked against the
# provider's model list. Most curated entries run at the lowest effort a backend supports;
# large reasoning models specify an explicit low effort. Expensive direct-API models start
# disabled by default until opted in.
PREP_CATALOG: tuple[CuratedBackend, ...] = (
    CuratedBackend("openrouter", "OpenRouter", "API", (
        CuratedModel("deepseek/deepseek-v4.1-flash-1214", "DeepSeek V4.1 Flash", "DeepSeek Flash"),
        CuratedModel("~deepseek/deepseek-flash-latest", "DeepSeek Flash Latest", "DeepSeek Latest"),
        CuratedModel("anthropic/claude-haiku-5.5", "Claude Haiku 5.5", "Haiku 5.5"),
    )),
    CuratedBackend("groq", "Groq", "API", (
        CuratedModel("qwen/qwen3.8-27b", "Qwen 3.8 27B", "Qwen 3.8"),
    )),
    CuratedBackend("gemini", "Gemini API", "API", (
        CuratedModel(
            "gemini-helium",
            "Gemini Helium",
            "Helium",
            default_enabled=False,
            note="Direct API, metered",
        ),
        CuratedModel(
            "gemini-4-neon",
            "Gemini 4 Neon",
            "Neon",
            default_enabled=False,
            note="Direct API, metered",
        ),
    )),
    CuratedBackend("openai", "OpenAI", "API", (
        CuratedModel("gpt-6-luna", "GPT-6 Luna", "Luna"),
    )),
    CuratedBackend("antigravity", "Antigravity", "Subscription CLI", (
        CuratedModel("gemini-helium-low", "Gemini Helium", "Helium"),
        CuratedModel("gemini-4-neon-low", "Gemini Neon", "Neon"),
    )),
    CuratedBackend("codex", "Codex", "Subscription CLI", (
        CuratedModel("gpt-6-luna", "GPT-6 Luna", "Luna"),
        CuratedModel("gpt-6.3-astra", "GPT-6.3 Astra, low effort", "Astra (low)", effort="low"),
    )),
    CuratedBackend("claude", "Claude Code", "Subscription CLI", (
        CuratedModel("claude-haiku-5-5", "Claude Haiku 5.5", "Haiku 5.5"),
    )),
    CuratedBackend("pi", "Pi", "Subscription CLI", (
        CuratedModel("", "Pi default model", "Pi"),
    )),
    CuratedBackend("opencode", "OpenCode", "Subscription CLI", (
        CuratedModel(
            "opencode/deepseek-v4.1-flash-free",
            "DeepSeek V4.1 Flash Free",
            "DeepSeek Free",
            default_enabled=True,
            note="Free, variable latency",
        ),
    )),
)


def is_openrouter_free_model(model: str) -> bool:
    """Report whether an OpenRouter model id targets a free endpoint."""
    norm = model.strip().lower()
    return norm == "openrouter/free" or norm.endswith(":free")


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


_CURATED_ENTRY_MAP: dict[str, tuple[CuratedBackend, CuratedModel]] = {
    f"{cb.backend}:{cm.id}": (cb, cm)
    for cb in PREP_CATALOG
    for cm in cb.models
}

_ANTIGRAVITY_SUFFIX_EFFORTS: tuple[str, ...] = ("-low", "-medium", "-high", "-xhigh")
_ANTIGRAVITY_SUFFIXABLE_PREFIXES: tuple[str, ...] = (
    "gemini-helium",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "claude-opus-",
    "claude-sonnet-",
)


def validate_effort(effort: str) -> str:
    """Validate and normalize a preparation effort level."""
    norm = str(effort).strip().lower()
    if norm not in EFFORTS:
        allowed = ", ".join(EFFORTS)
        raise ValueError(f"invalid prep effort {effort!r}; expected one of: {allowed}")
    return norm


def is_curated_entry_id(entry_id: str) -> bool:
    """Report whether ``entry_id`` names a built-in curated preparation entry."""
    return entry_id.strip() in _CURATED_ENTRY_MAP


def curated_default_enabled(entry_id: str) -> bool:
    """Return the default ``enabled`` state for a curated entry id (True for custom/unknown)."""
    curated = _CURATED_ENTRY_MAP.get(entry_id.strip())
    return curated[1].default_enabled if curated is not None else True


def make_entry_id(backend: str, model: str, effort: str = "lowest") -> str:
    """Construct an entry id ``<backend>:<model>[#<effort>]``.

    Custom entries whose backend and model match a curated one but differ in
    effort carry the ``#<effort>`` suffix.
    """
    canonical = resolve_backend(backend)
    if not canonical or canonical not in BACKEND_SPECS:
        raise ValueError(f"unknown preparation backend: {backend}")
    eff = validate_effort(effort)
    base = f"{canonical}:{model.strip()}"
    curated = _CURATED_ENTRY_MAP.get(base)
    if curated is not None and eff != curated[1].effort:
        return f"{base}#{eff}"
    return base


def parse_entry_id(entry_id: str) -> tuple[str, str, str | None]:
    """Parse ``<backend>:<model>[#<effort>]`` into ``(backend, model, effort_or_none)``."""
    raw = entry_id.strip()
    if ":" not in raw:
        raise ValueError(f"invalid prep entry id {entry_id!r}; expected <backend>:<model>")
    raw_backend, rest = raw.split(":", 1)
    canonical = resolve_backend(raw_backend)
    if not canonical or canonical not in BACKEND_SPECS:
        raise ValueError(f"unknown preparation backend in entry id {entry_id!r}: {raw_backend}")
    effort_suffix: str | None = None
    model = rest
    if "#" in rest:
        head, tail = rest.rsplit("#", 1)
        if tail in EFFORTS:
            model = head
            effort_suffix = tail
        else:
            raise ValueError(f"invalid effort suffix in prep entry id {entry_id!r}: {tail!r}")
    return canonical, model, effort_suffix


def default_custom_entry_fields(entry_id: str) -> dict[str, Any]:
    """Derive complete default field values for a custom entry from its id."""
    backend, model, effort_suffix = parse_entry_id(entry_id)
    base_id = f"{backend}:{model}"
    curated = _CURATED_ENTRY_MAP.get(base_id)
    if curated is not None:
        _, cm = curated
        label = cm.name
        short = cm.short
    else:
        cb = curated_backend(backend)
        if model:
            label = model
            short = model.rsplit("/", 1)[-1][:20]
        else:
            label = f"{cb.provider} default" if cb else backend
            short = cb.provider if cb else backend
    return {
        "backend": backend,
        "model": model,
        "effort": effort_suffix or "lowest",
        "label": label,
        "short": short,
        "enabled": True,
        "hidden": False,
    }


def _antigravity_stem(model: str) -> str | None:
    resolved = model.strip()
    if not resolved:
        return None
    for suffix in _ANTIGRAVITY_SUFFIX_EFFORTS:
        if resolved.endswith(suffix):
            return resolved[: -len(suffix)]
    for prefix in _ANTIGRAVITY_SUFFIXABLE_PREFIXES:
        if resolved == prefix or resolved.startswith(prefix):
            return resolved
    return None


def _antigravity_model_for_effort(model: str, effort: str) -> str:
    eff = validate_effort(effort)
    resolved = model.strip()
    if not resolved:
        return ""
    stem = _antigravity_stem(resolved)
    if stem is None:
        return resolved
    if eff == "lowest":
        if any(resolved.endswith(suffix) for suffix in _ANTIGRAVITY_SUFFIX_EFFORTS):
            return resolved
        return f"{stem}-low"
    return f"{stem}-{eff}"


def effort_supported(backend: str, model: str = "") -> bool:
    """Report whether ``backend`` + ``model`` honors custom reasoning effort."""
    canonical = resolve_backend(backend)
    resolved = (model or DEFAULT_MODELS.get(canonical, "")).strip().lower()
    if canonical in {"claude", "codex", "openrouter", "pi"}:
        return True
    if canonical == "antigravity":
        return _antigravity_stem(resolved) is not None
    if canonical == "groq":
        return resolved.startswith("qwen/qwen3")
    if canonical == "gemini":
        return resolved.startswith(("gemini-2.5-", "gemini-3", "gemini-4", "gemini-helium"))
    if canonical == "openai":
        return resolved in {"o1", "o3", "o4-mini", "gpt-5"} or resolved.startswith(
            ("o1-", "o3-", "o4-", "gpt-5-", "gpt-5.", "gpt-6")
        )
    return False


def _pin_from_table(table: Mapping[str, Any] | None) -> PrepPin | None:
    """Extract a ``PrepPin`` from a ``[prep_entries."<id>"]`` table when ``pin_tag`` is set."""
    if not isinstance(table, Mapping):
        return None
    raw_tag = str(table.get("pin_tag", "") or "").strip()
    if not raw_tag:
        return None
    raw_state = str(table.get("pin_state", "") or "").strip().lower()
    state = validate_pin_state(raw_state) if raw_state else "active"
    raw_set_at = str(table.get("pin_set_at", "") or "").strip()
    set_at = validate_pin_date(raw_set_at) if raw_set_at else ""
    return PrepPin(
        tag=raw_tag,
        prompt_usd_per_mtok=float(table.get("pin_prompt_usd_per_mtok", 0.0) or 0.0),
        completion_usd_per_mtok=float(table.get("pin_completion_usd_per_mtok", 0.0) or 0.0),
        discount=float(table.get("pin_discount", 0.0) or 0.0),
        set_at=set_at,
        state=state,
    )


_CUSTOM_ENTRY_DEF_FIELDS: frozenset[str] = frozenset(
    {"backend", "model", "effort", "label", "short"}
)


def _is_custom_entry_definition(table: Mapping[str, Any]) -> bool:
    """Report whether a ``[prep_entries.<id>]`` table defines a custom entry rather than a curated override or pin."""
    return any(key in table for key in _CUSTOM_ENTRY_DEF_FIELDS)


def list_entries(configured: Mapping[str, Any] | None = None) -> list[PrepEntry]:
    """Merge curated catalog entries with custom entries and flag overrides from config/settings."""
    raw_entries = configured.get("prep_entries") if isinstance(configured, Mapping) else None
    overrides: Mapping[str, Any] = raw_entries if isinstance(raw_entries, Mapping) else {}
    entries: list[PrepEntry] = []

    for cb in PREP_CATALOG:
        for cm in cb.models:
            eid = f"{cb.backend}:{cm.id}"
            ov = overrides.get(eid)
            enabled = (
                bool(ov["enabled"])
                if isinstance(ov, Mapping) and "enabled" in ov
                else cm.default_enabled
            )
            hidden = bool(ov["hidden"]) if isinstance(ov, Mapping) and "hidden" in ov else False
            pin = _pin_from_table(ov) if cb.backend == "openrouter" else None
            entries.append(
                PrepEntry(
                    id=eid,
                    backend=cb.backend,
                    model=cm.id,
                    effort=cm.effort,
                    label=cm.name,
                    short=cm.short,
                    enabled=enabled,
                    hidden=hidden,
                    origin="curated",
                    pin=pin,
                    default_enabled=cm.default_enabled,
                    note=cm.note,
                )
            )

    for eid in sorted(overrides):
        if eid in _CURATED_ENTRY_MAP:
            continue
        table = overrides[eid]
        if not isinstance(table, Mapping) or not _is_custom_entry_definition(table):
            continue
        try:
            defaults = default_custom_entry_fields(eid)
        except ValueError:
            raw_be = resolve_backend(str(table.get("backend", "")))
            if not raw_be or raw_be not in BACKEND_SPECS:
                continue
            raw_model = str(table.get("model", "")).strip()
            cb = curated_backend(raw_be)
            defaults = {
                "backend": raw_be,
                "model": raw_model,
                "effort": "lowest",
                "label": raw_model or (f"{cb.provider} default" if cb else raw_be),
                "short": (raw_model.rsplit("/", 1)[-1][:20] if raw_model else (cb.provider if cb else raw_be)),
                "enabled": True,
                "hidden": False,
            }
        backend = resolve_backend(str(table.get("backend") or defaults["backend"]))
        if not backend or backend not in BACKEND_SPECS:
            continue
        model = str(table["model"]) if "model" in table and table["model"] is not None else str(defaults["model"])
        effort = validate_effort(str(table.get("effort") or defaults["effort"]))
        label = str(table.get("label") or "").strip() or str(defaults["label"])
        short = str(table.get("short") or "").strip() or str(defaults["short"])
        enabled = bool(table["enabled"]) if "enabled" in table else True
        hidden = bool(table["hidden"]) if "hidden" in table else False
        pin = _pin_from_table(table) if backend == "openrouter" else None
        entries.append(
            PrepEntry(
                id=eid,
                backend=backend,
                model=model,
                effort=effort,
                label=label,
                short=short,
                enabled=enabled,
                hidden=hidden,
                origin="custom",
                pin=pin,
            )
        )

    return entries


def prep_config_errors(configured: Mapping[str, Any] | None) -> list[str]:
    """Return clear errors for any configured prep entry reference that no longer exists.

    Checks ``prep.entry``, ``prep.fallback_entry``, provider pins, and ``prep_entries``
    overrides against the active curated and valid custom entries.
    """
    if not isinstance(configured, Mapping):
        return []
    known_ids = {entry.id for entry in list_entries(configured)}
    errors: list[str] = []
    prep_cfg = configured.get("prep", {})
    if isinstance(prep_cfg, Mapping):
        entry_id = str(prep_cfg.get("entry", "")).strip()
        if entry_id and entry_id not in known_ids:
            errors.append(f"prep.entry references unknown prep entry '{entry_id}'")
        fb_id = str(prep_cfg.get("fallback_entry", "")).strip()
        if fb_id and fb_id not in known_ids:
            errors.append(f"prep.fallback_entry references unknown prep entry '{fb_id}'")

    raw_entries = configured.get("prep_entries")
    if isinstance(raw_entries, Mapping):
        for eid in sorted(raw_entries):
            if eid in known_ids:
                continue
            table = raw_entries[eid]
            if not isinstance(table, Mapping):
                continue
            if str(table.get("pin_tag", "") or "").strip():
                errors.append(f"provider pin references unknown prep entry '{eid}'")
            else:
                errors.append(f"prep_entries override references unknown prep entry '{eid}'")
    return errors


def prep_config_error(configured: Mapping[str, Any] | None) -> str:
    """Return a single human-readable error string for unknown prep entry references, or empty."""
    return "; ".join(prep_config_errors(configured))


def prep_badge(backend: str, model: str = "") -> str:
    """Short privacy badge for a preparation backend or entry."""
    claims = backend_privacy_claims(backend, model=model)
    if claims.get("training") == "none" and claims.get("retention") == "zero":
        return "ZDR"
    if claims.get("training") == "none":
        return "no training"
    return ""


def resolve_prep_targets(
    configured: Mapping[str, Any],
    *,
    reason_fn: Callable[[str], str] | None = None,
) -> tuple[PrepTarget, PrepTarget | None, str]:
    """Resolve ``(primary_target, fallback_target, primary_unavailable_reason)`` for a reading.

    When ``prep.enabled`` is false, returns a deterministic target with no fallback.
    Otherwise resolves ``prep.entry`` when it names an enabled entry whose backend is
    available (or when unavailable and a usable ``prep.fallback_entry`` is configured),
    else falls back to ``prep.backend`` / ``prep.model``.
    """
    prep_cfg = configured.get("prep", {}) if isinstance(configured, Mapping) else {}
    if not bool(prep_cfg.get("enabled", False)):
        return PrepTarget(entry_id="", backend="none", model="", effort="lowest"), None, ""

    get_reason = unavailable_reason if reason_fn is None else reason_fn
    entries = {entry.id: entry for entry in list_entries(configured)}

    def _resolve_fallback(
        primary_backend: str,
        primary_model: str,
        primary_effort: str,
        primary_entry_id: str,
    ) -> PrepTarget | None:
        fb_id = str(prep_cfg.get("fallback_entry", "")).strip()
        if not fb_id:
            return None
        fb = entries.get(fb_id)
        if fb is None or not fb.enabled:
            return None
        if get_reason(fb.backend):
            return None
        if primary_entry_id and fb.id == primary_entry_id:
            return None
        if (
            not primary_entry_id
            and (fb.backend, fb.model, fb.effort) == (primary_backend, primary_model, primary_effort)
        ):
            return None
        return PrepTarget(
            entry_id=fb.id,
            backend=fb.backend,
            model=fb.model,
            effort=fb.effort,
            pin=fb.pin,
        )

    entry_id = str(prep_cfg.get("entry", "")).strip()
    if entry_id:
        entry = entries.get(entry_id)
        if entry is None:
            return (
                PrepTarget(entry_id=entry_id, backend="none", model="", effort="lowest"),
                None,
                f"prep.entry references unknown prep entry '{entry_id}'",
            )
        if entry.enabled:
            reason = get_reason(entry.backend)
            fb = _resolve_fallback(entry.backend, entry.model, entry.effort, entry.id)
            if not reason:
                return (
                    PrepTarget(
                        entry_id=entry.id,
                        backend=entry.backend,
                        model=entry.model,
                        effort=entry.effort,
                        pin=entry.pin,
                    ),
                    fb,
                    "",
                )
            if fb is not None:
                return (
                    PrepTarget(
                        entry_id=entry.id,
                        backend=entry.backend,
                        model=entry.model,
                        effort=entry.effort,
                        pin=entry.pin,
                    ),
                    fb,
                    reason,
                )

    backend = effective_backend(True, str(prep_cfg.get("backend", "")))
    if not backend:
        return PrepTarget(entry_id="", backend="", model="", effort="lowest"), None, ""
    resolved_model = str(prep_cfg.get("model", "")).strip()
    if not resolved_model:
        cb = curated_backend(backend)
        if cb is not None:
            enabled_curated = next(
                (
                    m
                    for m in cb.models
                    if (cand := entries.get(f"{cb.backend}:{m.id}")) is not None and cand.enabled
                ),
                None,
            )
            if enabled_curated is not None:
                resolved_model = enabled_curated.id
        if not resolved_model:
            resolved_model = DEFAULT_MODELS.get(backend, "")
    legacy_id = make_entry_id(backend, resolved_model, "lowest") if backend in BACKEND_SPECS else ""
    legacy_entry = entries.get(legacy_id) if legacy_id else None
    legacy_pin = legacy_entry.pin if (legacy_entry is not None and legacy_entry.enabled) else None
    fb = _resolve_fallback(backend, resolved_model, "lowest", legacy_id)
    return (
        PrepTarget(
            entry_id=legacy_id,
            backend=backend,
            model=resolved_model,
            effort="lowest",
            pin=legacy_pin,
        ),
        fb,
        "",
    )


def describe_entries(
    configured: Mapping[str, Any],
    *,
    reason_fn: Callable[[str], str] | None = None,
) -> tuple[list[dict[str, Any]], str, str]:
    """Return ``(entry_dicts, effective_entry_id, fallback_entry_id)`` for snapshots and CLI."""
    get_reason = unavailable_reason if reason_fn is None else reason_fn
    entries = list_entries(configured)
    by_id = {entry.id: entry for entry in entries}
    prep_cfg = configured.get("prep", {}) if isinstance(configured, Mapping) else {}
    configured_entry = str(prep_cfg.get("entry", "")).strip()
    fallback_entry = str(prep_cfg.get("fallback_entry", "")).strip()

    reason_cache: dict[str, str] = {}

    def _reason(backend: str) -> str:
        if backend not in reason_cache:
            reason_cache[backend] = get_reason(backend)
        return reason_cache[backend]

    selected_obj = by_id.get(configured_entry) if configured_entry else None
    if configured_entry and selected_obj is None:
        effective_entry_id = ""
    elif selected_obj is not None and selected_obj.enabled and not _reason(selected_obj.backend):
        effective_entry_id = selected_obj.id
    else:
        configured_prep = resolve_backend(str(prep_cfg.get("backend", "")))
        prep_on = configured_prep if configured_prep not in {"", "none"} else ""
        default_backend = prep_on or "openrouter"
        default_curated = curated_backend(default_backend)
        default_model = str(prep_cfg.get("model", "")).strip() if prep_on else ""
        if not default_model and default_curated is not None:
            enabled_model = next(
                (
                    m
                    for m in default_curated.models
                    if (cand := by_id.get(f"{default_curated.backend}:{m.id}")) is not None
                    and cand.enabled
                ),
                None,
            )
            if enabled_model is not None:
                default_model = enabled_model.id
                effective_entry_id = make_entry_id(default_backend, default_model)
            else:
                effective_entry_id = ""
        elif default_backend in BACKEND_SPECS:
            effective_entry_id = make_entry_id(default_backend, default_model)
        else:
            effective_entry_id = ""

    rows: list[dict[str, Any]] = []
    for entry in entries:
        cb = curated_backend(entry.backend)
        reason = _reason(entry.backend)
        rows.append(
            {
                "id": entry.id,
                "backend": entry.backend,
                "model": entry.model,
                "effort": entry.effort,
                "label": entry.label,
                "short": entry.short,
                "provider": cb.provider if cb else entry.backend,
                "group": cb.group if cb else "API",
                "origin": entry.origin,
                "enabled": entry.enabled,
                "default_enabled": entry.default_enabled,
                "hidden": entry.hidden,
                "note": entry.note,
                "available": not reason,
                "reason": reason,
                "badge": prep_badge(entry.backend, entry.model),
                "effort_supported": effort_supported(entry.backend, entry.model),
                "pin": entry.pin.to_dict() if entry.pin is not None else None,
            }
        )
    return rows, effective_entry_id, fallback_entry


def default_openrouter_model(configured: Mapping[str, Any]) -> str:
    """Resolve the default OpenRouter model for ``fari prep providers [MODEL]``."""
    rows, effective_entry_id, _ = describe_entries(configured)
    by_id = {row["id"]: row for row in rows}
    selected = by_id.get(effective_entry_id)
    if selected is not None and selected.get("backend") == "openrouter" and selected.get("model"):
        return str(selected["model"])
    prep_cfg = configured.get("prep", {}) if isinstance(configured, Mapping) else {}
    if resolve_backend(str(prep_cfg.get("backend", ""))) == "openrouter":
        configured_model = str(prep_cfg.get("model", "")).strip()
        if configured_model:
            return configured_model
    return DEFAULT_MODELS["openrouter"]


def endpoints_cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    """Return ``$XDG_CACHE_HOME/fari/openrouter-endpoints``."""
    env = os.environ if environ is None else environ
    raw = (env.get("XDG_CACHE_HOME") or os.environ.get("XDG_CACHE_HOME") or "").strip()
    base = Path(raw) if raw else (Path.home() / ".cache")
    return base / "fari" / "openrouter-endpoints"


def endpoints_cache_path(model: str, environ: Mapping[str, str] | None = None) -> Path:
    """Return the per-model JSON cache path for OpenRouter ZDR endpoints."""
    encoded = urllib.parse.quote(model.strip(), safe="")
    return endpoints_cache_dir(environ) / f"{encoded}.json"


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def read_cached_endpoints(
    model: str,
    environ: Mapping[str, str] | None = None,
) -> tuple[datetime | None, list[OpenRouterEndpoint]] | None:
    """Read cached ZDR endpoints for ``model``, or return ``None`` when absent or unreadable."""
    path = endpoints_cache_path(model, environ)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    fetched_at = _parse_iso_utc(payload.get("fetched_at"))
    raw_items = payload.get("endpoints")
    if not isinstance(raw_items, list):
        return None
    endpoints: list[OpenRouterEndpoint] = []
    for item in raw_items:
        if isinstance(item, Mapping):
            try:
                endpoints.append(OpenRouterEndpoint.from_dict(item))
            except (TypeError, ValueError):
                continue
    return fetched_at, endpoints


def write_cached_endpoints(
    model: str,
    endpoints: Sequence[OpenRouterEndpoint],
    *,
    fetched_at: datetime | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Atomically cache parsed ZDR endpoints for ``model`` under ``$XDG_CACHE_HOME``."""
    target = endpoints_cache_path(model, environ)
    target.parent.mkdir(parents=True, exist_ok=True)
    stamp = (datetime.now(UTC) if fetched_at is None else fetched_at.astimezone(UTC)).isoformat()
    payload = {
        "schema": OPENROUTER_ENDPOINTS_CACHE_SCHEMA,
        "model": model.strip(),
        "fetched_at": stamp,
        "endpoints": [ep.to_dict() for ep in endpoints],
    }
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return target


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _extract_p50(value: Any) -> float | None:
    if isinstance(value, Mapping):
        return _safe_float(value.get("p50"))
    return _safe_float(value)


def _typical_prep_estimate(
    prompt_usd_per_mtok: float,
    completion_usd_per_mtok: float,
    p50_latency_ms: float | None,
    throughput_tps: float | None,
) -> tuple[float | None, float]:
    """Estimate duration (seconds) and cost (USD) for a 600-in / 550-out prep call."""
    est_cost = (
        TYPICAL_PREP_INPUT_TOKENS * prompt_usd_per_mtok
        + TYPICAL_PREP_OUTPUT_TOKENS * completion_usd_per_mtok
    ) / 1_000_000.0
    if p50_latency_ms is not None and throughput_tps is not None and throughput_tps > 0.0:
        est_secs: float | None = (p50_latency_ms / 1000.0) + (
            TYPICAL_PREP_OUTPUT_TOKENS / throughput_tps
        )
    else:
        est_secs = None
    return est_secs, est_cost


def parse_openrouter_endpoints(
    model: str,
    endpoints_payload: Mapping[str, Any],
    zdr_payload: Mapping[str, Any],
) -> list[OpenRouterEndpoint]:
    """Filter OpenRouter model endpoints to ZDR-eligible ones and sort by estimated time."""
    target_model = model.strip()
    zdr_tags: set[str] = set()
    zdr_data = zdr_payload.get("data", []) if isinstance(zdr_payload, Mapping) else []
    if isinstance(zdr_data, list):
        for item in zdr_data:
            if not isinstance(item, Mapping):
                continue
            item_model = str(item.get("model_id") or item.get("id") or "").strip()
            if item_model != target_model:
                continue
            tag = str(item.get("tag") or "").strip().lower()
            if tag:
                zdr_tags.add(tag)

    raw_data = endpoints_payload.get("data", {}) if isinstance(endpoints_payload, Mapping) else {}
    if isinstance(raw_data, Mapping):
        raw_endpoints = raw_data.get("endpoints", [])
    elif isinstance(raw_data, list):
        raw_endpoints = raw_data
    else:
        raw_endpoints = []

    results: list[OpenRouterEndpoint] = []
    seen_tags: set[str] = set()
    for ep in raw_endpoints if isinstance(raw_endpoints, list) else []:
        if not isinstance(ep, Mapping):
            continue
        tag = str(ep.get("tag") or "").strip()
        if not tag or tag.lower() not in zdr_tags or tag.lower() in seen_tags:
            continue
        seen_tags.add(tag.lower())
        pricing = ep.get("pricing") if isinstance(ep.get("pricing"), Mapping) else {}
        prompt_per_tok = _safe_float(pricing.get("prompt")) or 0.0
        completion_per_tok = _safe_float(pricing.get("completion")) or 0.0
        prompt_mtok = prompt_per_tok * 1_000_000.0
        completion_mtok = completion_per_tok * 1_000_000.0
        discount = _safe_float(pricing.get("discount")) or 0.0
        overrides = pricing.get("overrides") if "overrides" in pricing else None
        p50_latency_ms = _extract_p50(ep.get("latency_last_30m"))
        throughput_tps = _extract_p50(ep.get("throughput_last_30m"))
        uptime_pct = _safe_float(ep.get("uptime_last_30m"))
        est_secs, est_cost = _typical_prep_estimate(
            prompt_mtok, completion_mtok, p50_latency_ms, throughput_tps
        )
        results.append(
            OpenRouterEndpoint(
                model=target_model,
                tag=tag,
                provider_name=str(ep.get("provider_name") or tag.split("/", 1)[0]).strip(),
                prompt_usd_per_mtok=prompt_mtok,
                completion_usd_per_mtok=completion_mtok,
                discount=discount,
                overrides=overrides,
                p50_latency_ms=p50_latency_ms,
                throughput_tps=throughput_tps,
                uptime_pct=uptime_pct,
                estimated_seconds=est_secs,
                estimated_cost_usd=est_cost,
                zdr=True,
            )
        )

    results.sort(
        key=lambda item: (
            item.estimated_seconds is None,
            item.estimated_seconds if item.estimated_seconds is not None else float("inf"),
            item.estimated_cost_usd,
            item.tag,
        )
    )
    return results


def _extract_openrouter_alias_target(
    alias_model: str,
    models_payload: Mapping[str, Any],
) -> str:
    """Resolve an OpenRouter ``~`` alias model id to its ``alias_target.slug`` from ``/models``."""
    raw_items = models_payload.get("data", []) if isinstance(models_payload, Mapping) else []
    if not isinstance(raw_items, list):
        return ""
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        if str(item.get("id") or "").strip() != alias_model:
            continue
        target = item.get("alias_target")
        if isinstance(target, Mapping):
            slug = str(target.get("slug") or "").strip()
            if slug:
                return slug
    return ""


def _get_json(url: str, headers: Mapping[str, str], timeout: float) -> dict[str, Any]:
    parsed = _http_request_json(
        "GET",
        url,
        headers=headers,
        timeout=timeout,
        error_prefix="OpenRouter request failed",
    )
    return parsed if isinstance(parsed, dict) else {"data": parsed}


def fetch_openrouter_endpoints(
    model: str,
    *,
    api_key: str | None = None,
    keys_config: Mapping[str, Any] | None = None,
    timeout: float = 15.0,
    fetcher: Callable[[str, dict[str, str], float], dict[str, Any]] | None = None,
    write_cache: bool = True,
    now: datetime | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[OpenRouterEndpoint]:
    """Fetch ZDR-eligible OpenRouter endpoints for ``model`` and cache them."""
    target_model = model.strip()
    if not target_model:
        raise ValueError("OpenRouter model id cannot be empty")
    key = api_key
    if key is None:
        try:
            cred = credentials.resolve_credential(
                "openrouter",
                auth_host=OPENROUTER_HOST,
                env_vars=BACKEND_SPECS["openrouter"].env_vars,
                keys_config=keys_config,
                environ=environ,
            )
            key = cred.secret
        except ValueError:
            if fetcher is None:
                raise
            key = ""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    do_get = _get_json if fetcher is None else fetcher
    quoted_model = "/".join(
        urllib.parse.quote(part, safe="") for part in target_model.split("/")
    )
    endpoints_url = f"{OPENROUTER_API_BASE}/models/{quoted_model}/endpoints"
    zdr_url = f"{OPENROUTER_API_BASE}/endpoints/zdr"
    endpoints_payload = do_get(endpoints_url, headers, timeout)
    zdr_payload = do_get(zdr_url, headers, timeout)
    parsed = parse_openrouter_endpoints(target_model, endpoints_payload, zdr_payload)
    if not parsed and target_model.startswith("~"):
        models_payload = do_get(f"{OPENROUTER_API_BASE}/models", headers, timeout)
        alias_slug = _extract_openrouter_alias_target(target_model, models_payload)
        if alias_slug and alias_slug != target_model:
            quoted_alias = "/".join(
                urllib.parse.quote(part, safe="") for part in alias_slug.split("/")
            )
            alias_endpoints_url = f"{OPENROUTER_API_BASE}/models/{quoted_alias}/endpoints"
            alias_payload = do_get(alias_endpoints_url, headers, timeout)
            alias_parsed = parse_openrouter_endpoints(alias_slug, alias_payload, zdr_payload)
            parsed = [
                OpenRouterEndpoint(
                    model=target_model,
                    tag=ep.tag,
                    provider_name=ep.provider_name,
                    prompt_usd_per_mtok=ep.prompt_usd_per_mtok,
                    completion_usd_per_mtok=ep.completion_usd_per_mtok,
                    discount=ep.discount,
                    overrides=ep.overrides,
                    p50_latency_ms=ep.p50_latency_ms,
                    throughput_tps=ep.throughput_tps,
                    uptime_pct=ep.uptime_pct,
                    estimated_seconds=ep.estimated_seconds,
                    estimated_cost_usd=ep.estimated_cost_usd,
                    zdr=ep.zdr,
                )
                for ep in alias_parsed
            ]
    if write_cache:
        try:
            write_cached_endpoints(target_model, parsed, fetched_at=now, environ=environ)
        except OSError:
            pass
    return parsed


def _normalize_provider_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.strip().lower())


def _provider_matches_pin(response_provider: str | None, pin_tag: str) -> bool:
    """Compare an OpenRouter response ``provider`` value against a pinned endpoint tag."""
    if not response_provider or not response_provider.strip():
        return True
    resp = response_provider.strip().lower()
    tag = pin_tag.strip().lower()
    if resp == tag:
        return True
    if "/" in resp:
        return False
    pin_provider = tag.split("/", 1)[0]
    return _normalize_provider_id(resp) == _normalize_provider_id(pin_provider)


def evaluate_pin_against_endpoints(
    pin: PrepPin,
    endpoints: Sequence[OpenRouterEndpoint],
) -> str | None:
    """Return an end reason when a refreshed ZDR endpoints list invalidates ``pin``."""
    matched = next((ep for ep in endpoints if ep.tag.lower() == pin.tag.lower()), None)
    if matched is None:
        return f"endpoint {pin.tag} is no longer listed as a ZDR endpoint"
    if pin.discount > 0.0 and matched.discount + 1e-6 < pin.discount:
        return f"discount for {pin.tag} dropped from {pin.discount:g} to {matched.discount:g}"
    prompt_cap = pin.prompt_usd_per_mtok * (1.0 + PIN_REFRESH_PRICE_REL_TOLERANCE) + 1e-6
    completion_cap = pin.completion_usd_per_mtok * (1.0 + PIN_REFRESH_PRICE_REL_TOLERANCE) + 1e-6
    if matched.prompt_usd_per_mtok > prompt_cap or matched.completion_usd_per_mtok > completion_cap:
        return (
            f"price for {pin.tag} rose from "
            f"${pin.prompt_usd_per_mtok:g}/${pin.completion_usd_per_mtok:g} to "
            f"${matched.prompt_usd_per_mtok:g}/${matched.completion_usd_per_mtok:g} per Mtok"
        )
    return None


def evaluate_pin_against_response(
    pin: PrepPin,
    payload: Mapping[str, Any],
) -> str | None:
    """Return an end reason when a pinned OpenRouter response shows fallback or higher cost."""
    raw_provider = payload.get("provider")
    provider_str = str(raw_provider).strip() if isinstance(raw_provider, str) else None
    if provider_str and not _provider_matches_pin(provider_str, pin.tag):
        return f"served by {provider_str} instead of pinned {pin.tag}"
    usage_obj = payload.get("usage")
    if isinstance(usage_obj, Mapping):
        actual_cost = _safe_float(usage_obj.get("cost"))
        if actual_cost is None:
            actual_cost = _safe_float(usage_obj.get("total_cost"))
        prompt_tokens = _safe_float(usage_obj.get("prompt_tokens"))
        completion_tokens = _safe_float(usage_obj.get("completion_tokens"))
        if (
            actual_cost is not None
            and prompt_tokens is not None
            and completion_tokens is not None
            and (prompt_tokens + completion_tokens) > 0.0
        ):
            expected_cost = (
                prompt_tokens * pin.prompt_usd_per_mtok
                + completion_tokens * pin.completion_usd_per_mtok
            ) / 1_000_000.0
            threshold = max(
                expected_cost * (1.0 + PIN_PRICE_REL_TOLERANCE),
                expected_cost + PIN_PRICE_ABS_TOLERANCE_USD,
            )
            if actual_cost > threshold:
                return (
                    f"effective cost ${actual_cost:.6f} exceeded pinned estimate "
                    f"${expected_cost:.6f} for {pin.tag}"
                )
    return None


class PinGuard:
    """Thread-safe runtime guard for one pinned OpenRouter preparation entry."""

    def __init__(
        self,
        entry_id: str,
        model: str,
        pin: PrepPin,
        *,
        surface: str = "cli",
        route: str = "unknown",
        run_id: str | None = None,
        settings_path: Path | None = None,
        config_path: Path | None = None,
        on_notice: Callable[[str], None] | None = None,
        endpoints_fetcher: Callable[[str, dict[str, str], float], dict[str, Any]] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        extra_secrets: Iterable[str] = (),
        environ: Mapping[str, str] | None = None,
        keep_logs: bool = True,
    ) -> None:
        self.entry_id = entry_id
        self.model = model
        self.pin = pin
        self.surface = surface
        self.route = route
        self.run_id = run_id
        self.settings_path = settings_path
        self.config_path = config_path
        self.on_notice = on_notice
        self.endpoints_fetcher = endpoints_fetcher
        self._now_fn = (lambda: datetime.now(UTC)) if now_fn is None else now_fn
        self._extra_secrets = tuple(extra_secrets)
        self._environ = environ
        self._keep_logs = bool(keep_logs)
        self._lock = threading.Lock()
        self._ended = not pin.active
        self._daily_checked = False
        self.end_notice: str | None = None
        self.end_reason: str | None = None

    @property
    def ended(self) -> bool:
        with self._lock:
            return self._ended

    def _cache_needs_refresh(self, now: datetime) -> bool:
        cached = read_cached_endpoints(self.model, environ=self._environ)
        if cached is not None:
            fetched_at, _ = cached
            if fetched_at is None:
                return True
            return (now - fetched_at) >= timedelta(seconds=ENDPOINT_CACHE_TTL_SECONDS)
        if self.endpoints_fetcher is not None:
            return True
        if not self.pin.set_at:
            return True
        try:
            pinned_day = date.fromisoformat(self.pin.set_at)
        except ValueError:
            return True
        return pinned_day < now.date()

    def active_pin(self, *, api_key: str | None = None) -> PrepPin | None:
        """Return the active pin, performing at most one daily cache refresh when stale."""
        should_refresh = False
        now = self._now_fn()
        with self._lock:
            if self._ended or not self.pin.active:
                return None
            if not self._daily_checked:
                self._daily_checked = True
                should_refresh = self._cache_needs_refresh(now)
        if should_refresh:
            try:
                refreshed = fetch_openrouter_endpoints(
                    self.model,
                    api_key=api_key,
                    fetcher=self.endpoints_fetcher,
                    write_cache=True,
                    now=now,
                    environ=self._environ,
                )
            except (OSError, ValueError):
                refreshed = None
            if refreshed is not None:
                reason = evaluate_pin_against_endpoints(self.pin, refreshed)
                if reason is not None:
                    self.mark_ended(reason)
                    return None
        with self._lock:
            return None if self._ended else self.pin

    def check_response(self, payload: Mapping[str, Any]) -> str | None:
        """Inspect a pinned OpenRouter response and mark the pin ended on mismatch or overrun."""
        with self._lock:
            if self._ended:
                return None
        reason = evaluate_pin_against_response(self.pin, payload)
        if reason is not None:
            self.mark_ended(reason)
        return reason

    def mark_ended(self, reason: str) -> bool:
        """Persist ``pin_state = ended`` and emit warning + telemetry at most once."""
        with self._lock:
            if self._ended:
                return False
            self._ended = True
            self.end_reason = reason

        from . import config as configlib

        transitioned = True
        try:
            transitioned = configlib.mark_prep_pin_ended(
                self.entry_id,
                pin=self.pin,
                path=self.settings_path,
                environ=dict(self._environ) if self._environ is not None else None,
                config_path=self.config_path,
            )
        except OSError:
            transitioned = True

        if not transitioned:
            return False

        notice = f"Promotion for {self.pin.tag} ended; using the fastest available"
        with self._lock:
            self.end_notice = notice
        if self._keep_logs:
            try:
                telemetry.record_prep_pin_ended(
                    prep_entry=self.entry_id,
                    pin_tag=self.pin.tag,
                    reason=reason,
                    surface=self.surface,
                    route=self.route,
                    run_id=self.run_id,
                    extra_secrets=self._extra_secrets,
                )
            except OSError:
                pass
        if self.on_notice is not None:
            self.on_notice(notice)
        else:
            print(f"fari: {notice}", file=sys.stderr)
        return True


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


def estimate_prep_usd(
    backend: str,
    chars: int,
    *,
    declared_tier: str = "unknown",
    model: str = "",
) -> float:
    """Conservative USD estimate for metered API preparation backends."""
    if declared_tier == "free":
        return 0.0
    canonical = resolve_backend(backend)
    spec = BACKEND_SPECS.get(canonical)
    if spec is None or spec.cost_basis in ("subscription", "free"):
        return 0.0
    if canonical == "openrouter" and is_openrouter_free_model(model):
        return 0.0
    return max(0, chars) * spec.usd_per_char


def backend_privacy_claims(
    backend: str,
    *,
    declared_tier: str = "unknown",
    model: str = "",
) -> dict[str, str]:
    """Return baseline privacy claims for a preparation backend or entry."""
    canonical = resolve_backend(backend)
    if canonical in {"", "none", "deterministic"}:
        return {"training": "none", "retention": "zero"}
    spec = BACKEND_SPECS.get(canonical)
    if spec is None:
        return {"training": "unknown", "retention": "unknown"}
    return spec.privacy_claims(declared_tier, model=model)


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
        def kill() -> None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        # The command leads its own session, so an interrupt reaches it only from here.
        cancel = _ACTIVE_CANCEL.get()
        if cancel is not None:
            cancel.register_closer(kill)
        try:
            output, _ = process.communicate(text, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            kill()
            partial, _ = process.communicate()
            error.output = partial
            raise
        except BaseException:
            kill()
            raise
        finally:
            if cancel is not None:
                cancel.unregister_closer(kill)
        if cancel is not None and cancel.is_cancelled:
            raise InterruptedError("cancelled")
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


_PI_THINKING_MAP: dict[str, str] = {
    "lowest": "off",
    "low": "low",
    "medium": "medium",
    "high": "high",
}

_CLAUDE_EFFORT_MAP: dict[str, str] = {
    "lowest": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
}

_CODEX_EFFORT_MAP: dict[str, str] = {
    "lowest": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
}

_HTTP_EFFORT_MAP: dict[str, str] = {
    "lowest": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
}


def build_expressive_instruction(
    expression: str,
    dialect: dialects.DialectProfile,
    *,
    is_first: bool = True,
) -> str:
    """Build the compact expressive prep prompt with verbatim rules, listening-bar rules, and dialect profile."""
    parts = [
        EXPRESSIVE_BASE_INSTRUCTION,
        (
            "Split CHUNK into ordered JSON segments. A first-person narrator who also speaks is "
            'one speaker (use their canonical name, not narrator plus character); otherwise use '
            '"narrator" for narration. Attribute every quoted speech to the right speaker. Put '
            'songs or poetry in their own segment with kind "verse" and preserve line breaks. '
            "Keep attribution words in the narration. For example, in 'Go, said Elena', "
            "Elena speaks 'Go' and the narrator reads 'said Elena'. Reuse the cast's exact names. "
            "When narration and quoted speech share one segment, keep their quotation marks. "
            "Put only pure spoken text in text, never markup or stage directions."
        ),
    ]
    if expression == "speakers":
        parts.append('Leave delivery as "" and cues as [].')
    else:
        parts.append(
            "Split a speaker's turn into consecutive segments when the mood or pace shifts. "
            "Set delivery to 2 to 5 plain words of tone or pace, or empty string for ordinary "
            'narration. Put allowed point cues only in cues as {"at": <char offset into text>, "cue": "<name>"}.'
        )
    parts.append(dialect.prompt_block(expression))
    if is_first:
        parts.append(
            'Return JSON only: {"title": "<2-6 words>", '
            '"brief": {"kind": "...", "register": "...", "narrator": "<narrator name>", '
            '"cast": [{"name": "...", "voice_hint": "short phrase like female, warm"}], '
            '"lexicon": {"word": "respelling"}}, '
            '"segments": [{"speaker": "...", "delivery": "...", '
            '"kind": "prose|dialogue|heading|verse|footnote|code", "text": "...", '
            '"cues": [{"at": 0, "cue": "pause"}]}]}.'
        )
    else:
        parts.append(
            'Return JSON only: {"brief": {"cast": [{"name": "...", "voice_hint": "..."}], '
            '"lexicon": {}}, "segments": [{"speaker": "...", "delivery": "...", '
            '"kind": "prose|dialogue|heading|verse|footnote|code", "text": "...", '
            '"cues": []}]}. Keep canonical speaker names from the document brief, use the '
            "brief's narrator name for narration, and include in brief only newly introduced "
            "speakers or lexicon terms."
        )
    return "\n\n".join(parts)


def build_expressive_user_text(
    chunk: str,
    *,
    opening_excerpt: str | None = None,
    brief_context: script.DocumentBrief | None = None,
) -> str:
    """Format the user message for an expressive prep chunk with optional excerpt or brief context."""
    if opening_excerpt:
        excerpt = opening_excerpt[:OPENING_EXCERPT_CHARS].strip()
        return (
            "OPENING EXCERPT (read-only context for the document brief; segment only CHUNK below):\n"
            f"{excerpt}\n\n"
            "CHUNK:\n"
            f"{chunk}"
        )
    if brief_context is not None:
        ctx_json = json.dumps(brief_context.prompt_context(), ensure_ascii=False)
        return (
            "DOCUMENT BRIEF (read-only context; keep canonical speaker names):\n"
            f"{ctx_json}\n\n"
            "CHUNK:\n"
            f"{chunk}"
        )
    return f"CHUNK:\n{chunk}"


def extract_first_json_object(raw: str) -> dict[str, Any]:
    """Extract and parse the first JSON object from ``raw`` (handling prose or fences)."""
    decoder = json.JSONDecoder()
    idx = raw.find("{")
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(raw, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = raw.find("{", idx + 1)
    raise ValueError("preparation output did not contain a JSON object")


def _parse_raw_cues(raw_cues: Any, text_len: int) -> tuple[script.PointCue, ...]:
    if not isinstance(raw_cues, list):
        return ()
    parsed: list[script.PointCue] = []
    for item in raw_cues:
        if not isinstance(item, Mapping):
            continue
        raw_at = item.get("at")
        raw_cue = item.get("cue")
        if isinstance(raw_at, bool) or raw_at is None or not isinstance(raw_cue, str):
            continue
        try:
            at = int(raw_at)
        except (TypeError, ValueError):
            continue
        cue = raw_cue.strip().lower()
        if not cue:
            continue
        at = max(0, min(text_len, at))
        parsed.append(script.PointCue(at=at, cue=cue))
    return script.normalize_cues(parsed)


def parse_expressive_payload(
    raw_or_obj: str | Mapping[str, Any],
    *,
    expression: str,
) -> tuple[list[PreparedSegment], script.DocumentBrief | None, str | None]:
    """Parse an expressive JSON payload into ordered segments, optional brief, and optional title."""
    obj = extract_first_json_object(raw_or_obj) if isinstance(raw_or_obj, str) else raw_or_obj
    if not isinstance(obj, Mapping):
        raise ValueError("expressive preparation returned a non-object payload")
    raw_segments = obj.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("expressive preparation returned no segments")

    segments: list[PreparedSegment] = []
    for item in raw_segments:
        if not isinstance(item, Mapping):
            continue
        raw_text = item.get("text")
        if not isinstance(raw_text, str):
            continue
        seg_text = clean(raw_text).strip()
        if not seg_text:
            continue
        speaker = " ".join(str(item.get("speaker") or "narrator").split()) or "narrator"
        kind = script.effective_kind(str(item.get("kind") or script.DEFAULT_KIND).strip().lower())
        if expression == "speakers":
            delivery = ""
            cues: tuple[script.PointCue, ...] = ()
        else:
            delivery = str(item.get("delivery") or "").strip()
            cues = _parse_raw_cues(item.get("cues"), len(seg_text))
        segments.append(
            PreparedSegment(
                speaker=speaker,
                delivery=delivery,
                kind=kind,
                text=seg_text,
                cues=cues,
            )
        )
    if not segments:
        raise ValueError("expressive preparation returned only empty segments")

    brief_obj: script.DocumentBrief | None = None
    raw_brief = obj.get("brief")
    if isinstance(raw_brief, Mapping):
        brief_obj = script.DocumentBrief.from_dict(raw_brief)

    raw_title = obj.get("title")
    title = (
        " ".join(raw_title.split())[:120]
        if isinstance(raw_title, str) and " ".join(raw_title.split())
        else None
    )
    return segments, brief_obj, title


def build_pi_argv(
    model: str,
    effort: str = "lowest",
    *,
    instruction: str | None = None,
) -> tuple[str, ...]:
    """Build CLI argument vector for ``pi`` (excluding the executable name)."""
    thinking = _PI_THINKING_MAP[validate_effort(effort)]
    arguments: tuple[str, ...] = (
        "--print", "--no-tools", "--no-context-files", "--no-skills",
        "--no-extensions", "--no-mcp", "--no-prompt-templates", "--no-session",
        "--thinking", thinking, "--system-prompt", HARNESS_SYSTEM_PROMPT,
    )
    if model:
        arguments += ("--model", model)
    return (*arguments, "--", INSTRUCTION if instruction is None else instruction)


def pi(
    text: str,
    model: str,
    timeout: float,
    *,
    effort: str = "lowest",
    instruction: str | None = None,
) -> PrepOutput:
    argv = build_pi_argv(model, effort=effort, instruction=instruction)
    if instruction is None:
        return PrepOutput(text=CLIProvider("pi", argv).prepare(text, timeout))
    executable = shutil.which("pi")
    if not executable:
        raise FileNotFoundError("pi is required for preparation")
    returncode, output = _run_process([executable, *argv], text, timeout)
    if returncode:
        raise ValueError(f"pi preparation exited with status {returncode}")
    return PrepOutput(text=output)


def build_opencode_argv(executable: str, model: str) -> list[str]:
    """Build CLI command list for ``opencode run``."""
    arguments = [executable, "run"]
    if model:
        arguments.extend(["-m", model])
    arguments.extend(["--archived", "--format", "json"])
    return arguments


def _parse_opencode_stream(output: str) -> tuple[str | None, str, str | None]:
    """Parse ``opencode run --format json`` JSONL output into ``(session_ref, text, error)``."""
    session_ref: str | None = None
    text_chunks: list[str] = []
    stream_error: str | None = None
    saw_json = False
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
        saw_json = True
        sid = event.get("sessionID")
        if isinstance(sid, str) and sid:
            session_ref = sid
        etype = event.get("type")
        if etype == "text":
            part = event.get("part")
            if isinstance(part, dict):
                psid = part.get("sessionID")
                if isinstance(psid, str) and psid:
                    session_ref = psid
                if part.get("type") in (None, "text") and isinstance(part.get("text"), str):
                    text_chunks.append(part["text"])
        elif etype == "error":
            err = event.get("error")
            if isinstance(err, dict):
                raw_msg = err.get("message") or err.get("type") or "error"
                stream_error = " ".join(str(raw_msg).split())[:200]
            elif isinstance(err, str) and err.strip():
                stream_error = " ".join(err.split())[:200]
            else:
                stream_error = "error"
    if not saw_json:
        return None, output, None
    return session_ref, "".join(text_chunks), stream_error


def opencode(
    text: str,
    model: str,
    timeout: float,
    *,
    instruction: str | None = None,
) -> PrepOutput:
    executable = shutil.which("opencode")
    if not executable:
        raise FileNotFoundError("opencode is required for preparation")
    arguments = build_opencode_argv(executable, model)
    active_instruction = INSTRUCTION if instruction is None else instruction
    prompt = (
        f"{HARNESS_SYSTEM_PROMPT}\n\n"
        f"{active_instruction}\n"
        "Do not call any tools, read any files, or explain your work.\n\n"
        f"{text}"
    )
    with tempfile.TemporaryDirectory(prefix="fari-opencode-") as directory:
        returncode, output = _run_process(arguments, prompt, timeout, cwd=directory)
    session_ref, response, stream_error = _parse_opencode_stream(output)
    if returncode:
        raise _PrepInvocationError(
            f"opencode preparation exited with status {returncode}",
            session_ref=session_ref,
        )
    if stream_error:
        raise _PrepInvocationError(
            f"opencode preparation reported an error: {stream_error}",
            session_ref=session_ref,
        )
    if not response.strip():
        raise _PrepInvocationError(
            "opencode returned an unexpected response",
            session_ref=session_ref,
        )
    return PrepOutput(
        text=response if instruction is not None else clean(response),
        session_ref=session_ref,
    )


def build_claude_argv(
    executable: str,
    model: str,
    effort: str = "lowest",
    *,
    instruction: str | None = None,
) -> list[str]:
    """Build CLI command list for ``claude``."""
    mapped = _CLAUDE_EFFORT_MAP[validate_effort(effort)]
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
        mapped,
    ]
    if model:
        arguments.extend(["--model", model])
    arguments.extend(["--", INSTRUCTION if instruction is None else instruction])
    return arguments


def claude(
    text: str,
    model: str,
    timeout: float,
    *,
    effort: str = "lowest",
    instruction: str | None = None,
) -> PrepOutput:
    executable = shutil.which("claude")
    if not executable:
        raise FileNotFoundError("claude is required for preparation")
    arguments = build_claude_argv(executable, model, effort=effort, instruction=instruction)
    with tempfile.TemporaryDirectory(prefix="fari-claude-") as directory:
        returncode, output = _run_process(arguments, text, timeout, cwd=directory)
    if returncode:
        raise ValueError(f"claude preparation exited with status {returncode}")
    session_ref: str | None = None
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return PrepOutput(text=output if instruction is not None else clean(output))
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
    return PrepOutput(
        text=response if instruction is not None else clean(response),
        session_ref=session_ref,
    )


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


def build_antigravity_argv(executable: str, model: str, effort: str = "lowest") -> list[str]:
    """Build CLI command list for ``agy``, applying model effort suffix where supported."""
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
    effective_model = _antigravity_model_for_effort(model, effort)
    if effective_model:
        arguments.extend(["--model", effective_model])
    return arguments


def antigravity(
    text: str,
    model: str,
    timeout: float,
    *,
    effort: str = "lowest",
    instruction: str | None = None,
) -> PrepOutput:
    executable = shutil.which("agy")
    if not executable:
        raise FileNotFoundError("agy is required for preparation")
    arguments = build_antigravity_argv(executable, model, effort=effort)
    active_instruction = INSTRUCTION if instruction is None else instruction
    prompt = (
        f"{HARNESS_SYSTEM_PROMPT}\n\n"
        f"{active_instruction}\n"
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
    return PrepOutput(
        text=response if instruction is not None else clean(response),
        session_ref=conversation_id,
    )


def build_codex_argv(
    executable: str,
    model: str,
    schema_path: Path | str,
    output_path: Path | str,
    effort: str = "lowest",
    *,
    instruction: str | None = None,
) -> list[str]:
    """Build CLI command list for ``codex exec``."""
    mapped = _CODEX_EFFORT_MAP[validate_effort(effort)]
    command = [executable, "exec"]
    if model:
        command.extend(["-m", model])
    command.extend(
        [
            "-c",
            f'model_reasoning_effort="{mapped}"',
            "--ephemeral",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--output-schema",
            str(schema_path),
            "--output-last-message",
            str(output_path),
            INSTRUCTION if instruction is None else instruction,
        ]
    )
    return command


def codex(
    text: str,
    model: str,
    timeout: float,
    *,
    effort: str = "lowest",
    instruction: str | None = None,
    response_schema: Mapping[str, object] | None = None,
) -> PrepOutput:
    executable = shutil.which("codex")
    if not executable:
        raise FileNotFoundError("codex is required for preparation")
    with tempfile.TemporaryDirectory(prefix="fari-prep-") as directory:
        root = Path(directory)
        schema_path = root / "schema.json"
        output_path = root / "output.json"
        schema_obj = TEXT_SCHEMA if instruction is None else EXPRESSIVE_CODEX_SCHEMA
        if response_schema is not None:
            schema_obj = dict(response_schema)
        schema_path.write_text(json.dumps(schema_obj), encoding="utf-8")
        command = build_codex_argv(
            executable, model, schema_path, output_path, effort=effort, instruction=instruction
        )
        returncode, _ = _run_process(command, text, timeout)
        if returncode:
            raise ValueError(f"codex preparation exited with status {returncode}")
        raw_out = output_path.read_text(encoding="utf-8")
        if instruction is not None:
            return PrepOutput(text=raw_out)
        try:
            result = json.loads(raw_out)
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


_HTTP_POOL_LOCK = threading.Lock()
_HTTP_POOL: PersistentHttpPool | None = None
_ACTIVE_CANCEL: contextvars.ContextVar[CancelToken | None] = contextvars.ContextVar(
    "fari_prep_cancel", default=None
)


def _get_http_pool() -> PersistentHttpPool:
    global _HTTP_POOL
    if _HTTP_POOL is None:
        with _HTTP_POOL_LOCK:
            if _HTTP_POOL is None:
                from .adapters.http_transport import PersistentHttpPool

                _HTTP_POOL = PersistentHttpPool()
    return _HTTP_POOL


def http_origin_url(backend: str) -> str | None:
    """Return the endpoint URL for an HTTP prep backend, or None for non-HTTP backends."""
    canonical = resolve_backend(backend)
    if not canonical or canonical == "none":
        return None
    spec = BACKEND_SPECS.get(canonical)
    if spec is None or spec.kind != "http":
        return None
    if canonical == "openrouter":
        return OPENROUTER_ENDPOINT
    if canonical == "groq":
        return GROQ_ENDPOINT
    if canonical == "openai":
        return OPENAI_ENDPOINT
    if canonical == "gemini":
        return GEMINI_HOST if "://" in GEMINI_HOST else f"https://{GEMINI_HOST}"
    return f"https://{spec.auth_host}" if spec.auth_host else None


def http_client_for(backend: str) -> PersistentHttpsClient | None:
    """Return the pooled keep-alive client for an HTTP prep backend, or None."""
    url = http_origin_url(backend)
    if not url:
        return None
    return _get_http_pool().client_for(url)


def preconnect(
    backend: str,
    *,
    cancel: CancelToken | None = None,
    timeout: float | None = None,
) -> bool:
    """Pre-open one keep-alive connection for an HTTP prep backend."""
    url = http_origin_url(backend)
    if not url:
        return False
    return _get_http_pool().preconnect(url, cancel=cancel, timeout=timeout)


def close_http_pool() -> None:
    """Close all pooled HTTP prep connections."""
    pool = _HTTP_POOL
    if pool is not None:
        pool.close()


def _request_path(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    path = parsed.path or "/"
    if parsed.query:
        return f"{path}?{parsed.query}"
    return path


def _http_request_json(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    timeout: float,
    body: bytes | None = None,
    error_prefix: str = "request failed",
) -> Any:
    client = _get_http_pool().client_for(url)
    cancel = _ACTIVE_CANCEL.get()
    req_headers = {"User-Agent": USER_AGENT, **headers}
    try:
        with client.request_stream(
            method,
            _request_path(url),
            headers=req_headers,
            body=body,
            cancel=cancel,
            max_retries=0,
            timeout=timeout,
            raise_for_status=False,
        ) as (head, response):
            raw = response.read()
            if head.status >= 400:
                detail = " ".join(raw.decode("utf-8", errors="replace").split())[:200]
                raise ValueError(f"{error_prefix} ({head.status}): {detail}")
            return json.loads(raw.decode("utf-8"))
    except http.client.HTTPException as error:
        raise OSError(str(error)) from error


def _post(url: str, body: dict, headers: dict[str, str], timeout: float) -> dict:
    return _http_request_json(
        "POST",
        url,
        headers={"Content-Type": "application/json", **headers},
        timeout=timeout,
        body=json.dumps(body).encode("utf-8"),
        error_prefix="request failed",
    )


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


def build_groq_body(
    text: str,
    model: str,
    effort: str = "lowest",
    *,
    instruction: str | None = None,
    max_output_tokens: int | None = None,
) -> dict[str, object]:
    """Build JSON request body for Groq chat completions."""
    max_toks = max(1024, len(text)) if instruction is None else max(2048, len(text) * 3)
    if max_output_tokens is not None:
        max_toks = max_output_tokens
    body: dict[str, object] = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        # Headroom for a chunk that grows under correction, so a long
        # passage is never truncated mid-sentence.
        "max_completion_tokens": max_toks,
        "messages": [
            # Groq refuses a JSON response format unless the prompt itself
            # names JSON, so the instruction says the word literally.
            {
                "role": "system",
                "content": JSON_SHAPE if instruction is None else instruction,
            },
            {"role": "user", "content": text},
        ],
    }
    if effort_supported("groq", model):
        # Reasoning models otherwise deliberate away the whole completion
        # budget and return an empty message.
        body["reasoning_effort"] = _HTTP_EFFORT_MAP[validate_effort(effort)]
    return body


def groq(
    text: str,
    model: str,
    timeout: float,
    *,
    api_key: str | None = None,
    effort: str = "lowest",
    instruction: str | None = None,
    max_output_tokens: int | None = None,
) -> str | PrepOutput:
    key = _resolve_http_key("groq", api_key)
    payload = _post(
        GROQ_ENDPOINT,
        build_groq_body(text, model, effort=effort, instruction=instruction, max_output_tokens=max_output_tokens),
        {"Authorization": f"Bearer {key}"},
        timeout,
    )
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Groq returned an unexpected response") from error
    if instruction is not None:
        return PrepOutput(text=str(content))
    return _extract_json_text(content, "Groq")


def build_gemini_body(
    text: str,
    model: str,
    effort: str = "lowest",
    *,
    instruction: str | None = None,
    response_schema: Mapping[str, object] | None = None,
    max_output_tokens: int | None = None,
) -> dict[str, object]:
    """Build JSON request body for Gemini generateContent."""
    schema: dict[str, object] = (
        {
            "type": "object",
            "properties": {"text": {"type": "string"}, "title": {"type": "string"}},
            "required": ["text"],
        }
        if instruction is None
        else EXPRESSIVE_GEMINI_SCHEMA
    )
    if response_schema is not None:
        schema = {k: v for k, v in response_schema.items() if k != "additionalProperties"}
    gen_cfg: dict[str, object] = {
        "temperature": 0,
        "responseMimeType": "application/json",
        # Gemini accepts the OpenAPI subset, which has no
        # additionalProperties, so it cannot reuse TEXT_SCHEMA verbatim.
        "responseSchema": schema,
    }
    if max_output_tokens is not None:
        gen_cfg["maxOutputTokens"] = max_output_tokens
    if effort_supported("gemini", model):
        gen_cfg["thinkingConfig"] = {"thinkingLevel": _HTTP_EFFORT_MAP[validate_effort(effort)]}
    return {
        "systemInstruction": {
            "parts": [{"text": (INSTRUCTION + TITLE_INSTRUCTION) if instruction is None else instruction}]
        },
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "generationConfig": gen_cfg,
    }


def gemini(
    text: str,
    model: str,
    timeout: float,
    *,
    api_key: str | None = None,
    effort: str = "lowest",
    instruction: str | None = None,
    response_schema: Mapping[str, object] | None = None,
    max_output_tokens: int | None = None,
) -> str | PrepOutput:
    key = _resolve_http_key("gemini", api_key)
    base = GEMINI_HOST.rstrip("/") if "://" in GEMINI_HOST else f"https://{GEMINI_HOST}"
    payload = _post(
        f"{base}/v1beta/models/{model}:generateContent?key={key}",
        build_gemini_body(
            text,
            model,
            effort=effort,
            instruction=instruction,
            response_schema=response_schema,
            max_output_tokens=max_output_tokens,
        ),
        {},
        timeout,
    )
    try:
        content = payload["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Gemini returned an unexpected response") from error
    if instruction is not None:
        return PrepOutput(text=str(content))
    return _extract_json_text(content, "Gemini")


def build_openrouter_body(
    text: str,
    model: str,
    effort: str = "lowest",
    *,
    pin: PrepPin | str | None = None,
    instruction: str | None = None,
    max_output_tokens: int | None = None,
    zdr: bool = True,
    allow_training: bool = False,
) -> dict[str, object]:
    """Build JSON request body for OpenRouter chat completions."""
    eff = validate_effort(effort)
    pin_tag = ""
    if isinstance(pin, PrepPin):
        if pin.active:
            pin_tag = pin.tag.strip()
    elif isinstance(pin, str):
        pin_tag = pin.strip()

    auto_zdr = zdr or (not allow_training and not is_openrouter_free_model(model))
    provider: dict[str, object] = {"sort": "latency"}
    if auto_zdr:
        provider["zdr"] = True
        provider["data_collection"] = "deny"
    elif not allow_training:
        provider["data_collection"] = "deny"
    if pin_tag:
        provider["order"] = [pin_tag]
        provider["allow_fallbacks"] = True

    max_toks = max(1024, len(text)) if instruction is None else max(2048, len(text) * 3)
    if max_output_tokens is not None:
        max_toks = max_output_tokens
    body: dict[str, object] = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        # Zero-retention endpoints by default for paid models, fastest first.
        "provider": provider,
        "max_tokens": max_toks,
        "messages": [
            {
                "role": "system",
                "content": JSON_SHAPE if instruction is None else instruction,
            },
            {"role": "user", "content": text},
        ],
    }
    if pin_tag:
        body["usage"] = {"include": True}
    reasoning = openrouter_reasoning(model) if eff == "lowest" else {"effort": eff}
    if reasoning is not None:
        body["reasoning"] = reasoning
    return body


def openrouter(
    text: str,
    model: str,
    timeout: float,
    *,
    api_key: str | None = None,
    effort: str = "lowest",
    pin: PrepPin | str | None = None,
    on_response: Callable[[Mapping[str, Any]], Any] | None = None,
    instruction: str | None = None,
    max_output_tokens: int | None = None,
    zdr: bool = True,
    allow_training: bool = False,
) -> str | PrepOutput:
    key = _resolve_http_key("openrouter", api_key)
    body = build_openrouter_body(
        text,
        model,
        effort=effort,
        pin=pin,
        instruction=instruction,
        max_output_tokens=max_output_tokens,
        zdr=zdr,
        allow_training=allow_training,
    )
    try:
        payload = _post(
            OPENROUTER_ENDPOINT,
            body,
            {"Authorization": f"Bearer {key}", "X-Title": "fari"},
            timeout,
        )
    except ValueError as error:
        msg = str(error)
        lowered = msg.lower()
        auto_zdr = zdr or (not allow_training and not is_openrouter_free_model(model))
        if not allow_training and (
            "no endpoints found matching your data policy" in lowered
            or "zero data retention" in lowered
            or (zdr and "(404)" in msg and is_openrouter_free_model(model))
        ):
            if auto_zdr:
                raise ValueError(
                    f"OpenRouter model {model!r} has no endpoints matching your ZDR/no-training policy; "
                    "disable ZDR (routing.zdr = false / --no-zdr), and allow training "
                    '(routing.training = "allow" / --allow-training) if the model requires data collection: '
                    f"{msg}"
                ) from error
            raise ValueError(
                f"OpenRouter model {model!r} has no endpoints matching your no-training policy; "
                'allow training (routing.training = "allow" / --allow-training) if you want to opt in: '
                f"{msg}"
            ) from error
        raise
    if on_response is not None and isinstance(payload, Mapping):
        on_response(payload)
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("OpenRouter returned an unexpected response") from error
    if instruction is not None:
        return PrepOutput(text=str(content))
    return _extract_json_text(content, "OpenRouter")


def build_openai_body(
    text: str,
    model: str,
    effort: str = "lowest",
    *,
    instruction: str | None = None,
    max_output_tokens: int | None = None,
) -> dict[str, object]:
    """Build JSON request body for OpenAI chat completions."""
    max_toks = max(1024, len(text)) if instruction is None else max(2048, len(text) * 3)
    if max_output_tokens is not None:
        max_toks = max_output_tokens
    body: dict[str, object] = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "max_completion_tokens": max_toks,
        "messages": [
            {
                "role": "system",
                "content": JSON_SHAPE if instruction is None else instruction,
            },
            {"role": "user", "content": text},
        ],
    }
    if effort_supported("openai", model):
        # OpenAI reasoning models accept only the default temperature and reject 0.
        body.pop("temperature", None)
        body["reasoning_effort"] = _HTTP_EFFORT_MAP[validate_effort(effort)]
    return body


def openai(
    text: str,
    model: str,
    timeout: float,
    *,
    api_key: str | None = None,
    effort: str = "lowest",
    instruction: str | None = None,
    max_output_tokens: int | None = None,
) -> str | PrepOutput:
    key = _resolve_http_key("openai", api_key)
    payload = _post(
        OPENAI_ENDPOINT,
        build_openai_body(text, model, effort=effort, instruction=instruction, max_output_tokens=max_output_tokens),
        {"Authorization": f"Bearer {key}"},
        timeout,
    )
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("OpenAI returned an unexpected response") from error
    if instruction is not None:
        return PrepOutput(text=str(content))
    return _extract_json_text(content, "OpenAI")


CORRECTORS: dict[str, Callable[..., str | PrepOutput]] = {
    "antigravity": antigravity,
    "codex": codex,
    "claude": claude,
    "pi": pi,
    "opencode": opencode,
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
    return credentials.has_credential_configured(
        spec.name,
        auth_host=spec.auth_host,
        env_vars=spec.env_vars,
    )


def _call_corrector(
    backend: str,
    text_input: str,
    resolved_model: str,
    timeout: float,
    api_key: str | None = None,
    effort: str = "lowest",
    pin: PrepPin | None = None,
    on_response: Callable[[Mapping[str, Any]], Any] | None = None,
    instruction: str | None = None,
    zdr: bool = True,
    allow_training: bool = False,
    response_schema: Mapping[str, object] | None = None,
    max_output_tokens: int | None = None,
) -> PrepOutput:
    fn = CORRECTORS[backend]
    params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {}
    if api_key is not None and "api_key" in params:
        kwargs["api_key"] = api_key
    if "effort" in params:
        kwargs["effort"] = effort
    if pin is not None and "pin" in params:
        kwargs["pin"] = pin
    if on_response is not None and "on_response" in params:
        kwargs["on_response"] = on_response
    if instruction is not None and "instruction" in params:
        kwargs["instruction"] = instruction
    if "zdr" in params:
        kwargs["zdr"] = zdr
    if "allow_training" in params:
        kwargs["allow_training"] = allow_training
    if response_schema is not None and "response_schema" in params:
        kwargs["response_schema"] = response_schema
    if max_output_tokens is not None and "max_output_tokens" in params:
        kwargs["max_output_tokens"] = max_output_tokens
    raw = fn(text_input, resolved_model, timeout, **kwargs)
    if isinstance(raw, PrepOutput):
        return raw
    return PrepOutput(text=str(raw))


def _resolve_dialect(dialect: dialects.DialectProfile | str | None) -> dialects.DialectProfile:
    if isinstance(dialect, dialects.DialectProfile):
        return dialect
    return dialects.load_dialect(dialect or "plain")


def _ensure_brief_speakers(
    brief: script.DocumentBrief,
    segments: Sequence[PreparedSegment],
) -> None:
    """Record any segment speakers missing from ``brief.cast`` and resolve narrator."""
    if not segments:
        return
    if not brief.narrator:
        has_generic = any(seg.speaker.lower() == "narrator" for seg in segments)
        if has_generic:
            brief.narrator = "narrator"
        else:
            prose_seg = next((seg for seg in segments if seg.kind == "prose"), None)
            if prose_seg is not None:
                brief.narrator = brief.canonical_speaker(prose_seg.speaker)
    for seg in segments:
        speaker = brief.canonical_speaker(seg.speaker)
        is_narr = bool(brief.narrator) and speaker.lower() == brief.narrator.lower()
        brief.ensure_speaker(speaker, is_narrator=is_narr)


def _correct(
    baseline: str,
    backend: str,
    model: str,
    timeout: float,
    *,
    effort: str = "lowest",
    entry_id: str = "",
    api_key: str | None = None,
    declared_tier: str = "unknown",
    budget_hook: Callable[..., Callable[[float], None]] | None = None,
    pin_guard: PinGuard | None = None,
    expression: str = "clean",
    dialect: dialects.DialectProfile | str | None = None,
    opening_excerpt: str | None = None,
    brief_context: script.DocumentBrief | None = None,
    is_first: bool = True,
    zdr: bool = True,
    allow_training: bool = False,
) -> Preparation:
    resolved_model = model or DEFAULT_MODELS.get(backend, "")
    resolved_entry = entry_id or (make_entry_id(backend, resolved_model, effort) if backend in BACKEND_SPECS else "")
    active_pin: PrepPin | None = None
    on_response: Callable[[Mapping[str, Any]], Any] | None = None
    if backend == "openrouter" and pin_guard is not None:
        active_pin = pin_guard.active_pin(api_key=api_key)
        if active_pin is not None:
            on_response = pin_guard.check_response

    is_expressive = expression in {"speakers", "directed"}
    dialect_profile = _resolve_dialect(dialect) if is_expressive else None
    instruction: str | None = None
    text_input = baseline
    if is_expressive:
        assert dialect_profile is not None
        instruction = build_expressive_instruction(
            expression, dialect_profile, is_first=is_first
        )
        text_input = build_expressive_user_text(
            baseline,
            opening_excerpt=opening_excerpt if is_first else None,
            brief_context=brief_context if not is_first else None,
        )

    settle: Callable[[float], None] | None = None
    if budget_hook is not None:
        settle = budget_hook(backend, len(text_input), resolved_model)
    settled = False
    try:
        output = _call_corrector(
            backend,
            text_input,
            resolved_model,
            timeout,
            api_key=api_key,
            effort=effort,
            pin=active_pin,
            on_response=on_response,
            instruction=instruction,
            zdr=zdr,
            allow_training=allow_training,
        )
        if settle is not None:
            settle(
                estimate_prep_usd(
                    backend,
                    len(text_input),
                    declared_tier=declared_tier,
                    model=resolved_model,
                )
            )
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

    if not is_expressive:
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
            prep_entry=resolved_entry,
            prep_fallback_used=False,
        )

    parsed_segments, parsed_brief, parsed_title = parse_expressive_payload(
        candidate, expression=expression
    )
    assert dialect_profile is not None
    validated_segments, validation_notice = validate.validate_segments(
        baseline,
        parsed_segments,
        expression=expression,
        dialect=dialect_profile,
        brief=parsed_brief,
    )
    if validation_notice and parsed_brief is not None:
        # Discard rejected cast assignments and pronunciation changes. A plain
        # fallback can still establish the document's narrator and register.
        parsed_brief = script.DocumentBrief(
            narrator=parsed_brief.narrator,
            register=validate.register_delivery(
                parsed_brief.register, expression=expression, dialect=dialect_profile
            ),
        )
    joined_text = "\n\n".join(seg.text for seg in validated_segments) + "\n"
    units = {
        "input_chars": len(text_input),
        "output_chars": len(joined_text),
        **output.usage_units,
    }
    return Preparation(
        text=joined_text,
        requested_backend=backend,
        applied_backend=backend,
        accepted=validation_notice is None,
        model=resolved_model,
        usage_units=units,
        session_ref=output.session_ref,
        title=parsed_title or output.title,
        prep_entry=resolved_entry,
        prep_fallback_used=False,
        segments=validated_segments,
        brief=parsed_brief,
        validation_notice=validation_notice,
    )


# Largest text sent whole in one call, by backend. A rewrite can be as long as its
# source, so the ceiling leaves room for both sides of the exchange.
WHOLE_TEXT_MAX_CHARS = 60_000
WHOLE_TEXT_BACKEND_MAX_CHARS: dict[str, int] = {"groq": 24_000}


def whole_text_limit(backend: str) -> int:
    """Return how many characters ``backend`` may be given to rewrite in one call."""
    return WHOLE_TEXT_BACKEND_MAX_CHARS.get(resolve_backend(backend), WHOLE_TEXT_MAX_CHARS)


def transform(
    message: str,
    instruction: str,
    response_schema: Mapping[str, object],
    target: PrepTarget,
    parse: Callable[[str], Parsed],
    *,
    timeout: float,
    api_key: str | None = None,
    declared_tier: str = "unknown",
    budget_hook: Callable[..., Callable[[float], None]] | None = None,
    cancel: CancelToken | None = None,
    zdr: bool = True,
    allow_training: bool = False,
    billed: list[Preparation] | None = None,
) -> Parsed:
    """Send one whole text to one entry and return its parsed reply.

    The output budget and the timeout grow with the text. A reply is charged and
    added to ``billed`` before it is parsed, because an unusable reply still costs.
    """
    backend = resolve_backend(target.backend)
    model = target.model or DEFAULT_MODELS.get(backend, "")
    settle = budget_hook(backend, len(message), model) if budget_hook is not None else None
    spent = 0.0
    token = _ACTIVE_CANCEL.set(cancel)
    try:
        guard = _as_pin_guard(target.pin, target.entry_id, model) if backend == "openrouter" else None
        pin = guard.active_pin(api_key=api_key) if guard is not None else None
        output = _call_corrector(
            backend,
            message,
            model,
            max(timeout, min(600.0, 60.0 + len(message) / 100)),
            api_key=api_key,
            effort=target.effort,
            pin=pin,
            on_response=guard.check_response if guard is not None and pin is not None else None,
            instruction=instruction,
            zdr=zdr,
            allow_training=allow_training,
            response_schema=response_schema,
            max_output_tokens=max(4096, len(message) // 2 + 2048),
        )
        spent = estimate_prep_usd(backend, len(message), declared_tier=declared_tier, model=model)
    finally:
        _ACTIVE_CANCEL.reset(token)
        if settle is not None:
            settle(spent)
    if billed is not None:
        billed.append(
            Preparation(
                text="",
                requested_backend=backend,
                applied_backend=backend,
                accepted=True,
                model=model,
                usage_units={"input_chars": len(message), "output_chars": len(output.text), **output.usage_units},
                session_ref=output.session_ref,
                prep_entry=target.entry_id,
            )
        )
    if cancel is not None and cancel.is_cancelled:
        raise InterruptedError("cancelled")
    return parse(output.text)


def _as_pin_guard(
    pin: PrepPin | PinGuard | None,
    entry_id: str,
    model: str,
) -> PinGuard | None:
    if isinstance(pin, PinGuard):
        return pin
    if isinstance(pin, PrepPin) and pin.active:
        return PinGuard(entry_id=entry_id, model=model, pin=pin)
    return None


def _plain_fallback_segments(baseline: str) -> tuple[PreparedSegment, ...]:
    cleaned = baseline.strip()
    if not cleaned:
        return ()
    return (
        PreparedSegment(
            speaker="narrator",
            delivery="",
            kind=script.DEFAULT_KIND,
            text=cleaned,
            cues=(),
        ),
    )


def _serialize_preparation(result: Preparation) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "text": result.text,
        "applied_backend": result.applied_backend,
        "model": result.model,
        "prep_entry": result.prep_entry,
        "segments": [
            {
                "speaker": seg.speaker,
                "delivery": seg.delivery,
                "kind": seg.kind,
                "text": seg.text,
                "cues": [c.to_dict() for c in seg.cues],
            }
            for seg in result.segments
        ],
    }
    if result.title:
        payload["title"] = result.title
    if result.brief is not None:
        payload["brief"] = result.brief.to_dict()
    return payload


def _deserialize_preparation(
    data: Mapping[str, Any],
    *,
    requested_backend: str,
    fallback_used: bool = False,
) -> Preparation | None:
    text = data.get("text")
    applied_backend = data.get("applied_backend")
    if not isinstance(text, str) or not isinstance(applied_backend, str) or not applied_backend:
        return None
    raw_segments = data.get("segments", ())
    if not isinstance(raw_segments, list):
        return None
    segments: list[PreparedSegment] = []
    for item in raw_segments:
        if not isinstance(item, Mapping):
            return None
        seg_text = item.get("text")
        if not isinstance(seg_text, str):
            return None
        try:
            cues = script.normalize_cues(item.get("cues", ()))
        except (TypeError, ValueError):
            return None
        segments.append(
            PreparedSegment(
                speaker=str(item.get("speaker") or "narrator"),
                delivery=str(item.get("delivery") or ""),
                kind=script.effective_kind(str(item.get("kind") or script.DEFAULT_KIND)),
                text=seg_text,
                cues=cues,
            )
        )
    raw_brief = data.get("brief")
    brief_obj: script.DocumentBrief | None = None
    if raw_brief is not None:
        if not isinstance(raw_brief, Mapping):
            return None
        brief_obj = script.DocumentBrief.from_dict(raw_brief)
    raw_title = data.get("title")
    title = raw_title if isinstance(raw_title, str) and raw_title else None
    model = str(data.get("model") or "")
    prep_entry = str(data.get("prep_entry") or "")
    return Preparation(
        text=text,
        requested_backend=requested_backend,
        applied_backend=applied_backend,
        accepted=True,
        error=None,
        model=model,
        usage_units={},
        session_ref=None,
        title=title,
        prep_entry=prep_entry,
        prep_fallback_used=fallback_used,
        segments=tuple(segments),
        brief=brief_obj,
        validation_notice=None,
        cached=True,
    )


def _prep_cache_key_for(
    *,
    text: str,
    should_unwrap: bool,
    backend: str,
    model: str,
    effort: str,
    entry_id: str,
    expression: str,
    dialect: dialects.DialectProfile | str | None,
    opening_excerpt: str | None,
    brief_context: script.DocumentBrief | None,
    is_first: bool,
) -> str:
    is_expressive = expression in {"speakers", "directed"}
    dialect_profile = _resolve_dialect(dialect) if is_expressive else None
    return cache.prep_cache_key(
        text=text,
        should_unwrap=should_unwrap,
        backend=backend,
        model=model,
        effort=effort,
        entry_id=entry_id,
        expression=expression,
        dialect_name=dialect_profile.id if dialect_profile is not None else "",
        dialect_version=dialect_profile.version if dialect_profile is not None else 0,
        is_first=bool(is_first),
        prompt_version=PREP_PROMPT_VERSION,
        opening_excerpt=(
            opening_excerpt if (is_expressive and is_first and opening_excerpt) else None
        ),
        brief_context=(
            brief_context.prompt_context()
            if (is_expressive and not is_first and brief_context is not None)
            else None
        ),
    )


def prepare(
    text: str,
    backend: str,
    model: str = "",
    should_unwrap: bool = True,
    timeout: float = 60.0,
    *,
    effort: str = "lowest",
    entry_id: str = "",
    fallback: PrepTarget | PrepEntry | None = None,
    primary_unavailable: str = "",
    api_keys: dict[str, str] | None = None,
    declared_tiers: dict[str, str] | None = None,
    budget_hook: Callable[..., Callable[[float], None]] | None = None,
    pin: PrepPin | PinGuard | None = None,
    fallback_pin: PrepPin | PinGuard | None = None,
    expression: str = "clean",
    dialect: dialects.DialectProfile | str | None = None,
    opening_excerpt: str | None = None,
    brief_context: script.DocumentBrief | None = None,
    is_first: bool = True,
    cancel: CancelToken | None = None,
    cache_read: bool = False,
    cache_write: bool = False,
    cache_max_bytes: int | None = None,
    cache_evict: bool = True,
    on_cache_write: Callable[[], None] | None = None,
    on_cache_notice: Callable[[str], None] | None = None,
    zdr: bool = True,
    allow_training: bool = False,
) -> Preparation:
    """Prepare one chunk, trying an optional fallback entry once before deterministic text."""
    canonical = resolve_backend(backend)
    baseline = unwrap(text) if should_unwrap else clean(text)
    if not canonical or canonical == "none":
        return Preparation(baseline, "none", "deterministic", True)
    if canonical not in CORRECTORS:
        raise ValueError(f"unknown preparation backend: {backend}")
    keys = api_keys or {}
    tiers = declared_tiers or {}
    eff = validate_effort(effort)
    resolved_model = model or DEFAULT_MODELS.get(canonical, "")
    primary_id = entry_id or make_entry_id(canonical, resolved_model, eff)
    primary_guard = _as_pin_guard(pin, primary_id, resolved_model) if canonical == "openrouter" else None
    is_expressive = expression in {"speakers", "directed"}
    cancel_token_var = _ACTIVE_CANCEL.set(cancel) if cancel is not None else None
    try:
        primary_error: str
        primary_session_ref: str | None = None
        if primary_unavailable:
            primary_error = primary_unavailable
        else:
            primary_cache_key: str | None = None
            if cache_read or cache_write:
                primary_cache_key = _prep_cache_key_for(
                    text=text,
                    should_unwrap=should_unwrap,
                    backend=canonical,
                    model=resolved_model,
                    effort=eff,
                    entry_id=primary_id,
                    expression=expression,
                    dialect=dialect,
                    opening_excerpt=opening_excerpt,
                    brief_context=brief_context,
                    is_first=is_first,
                )
            if cache_read and primary_cache_key is not None:
                cached_raw = cache.get_prep(primary_cache_key)
                if cached_raw is not None:
                    loaded = _deserialize_preparation(
                        cached_raw,
                        requested_backend=canonical,
                        fallback_used=False,
                    )
                    if loaded is not None:
                        return loaded
            try:
                result = _correct(
                    baseline,
                    canonical,
                    model,
                    timeout,
                    effort=eff,
                    entry_id=primary_id,
                    api_key=keys.get(canonical),
                    declared_tier=tiers.get(canonical, "unknown"),
                    budget_hook=budget_hook,
                    pin_guard=primary_guard,
                    expression=expression,
                    dialect=dialect,
                    opening_excerpt=opening_excerpt,
                    brief_context=brief_context,
                    is_first=is_first,
                    zdr=zdr,
                    allow_training=allow_training,
                )
                if (
                    cache_write
                    and primary_cache_key is not None
                    and result.accepted
                    and result.applied_backend != "deterministic"
                    and result.validation_notice is None
                ):
                    try:
                        cache.put_prep(
                            primary_cache_key,
                            _serialize_preparation(result),
                            max_bytes=cache_max_bytes,
                            evict=cache_evict,
                        )
                        if on_cache_write is not None:
                            on_cache_write()
                    except OSError as err:
                        if on_cache_notice is not None:
                            on_cache_notice(f"could not write prep cache: {err}")
                return result
            except RETRIABLE as error:
                if isinstance(error, InterruptedError) and cancel is not None and cancel.is_cancelled:
                    raise
                primary_error = str(error)
                raw_ref = getattr(error, "session_ref", None)
                primary_session_ref = raw_ref if isinstance(raw_ref, str) else None

        if fallback is not None:
            fb_backend = resolve_backend(fallback.backend)
            fb_model = fallback.model
            fb_effort = validate_effort(fallback.effort)
            fb_resolved_model = fb_model or DEFAULT_MODELS.get(fb_backend, "")
            fb_id = (
                getattr(fallback, "entry_id", "")
                or getattr(fallback, "id", "")
                or (make_entry_id(fb_backend, fb_resolved_model, fb_effort) if fb_backend in BACKEND_SPECS else "")
            )
            is_distinct = (fb_id != primary_id) and (
                (fb_backend, fb_resolved_model, fb_effort) != (canonical, resolved_model, eff)
            )
            if fb_backend in CORRECTORS and is_distinct:
                fb_cache_key: str | None = None
                if cache_read or cache_write:
                    fb_cache_key = _prep_cache_key_for(
                        text=text,
                        should_unwrap=should_unwrap,
                        backend=fb_backend,
                        model=fb_resolved_model,
                        effort=fb_effort,
                        entry_id=fb_id,
                        expression=expression,
                        dialect=dialect,
                        opening_excerpt=opening_excerpt,
                        brief_context=brief_context,
                        is_first=is_first,
                    )
                if cache_read and fb_cache_key is not None:
                    cached_fb_raw = cache.get_prep(fb_cache_key)
                    if cached_fb_raw is not None:
                        loaded_fb = _deserialize_preparation(
                            cached_fb_raw,
                            requested_backend=canonical,
                            fallback_used=True,
                        )
                        if loaded_fb is not None:
                            return loaded_fb
                fb_raw_pin = fallback_pin if fallback_pin is not None else getattr(fallback, "pin", None)
                fb_guard = (
                    _as_pin_guard(fb_raw_pin, fb_id, fb_resolved_model)
                    if fb_backend == "openrouter"
                    else None
                )
                try:
                    fb_result = _correct(
                        baseline,
                        fb_backend,
                        fb_model,
                        timeout,
                        effort=fb_effort,
                        entry_id=fb_id,
                        api_key=keys.get(fb_backend),
                        declared_tier=tiers.get(fb_backend, "unknown"),
                        budget_hook=budget_hook,
                        pin_guard=fb_guard,
                        expression=expression,
                        dialect=dialect,
                        opening_excerpt=opening_excerpt,
                        brief_context=brief_context,
                        is_first=is_first,
                        zdr=zdr,
                        allow_training=allow_training,
                    )
                    wrapped_fb = Preparation(
                        text=fb_result.text,
                        requested_backend=canonical,
                        applied_backend=fb_result.applied_backend,
                        accepted=fb_result.accepted,
                        error=None,
                        model=fb_result.model,
                        usage_units=fb_result.usage_units,
                        session_ref=fb_result.session_ref,
                        title=fb_result.title,
                        prep_entry=fb_id,
                        prep_fallback_used=True,
                        segments=fb_result.segments,
                        brief=fb_result.brief,
                        validation_notice=fb_result.validation_notice,
                    )
                    if (
                        cache_write
                        and fb_cache_key is not None
                        and wrapped_fb.accepted
                        and wrapped_fb.applied_backend != "deterministic"
                        and wrapped_fb.validation_notice is None
                    ):
                        try:
                            cache.put_prep(
                                fb_cache_key,
                                _serialize_preparation(wrapped_fb),
                                max_bytes=cache_max_bytes,
                                evict=cache_evict,
                            )
                            if on_cache_write is not None:
                                on_cache_write()
                        except OSError as err:
                            if on_cache_notice is not None:
                                on_cache_notice(f"could not write prep cache: {err}")
                    return wrapped_fb
                except RETRIABLE as fb_error:
                    if (
                        isinstance(fb_error, InterruptedError)
                        and cancel is not None
                        and cancel.is_cancelled
                    ):
                        raise
                    fb_ref = getattr(fb_error, "session_ref", None)
                    return Preparation(
                        text=baseline,
                        requested_backend=canonical,
                        applied_backend="deterministic",
                        accepted=False,
                        error=f"{primary_error}; fallback {fb_id or fb_backend}: {fb_error}",
                        model=resolved_model,
                        session_ref=fb_ref if isinstance(fb_ref, str) else primary_session_ref,
                        prep_entry="",
                        prep_fallback_used=False,
                        segments=_plain_fallback_segments(baseline) if is_expressive else (),
                    )

        return Preparation(
            text=baseline,
            requested_backend=canonical,
            applied_backend="deterministic",
            accepted=False,
            error=primary_error,
            model=resolved_model,
            session_ref=primary_session_ref,
            prep_entry="",
            prep_fallback_used=False,
            segments=_plain_fallback_segments(baseline) if is_expressive else (),
        )
    finally:
        if cancel_token_var is not None:
            _ACTIVE_CANCEL.reset(cancel_token_var)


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

    Expressive chunks inherit the complete cast and lexicon of all preceding
    chunks. Preparation can overlap synthesis of the preceding chunk.
    """
    source = iter(chunks)
    canonical = resolve_backend(backend)
    if not canonical or canonical == "none":
        for chunk in source:
            yield prepare(chunk, "none", model, **options)  # type: ignore[arg-type]
        return
    stream_options = dict(options)
    if canonical == "openrouter" and isinstance(stream_options.get("pin"), PrepPin):
        resolved_model = model or DEFAULT_MODELS.get(canonical, "")
        eff = validate_effort(str(stream_options.get("effort", "lowest")))
        entry_id = str(stream_options.get("entry_id", "") or make_entry_id(canonical, resolved_model, eff))
        stream_options["pin"] = _as_pin_guard(stream_options["pin"], entry_id, resolved_model)
    fb_obj = stream_options.get("fallback")
    if (
        isinstance(fb_obj, (PrepTarget, PrepEntry))
        and resolve_backend(fb_obj.backend) == "openrouter"
        and stream_options.get("fallback_pin") is None
        and isinstance(getattr(fb_obj, "pin", None), PrepPin)
    ):
        fb_resolved = fb_obj.model or DEFAULT_MODELS.get("openrouter", "")
        fb_id = getattr(fb_obj, "entry_id", "") or getattr(fb_obj, "id", "") or make_entry_id("openrouter", fb_resolved, fb_obj.effort)
        stream_options["fallback_pin"] = _as_pin_guard(fb_obj.pin, fb_id, fb_resolved)

    expression = str(stream_options.get("expression", "clean") or "clean").strip().lower()
    is_expressive = expression in {"speakers", "directed"}
    opening_excerpt = stream_options.pop("opening_excerpt", None)
    caller_cancel = stream_options.pop("cancel", None)
    stream_options.pop("brief_context", None)
    stream_options.pop("is_first", None)

    from .adapters.contract import CancelToken as _CancelToken

    window = max(1, concurrency if max_in_flight is None else min(concurrency, max_in_flight))
    pool = concurrent.futures.ThreadPoolExecutor(window, "fari-prep")
    slots = threading.Semaphore(window)
    stop = threading.Event()
    stream_cancel = _CancelToken()
    if isinstance(caller_cancel, _CancelToken):
        caller_cancel.register_closer(stream_cancel.cancel)
    ready: queue.Queue[tuple[str, object]] = queue.Queue()
    brief_ready = threading.Event()
    shared_brief = script.DocumentBrief()

    def produce() -> None:
        try:
            chunk_idx = 0
            while True:
                slots.acquire()
                if stop.is_set() or stream_cancel.is_cancelled:
                    break
                try:
                    chunk = next(source)
                except StopIteration:
                    ready.put(("done", None))
                    return
                if stop.is_set() or stream_cancel.is_cancelled:
                    return
                call_opts = dict(stream_options)
                call_opts["cancel"] = stream_cancel
                if is_expressive:
                    if chunk_idx == 0:
                        call_opts["is_first"] = True
                        call_opts["opening_excerpt"] = opening_excerpt
                        call_opts["brief_context"] = None
                    else:
                        brief_ready.wait()
                        if stop.is_set() or stream_cancel.is_cancelled:
                            return
                        call_opts["is_first"] = False
                        call_opts["opening_excerpt"] = None
                        brief_ready.clear()
                        call_opts["brief_context"] = deepcopy(shared_brief)
                future = pool.submit(prepare, chunk, canonical, model, **call_opts)  # type: ignore[arg-type]
                ready.put(("future", future))
                chunk_idx += 1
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
            if is_expressive:
                if result.brief is not None:
                    shared_brief.merge(result.brief)
                _ensure_brief_speakers(shared_brief, result.segments)
                merged_snapshot = deepcopy(shared_brief)
                brief_ready.set()
                result = Preparation(
                    text=result.text,
                    requested_backend=result.requested_backend,
                    applied_backend=result.applied_backend,
                    accepted=result.accepted,
                    error=result.error,
                    model=result.model,
                    usage_units=result.usage_units,
                    session_ref=result.session_ref,
                    title=result.title,
                    prep_entry=result.prep_entry,
                    prep_fallback_used=result.prep_fallback_used,
                    segments=result.segments,
                    brief=merged_snapshot,
                    validation_notice=result.validation_notice,
                    cached=result.cached,
                )
            yield result
            slots.release()
    finally:
        # A listener who stops the speech wants nothing more prepared, so
        # chunks not yet sent to a model are dropped rather than waited for.
        stop.set()
        stream_cancel.cancel()
        if isinstance(caller_cancel, _CancelToken):
            caller_cancel.unregister_closer(stream_cancel.cancel)
        brief_ready.set()
        slots.release()
        pool.shutdown(wait=False, cancel_futures=True)
