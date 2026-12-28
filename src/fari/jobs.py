"""Durable batch job records (job.json), state-home index, and verify stage hook."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import script

JOB_SCHEMA = "fari/job-1"
SEGMENT_STATES = frozenset(
    {"pending", "submitted", "complete", "failed", "expired", "cancelled", "verified"}
)
JOB_STATES = frozenset(
    {"pending", "submitted", "partial", "complete", "failed", "expired", "cancelled", "verified"}
)


def state_home() -> Path:
    configured = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(configured) if configured else (Path.home() / ".local" / "state")
    return base / "fari"


def jobs_index_dir() -> Path:
    return state_home() / "jobs"


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class JobSegment:
    id: str
    render_key: str
    text: str
    speaker: str = "narrator"
    lang: str = "a"
    style: str = ""
    cues: tuple[script.PointCue, ...] = ()
    kind: str = "prose"
    source_span: tuple[int, int] | None = None
    state: str = "pending"
    provider_request_id: str = ""
    audio_path: str = ""
    audio_sha256: str = ""
    audio_seconds: float = 0.0
    actual_usd: float = 0.0
    error: str = ""
    language_code: str = ""
    # Baseline style of this line's request, or None where it is the job's own.
    request_style: str | None = None
    voice: str = ""
    line_id: str = ""
    alias: str = ""
    group: int | None = None
    group_title: str = ""
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        line = {
            name: getattr(self, name)
            for name in ("voice", "line_id", "alias", "group", "group_title", "seed", "language_code")
            if getattr(self, name) not in ("", None)
        }
        if self.request_style is not None:
            line["request_style"] = self.request_style
        return {
            **line,
            "id": self.id,
            "render_key": self.render_key,
            "text": self.text,
            "speaker": self.speaker,
            "lang": self.lang,
            "style": self.style,
            "cues": [c.to_dict() for c in script.normalize_cues(self.cues)],
            "kind": self.kind,
            "source_span": list(self.source_span) if self.source_span is not None else None,
            "state": self.state,
            "provider_request_id": self.provider_request_id,
            "audio_path": self.audio_path,
            "audio_sha256": self.audio_sha256,
            "audio_seconds": round(self.audio_seconds, 4),
            "actual_usd": round(self.actual_usd, 6),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobSegment:
        span_raw = data.get("source_span")
        span = (
            (int(span_raw[0]), int(span_raw[1]))
            if isinstance(span_raw, (list, tuple)) and len(span_raw) == 2
            else None
        )
        state = str(data.get("state", "pending"))
        if state not in SEGMENT_STATES:
            raise ValueError(f"invalid segment state: {state!r}")
        return cls(
            id=str(data["id"]),
            render_key=str(data["render_key"]),
            text=str(data["text"]),
            speaker=str(data.get("speaker", "narrator")),
            lang=str(data.get("lang", "a")),
            style=str(data.get("style", "")),
            cues=script.normalize_cues(data.get("cues", ())),
            kind=str(data.get("kind", "prose")),
            source_span=span,
            state=state,
            provider_request_id=str(data.get("provider_request_id", "")),
            audio_path=str(data.get("audio_path", "")),
            audio_sha256=str(data.get("audio_sha256", "")),
            audio_seconds=float(data.get("audio_seconds", 0.0)),
            actual_usd=float(data.get("actual_usd", 0.0)),
            error=str(data.get("error", "")),
            language_code=str(data.get("language_code", "")),
            request_style=None if data.get("request_style") is None else str(data["request_style"]),
            voice=str(data.get("voice", "")),
            line_id=str(data.get("line_id", "")),
            alias=str(data.get("alias", "")),
            group=data.get("group"),
            group_title=str(data.get("group_title", "")),
            seed=data.get("seed"),
        )


@dataclass
class JobRecord:
    job_id: str
    run_path: str
    route: str
    model: str
    voice: str
    style: str
    sample_rate: int
    status: str = "pending"
    provider_batch_id: str = ""
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    policy_satisfied: str = ""
    declared_tier: str = "unknown"
    key_fingerprint: str | None = None
    credential_source: str | None = None
    privacy_claims: dict[str, Any] = field(default_factory=dict)
    reserved_ceiling_usd: float = 0.0
    estimated_usd: float = 0.0
    settled_usd: float = 0.0
    receipt_settled: bool = False
    audio_format: str = "opus"
    opus_bitrate: int = 32
    verify_hook: str = "none"
    verify_report: dict[str, Any] = field(default_factory=dict)
    segments: list[JobSegment] = field(default_factory=list)
    schema: str = JOB_SCHEMA
    script_id: str = ""
    lexicon: dict[str, str] = field(default_factory=dict)

    def segment_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for seg in self.segments:
            counts[seg.state] = counts.get(seg.state, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "job_id": self.job_id,
            "run_path": self.run_path,
            "route": self.route,
            "model": self.model,
            "voice": self.voice,
            "style": self.style,
            "sample_rate": self.sample_rate,
            "status": self.status,
            "provider_batch_id": self.provider_batch_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "policy_satisfied": self.policy_satisfied,
            "declared_tier": self.declared_tier,
            "key_fingerprint": self.key_fingerprint,
            "credential_source": self.credential_source,
            "privacy_claims": dict(self.privacy_claims),
            "reserved_ceiling_usd": round(self.reserved_ceiling_usd, 6),
            "estimated_usd": round(self.estimated_usd, 6),
            "settled_usd": round(self.settled_usd, 6),
            "receipt_settled": self.receipt_settled,
            "audio_format": self.audio_format,
            "opus_bitrate": self.opus_bitrate,
            "verify_hook": self.verify_hook,
            "verify_report": dict(self.verify_report),
            "segments": [seg.to_dict() for seg in self.segments],
            **({"script_id": self.script_id, "lexicon": dict(self.lexicon)} if self.script_id else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobRecord:
        status = str(data.get("status", "pending"))
        if status not in JOB_STATES:
            raise ValueError(f"invalid job status: {status!r}")
        return cls(
            schema=str(data.get("schema", JOB_SCHEMA)),
            job_id=str(data["job_id"]),
            run_path=str(data["run_path"]),
            route=str(data["route"]),
            model=str(data["model"]),
            voice=str(data.get("voice", "")),
            style=str(data.get("style", "")),
            sample_rate=int(data.get("sample_rate", 24000)),
            status=status,
            provider_batch_id=str(data.get("provider_batch_id", "")),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            policy_satisfied=str(data.get("policy_satisfied", "")),
            declared_tier=str(data.get("declared_tier", "unknown")),
            key_fingerprint=data.get("key_fingerprint"),
            credential_source=data.get("credential_source"),
            privacy_claims=dict(data.get("privacy_claims", {})),
            reserved_ceiling_usd=float(data.get("reserved_ceiling_usd", 0.0)),
            estimated_usd=float(data.get("estimated_usd", 0.0)),
            settled_usd=float(data.get("settled_usd", 0.0)),
            receipt_settled=bool(data.get("receipt_settled", False)),
            audio_format=str(data.get("audio_format", "opus")),
            opus_bitrate=int(data.get("opus_bitrate", 32)),
            verify_hook=str(data.get("verify_hook", "none")),
            verify_report=dict(data.get("verify_report", {})),
            segments=[JobSegment.from_dict(s) for s in data.get("segments", [])],
            script_id=str(data.get("script_id", "")),
            lexicon=dict(data.get("lexicon", {})),
        )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_job(job: JobRecord) -> Path:
    """Persist ``job.json`` in the run directory and refresh the state-home index."""
    job.updated_at = now_iso()
    run_dir = Path(job.run_path)
    job_file = run_dir / "job.json"
    _atomic_write_json(job_file, job.to_dict())

    idx_entry = {
        "schema": JOB_SCHEMA,
        "job_id": job.job_id,
        "run_path": job.run_path,
        "route": job.route,
        "model": job.model,
        "status": job.status,
        "provider_batch_id": job.provider_batch_id,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "segment_counts": job.segment_counts(),
        "reserved_ceiling_usd": round(job.reserved_ceiling_usd, 6),
        "settled_usd": round(job.settled_usd, 6),
    }
    _atomic_write_json(jobs_index_dir() / f"{job.job_id}.json", idx_entry)
    return job_file


def load_job(run_path: Path) -> JobRecord:
    job_file = run_path / "job.json" if run_path.is_dir() else run_path
    data = json.loads(job_file.read_text(encoding="utf-8"))
    return JobRecord.from_dict(data)


def list_indexed_jobs() -> list[dict[str, Any]]:
    idx_dir = jobs_index_dir()
    if not idx_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for path in sorted(idx_dir.glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("job_id"):
            entries.append(data)
    entries.sort(key=lambda e: str(e.get("updated_at", "")), reverse=True)
    return entries


def resolve_job(target: str) -> JobRecord:
    """Locate a job by full/prefix job_id, ``latest``, or run directory path."""
    candidate = Path(target).expanduser()
    if candidate.exists():
        return load_job(candidate)

    entries = list_indexed_jobs()
    if target == "latest":
        if not entries:
            raise FileNotFoundError("no batch jobs recorded in index")
        return load_job(Path(entries[0]["run_path"]))

    matches = [
        e for e in entries if str(e.get("job_id", "")) == target or str(e.get("job_id", "")).startswith(target)
    ]
    if not matches:
        raise FileNotFoundError(f"no batch job matches {target!r}")
    if len(matches) > 1:
        ids = ", ".join(str(m["job_id"]) for m in matches[:4])
        raise ValueError(f"ambiguous batch job prefix {target!r}: matches {ids}")
    return load_job(Path(matches[0]["run_path"]))


VerifyHook = Callable[[JobRecord, Path], dict[str, Any]]

_VERIFY_HOOKS: dict[str, VerifyHook] = {}


def default_verify_hook(job: JobRecord, run_dir: Path) -> dict[str, Any]:
    """Empty default verify stage hook reserved for post-synthesis ASR verification."""
    return {"hook": "none", "passed": True, "checked_segments": len(job.segments), "run_dir": str(run_dir)}


def register_verify_hook(name: str, hook: VerifyHook) -> None:
    _VERIFY_HOOKS[name] = hook


def run_verify_stage(job: JobRecord, run_dir: Path) -> dict[str, Any]:
    hook = _VERIFY_HOOKS.get(job.verify_hook, default_verify_hook)
    report = hook(job, run_dir)
    job.verify_report = dict(report)
    if report.get("passed", False):
        for seg in job.segments:
            if seg.state == "complete":
                seg.state = "verified"
        if all(seg.state == "verified" for seg in job.segments):
            job.status = "verified"
    return report
