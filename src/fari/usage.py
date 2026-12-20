"""Standalone content-free usage receipt ledger.

Every synthesis, preparation, or OCR egress appends one compact JSONL line to
``$XDG_DATA_HOME/fari/usage.jsonl``, independent of run retention. Ephemeral and
embedded runs write no run manifest, so keeping receipts in their own ledger
guarantees spend and privacy claims remain auditable without retaining user text.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import artifacts

SCHEMA = "fari/receipt-1"


def ledger_path() -> Path:
    return artifacts.data_root() / "usage.jsonl"


def key_fingerprint(secret: str) -> str:
    """Short stable identifier for a credential without exposing it."""
    digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()[:16]
    return f"sha256:{digest}"


@dataclass(frozen=True)
class Receipt:
    """One content-free egress accounting record."""

    stage: str
    route: str
    model: str
    declared_tier: str
    privacy_claims: dict[str, Any]
    policy_satisfied: str
    cost_basis: str
    estimated_units: dict[str, float | int] = field(default_factory=dict)
    actual_units: dict[str, float | int] = field(default_factory=dict)
    estimated_usd: float = 0.0
    actual_usd: float = 0.0
    provider: str | None = None
    key_fingerprint: str | None = None
    credential_source: str | None = None
    run_id: str | None = None
    ephemeral: bool = False
    outcome: str = "complete"
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "schema": SCHEMA,
            "timestamp": self.timestamp,
            "stage": self.stage,
            "route": self.route,
            "model": self.model,
            "declared_tier": self.declared_tier,
            "privacy_claims": dict(self.privacy_claims),
            "policy_satisfied": self.policy_satisfied,
            "cost_basis": self.cost_basis,
            "estimated_units": dict(self.estimated_units),
            "actual_units": dict(self.actual_units),
            "estimated_usd": round(float(self.estimated_usd), 8),
            "actual_usd": round(float(self.actual_usd), 8),
            "ephemeral": bool(self.ephemeral),
            "outcome": self.outcome,
        }
        if self.provider is not None:
            record["provider"] = self.provider
        if self.key_fingerprint is not None:
            record["key_fingerprint"] = self.key_fingerprint
        if self.credential_source is not None:
            record["credential_source"] = self.credential_source
        if self.run_id is not None:
            record["run_id"] = self.run_id
        return record


def record(receipt: Receipt, path: Path | None = None) -> Path:
    """Atomically append one receipt line using ``O_APPEND`` and ``flock``."""
    target = ledger_path() if path is None else path
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = (json.dumps(receipt.to_dict(), separators=(",", ":"), ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            view = memoryview(line)
            written = 0
            while written < len(line):
                written += os.write(fd, view[written:])
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
    return target


def read_all(path: Path | None = None) -> list[dict[str, Any]]:
    """Read every valid receipt line from the ledger in append order."""
    target = ledger_path() if path is None else path
    if not target.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for raw in target.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            entries.append(parsed)
    return entries


def summarize(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate receipt counts and USD totals by stage and route."""
    by_route: dict[str, dict[str, Any]] = {}
    total_usd = 0.0
    for entry in entries:
        route = str(entry.get("route", "unknown"))
        stage = str(entry.get("stage", "unknown"))
        key = f"{stage}:{route}"
        usd = float(entry.get("actual_usd", 0.0) or 0.0)
        total_usd += usd
        bucket = by_route.setdefault(
            key,
            {
                "stage": stage,
                "route": route,
                "calls": 0,
                "actual_usd": 0.0,
                "audio_seconds": 0.0,
                "chars": 0,
            },
        )
        bucket["calls"] += 1
        bucket["actual_usd"] = round(bucket["actual_usd"] + usd, 8)
        actual = entry.get("actual_units") or {}
        if isinstance(actual, dict):
            bucket["audio_seconds"] = round(
                bucket["audio_seconds"] + float(actual.get("audio_seconds", 0.0) or 0.0), 3
            )
            bucket["chars"] += int(actual.get("chars", 0) or 0)
    return {
        "calls": len(entries),
        "total_usd": round(total_usd, 8),
        "groups": [by_route[k] for k in sorted(by_route)],
    }
