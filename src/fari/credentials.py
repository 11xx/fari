"""Credential resolution and SHA-256 key-fingerprint tier binding.

Raw secrets are never written to receipts, manifests, or diagnostics. Paid-tier
declarations in ``[keys.<provider>]`` are bound to the active key's fingerprint
so swapping or rotating a key drops any paid-tier privacy claim until reconfirmed.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class MissingCredentialError(ValueError):
    """Raised when no API key is configured for a cloud provider."""


@dataclass(frozen=True)
class ResolvedCredential:
    provider: str
    secret: str
    source: str
    fingerprint: str
    declared_tier: str  # "paid" | "free" | "zdr_enterprise" | "unknown"
    known_balance_usd: float | None = None
    tier_warning: str | None = None


def fingerprint(secret: str) -> str:
    digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()[:16]
    return f"sha256:{digest}"


def authinfo_credential(host: str, authinfo_path: Path | None = None) -> str | None:
    path = authinfo_path or Path(os.environ.get("AUTHINFO", Path.home() / ".authinfo"))
    if not path.exists():
        return None
    pattern = re.compile(rf"machine\s+{re.escape(host)}\s+login\s+\S+\s+password\s+(\S+)")
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        match = pattern.search(stripped)
        if match:
            return match.group(1)
    return None


def lookup_key_entry(
    keys_config: Mapping[str, Any] | None,
    provider: str,
    auth_host: str = "",
) -> tuple[str, Mapping[str, Any] | None]:
    """Find a ``[keys.<provider>]`` or ``[keys.<auth_host>]`` declaration."""
    keys = keys_config or {}
    entry = keys.get(provider)
    if isinstance(entry, Mapping):
        return provider, entry
    if auth_host:
        host_entry = keys.get(auth_host)
        if isinstance(host_entry, Mapping):
            return auth_host, host_entry
    return provider, None


def resolve_credential(
    provider: str,
    *,
    auth_host: str = "",
    env_vars: tuple[str, ...] = (),
    keys_config: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    authinfo_path: Path | None = None,
) -> ResolvedCredential:
    """Resolve a provider API key and validate its bound tier declaration."""
    env = os.environ if environ is None else environ
    secret: str | None = None
    source = ""

    for var in env_vars:
        val = env.get(var, "").strip()
        if val:
            secret = val
            source = f"env:{var}"
            break

    if secret is None and auth_host:
        found = authinfo_credential(auth_host, authinfo_path=authinfo_path)
        if found:
            secret = found
            source = f"authinfo:{auth_host}"

    if not secret:
        hints = list(env_vars)
        if auth_host:
            hints.append(f"~/.authinfo ({auth_host})")
        raise MissingCredentialError(
            f"no API key configured for {provider}; set {' or '.join(hints)}"
        )

    fp = fingerprint(secret)
    entry_label, entry = lookup_key_entry(keys_config, provider, auth_host)
    declared_tier = "unknown"
    known_balance: float | None = None
    warning: str | None = None

    if isinstance(entry, Mapping):
        if entry.get("known_balance_usd") is not None:
            known_balance = float(entry["known_balance_usd"])
        raw_tier = str(entry.get("tier", "unknown")).strip().lower() or "unknown"
        pinned_fp = str(entry.get("key_fingerprint", "")).strip()
        if raw_tier in {"paid", "zdr_enterprise"}:
            if not pinned_fp:
                declared_tier = "unknown"
                warning = (
                    f"[keys.{entry_label}] declares tier={raw_tier!r} without key_fingerprint; "
                    f"paid claim dropped until key_fingerprint = {fp!r} is pinned"
                )
            elif pinned_fp != fp:
                declared_tier = "unknown"
                warning = (
                    f"[keys.{entry_label}] key_fingerprint mismatch (config has {pinned_fp}, "
                    f"active key is {fp}); paid claim dropped until reconfirmed"
                )
            else:
                declared_tier = raw_tier
        elif raw_tier == "free":
            declared_tier = "free"

    return ResolvedCredential(
        provider=provider,
        secret=secret,
        source=source,
        fingerprint=fp,
        declared_tier=declared_tier,
        known_balance_usd=known_balance,
        tier_warning=warning,
    )
