"""Credential resolution, SHA-256 key-fingerprint tier binding, and capability records.

Raw secrets are never written to receipts, manifests, state files, snapshots,
or diagnostics. Paid-tier declarations in ``[keys.<provider>]`` are bound to
the active key's fingerprint so swapping or rotating a key drops any paid-tier
privacy claim until reconfirmed. Observed missing permissions from provider
401 responses are recorded per key fingerprint under
``$XDG_STATE_HOME/fari/key-capabilities.json``.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

KEY_CAPABILITIES_SCHEMA = "fari/key-capabilities-1"
DEFAULT_PASS_TIMEOUT = 10.0

_PERMISSION_TO_FEATURE = {
    "text_to_speech": "tts",
    "tts": "tts",
    "sound_generation": "sfx",
    "sound_effects": "sfx",
    "sfx": "sfx",
    "voices_read": "voices_read",
    "user_read": "user_read",
    "models_read": "models_read",
}


def permission_to_feature(permission: str) -> str:
    """Map a provider permission name to its fari capability feature name."""
    norm = permission.strip().lower()
    return _PERMISSION_TO_FEATURE.get(norm, norm)


class MissingCredentialError(ValueError):
    """Raised when no API key is configured or a configured secret source fails."""


@dataclass(frozen=True)
class ResolvedCredential:
    provider: str
    secret: str
    source: str
    fingerprint: str
    declared_tier: str  # "paid" | "free" | "zdr_enterprise" | "unknown"
    known_balance_usd: float | None = None
    tier_warning: str | None = None
    declared_capabilities: tuple[str, ...] = ()


def fingerprint(secret: str) -> str:
    digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()[:16]
    return f"sha256:{digest}"


def key_capabilities_path(environ: Mapping[str, str] | None = None) -> Path:
    """Return ``$XDG_STATE_HOME/fari/key-capabilities.json``."""
    env = os.environ if environ is None else environ
    raw = (env.get("XDG_STATE_HOME") or os.environ.get("XDG_STATE_HOME") or "").strip()
    base = Path(raw) if raw else (Path.home() / ".local" / "state")
    return base / "fari" / "key-capabilities.json"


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


def pass_credential(
    entry: str,
    *,
    timeout: float = DEFAULT_PASS_TIMEOUT,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Read the first line of ``pass show <entry>`` without a shell."""
    name = entry.strip()
    if not name:
        raise MissingCredentialError("pass secret source has an empty entry name")
    if name.startswith("-"):
        raise MissingCredentialError(f"invalid pass entry name: {name!r}")
    proc_env: dict[str, str] | None = None
    if environ is not None:
        proc_env = dict(os.environ)
        proc_env.update(environ)
    try:
        proc = subprocess.run(
            ["pass", "show", name],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=proc_env,
        )
    except FileNotFoundError:
        raise MissingCredentialError(
            f"pass command not found while resolving pass:{name}"
        ) from None
    except subprocess.TimeoutExpired:
        raise MissingCredentialError(
            f"timed out after {timeout:.0f}s reading pass:{name}"
        ) from None
    except OSError as err:
        raise MissingCredentialError(
            f"failed to run pass for pass:{name}: {err}"
        ) from None

    if proc.returncode != 0:
        detail = " ".join((proc.stderr or "").split())
        suffix = f": {detail}" if detail else ""
        raise MissingCredentialError(
            f"pass show {name} failed (exit {proc.returncode}){suffix}"
        )
    lines = (proc.stdout or "").splitlines()
    first = lines[0].strip() if lines else ""
    if not first:
        raise MissingCredentialError(f"pass:{name} returned an empty first line")
    return first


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


def _normalize_capabilities(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, (list, tuple)):
        items = [str(part).strip().lower() for part in raw if str(part).strip()]
    else:
        return ()
    return tuple(dict.fromkeys(items))


def resolve_credential(
    provider: str,
    *,
    auth_host: str = "",
    env_vars: tuple[str, ...] = (),
    keys_config: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    authinfo_path: Path | None = None,
    pass_timeout: float = DEFAULT_PASS_TIMEOUT,
) -> ResolvedCredential:
    """Resolve a provider API key and validate its bound tier declaration.

    Resolution order: environment variables, configured ``secret = "pass:<entry>"``
    under ``[keys.<provider|host>]``, then ``~/.authinfo``.
    """
    env = os.environ if environ is None else environ
    entry_label, entry = lookup_key_entry(keys_config, provider, auth_host)
    secret: str | None = None
    source = ""

    for var in env_vars:
        val = env.get(var, "").strip()
        if val:
            secret = val
            source = f"env:{var}"
            break

    if secret is None and isinstance(entry, Mapping):
        secret_spec = str(entry.get("secret", "") or "").strip()
        if secret_spec:
            if not secret_spec.startswith("pass:"):
                raise MissingCredentialError(
                    f"[keys.{entry_label}].secret must use the 'pass:<entry>' scheme"
                )
            pass_entry = secret_spec[len("pass:") :].strip()
            if not pass_entry:
                raise MissingCredentialError(
                    f"[keys.{entry_label}].secret has an empty pass entry name"
                )
            secret = pass_credential(pass_entry, timeout=pass_timeout, environ=environ)
            source = f"pass:{pass_entry}"

    if secret is None and auth_host:
        found = authinfo_credential(auth_host, authinfo_path=authinfo_path)
        if found:
            secret = found
            source = f"authinfo:{auth_host}"

    if not secret:
        hints = list(env_vars)
        if auth_host:
            hints.append(f'[keys."{auth_host}"] secret = "pass:<entry>"')
            hints.append(f"~/.authinfo ({auth_host})")
        raise MissingCredentialError(
            f"no API key configured for {provider}; set {' or '.join(hints)}"
        )

    fp = fingerprint(secret)
    declared_tier = "unknown"
    known_balance: float | None = None
    warning: str | None = None
    declared_caps: tuple[str, ...] = ()

    if isinstance(entry, Mapping):
        declared_caps = _normalize_capabilities(entry.get("capabilities"))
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
        declared_capabilities=declared_caps,
    )


def _read_key_caps_unlocked(target: Path) -> dict[str, Any]:
    if not target.is_file():
        return {"schema": KEY_CAPABILITIES_SCHEMA, "keys": {}}
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {"schema": KEY_CAPABILITIES_SCHEMA, "keys": {}}
    if not isinstance(loaded, dict):
        return {"schema": KEY_CAPABILITIES_SCHEMA, "keys": {}}
    keys = loaded.get("keys")
    if not isinstance(keys, dict):
        keys = {}
    return {"schema": KEY_CAPABILITIES_SCHEMA, "keys": keys}


def _write_key_caps_atomic(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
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
            os.chmod(tmp_path, 0o600)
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


def _mutate_key_caps(
    target: Path,
    mutator: Callable[[dict[str, Any]], Any],
) -> Any:
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = target.with_name(f".{target.name}.lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            state = _read_key_caps_unlocked(target)
            result, changed = mutator(state)
            if changed:
                _write_key_caps_atomic(target, state)
            return result
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def get_key_capability_record(
    key_fp: str,
    *,
    path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return the persisted capability/allowance record for ``key_fp``, or ``{}``."""
    if not key_fp:
        return {}
    target = key_capabilities_path(environ) if path is None else path
    state = _read_key_caps_unlocked(target)
    entry = state.get("keys", {}).get(key_fp)
    return dict(entry) if isinstance(entry, dict) else {}


def observed_missing_permissions(
    key_fp: str,
    *,
    path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return ``{permission: metadata}`` recorded as missing for ``key_fp``."""
    rec = get_key_capability_record(key_fp, path=path, environ=environ)
    raw = rec.get("missing_permissions")
    if not isinstance(raw, dict):
        return {}
    return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}


def record_missing_permission(
    key_fp: str,
    permission: str,
    *,
    host: str = "",
    feature: str | None = None,
    message: str = "",
    path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Persist an observed missing permission for ``key_fp``.

    Returns ``(newly_recorded, notice)``. Callers should emit ``notice`` only
    when ``newly_recorded`` is True so a missing permission produces one notice
    instead of failing noisily on every request.
    """
    norm_perm = permission.strip().lower() or "unknown"
    resolved_feature = (feature or permission_to_feature(norm_perm)).strip().lower() or norm_perm
    target = key_capabilities_path(environ) if path is None else path
    label = host or "configured key"
    notice = (
        f"disabled {resolved_feature} for {label}: "
        f"API key is missing permission {norm_perm}"
    )

    def _update(state: dict[str, Any]) -> tuple[tuple[bool, str], bool]:
        keys = state.setdefault("keys", {})
        rec = keys.get(key_fp)
        if not isinstance(rec, dict):
            rec = {}
            keys[key_fp] = rec
        if host:
            rec["host"] = host
        missing = rec.get("missing_permissions")
        if not isinstance(missing, dict):
            missing = {}
            rec["missing_permissions"] = missing
        if norm_perm in missing:
            return (False, notice), False
        missing[norm_perm] = {
            "feature": resolved_feature,
            "observed_at": datetime.now(UTC).isoformat(),
            "message": " ".join(message.split())[:200] if message else "",
        }
        return (True, notice), True

    return _mutate_key_caps(target, _update)


def record_key_allowance(
    key_fp: str,
    *,
    host: str = "",
    character_count: int,
    character_limit: int,
    tier: str = "",
    path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Persist the latest observed allowance (e.g. ElevenLabs subscription) for ``key_fp``."""
    count = max(0, int(character_count))
    limit = max(0, int(character_limit))
    allowance: dict[str, Any] = {
        "character_count": count,
        "character_limit": limit,
        "remaining": max(0, limit - count),
        "observed_at": datetime.now(UTC).isoformat(),
    }
    if tier:
        allowance["provider_tier"] = str(tier)
    target = key_capabilities_path(environ) if path is None else path

    def _update(state: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        keys = state.setdefault("keys", {})
        rec = keys.get(key_fp)
        if not isinstance(rec, dict):
            rec = {}
            keys[key_fp] = rec
        if host:
            rec["host"] = host
        rec["allowance"] = dict(allowance)
        return allowance, True

    return _mutate_key_caps(target, _update)


def feature_disabled_reason(
    key_fp: str,
    feature: str,
    *,
    declared_capabilities: tuple[str, ...] | list[str] = (),
    require_declared: bool = False,
    path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Return a refusal reason if ``feature`` is disallowed or observed missing."""
    norm_feature = feature.strip().lower()
    declared = _normalize_capabilities(declared_capabilities)
    if require_declared:
        if norm_feature not in declared:
            return (
                f"key does not declare capability {norm_feature!r}; "
                f'add {norm_feature!r} to capabilities in [keys."..."]'
            )
    elif declared and norm_feature not in declared:
        return f"key capabilities {list(declared)} exclude {norm_feature!r}"

    missing = observed_missing_permissions(key_fp, path=path, environ=environ)
    for perm_name, meta in missing.items():
        mapped = str(meta.get("feature") or permission_to_feature(perm_name)).strip().lower()
        if mapped == norm_feature or perm_name == norm_feature:
            return (
                f"feature {norm_feature!r} is disabled for this key "
                f"(observed missing permission: {perm_name})"
            )
    return None


def _resolve_key_provider_meta(
    key_name: str,
    route_catalog: Mapping[str, Any] | None = None,
) -> tuple[str, str, tuple[str, ...]]:
    """Map a ``[keys.<name>]`` section key to ``(provider, auth_host, env_vars)``."""
    from . import catalog as catalog_mod
    from . import prep as prep_mod

    routes = catalog_mod.load_catalog() if route_catalog is None else route_catalog
    for route in routes.values():
        if route.provider == key_name or (route.auth_host and route.auth_host == key_name):
            return route.provider, route.auth_host, tuple(route.env_vars)
    for spec in prep_mod.BACKEND_SPECS.values():
        if spec.kind == "http" and (spec.name == key_name or spec.auth_host == key_name):
            return spec.name, spec.auth_host, tuple(spec.env_vars)
    return key_name, key_name if "." in key_name else "", ()


def inspect_configured_keys(
    configured: Mapping[str, Any],
    *,
    route_catalog: Mapping[str, Any] | None = None,
    fetch_allowance: bool = False,
    subscription_fetcher: Callable[[ResolvedCredential], tuple[dict[str, Any] | None, str | None]] | None = None,
    caps_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Inspect every configured ``[keys.<host|provider>]`` entry.

    Returns ``(records, notices, warnings)``. No raw secrets are ever returned.
    """
    keys_cfg = configured.get("keys")
    if not isinstance(keys_cfg, Mapping) or not keys_cfg:
        return [], [], []

    records: list[dict[str, Any]] = []
    notices: list[str] = []
    warnings: list[str] = []

    for key_name, raw_entry in keys_cfg.items():
        entry = raw_entry if isinstance(raw_entry, Mapping) else {}
        provider, host, envs = _resolve_key_provider_meta(str(key_name), route_catalog)
        display_host = host or str(key_name)
        declared_caps = list(_normalize_capabilities(entry.get("capabilities")))
        raw_tier = str(entry.get("tier", "unknown")).strip().lower() or "unknown"

        cred: ResolvedCredential | None = None
        resolve_error: str | None = None
        try:
            cred = resolve_credential(
                provider,
                auth_host=host,
                env_vars=envs,
                keys_config=keys_cfg,
                environ=environ,
            )
            if cred.tier_warning:
                warnings.append(cred.tier_warning)
        except ValueError as err:
            resolve_error = str(err)
            warnings.append(f"[keys.{key_name}]: {err}")

        missing_map: dict[str, dict[str, Any]] = {}
        allowance: dict[str, Any] | None = None
        if cred is None and display_host:
            target = key_capabilities_path(environ) if caps_path is None else caps_path
            all_keys = _read_key_caps_unlocked(target).get("keys", {})
            host_matches = [
                rec
                for rec in all_keys.values()
                if isinstance(rec, dict) and rec.get("host") == display_host
            ]
            if len(host_matches) == 1:
                raw_missing = host_matches[0].get("missing_permissions")
                if isinstance(raw_missing, dict):
                    missing_map = {
                        str(k): dict(v) for k, v in raw_missing.items() if isinstance(v, dict)
                    }
                raw_allowance = host_matches[0].get("allowance")
                if isinstance(raw_allowance, dict):
                    allowance = dict(raw_allowance)
        if cred is not None:
            persisted = get_key_capability_record(
                cred.fingerprint, path=caps_path, environ=environ
            )
            raw_missing = persisted.get("missing_permissions")
            if isinstance(raw_missing, dict):
                missing_map = {str(k): dict(v) for k, v in raw_missing.items() if isinstance(v, dict)}
            raw_allowance = persisted.get("allowance")
            if isinstance(raw_allowance, dict):
                allowance = dict(raw_allowance)

            if fetch_allowance and provider == "elevenlabs":
                fetcher = subscription_fetcher
                if fetcher is None:
                    from .adapters.elevenlabs import fetch_subscription

                    def _default_fetch(c: ResolvedCredential) -> tuple[dict[str, Any] | None, str | None]:
                        return fetch_subscription(c, caps_path=caps_path, environ=environ)

                    fetcher = _default_fetch
                try:
                    live_allowance, notice = fetcher(cred)
                    if notice:
                        notices.append(notice)
                    if live_allowance is not None:
                        allowance = live_allowance
                    # Re-read missing_permissions in case fetch_subscription recorded user_read.
                    missing_map = observed_missing_permissions(
                        cred.fingerprint, path=caps_path, environ=environ
                    )
                except Exception as err:
                    warnings.append(f"[keys.{key_name}]: subscription check failed: {err}")

        missing_perms = sorted(missing_map)
        disabled_features = sorted(
            {
                str(meta.get("feature") or permission_to_feature(perm)).strip().lower()
                for perm, meta in missing_map.items()
            }
        )
        records.append(
            {
                "key": str(key_name),
                "host": display_host,
                "provider": provider,
                "tier": cred.declared_tier if cred is not None else raw_tier,
                "source": cred.source if cred is not None else "",
                "configured": cred is not None,
                "capabilities": declared_caps,
                "missing_permissions": missing_perms,
                "disabled_features": disabled_features,
                "allowance": allowance,
                "warning": (cred.tier_warning if cred is not None else resolve_error),
            }
        )

    return records, notices, warnings


def snapshot_keys(
    configured: Mapping[str, Any],
    *,
    route_catalog: Mapping[str, Any] | None = None,
    caps_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build the UI snapshot ``keys`` list (offline, no secrets, no full fingerprints)."""
    records, _, _ = inspect_configured_keys(
        configured,
        route_catalog=route_catalog,
        fetch_allowance=False,
        caps_path=caps_path,
        environ=environ,
    )
    items: list[dict[str, Any]] = []
    for rec in records:
        item: dict[str, Any] = {
            "host": rec["host"],
            "provider": rec["provider"],
            "tier": rec["tier"],
            "source": rec["source"],
            "configured": bool(rec["configured"]),
            "capabilities": list(rec["capabilities"]),
            "missing_permissions": list(rec["missing_permissions"]),
            "disabled_features": list(rec["disabled_features"]),
            "allowance": dict(rec["allowance"]) if isinstance(rec["allowance"], dict) else None,
        }
        items.append(item)
    return items
