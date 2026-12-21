"""Credential resolution, runtime key state, secret backends, and capability records.

Raw secrets are never written to receipts, manifests, state files, snapshots,
or diagnostics. Interactive key bindings live in ``$XDG_STATE_HOME/fari/keys.json``
(overridable via ``FARI_KEYS_STATE``) as non-secret pointers (``keyring:<name>``,
``pass:<entry>``, ``rbw:<id>``), leaving ``config.toml`` untouched. Hand-written
``[keys.<provider|host>]`` tables in ``config.toml`` remain supported as read-only
fallbacks.

Paid-tier declarations are bound to the active key's SHA-256 fingerprint so
swapping or rotating a key drops any paid-tier privacy claim until reconfirmed.
Observed missing permissions from provider 401 responses are recorded per key
fingerprint under ``$XDG_STATE_HOME/fari/key-capabilities.json``.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

KEY_CAPABILITIES_SCHEMA = "fari/key-capabilities-1"
KEYS_STATE_SCHEMA = "fari/keys-state-1"

DEFAULT_PASS_TIMEOUT = 10.0
DEFAULT_KEYRING_TIMEOUT = 10.0
DEFAULT_RBW_STATUS_TIMEOUT = 2.0
DEFAULT_RBW_TIMEOUT = 10.0

KNOWN_API_PROVIDERS: tuple[str, ...] = (
    "openrouter",
    "gemini",
    "openai",
    "groq",
    "elevenlabs",
)

VALID_KEY_TIERS: tuple[str, ...] = ("paid", "free", "zdr_enterprise", "unknown")
PROVIDER_AVAILABLE_TIERS: dict[str, tuple[str, ...]] = {
    "gemini": ("free", "paid"),
    "elevenlabs": ("free", "paid"),
    "openrouter": (),
    "openai": (),
    "groq": (),
}
SECRET_SCHEMES: tuple[str, ...] = ("keyring", "pass", "rbw")


def provider_available_tiers(provider: str) -> tuple[str, ...]:
    """Return the user-selectable key tiers for ``provider``."""
    norm = (provider or "").strip().lower()
    return PROVIDER_AVAILABLE_TIERS.get(norm, ())


def provider_tier_applicable(provider: str) -> bool:
    """Report whether ``provider`` distinguishes user-selectable API key tiers."""
    return bool(provider_available_tiers(provider))

_KNOWN_PROVIDER_META: dict[str, tuple[str, tuple[str, ...]]] = {
    "openrouter": ("openrouter.ai", ("OPENROUTER_API_KEY",)),
    "gemini": ("generativelanguage.googleapis.com", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    "openai": ("api.openai.com", ("OPENAI_API_KEY",)),
    "groq": ("api.groq.com", ("GROQ_API_KEY",)),
    "elevenlabs": ("api.elevenlabs.io", ("ELEVENLABS_API_KEY",)),
}

_FINGERPRINT_RE = re.compile(r"^sha256:[0-9a-f]+$")
_KEYRING_PROVIDER_RE = re.compile(r"^\s*attribute\.provider\s*=\s*(\S+)\s*$")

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


def fingerprint_short(fp: str) -> str:
    """Return the first 8 hex chars after ``sha256:``, or an empty string."""
    raw = (fp or "").strip().lower()
    if raw.startswith("sha256:"):
        return raw[len("sha256:") :][:8]
    return ""


def parse_secret_uri(spec: str) -> tuple[str, str] | None:
    """Parse ``keyring:<name>``, ``pass:<entry>``, or ``rbw:<id>``; else ``None``."""
    cleaned = (spec or "").strip()
    for scheme in SECRET_SCHEMES:
        prefix = f"{scheme}:"
        if cleaned.startswith(prefix):
            return scheme, cleaned[len(prefix) :].strip()
    return None


def source_kind(source: str) -> str:
    """Classify a credential source string into its backend kind."""
    raw = (source or "").strip()
    for kind in ("keyring", "pass", "rbw", "env", "authinfo"):
        if raw.startswith(f"{kind}:"):
            return kind
    return "none"


def _env_lookup(key: str, environ: Mapping[str, str] | None) -> str:
    if environ is not None and key in environ:
        return str(environ[key])
    return os.environ.get(key, "")


def _lookup_path(environ: Mapping[str, str] | None) -> str | None:
    if environ is not None and "PATH" in environ:
        return environ["PATH"]
    return os.environ.get("PATH")


def _subprocess_env(environ: Mapping[str, str] | None) -> dict[str, str] | None:
    if environ is None:
        return None
    proc_env = dict(os.environ)
    proc_env.update(environ)
    return proc_env


def _state_dir(environ: Mapping[str, str] | None = None) -> Path:
    raw = _env_lookup("XDG_STATE_HOME", environ).strip()
    base = Path(raw) if raw else (Path.home() / ".local" / "state")
    return base / "fari"


def key_capabilities_path(environ: Mapping[str, str] | None = None) -> Path:
    """Return ``$XDG_STATE_HOME/fari/key-capabilities.json``."""
    return _state_dir(environ) / "key-capabilities.json"


def keys_state_path(
    environ: Mapping[str, str] | None = None,
    *,
    path: Path | None = None,
) -> Path:
    """Return ``$FARI_KEYS_STATE`` or ``$XDG_STATE_HOME/fari/keys.json``."""
    if path is not None:
        return Path(path)
    override = _env_lookup("FARI_KEYS_STATE", environ).strip()
    if override:
        return Path(override).expanduser()
    return _state_dir(environ) / "keys.json"


def authinfo_credential(
    host: str,
    authinfo_path: Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    if authinfo_path is not None:
        path = authinfo_path
    else:
        raw = _env_lookup("AUTHINFO", environ).strip()
        path = Path(raw) if raw else (Path.home() / ".authinfo")
    if not path.is_file():
        return None
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return None
    pattern = re.compile(rf"machine\s+{re.escape(host)}\s+login\s+\S+\s+password\s+(\S+)")
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        match = pattern.search(stripped)
        if match:
            return match.group(1)
    return None


def _validate_secret_ref(ref: str, scheme: str) -> str:
    name = ref.strip()
    if not name:
        raise MissingCredentialError(f"{scheme} secret source has an empty entry name")
    if name.startswith("-"):
        raise MissingCredentialError(f"invalid {scheme} entry name: {name!r}")
    return name


def _redact_secret(text: str, secret: str) -> str:
    cleaned = " ".join((text or "").split())
    if secret and secret in cleaned:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def keyring_available(environ: Mapping[str, str] | None = None) -> bool:
    """Report whether ``secret-tool`` is installed on ``PATH``."""
    return shutil.which("secret-tool", path=_lookup_path(environ)) is not None


def keyring_credential(
    name: str,
    *,
    timeout: float = DEFAULT_KEYRING_TIMEOUT,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Read a secret from the Freedesktop Secret Service via ``secret-tool lookup``."""
    clean = _validate_secret_ref(name, "keyring")
    try:
        proc = subprocess.run(
            ["secret-tool", "lookup", "application", "fari", "provider", clean],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=_subprocess_env(environ),
        )
    except FileNotFoundError:
        raise MissingCredentialError(
            f"secret-tool command not found while resolving keyring:{clean}"
        ) from None
    except subprocess.TimeoutExpired:
        raise MissingCredentialError(
            f"timed out after {timeout:.0f}s reading keyring:{clean}"
        ) from None
    except OSError as err:
        raise MissingCredentialError(
            f"failed to run secret-tool for keyring:{clean}: {err}"
        ) from None

    if proc.returncode != 0:
        detail = " ".join((proc.stderr or "").split())
        suffix = f": {detail}" if detail else ""
        raise MissingCredentialError(
            f"secret-tool lookup failed for keyring:{clean} (exit {proc.returncode}){suffix}"
        )
    lines = (proc.stdout or "").splitlines()
    first = lines[0].strip() if lines else ""
    if not first:
        raise MissingCredentialError(f"keyring:{clean} returned an empty secret")
    return first


def keyring_store(
    name: str,
    secret: str,
    *,
    timeout: float = DEFAULT_KEYRING_TIMEOUT,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Store a secret in the Freedesktop Secret Service via stdin (never argv)."""
    clean_name = _validate_secret_ref(name, "keyring")
    clean_secret = (secret or "").strip()
    if not clean_secret:
        raise MissingCredentialError(f"cannot store an empty secret for keyring:{clean_name}")
    try:
        proc = subprocess.run(
            [
                "secret-tool",
                "store",
                "--label",
                f"fari {clean_name} API key",
                "application",
                "fari",
                "provider",
                clean_name,
            ],
            input=clean_secret,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=_subprocess_env(environ),
        )
    except FileNotFoundError:
        raise MissingCredentialError(
            f"secret-tool command not found while storing keyring:{clean_name}"
        ) from None
    except subprocess.TimeoutExpired:
        raise MissingCredentialError(
            f"timed out after {timeout:.0f}s storing keyring:{clean_name}"
        ) from None
    except OSError as err:
        raise MissingCredentialError(
            f"failed to run secret-tool while storing keyring:{clean_name}: "
            f"{_redact_secret(str(err), clean_secret)}"
        ) from None

    if proc.returncode != 0:
        detail = _redact_secret(proc.stderr or "", clean_secret)
        suffix = f": {detail}" if detail else ""
        raise MissingCredentialError(
            f"secret-tool store failed for keyring:{clean_name} (exit {proc.returncode}){suffix}"
        )


def keyring_clear(
    name: str,
    *,
    timeout: float = DEFAULT_KEYRING_TIMEOUT,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Remove a fari entry from the Freedesktop Secret Service via ``secret-tool clear``."""
    clean_name = _validate_secret_ref(name, "keyring")
    try:
        proc = subprocess.run(
            ["secret-tool", "clear", "application", "fari", "provider", clean_name],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=_subprocess_env(environ),
        )
    except FileNotFoundError:
        raise MissingCredentialError(
            f"secret-tool command not found while clearing keyring:{clean_name}"
        ) from None
    except subprocess.TimeoutExpired:
        raise MissingCredentialError(
            f"timed out after {timeout:.0f}s clearing keyring:{clean_name}"
        ) from None
    except OSError as err:
        raise MissingCredentialError(
            f"failed to run secret-tool while clearing keyring:{clean_name}: {err}"
        ) from None

    if proc.returncode != 0:
        detail = " ".join((proc.stderr or "").split())
        suffix = f": {detail}" if detail else ""
        raise MissingCredentialError(
            f"secret-tool clear failed for keyring:{clean_name} (exit {proc.returncode}){suffix}"
        )
    return True


def keyring_list(
    *,
    timeout: float = DEFAULT_KEYRING_TIMEOUT,
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """List ``attribute.provider`` names stored under ``application=fari``.

    ``secret-tool search`` may emit secret values on stdout; only
    ``attribute.provider`` lines are retained and all other output is discarded.
    """
    try:
        proc = subprocess.run(
            ["secret-tool", "search", "--all", "application", "fari"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=_subprocess_env(environ),
        )
    except FileNotFoundError:
        raise MissingCredentialError("secret-tool command not found") from None
    except subprocess.TimeoutExpired:
        raise MissingCredentialError(
            f"timed out after {timeout:.0f}s listing keyring entries"
        ) from None
    except OSError as err:
        raise MissingCredentialError(f"failed to run secret-tool search: {err}") from None

    if proc.returncode != 0:
        detail = " ".join((proc.stderr or "").split())
        suffix = f": {detail}" if detail else ""
        raise MissingCredentialError(
            f"secret-tool search failed (exit {proc.returncode}){suffix}"
        )
    providers: set[str] = set()
    for line in (proc.stdout or "").splitlines():
        match = _KEYRING_PROVIDER_RE.match(line)
        if match:
            providers.add(match.group(1))
    return sorted(providers)


def pass_store_dir(
    store_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Return ``$PASSWORD_STORE_DIR`` or ``~/.password-store``."""
    if store_dir is not None:
        return Path(store_dir)
    raw = _env_lookup("PASSWORD_STORE_DIR", environ).strip()
    return Path(raw).expanduser() if raw else (Path.home() / ".password-store")


def pass_list_entries(
    store_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """List ``pass`` entry names by walking ``*.gpg`` files without invoking GPG."""
    root = pass_store_dir(store_dir=store_dir, environ=environ)
    if not root.is_dir():
        return []
    entries: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        base = Path(dirpath)
        for fname in filenames:
            if fname.startswith(".") or not fname.endswith(".gpg"):
                continue
            rel = (base / fname).relative_to(root).as_posix()
            entry_name = rel[: -len(".gpg")]
            if entry_name:
                entries.append(entry_name)
    return sorted(entries)


def pass_credential(
    entry: str,
    *,
    timeout: float = DEFAULT_PASS_TIMEOUT,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Read the first line of ``pass show <entry>`` without a shell."""
    name = _validate_secret_ref(entry, "pass")
    try:
        proc = subprocess.run(
            ["pass", "show", name],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=_subprocess_env(environ),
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


def rbw_status(
    environ: Mapping[str, str] | None = None,
    *,
    timeout: float = DEFAULT_RBW_STATUS_TIMEOUT,
) -> str:
    """Return ``"absent"``, ``"locked"``, or ``"unlocked"`` without triggering unlock."""
    if shutil.which("rbw", path=_lookup_path(environ)) is None:
        return "absent"
    try:
        proc = subprocess.run(
            ["rbw", "unlocked"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=_subprocess_env(environ),
        )
    except FileNotFoundError:
        return "absent"
    except (subprocess.TimeoutExpired, OSError):
        return "locked"
    return "unlocked" if proc.returncode == 0 else "locked"


def rbw_list_entries(
    *,
    status_timeout: float = DEFAULT_RBW_STATUS_TIMEOUT,
    timeout: float = DEFAULT_RBW_TIMEOUT,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Return ``(status, entries)`` using ``rbw list --fields id,name,folder`` when unlocked."""
    status = rbw_status(environ=environ, timeout=status_timeout)
    if status != "unlocked":
        return status, []
    try:
        proc = subprocess.run(
            ["rbw", "list", "--fields", "id,name,folder"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=_subprocess_env(environ),
        )
    except FileNotFoundError:
        return "absent", []
    except (subprocess.TimeoutExpired, OSError):
        return status, []
    if proc.returncode != 0:
        detail = (proc.stderr or "").lower()
        if "locked" in detail or "unlock" in detail:
            return "locked", []
        return status, []
    entries: list[dict[str, str]] = []
    for raw in (proc.stdout or "").splitlines():
        if not raw.strip():
            continue
        parts = raw.split("\t", 2)
        entry_id = parts[0].strip() if len(parts) >= 1 else ""
        entry_name = parts[1].strip() if len(parts) >= 2 else ""
        entry_folder = parts[2].strip() if len(parts) >= 3 else ""
        if not entry_id:
            continue
        entries.append(
            {
                "id": entry_id,
                "name": entry_name,
                "folder": entry_folder,
            }
        )
    entries.sort(key=lambda item: (item["folder"].lower(), item["name"].lower(), item["id"]))
    return "unlocked", entries


def rbw_credential(
    ref: str,
    *,
    status_timeout: float = DEFAULT_RBW_STATUS_TIMEOUT,
    timeout: float = DEFAULT_RBW_TIMEOUT,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve ``rbw:<id_or_name>`` non-blockingly after verifying ``rbw unlocked``."""
    name = _validate_secret_ref(ref, "rbw")
    status = rbw_status(environ=environ, timeout=status_timeout)
    if status == "absent":
        raise MissingCredentialError(
            f"rbw command not found while resolving rbw:{name}"
        )
    if status != "unlocked":
        raise MissingCredentialError("Bitwarden (rbw) is locked; run 'rbw unlock'")
    try:
        proc = subprocess.run(
            ["rbw", "get", name],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=_subprocess_env(environ),
        )
    except FileNotFoundError:
        raise MissingCredentialError(
            f"rbw command not found while resolving rbw:{name}"
        ) from None
    except subprocess.TimeoutExpired:
        raise MissingCredentialError(
            f"timed out after {timeout:.0f}s reading rbw:{name}"
        ) from None
    except OSError as err:
        raise MissingCredentialError(
            f"failed to run rbw for rbw:{name}: {err}"
        ) from None

    if proc.returncode != 0:
        detail = " ".join((proc.stderr or "").split())
        if "locked" in detail.lower() or "unlock" in detail.lower():
            raise MissingCredentialError("Bitwarden (rbw) is locked; run 'rbw unlock'")
        suffix = f": {detail}" if detail else ""
        raise MissingCredentialError(
            f"rbw get {name} failed (exit {proc.returncode}){suffix}"
        )
    for line in (proc.stdout or "").splitlines():
        candidate = line.strip()
        if candidate:
            return candidate
    raise MissingCredentialError(f"rbw:{name} returned an empty secret")


def _resolve_secret_uri(
    secret_spec: str,
    entry_context: str,
    *,
    pass_timeout: float = DEFAULT_PASS_TIMEOUT,
    keyring_timeout: float = DEFAULT_KEYRING_TIMEOUT,
    rbw_status_timeout: float = DEFAULT_RBW_STATUS_TIMEOUT,
    rbw_timeout: float = DEFAULT_RBW_TIMEOUT,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    parsed = parse_secret_uri(secret_spec)
    if parsed is None:
        raise MissingCredentialError(
            f"{entry_context}.secret must use 'keyring:<name>', 'pass:<entry>', or 'rbw:<id>'"
        )
    scheme, ref = parsed
    if not ref:
        raise MissingCredentialError(
            f"{entry_context}.secret has an empty {scheme} entry name"
        )
    if scheme == "keyring":
        return (
            keyring_credential(ref, timeout=keyring_timeout, environ=environ),
            f"keyring:{ref}",
        )
    if scheme == "pass":
        return (
            pass_credential(ref, timeout=pass_timeout, environ=environ),
            f"pass:{ref}",
        )
    return (
        rbw_credential(
            ref,
            status_timeout=rbw_status_timeout,
            timeout=rbw_timeout,
            environ=environ,
        ),
        f"rbw:{ref}",
    )


def _write_json_atomic(target: Path, payload: dict[str, Any]) -> None:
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


def _mutate_json_state(
    target: Path,
    read_fn: Callable[[Path], dict[str, Any]],
    mutator: Callable[[dict[str, Any]], tuple[Any, bool]],
) -> Any:
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = target.with_name(f".{target.name}.lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            state = read_fn(target)
            result, changed = mutator(state)
            if changed:
                _write_json_atomic(target, state)
            return result
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _read_keys_state_unlocked(target: Path) -> dict[str, Any]:
    if not target.is_file():
        return {"schema": KEYS_STATE_SCHEMA, "keys": {}}
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {"schema": KEYS_STATE_SCHEMA, "keys": {}}
    if not isinstance(loaded, dict):
        return {"schema": KEYS_STATE_SCHEMA, "keys": {}}
    raw_keys = loaded.get("keys")
    if not isinstance(raw_keys, dict):
        raw_keys = {}
    cleaned: dict[str, dict[str, Any]] = {}
    for key, value in raw_keys.items():
        if isinstance(value, Mapping):
            cleaned[str(key)] = dict(value)
    return {"schema": KEYS_STATE_SCHEMA, "keys": cleaned}


def read_keys_state(
    *,
    path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return non-secret key pointer entries from ``keys.json``."""
    target = keys_state_path(environ, path=path)
    state = _read_keys_state_unlocked(target)
    return {k: dict(v) for k, v in state.get("keys", {}).items()}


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


def set_key_state_entry(
    provider: str,
    *,
    secret: str | None = None,
    tier: str | None = None,
    key_fingerprint: str | None = None,
    capabilities: list[str] | tuple[str, ...] | None = None,
    known_balance_usd: float | None = None,
    aliases_to_remove: tuple[str, ...] = (),
    path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Atomically upsert a non-secret pointer record in ``keys.json``."""
    canon = provider.strip()
    if not canon:
        raise ValueError("provider name cannot be empty")
    if secret is not None and secret != "":
        parsed = parse_secret_uri(secret)
        if parsed is None:
            raise ValueError(
                "keys.json secret pointer must use 'keyring:<name>', 'pass:<entry>', or 'rbw:<id>'"
            )
        scheme, ref = parsed
        _validate_secret_ref(ref, scheme)
        normalized_secret: str | None = f"{scheme}:{ref}"
    else:
        normalized_secret = secret

    if tier is not None:
        norm_tier = tier.strip().lower() or "unknown"
        if norm_tier not in VALID_KEY_TIERS:
            allowed = ", ".join(VALID_KEY_TIERS)
            raise ValueError(f"invalid key tier {tier!r}; expected one of: {allowed}")
    else:
        norm_tier = None

    if key_fingerprint is not None and key_fingerprint != "":
        norm_fp = key_fingerprint.strip().lower()
        if not _FINGERPRINT_RE.match(norm_fp):
            raise ValueError("key_fingerprint must match 'sha256:<hex>'")
    else:
        norm_fp = key_fingerprint

    target = keys_state_path(environ, path=path)

    def _update(state: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        keys = state.setdefault("keys", {})
        existing = dict(keys.get(canon) or {})
        for alias in aliases_to_remove:
            if alias and alias != canon and alias in keys:
                if not existing and isinstance(keys.get(alias), Mapping):
                    existing = dict(keys[alias])
                del keys[alias]
        record = dict(existing)
        if normalized_secret == "":
            record.pop("secret", None)
        elif normalized_secret is not None:
            record["secret"] = normalized_secret
        if norm_tier is not None:
            record["tier"] = norm_tier
        elif "tier" not in record:
            record["tier"] = "unknown"
        if norm_fp == "":
            record.pop("key_fingerprint", None)
        elif norm_fp is not None:
            record["key_fingerprint"] = norm_fp
        if capabilities is not None:
            record["capabilities"] = list(_normalize_capabilities(capabilities))
        if known_balance_usd is not None:
            record["known_balance_usd"] = float(known_balance_usd)
        record["updated_at"] = datetime.now(UTC).isoformat()
        keys[canon] = record
        return dict(record), True

    return _mutate_json_state(target, _read_keys_state_unlocked, _update)


def unset_key_state_entry(
    provider: str,
    *,
    aliases: tuple[str, ...] = (),
    path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Atomically remove ``provider`` (and any host alias) from ``keys.json``."""
    target = keys_state_path(environ, path=path)
    names = [name for name in (provider.strip(), *(a.strip() for a in aliases)) if name]
    if not names:
        return None

    def _remove(state: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
        keys = state.setdefault("keys", {})
        removed: dict[str, Any] | None = None
        changed = False
        for name in names:
            if name in keys:
                entry = keys.pop(name)
                if removed is None and isinstance(entry, Mapping):
                    removed = dict(entry)
                changed = True
        return removed, changed

    return _mutate_json_state(target, _read_keys_state_unlocked, _remove)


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


def _select_tier_metadata(
    state_entry: Mapping[str, Any] | None,
    state_label: str,
    cfg_entry: Mapping[str, Any] | None,
    cfg_label: str,
) -> tuple[str, str, str]:
    """Return ``(context_label, raw_tier, pinned_fingerprint)`` preferring ``keys.json``."""
    if isinstance(state_entry, Mapping) and state_entry.get("tier") is not None:
        raw = str(state_entry.get("tier", "unknown")).strip().lower() or "unknown"
        pinned = str(state_entry.get("key_fingerprint", "") or "").strip()
        return f"keys.json [{state_label}]", raw, pinned
    if isinstance(cfg_entry, Mapping):
        raw = str(cfg_entry.get("tier", "unknown")).strip().lower() or "unknown"
        pinned = str(cfg_entry.get("key_fingerprint", "") or "").strip()
        return f"[keys.{cfg_label}]", raw, pinned
    return f"keys.json [{state_label}]", "unknown", ""


def _evaluate_tier(
    context_label: str,
    raw_tier: str,
    pinned_fp: str,
    active_fp: str,
    *,
    verify_pin: bool = True,
) -> tuple[str, str | None]:
    if raw_tier in {"paid", "zdr_enterprise"}:
        if not pinned_fp:
            hint_fp = active_fp or "sha256:..."
            return (
                "unknown",
                f"{context_label} declares tier={raw_tier!r} without key_fingerprint; "
                f"paid claim dropped until key_fingerprint = {hint_fp!r} is pinned",
            )
        if verify_pin and active_fp and pinned_fp != active_fp:
            return (
                "unknown",
                f"{context_label} key_fingerprint mismatch (config has {pinned_fp}, "
                f"active key is {active_fp}); paid claim dropped until reconfirmed",
            )
        return raw_tier, None
    if raw_tier == "free":
        return "free", None
    return "unknown", None


def _select_capabilities_and_balance(
    state_entry: Mapping[str, Any] | None,
    cfg_entry: Mapping[str, Any] | None,
) -> tuple[tuple[str, ...], float | None]:
    caps: tuple[str, ...] = ()
    balance: float | None = None
    if isinstance(state_entry, Mapping) and state_entry.get("capabilities") is not None:
        caps = _normalize_capabilities(state_entry.get("capabilities"))
    elif isinstance(cfg_entry, Mapping):
        caps = _normalize_capabilities(cfg_entry.get("capabilities"))

    if isinstance(state_entry, Mapping) and state_entry.get("known_balance_usd") is not None:
        balance = float(state_entry["known_balance_usd"])
    elif isinstance(cfg_entry, Mapping) and cfg_entry.get("known_balance_usd") is not None:
        balance = float(cfg_entry["known_balance_usd"])
    return caps, balance


def resolve_credential(
    provider: str,
    *,
    auth_host: str = "",
    env_vars: tuple[str, ...] = (),
    keys_config: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    authinfo_path: Path | None = None,
    keys_state_file: Path | None = None,
    pass_timeout: float = DEFAULT_PASS_TIMEOUT,
    keyring_timeout: float = DEFAULT_KEYRING_TIMEOUT,
    rbw_status_timeout: float = DEFAULT_RBW_STATUS_TIMEOUT,
    rbw_timeout: float = DEFAULT_RBW_TIMEOUT,
) -> ResolvedCredential:
    """Resolve a provider API key and validate its bound tier declaration.

    Resolution order:
    1. Environment variables (``env:<VAR>``)
    2. Runtime state file ``$XDG_STATE_HOME/fari/keys.json`` (``keyring:``/``pass:``/``rbw:``)
    3. Hand-written ``[keys.<provider|host>]`` in ``config.toml`` (read-only fallback)
    4. Legacy ``~/.authinfo`` fallback (``authinfo:<host>``)
    """
    env = os.environ if environ is None else environ
    state_keys = read_keys_state(path=keys_state_file, environ=environ)
    state_label, state_entry = lookup_key_entry(state_keys, provider, auth_host)
    cfg_label, cfg_entry = lookup_key_entry(keys_config, provider, auth_host)
    secret: str | None = None
    source = ""

    for var in env_vars:
        val = str(env.get(var, "")).strip()
        if val:
            secret = val
            source = f"env:{var}"
            break

    if secret is None and isinstance(state_entry, Mapping):
        secret_spec = str(state_entry.get("secret", "") or "").strip()
        if secret_spec:
            secret, source = _resolve_secret_uri(
                secret_spec,
                f"keys.json [{state_label}]",
                pass_timeout=pass_timeout,
                keyring_timeout=keyring_timeout,
                rbw_status_timeout=rbw_status_timeout,
                rbw_timeout=rbw_timeout,
                environ=environ,
            )

    if secret is None and isinstance(cfg_entry, Mapping):
        secret_spec = str(cfg_entry.get("secret", "") or "").strip()
        if secret_spec:
            secret, source = _resolve_secret_uri(
                secret_spec,
                f"[keys.{cfg_label}]",
                pass_timeout=pass_timeout,
                keyring_timeout=keyring_timeout,
                rbw_status_timeout=rbw_status_timeout,
                rbw_timeout=rbw_timeout,
                environ=environ,
            )

    if secret is None and auth_host:
        found = authinfo_credential(auth_host, authinfo_path=authinfo_path, environ=environ)
        if found:
            secret = found
            source = f"authinfo:{auth_host}"

    if not secret:
        hints = list(env_vars)
        hints.append(f"fari keys set {provider} --keyring|--pass <entry>|--rbw <id>")
        if auth_host:
            hints.append(f"~/.authinfo ({auth_host})")
        raise MissingCredentialError(
            f"no API key configured for {provider}; set {' or '.join(hints)}"
        )

    fp = fingerprint(secret)
    declared_caps, known_balance = _select_capabilities_and_balance(state_entry, cfg_entry)
    tier_ctx, raw_tier, pinned_fp = _select_tier_metadata(
        state_entry, state_label, cfg_entry, cfg_label
    )
    declared_tier, warning = _evaluate_tier(tier_ctx, raw_tier, pinned_fp, fp, verify_pin=True)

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


def has_credential_configured(
    provider: str,
    *,
    auth_host: str = "",
    env_vars: tuple[str, ...] = (),
    keys_config: Mapping[str, Any] | None = None,
    state_keys: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    authinfo_path: Path | None = None,
    keys_state_file: Path | None = None,
) -> bool:
    """Passively check whether a credential source exists without invoking decryption."""
    env = os.environ if environ is None else environ
    for var in env_vars:
        if str(env.get(var, "")).strip():
            return True
    skeys = read_keys_state(path=keys_state_file, environ=environ) if state_keys is None else state_keys
    _, state_entry = lookup_key_entry(skeys, provider, auth_host)
    if isinstance(state_entry, Mapping):
        spec = str(state_entry.get("secret", "") or "").strip()
        parsed = parse_secret_uri(spec)
        if parsed is not None and parsed[1]:
            return True
    _, cfg_entry = lookup_key_entry(keys_config, provider, auth_host)
    if isinstance(cfg_entry, Mapping):
        spec = str(cfg_entry.get("secret", "") or "").strip()
        parsed = parse_secret_uri(spec)
        if parsed is not None and parsed[1]:
            return True
    if auth_host and authinfo_credential(auth_host, authinfo_path=authinfo_path, environ=environ):
        return True
    return False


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


def _mutate_key_caps(
    target: Path,
    mutator: Callable[[dict[str, Any]], Any],
) -> Any:
    return _mutate_json_state(target, _read_key_caps_unlocked, mutator)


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
    """Map a provider or auth-host name to ``(provider, auth_host, env_vars)``."""
    from . import catalog as catalog_mod
    from . import prep as prep_mod

    norm = key_name.strip().lower()
    if norm in _KNOWN_PROVIDER_META:
        host, envs = _KNOWN_PROVIDER_META[norm]
        return norm, host, envs
    for provider, (host, envs) in _KNOWN_PROVIDER_META.items():
        if host and host.lower() == norm:
            return provider, host, envs

    routes = catalog_mod.load_catalog() if route_catalog is None else route_catalog
    for route in routes.values():
        if route.provider == key_name or (route.auth_host and route.auth_host == key_name):
            return route.provider, route.auth_host, tuple(route.env_vars)
    for spec in prep_mod.BACKEND_SPECS.values():
        if spec.kind == "http" and (spec.name == key_name or spec.auth_host == key_name):
            return spec.name, spec.auth_host, tuple(spec.env_vars)
    return key_name, key_name if "." in key_name else "", ()


def normalize_key_provider(
    raw_name: str,
    route_catalog: Mapping[str, Any] | None = None,
) -> tuple[str, str, tuple[str, ...]]:
    """Validate and resolve a canonical API provider name or auth host."""
    cleaned = (raw_name or "").strip().lower()
    if not cleaned:
        allowed = ", ".join(KNOWN_API_PROVIDERS)
        raise ValueError(f"provider cannot be empty; expected one of: {allowed}")
    provider, host, envs = _resolve_key_provider_meta(cleaned, route_catalog)
    if provider not in KNOWN_API_PROVIDERS:
        allowed = ", ".join(KNOWN_API_PROVIDERS)
        raise ValueError(f"unknown API provider {raw_name!r}; expected one of: {allowed}")
    return provider, host, envs


def _inspect_entry_passive(
    provider: str,
    auth_host: str,
    env_vars: tuple[str, ...],
    state_label: str,
    state_entry: Mapping[str, Any] | None,
    cfg_label: str,
    cfg_entry: Mapping[str, Any] | None,
    *,
    environ: Mapping[str, str] | None = None,
    authinfo_path: Path | None = None,
) -> dict[str, Any]:
    """Inspect a provider's active source, fingerprint, and tier without decrypting secrets."""
    env = os.environ if environ is None else environ
    source = ""
    configured = False
    active_fp = ""
    resolve_error: str | None = None

    for var in env_vars:
        val = str(env.get(var, "")).strip()
        if val:
            source = f"env:{var}"
            configured = True
            active_fp = fingerprint(val)
            break

    if not configured and isinstance(state_entry, Mapping):
        spec = str(state_entry.get("secret", "") or "").strip()
        if spec:
            parsed = parse_secret_uri(spec)
            if parsed is None:
                resolve_error = (
                    f"keys.json [{state_label}].secret must use "
                    "'keyring:<name>', 'pass:<entry>', or 'rbw:<id>'"
                )
            elif not parsed[1]:
                resolve_error = f"keys.json [{state_label}].secret has an empty {parsed[0]} entry name"
            else:
                source = f"{parsed[0]}:{parsed[1]}"
                configured = True
                active_fp = str(state_entry.get("key_fingerprint", "") or "").strip()

    if not configured and resolve_error is None and isinstance(cfg_entry, Mapping):
        spec = str(cfg_entry.get("secret", "") or "").strip()
        if spec:
            parsed = parse_secret_uri(spec)
            if parsed is None:
                resolve_error = (
                    f"[keys.{cfg_label}].secret must use "
                    "'keyring:<name>', 'pass:<entry>', or 'rbw:<id>'"
                )
            elif not parsed[1]:
                resolve_error = f"[keys.{cfg_label}].secret has an empty {parsed[0]} entry name"
            else:
                source = f"{parsed[0]}:{parsed[1]}"
                configured = True
                active_fp = str(cfg_entry.get("key_fingerprint", "") or "").strip()

    if not configured and resolve_error is None and auth_host:
        found = authinfo_credential(auth_host, authinfo_path=authinfo_path, environ=environ)
        if found:
            source = f"authinfo:{auth_host}"
            configured = True
            active_fp = fingerprint(found)

    declared_caps, _ = _select_capabilities_and_balance(state_entry, cfg_entry)
    tier_ctx, raw_tier, pinned_fp = _select_tier_metadata(
        state_entry, state_label, cfg_entry, cfg_label
    )
    if configured:
        # Only verify pin against an active hash derived in-memory (env/authinfo);
        # for keyring/pass/rbw pointers we avoid invoking decryption here.
        verify_pin = source_kind(source) in {"env", "authinfo"}
        tier, tier_warning = _evaluate_tier(
            tier_ctx, raw_tier, pinned_fp, active_fp, verify_pin=verify_pin
        )
    else:
        tier = raw_tier
        tier_warning = resolve_error

    return {
        "configured": configured,
        "source": source,
        "source_kind": source_kind(source),
        "fingerprint": active_fp,
        "tier": tier,
        "capabilities": list(declared_caps),
        "warning": tier_warning,
    }


def _load_caps_for_match(
    key_fp: str,
    display_host: str,
    *,
    caps_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    missing_map: dict[str, dict[str, Any]] = {}
    allowance: dict[str, Any] | None = None
    if key_fp:
        persisted = get_key_capability_record(key_fp, path=caps_path, environ=environ)
        raw_missing = persisted.get("missing_permissions")
        if isinstance(raw_missing, dict):
            missing_map = {str(k): dict(v) for k, v in raw_missing.items() if isinstance(v, dict)}
        raw_allowance = persisted.get("allowance")
        if isinstance(raw_allowance, dict):
            allowance = dict(raw_allowance)
        return missing_map, allowance

    if display_host:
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
    return missing_map, allowance


def inspect_configured_keys(
    configured: Mapping[str, Any],
    *,
    route_catalog: Mapping[str, Any] | None = None,
    fetch_allowance: bool = False,
    resolve_secrets: bool = True,
    subscription_fetcher: Callable[[ResolvedCredential], tuple[dict[str, Any] | None, str | None]] | None = None,
    caps_path: Path | None = None,
    keys_state_file: Path | None = None,
    authinfo_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Inspect all 5 known API providers plus any custom ``keys.json`` / ``[keys.*]`` entries.

    When ``resolve_secrets=False``, no ``keyring:``, ``pass:``, or ``rbw:`` command is
    invoked, so passive UI snapshots and listings never trigger GPG/pinentry prompts.
    Returns ``(records, notices, warnings)``. No raw secrets are ever returned.
    """
    keys_cfg = configured.get("keys")
    cfg_map: Mapping[str, Any] = keys_cfg if isinstance(keys_cfg, Mapping) else {}
    state_map = read_keys_state(path=keys_state_file, environ=environ)

    # Emit the 5 canonical API providers first, then any extra custom entries.
    targets: list[tuple[str, str]] = [(name, name) for name in KNOWN_API_PROVIDERS]
    seen_providers = set(KNOWN_API_PROVIDERS)
    for source_map in (state_map, cfg_map):
        for raw_key in source_map:
            key_str = str(raw_key)
            provider, _, _ = _resolve_key_provider_meta(key_str, route_catalog)
            if provider not in seen_providers:
                seen_providers.add(provider)
                targets.append((key_str, provider))

    records: list[dict[str, Any]] = []
    notices: list[str] = []
    warnings: list[str] = []

    for default_label, provider in targets:
        _, host, envs = _resolve_key_provider_meta(provider, route_catalog)
        display_host = host or default_label
        state_label, state_entry = lookup_key_entry(state_map, provider, host)
        cfg_label, cfg_entry = lookup_key_entry(cfg_map, provider, host)
        if state_entry is not None:
            record_key = state_label
        elif cfg_entry is not None:
            record_key = cfg_label
        else:
            record_key = default_label

        if resolve_secrets:
            declared_caps_tuple, _ = _select_capabilities_and_balance(state_entry, cfg_entry)
            declared_caps = list(declared_caps_tuple)
            _, raw_tier, _ = _select_tier_metadata(state_entry, state_label, cfg_entry, cfg_label)
            has_declared_entry = state_entry is not None or cfg_entry is not None
            cred: ResolvedCredential | None = None
            resolve_error: str | None = None
            try:
                cred = resolve_credential(
                    provider,
                    auth_host=host,
                    env_vars=envs,
                    keys_config=cfg_map,
                    environ=environ,
                    authinfo_path=authinfo_path,
                    keys_state_file=keys_state_file,
                )
                if cred.tier_warning:
                    warnings.append(cred.tier_warning)
            except ValueError as err:
                resolve_error = str(err)
                if has_declared_entry:
                    warnings.append(f"[keys.{record_key}]: {err}")

            active_fp = cred.fingerprint if cred is not None else ""
            src = cred.source if cred is not None else ""
            src_kind = source_kind(src)
            tier = cred.declared_tier if cred is not None else raw_tier
            is_configured = cred is not None
            item_warning = cred.tier_warning if cred is not None else (resolve_error if has_declared_entry else None)
            missing_map, allowance = _load_caps_for_match(
                active_fp, display_host, caps_path=caps_path, environ=environ
            )
            if cred is not None and fetch_allowance and provider == "elevenlabs":
                fetcher = subscription_fetcher
                if fetcher is None:
                    from .adapters.elevenlabs import fetch_subscription

                    def _default_fetch(
                        c: ResolvedCredential,
                    ) -> tuple[dict[str, Any] | None, str | None]:
                        return fetch_subscription(c, caps_path=caps_path, environ=environ)

                    fetcher = _default_fetch
                try:
                    live_allowance, notice = fetcher(cred)
                    if notice:
                        notices.append(notice)
                    if live_allowance is not None:
                        allowance = live_allowance
                    missing_map = observed_missing_permissions(
                        cred.fingerprint, path=caps_path, environ=environ
                    )
                except Exception as err:
                    warnings.append(f"[keys.{record_key}]: subscription check failed: {err}")
        else:
            passive = _inspect_entry_passive(
                provider,
                host,
                envs,
                state_label,
                state_entry,
                cfg_label,
                cfg_entry,
                environ=environ,
                authinfo_path=authinfo_path,
            )
            is_configured = bool(passive["configured"])
            src = str(passive["source"])
            src_kind = str(passive["source_kind"])
            active_fp = str(passive["fingerprint"])
            tier = str(passive["tier"])
            declared_caps = list(passive["capabilities"])
            item_warning = passive["warning"]
            if item_warning:
                warnings.append(str(item_warning))
            missing_map, allowance = _load_caps_for_match(
                active_fp, display_host, caps_path=caps_path, environ=environ
            )

        if is_configured and src_kind == "authinfo":
            notices.append(
                f"legacy ~/.authinfo is active for {provider} ({display_host}); "
                f"consider migrating with 'fari keys set {provider} --keyring' "
                f"or 'fari keys set {provider} --pass <entry>'"
            )

        missing_perms = sorted(missing_map)
        disabled_features = sorted(
            {
                str(meta.get("feature") or permission_to_feature(perm)).strip().lower()
                for perm, meta in missing_map.items()
            }
        )
        records.append(
            {
                "key": record_key,
                "host": display_host,
                "provider": provider,
                "tier": tier,
                "source": src,
                "source_kind": src_kind,
                "fingerprint_short": fingerprint_short(active_fp),
                "configured": is_configured,
                "capabilities": declared_caps,
                "missing_permissions": missing_perms,
                "disabled_features": disabled_features,
                "allowance": allowance,
                "warning": item_warning,
            }
        )

    return records, notices, warnings


def snapshot_keys(
    configured: Mapping[str, Any],
    *,
    route_catalog: Mapping[str, Any] | None = None,
    caps_path: Path | None = None,
    keys_state_file: Path | None = None,
    authinfo_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build the UI snapshot ``keys`` list (offline, non-decrypting, no secrets or full fingerprints)."""
    records, _, _ = inspect_configured_keys(
        configured,
        route_catalog=route_catalog,
        fetch_allowance=False,
        resolve_secrets=False,
        caps_path=caps_path,
        keys_state_file=keys_state_file,
        authinfo_path=authinfo_path,
        environ=environ,
    )
    items: list[dict[str, Any]] = []
    for rec in records:
        available_tiers = list(provider_available_tiers(rec["provider"]))
        items.append(
            {
                "provider": rec["provider"],
                "host": rec["host"],
                "configured": bool(rec["configured"]),
                "source": rec["source"],
                "source_kind": rec["source_kind"],
                "fingerprint_short": rec["fingerprint_short"],
                "tier": rec["tier"],
                "tier_applicable": bool(available_tiers),
                "available_tiers": available_tiers,
                "capabilities": list(rec["capabilities"]),
                "missing_permissions": list(rec["missing_permissions"]),
                "disabled_features": list(rec["disabled_features"]),
                "allowance": dict(rec["allowance"]) if isinstance(rec["allowance"], dict) else None,
                "warning": rec["warning"],
            }
        )
    return items
