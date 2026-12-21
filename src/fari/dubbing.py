"""Provider dubbing orchestration and local job metadata records."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from . import catalog, credentials, errors, policy
from .adapters.elevenlabs import ElevenLabsAdapter
from .adapters.http_transport import PersistentHttpsClient

DUB_SCHEMA = "fari.dub/1"
DEFAULT_DUB_ROUTE = "elevenlabs:eleven-v4"
VALID_TRANSCRIPT_FORMATS: tuple[str, ...] = ("srt", "webvtt")
_DUB_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def validate_dubbing_id(dubbing_id: str) -> str:
    """Validate a provider dubbing identifier for safe URL and filename use."""
    did = str(dubbing_id or "").strip()
    if not did or did in {".", ".."} or not _DUB_ID_RE.fullmatch(did):
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"invalid dubbing_id {dubbing_id!r}",
        )
    return did


def dubs_dir(root: Path) -> Path:
    """Return ``<root>/dubs`` for persisted dubbing job metadata."""
    return Path(root) / "dubs"


def dub_record_path(root: Path, dubbing_id: str) -> Path:
    """Return ``<root>/dubs/<dubbing_id>.json`` after validating ``dubbing_id``."""
    return dubs_dir(root) / f"{validate_dubbing_id(dubbing_id)}.json"


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    encoded = (json.dumps(dict(payload), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(encoded)
            handle.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    encoded = text.encode("utf-8")
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(encoded)
            handle.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def read_dub_record(root: Path, dubbing_id: str) -> dict[str, Any] | None:
    """Load a persisted dubbing job record if present and valid."""
    path = dub_record_path(root, dubbing_id)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def save_dub_record(root: Path, record: Mapping[str, Any]) -> Path:
    """Persist a dubbing job metadata record under ``<root>/dubs/<dubbing_id>.json``."""
    did = validate_dubbing_id(str(record.get("dubbing_id") or ""))
    path = dub_record_path(root, did)
    payload = dict(record)
    payload["schema"] = DUB_SCHEMA
    payload["dubbing_id"] = did
    payload["updated_at"] = _utc_now_iso()
    _write_json_atomic(path, payload)
    return path


def _resolve_dub_route(configuration: Mapping[str, Any], route: str | None) -> str:
    explicit = str(route or "").strip()
    if explicit:
        return explicit
    configured_route = str(configuration.get("speech", {}).get("route", "") or "").strip()
    if configured_route.startswith("elevenlabs:"):
        return configured_route
    return DEFAULT_DUB_ROUTE


def _privacy_policy(
    configuration: Mapping[str, Any],
    *,
    zdr: bool | None = None,
    allow_training: bool | None = None,
) -> policy.PrivacyPolicy:
    routing = configuration.get("routing", {})
    eff_zdr = bool(routing.get("zdr", False)) if zdr is None else bool(zdr)
    if allow_training is None:
        eff_train = str(routing.get("training", "forbid")).strip().lower() == "allow"
    else:
        eff_train = bool(allow_training)
    return policy.PrivacyPolicy(zdr=eff_zdr, allow_training=eff_train)


def _open_adapter(
    configuration: Mapping[str, Any],
    *,
    route: str | None = None,
    zdr: bool | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    client: PersistentHttpsClient | None = None,
    caps_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[ElevenLabsAdapter, bool]:
    route_id = _resolve_dub_route(configuration, route)
    spec = catalog.get_route(route_id, catalog=route_catalog)
    if spec.adapter != "elevenlabs":
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"dubbing requires an elevenlabs route, got {route_id!r} (adapter {spec.adapter!r})",
        )
    cred = credentials.resolve_credential(
        spec.provider,
        auth_host=spec.auth_host,
        env_vars=spec.env_vars,
        keys_config=dict(configuration.get("keys", {})),
        environ=environ,
    )
    eff_zdr = bool(configuration.get("routing", {}).get("zdr", False)) if zdr is None else bool(zdr)
    adapter = ElevenLabsAdapter(
        spec,
        cred,
        zdr=eff_zdr,
        client=client,
        caps_path=caps_path,
        environ=environ,
    )
    return adapter, client is None


def _check_privacy(
    adapter: ElevenLabsAdapter,
    configuration: Mapping[str, Any],
    *,
    zdr: bool | None = None,
    allow_training: bool | None = None,
    today: date | None = None,
) -> str:
    now_date = date.today() if today is None else today
    priv_policy = _privacy_policy(configuration, zdr=zdr, allow_training=allow_training)
    tier_claims = adapter.spec.privacy_for_tier(adapter.declared_tier(), today=now_date)
    effective_raw = adapter.privacy_claims()
    claims = catalog.PrivacyClaims(
        training_claim=str(effective_raw.get("training", tier_claims.training_claim)),
        retention_claim=str(effective_raw.get("retention", tier_claims.retention_claim)),
        retention_days=effective_raw.get("retention_days", tier_claims.retention_days),
        observed_on=tier_claims.observed_on,
        sources=tier_claims.sources,
    )
    return policy.check_privacy(
        stage="dub",
        route_name=adapter.route,
        claims=claims,
        policy=priv_policy,
        is_local=adapter.spec.is_local,
        today=now_date,
        tier_warning=adapter.credential.tier_warning,
    )


def _transcript_extension(fmt: str) -> str:
    return "vtt" if fmt == "webvtt" else "srt"


def _default_dub_out(dubbing_id: str, lang: str, cwd: Path) -> Path:
    return Path(os.path.abspath(str(cwd / f"{dubbing_id}-{lang}.mp3")))


def _download_artifacts(
    adapter: ElevenLabsAdapter,
    dubbing_id: str,
    lang: str,
    *,
    out: str | Path | None,
    transcript: str | None,
    force: bool,
    cwd: Path,
) -> dict[str, Any]:
    if transcript is not None:
        fmt_norm = str(transcript).strip().lower()
        if fmt_norm not in VALID_TRANSCRIPT_FORMATS:
            allowed = ", ".join(VALID_TRANSCRIPT_FORMATS)
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"unsupported transcript format {transcript!r}; expected one of: {allowed}",
            )
    else:
        fmt_norm = None

    if out is None:
        audio_path = _default_dub_out(dubbing_id, lang, cwd)
    else:
        raw = str(out)
        expanded = Path(raw).expanduser()
        if not expanded.is_absolute():
            expanded = cwd / expanded
        if raw.endswith(os.sep) or (os.altsep and raw.endswith(os.altsep)) or expanded.is_dir():
            audio_path = Path(os.path.abspath(str(expanded / f"{dubbing_id}-{lang}.mp3")))
        else:
            audio_path = Path(os.path.abspath(str(expanded)))

    transcript_path = (
        audio_path.with_suffix(f".{_transcript_extension(fmt_norm)}")
        if fmt_norm is not None
        else None
    )
    if os.path.lexists(audio_path) and not force:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"output file already exists: {audio_path}; pass --force to overwrite",
        )
    if transcript_path is not None and os.path.lexists(transcript_path) and not force:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"transcript file already exists: {transcript_path}; pass --force to overwrite",
        )

    adapter.download_dubbed_audio(dubbing_id, lang, audio_path)
    artifacts: dict[str, Any] = {
        "audio_path": str(audio_path),
        "audio_bytes": audio_path.stat().st_size,
        "language": lang,
    }
    if fmt_norm is not None and transcript_path is not None:
        transcript_text = adapter.download_dubbed_transcript(dubbing_id, lang, fmt=fmt_norm)
        _write_text_atomic(transcript_path, transcript_text)
        artifacts["transcript_format"] = fmt_norm
        artifacts["transcript_path"] = str(transcript_path)
        artifacts["transcript_bytes"] = transcript_path.stat().st_size
    return artifacts


def submit_dub(
    configuration: Mapping[str, Any],
    root: Path,
    *,
    file_path: str | Path | None = None,
    source_url: str | None = None,
    target_lang: str,
    source_lang: str | None = None,
    num_speakers: int = 0,
    watermark: bool = False,
    start_time: int | None = None,
    end_time: int | None = None,
    highest_resolution: bool = False,
    drop_background_audio: bool = False,
    name: str | None = None,
    wait: bool = False,
    poll_interval: float = 2.0,
    timeout: float = 300.0,
    out: str | Path | None = None,
    transcript: str | None = None,
    force: bool = False,
    route: str | None = None,
    zdr: bool | None = None,
    allow_training: bool | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    client: PersistentHttpsClient | None = None,
    caps_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    today: date | None = None,
    cwd: Path | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Submit a provider dubbing job and optionally poll and download artifacts."""
    has_file = file_path is not None
    has_url = bool(source_url and str(source_url).strip())
    if has_file == has_url:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "provide exactly one of a media file or --url",
        )
    if poll_interval <= 0:
        raise errors.FariError(errors.INVALID_REQUEST, "poll_interval must be > 0")
    if timeout < 0:
        raise errors.FariError(errors.INVALID_REQUEST, "timeout must be >= 0")
    if transcript is not None and str(transcript).strip().lower() not in VALID_TRANSCRIPT_FORMATS:
        allowed = ", ".join(VALID_TRANSCRIPT_FORMATS)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported transcript format {transcript!r}; expected one of: {allowed}",
        )

    adapter, owns_client = _open_adapter(
        configuration,
        route=route,
        zdr=zdr,
        route_catalog=route_catalog,
        client=client,
        caps_path=caps_path,
        environ=environ,
    )
    try:
        policy_label = _check_privacy(
            adapter,
            configuration,
            zdr=zdr,
            allow_training=allow_training,
            today=today,
        )
        src_path = Path(file_path).expanduser() if file_path is not None else None
        created = adapter.create_dubbing(
            file_path=src_path,
            source_url=source_url,
            target_lang=target_lang,
            source_lang=source_lang,
            num_speakers=num_speakers,
            watermark=watermark,
            start_time=start_time,
            end_time=end_time,
            highest_resolution=highest_resolution,
            drop_background_audio=drop_background_audio,
            name=name,
        )
        dubbing_id = validate_dubbing_id(str(created["dubbing_id"]))
        record: dict[str, Any] = {
            "schema": DUB_SCHEMA,
            "dubbing_id": dubbing_id,
            "route": adapter.route,
            "provider": adapter.spec.provider,
            "policy_satisfied": policy_label,
            "status": str(created.get("status") or "dubbing"),
            "target_lang": str(target_lang).strip(),
            "source_lang": str(source_lang).strip() if source_lang else None,
            "source_file": str(src_path) if src_path is not None else None,
            "source_url": str(source_url).strip() if has_url else None,
            "expected_duration_sec": created.get("expected_duration_sec"),
            "created_at": _utc_now_iso(),
            "credential_source": adapter.credential.source,
        }
        record_path = save_dub_record(root, record)

        if wait:
            deadline = clock_fn() + float(timeout)
            while True:
                status_doc = adapter.dubbing_status(dubbing_id)
                state = str(status_doc.get("status") or "").strip().lower()
                record["status"] = state or record["status"]
                if "target_languages" in status_doc:
                    record["target_languages"] = status_doc["target_languages"]
                if status_doc.get("error"):
                    record["error"] = status_doc["error"]
                save_dub_record(root, record)
                if state == "dubbed":
                    break
                if state == "failed":
                    err_msg = str(status_doc.get("error") or "provider reported dubbing failure")
                    raise errors.FariError(
                        errors.PROVIDER_FAILED,
                        f"dubbing job {dubbing_id} failed: {err_msg}",
                    )
                if clock_fn() >= deadline:
                    raise errors.FariError(
                        errors.PROVIDER_FAILED,
                        f"dubbing job {dubbing_id} timed out after {timeout:g}s (status={state or 'unknown'})",
                        retryable=True,
                    )
                sleep_fn(float(poll_interval))

            if out is not None or transcript is not None:
                base_cwd = Path.cwd() if cwd is None else cwd
                artifacts = _download_artifacts(
                    adapter,
                    dubbing_id,
                    str(target_lang).strip(),
                    out=out,
                    transcript=transcript,
                    force=force,
                    cwd=base_cwd,
                )
                record["artifacts"] = artifacts
                save_dub_record(root, record)

        record["record_path"] = str(record_path)
        return record
    finally:
        if owns_client:
            adapter.close()


def check_dub_status(
    configuration: Mapping[str, Any],
    root: Path,
    dubbing_id: str,
    *,
    route: str | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    client: PersistentHttpsClient | None = None,
    caps_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Query provider status for ``dubbing_id`` and refresh its local record."""
    did = validate_dubbing_id(dubbing_id)
    existing = read_dub_record(root, did) or {}
    effective_route = route or existing.get("route")
    adapter, owns_client = _open_adapter(
        configuration,
        route=str(effective_route) if effective_route else None,
        route_catalog=route_catalog,
        client=client,
        caps_path=caps_path,
        environ=environ,
    )
    try:
        status_doc = adapter.dubbing_status(did)
        record = dict(existing)
        record.update(status_doc)
        record["schema"] = DUB_SCHEMA
        record["dubbing_id"] = did
        record["route"] = adapter.route
        record.setdefault("created_at", _utc_now_iso())
        record_path = save_dub_record(root, record)
        record["record_path"] = str(record_path)
        return record
    finally:
        if owns_client:
            adapter.close()


def fetch_dub(
    configuration: Mapping[str, Any],
    root: Path,
    dubbing_id: str,
    *,
    lang: str,
    out: str | Path | None = None,
    transcript: str | None = None,
    force: bool = False,
    route: str | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    client: PersistentHttpsClient | None = None,
    caps_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Download dubbed audio (and optional SRT/WebVTT transcript) for ``dubbing_id``."""
    did = validate_dubbing_id(dubbing_id)
    cleaned_lang = str(lang or "").strip()
    if not cleaned_lang:
        raise errors.FariError(errors.INVALID_REQUEST, "--lang cannot be empty")
    existing = read_dub_record(root, did) or {}
    effective_route = route or existing.get("route")
    adapter, owns_client = _open_adapter(
        configuration,
        route=str(effective_route) if effective_route else None,
        route_catalog=route_catalog,
        client=client,
        caps_path=caps_path,
        environ=environ,
    )
    try:
        base_cwd = Path.cwd() if cwd is None else cwd
        artifacts = _download_artifacts(
            adapter,
            did,
            cleaned_lang,
            out=out,
            transcript=transcript,
            force=force,
            cwd=base_cwd,
        )
        record = dict(existing)
        record["schema"] = DUB_SCHEMA
        record["dubbing_id"] = did
        record["route"] = adapter.route
        record.setdefault("created_at", _utc_now_iso())
        record["artifacts"] = artifacts
        record_path = save_dub_record(root, record)
        record["record_path"] = str(record_path)
        return record
    finally:
        if owns_client:
            adapter.close()


def delete_dub(
    configuration: Mapping[str, Any],
    root: Path,
    dubbing_id: str,
    *,
    route: str | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    client: PersistentHttpsClient | None = None,
    caps_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Delete ``dubbing_id`` at the provider and mark its local record deleted."""
    did = validate_dubbing_id(dubbing_id)
    existing = read_dub_record(root, did) or {}
    effective_route = route or existing.get("route")
    adapter, owns_client = _open_adapter(
        configuration,
        route=str(effective_route) if effective_route else None,
        route_catalog=route_catalog,
        client=client,
        caps_path=caps_path,
        environ=environ,
    )
    try:
        resp = adapter.delete_dubbing(did)
        record = dict(existing)
        record["schema"] = DUB_SCHEMA
        record["dubbing_id"] = did
        record["route"] = adapter.route
        record["status"] = "deleted"
        record["deleted_at"] = _utc_now_iso()
        record["provider_response"] = resp
        record.setdefault("created_at", record["deleted_at"])
        record_path = save_dub_record(root, record)
        record["record_path"] = str(record_path)
        return record
    finally:
        if owns_client:
            adapter.close()


__all__ = [
    "DEFAULT_DUB_ROUTE",
    "DUB_SCHEMA",
    "VALID_TRANSCRIPT_FORMATS",
    "check_dub_status",
    "delete_dub",
    "dub_record_path",
    "dubs_dir",
    "fetch_dub",
    "read_dub_record",
    "save_dub_record",
    "submit_dub",
    "validate_dubbing_id",
]
