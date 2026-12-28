"""Project roots, library layout, manifests, and rebuildable SQLite index."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import secrets
import sqlite3
import stat
import tempfile
import threading
import time
import tomllib
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from . import ids, telemetry

PROJECT_SCHEMA = "fari.project/1"
READING_SCHEMA = "fari.reading/1"
TAKE_SCHEMA = "fari.take/1"
INDEX_SCHEMA_VERSION = 2

KEEP_LEVELS: tuple[str, ...] = ("everything", "text", "nothing")
READING_KINDS: frozenset[str] = frozenset({"speak", "region", "batch"})

# Phases a take passes through while its process is alive. A take left in one by
# a process that has exited was cut off without recording a terminal outcome.
LIVE_PHASES: frozenset[str] = frozenset({"created", "speaking"})

MARKER = "fari.json"
LOCK_FILE = "fari.lock"
INDEX_FILE = "library.sqlite3"
ARCHIVE_MARKER = "archive.json"
YTEV_MARKER = "ytev.toml"
CAST_FILE = "cast.toml"
LEXICON_FILE = "lexicon.toml"

_INDEX_SCHEMA = """
CREATE TABLE meta (
    schema_version INTEGER NOT NULL
);

CREATE TABLE readings (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    kind TEXT NOT NULL,
    created_at TEXT NOT NULL,
    source_digest TEXT NOT NULL,
    latest_take_id TEXT,
    caller TEXT,
    tags_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE takes (
    id TEXT PRIMARY KEY,
    reading_id TEXT NOT NULL,
    script_id TEXT,
    created_at TEXT NOT NULL,
    phase TEXT NOT NULL,
    keep TEXT NOT NULL,
    route TEXT NOT NULL,
    audio_seconds REAL,
    bytes INTEGER NOT NULL
);

CREATE TABLE operations (
    caller TEXT NOT NULL,
    key TEXT NOT NULL,
    request_digest TEXT NOT NULL,
    take_id TEXT NOT NULL,
    PRIMARY KEY (caller, key)
);

CREATE INDEX takes_by_reading ON takes (reading_id, created_at);
CREATE INDEX readings_by_created ON readings (created_at);
CREATE INDEX readings_by_caller ON readings (caller, created_at);
"""


class LibraryError(ValueError):
    """Raised when a library root, project marker, or layout invariant fails."""


EXPORT_SETTINGS = {
    "format": ("flac", "wav", "opus"),
    "subtitles": ("srt", "vtt", "ass", "json"),
}


@dataclass(frozen=True)
class ResolvedRoot:
    """Resolved library root path paired with how it was chosen."""

    path: Path
    source: str  # "flag" | "env" | "discovered" | "default"


def utc_iso(moment: datetime | None = None) -> str:
    """Format a UTC timestamp as an ISO-8601 string with a trailing ``Z``."""
    dt = datetime.now(UTC) if moment is None else moment
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def data_root(environ: Mapping[str, str] | None = None) -> Path:
    """Return ``$XDG_DATA_HOME/fari`` (defaulting to ``~/.local/share/fari``)."""
    env = os.environ if environ is None else environ
    raw = (env.get("XDG_DATA_HOME") or "").strip()
    base = Path(raw).expanduser() if raw else (Path.home() / ".local" / "share")
    return Path(os.path.abspath(str(base / "fari")))


def default_root(environ: Mapping[str, str] | None = None) -> Path:
    """Return the default library root at ``$XDG_DATA_HOME/fari/library``."""
    return data_root(environ) / "library"


def work_root(environ: Mapping[str, str] | None = None) -> Path:
    """Return the transient runtime directory for ``keep = 'nothing'`` takes."""
    env = os.environ if environ is None else environ
    raw = (env.get("XDG_RUNTIME_DIR") or "").strip()
    if raw:
        return Path(os.path.abspath(str(Path(raw).expanduser() / "fari" / "work")))
    return Path(f"/tmp/fari-work-{os.getuid()}")


def edit_root(environ: Mapping[str, str] | None = None) -> Path:
    """Return the runtime directory for temporary script edit buffers."""
    env = os.environ if environ is None else environ
    raw = (env.get("XDG_RUNTIME_DIR") or "").strip()
    if raw:
        return Path(os.path.abspath(str(Path(raw).expanduser() / "fari" / "edit")))
    return Path(f"/tmp/fari-edit-{os.getuid()}")


def create_work_dir(take_id: str, environ: Mapping[str, str] | None = None) -> Path:
    """Create a mode-0700 transient working directory for one ``keep = 'nothing'`` take."""
    root = work_root(environ)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / take_id
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def title(text: str, limit: int = 60) -> str:
    """The opening words of ``text`` on one line, cut at a word boundary."""
    words = " ".join(text.split())
    if len(words) <= limit:
        return words
    cut = words.rfind(" ", 0, limit)
    return words[: cut if cut > 0 else limit].rstrip(" ,;:") + "…"


def process_alive(pid: object) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def text_digest(text: str) -> str:
    """Return the ``sha256:`` digest of UTF-8 text."""
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def lexicon_digest(words: Mapping[str, str]) -> str:
    """Return a deterministic ``sha256:`` digest of a word-to-respelling map."""
    canonical = json.dumps(
        {str(k): str(v) for k, v in sorted(words.items())},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_json_atomic(path: Path, payload: Mapping[str, Any], *, durable: bool = False) -> None:
    """Atomically write JSON to ``path`` via a sibling temp file and replace.

    Readers always see a whole document. ``durable`` also fsyncs the data before
    the replace; manifests rewritten many times per reading skip it, because the
    cost lands before first audio and a take is rewritten again at completion.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _absolute(path: Path | str, *, base: Path | None = None) -> Path:
    raw = Path(os.path.expanduser(str(path)))
    if not raw.is_absolute():
        anchor = Path.cwd() if base is None else base
        raw = anchor / raw
    return Path(os.path.abspath(str(raw)))


def _resolved_spelling(path: Path) -> Path:
    """Resolve existing parent symlinks while preserving non-existent tail components."""
    parts = list(path.parts)
    if not parts:
        return path
    cur = Path(parts[0])
    for part in parts[1:]:
        cur = cur / part
        if cur.exists() or cur.is_symlink():
            try:
                cur = cur.resolve()
            except OSError:
                pass
    return cur


def _same_path(first: Path, second: Path) -> bool:
    return _resolved_spelling(_absolute(first)) == _resolved_spelling(_absolute(second))


def _is_regular(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def _describe_archive_marker(directory: Path) -> str:
    marker = directory / ARCHIVE_MARKER
    try:
        if not _is_regular(marker):
            return f"{ARCHIVE_MARKER} (not a regular file)"
        doc = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"{ARCHIVE_MARKER} (unreadable)"
    if not isinstance(doc, dict):
        return f"{ARCHIVE_MARKER} (invalid)"
    schema = doc.get("schema")
    if isinstance(schema, str) and schema.startswith("mediahold.archive/"):
        return f"mediahold ({ARCHIVE_MARKER}, schema {schema!r})"
    if isinstance(schema, str) and schema.startswith("gramvault-archive/"):
        return f"gramvault ({ARCHIVE_MARKER}, schema {schema!r})"
    return f"foreign archive ({ARCHIVE_MARKER}, schema {schema!r})"


def _describe_foreign_markers(directory: Path) -> list[str]:
    found: list[str] = []
    if os.path.lexists(directory / ARCHIVE_MARKER):
        found.append(_describe_archive_marker(directory))
    if os.path.lexists(directory / YTEV_MARKER):
        found.append(f"ytev ({YTEV_MARKER})")
    return found


def _check_mixed_markers(directory: Path) -> None:
    has_fari = os.path.lexists(directory / MARKER)
    foreign = _describe_foreign_markers(directory)
    if has_fari and foreign:
        others = " and ".join(foreign)
        raise LibraryError(f"{directory}: conflicting root markers: {MARKER} and {others}")


def _validate_project_settings(raw: Any, root: Path) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise LibraryError(f"{root}: invalid settings in {MARKER}: expected a JSON object")
    out: dict[str, Any] = dict(raw)
    for bool_key in ("lossless", "no_pack", "stems"):
        if bool_key in out and out[bool_key] is not None:
            if not isinstance(out[bool_key], bool):
                raise LibraryError(
                    f"{root}: invalid settings.{bool_key} in {MARKER}: expected a boolean"
                )
    for name, allowed_values in EXPORT_SETTINGS.items():
        if out.get(name) is not None and out[name] not in allowed_values:
            raise LibraryError(
                f"{root}: invalid settings.{name} {out[name]!r} in {MARKER}; "
                f"expected {', '.join(allowed_values)}"
            )
    if "keep" in out and out["keep"] is not None:
        keep_val = str(out["keep"]).strip().lower()
        if keep_val not in KEEP_LEVELS:
            allowed = ", ".join(KEEP_LEVELS)
            raise LibraryError(
                f"{root}: invalid settings.keep {out['keep']!r} in {MARKER}; expected {allowed}"
            )
        out["keep"] = keep_val
    if "sample_rate" in out and out["sample_rate"] is not None:
        sr = out["sample_rate"]
        if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
            raise LibraryError(
                f"{root}: invalid settings.sample_rate in {MARKER}: expected a positive integer"
            )
    if "loudness" in out and out["loudness"] is not None:
        val = out["loudness"]
        if isinstance(val, bool) or not isinstance(val, (str, int, float)):
            raise LibraryError(
                f"{root}: invalid settings.loudness in {MARKER}: expected a preset string or number"
            )
    return out


def read_project_manifest(root: Path) -> dict[str, Any]:
    """Read and validate ``fari.json`` in ``root``."""
    _check_mixed_markers(root)
    marker = root / MARKER
    if not _is_regular(marker):
        raise LibraryError(f"{root}: invalid {MARKER}: expected a regular file")
    try:
        doc = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise LibraryError(f"{root}: invalid {MARKER}: {err}") from err
    if not isinstance(doc, dict):
        raise LibraryError(f"{root}: invalid {MARKER}: expected a JSON object")
    schema = doc.get("schema")
    if schema != PROJECT_SCHEMA:
        raise LibraryError(
            f"{root}: unsupported {MARKER} schema {schema!r}; expected {PROJECT_SCHEMA!r}"
        )
    project_id = doc.get("project_id")
    try:
        ids.parse_id(str(project_id or ""), prefix="project")
    except ValueError as err:
        raise LibraryError(f"{root}: invalid project_id in {MARKER}: {err}") from err
    created_at = doc.get("created_at")
    if not isinstance(created_at, str) or not created_at.strip():
        raise LibraryError(f"{root}: missing created_at in {MARKER}")
    if "keep" in doc and doc["keep"] is not None:
        keep_val = str(doc["keep"]).strip().lower()
        if keep_val not in KEEP_LEVELS:
            allowed = ", ".join(KEEP_LEVELS)
            raise LibraryError(f"{root}: invalid keep {doc['keep']!r} in {MARKER}; expected {allowed}")
        doc["keep"] = keep_val
    if "settings" in doc and doc["settings"] is not None:
        doc["settings"] = _validate_project_settings(doc["settings"], root)
    return doc


def _validate_explicit_root(target: Path, default_lib: Path) -> None:
    if os.path.lexists(target):
        if target.is_symlink() or not target.is_dir():
            raise LibraryError(f"{target}: library root must be a directory")
        _check_mixed_markers(target)
        foreign = _describe_foreign_markers(target)
        if foreign:
            raise LibraryError(f"{target}: directory belongs to {' and '.join(foreign)}, not fari")
    if os.path.lexists(target / MARKER):
        read_project_manifest(target)
        return
    if _same_path(target, default_lib):
        return
    raise LibraryError(f"no initialized fari root at {target}; run 'fari init'")


def resolve_root(
    flag: Path | str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> ResolvedRoot:
    """Resolve the active library root: ``--root`` > ``FARI_ROOT`` > discovery > default."""
    env = os.environ if environ is None else environ
    default_lib = default_root(env)

    if flag is not None:
        raw_flag = str(flag)
        if not raw_flag.strip():
            raise LibraryError("--root must not be empty")
        target = _absolute(raw_flag, base=cwd)
        _validate_explicit_root(target, default_lib)
        return ResolvedRoot(target, "flag")

    if "FARI_ROOT" in env:
        raw_env = env["FARI_ROOT"]
        if not raw_env.strip():
            raise LibraryError("FARI_ROOT must not be empty")
        target = _absolute(raw_env, base=cwd)
        _validate_explicit_root(target, default_lib)
        return ResolvedRoot(target, "env")

    start = (Path.cwd() if cwd is None else cwd).resolve()
    for directory in (start, *start.parents):
        _check_mixed_markers(directory)
        if os.path.lexists(directory / MARKER):
            read_project_manifest(directory)
            return ResolvedRoot(directory, "discovered")
        if os.path.lexists(directory / ARCHIVE_MARKER) or os.path.lexists(directory / YTEV_MARKER):
            return ResolvedRoot(default_lib, "default")

    return ResolvedRoot(default_lib, "default")


def resolve_init_target(
    positional: Path | str | None = None,
    flag: Path | str | None = None,
    *,
    cwd: Path | None = None,
) -> Path:
    """Resolve the directory targeted by ``fari init [DIR]`` and optional ``--root``."""
    if positional is not None and not str(positional).strip():
        raise LibraryError("init directory must not be empty")
    if flag is not None and not str(flag).strip():
        raise LibraryError("--root must not be empty")

    base = Path.cwd() if cwd is None else cwd
    if positional is None and flag is None:
        return _absolute(base)

    chosen = positional if positional is not None else flag
    assert chosen is not None
    target = _absolute(chosen, base=base)
    if positional is not None and flag is not None:
        other = _absolute(flag, base=base)
        if _resolved_spelling(target) != _resolved_spelling(other):
            raise LibraryError("init directory conflicts with --root")
    return target


def _check_init_target_type(target: Path) -> None:
    if target.is_symlink():
        raise LibraryError(f"{target}: init target must not be a symlink")
    if os.path.lexists(target) and not target.is_dir():
        raise LibraryError(f"{target}: init target must be a directory")


def _check_init_boundaries(target: Path) -> None:
    if os.path.lexists(target):
        _check_mixed_markers(target)
        foreign = _describe_foreign_markers(target)
        if foreign:
            raise LibraryError(
                f"{target}: cannot initialize a fari project inside {' and '.join(foreign)}"
            )
    parent = _resolved_spelling(target.parent)
    for ancestor in (parent, *parent.parents):
        _check_mixed_markers(ancestor)
        if os.path.lexists(ancestor / MARKER):
            raise LibraryError(
                f"{target}: cannot nest a fari project inside existing fari project at {ancestor}"
            )
        foreign = _describe_foreign_markers(ancestor)
        if foreign:
            raise LibraryError(
                f"{target}: cannot initialize inside {' and '.join(foreign)} at {ancestor}"
            )


def init_root(
    target: Path | str,
    *,
    clock: Callable[[], datetime] | None = None,
    lossless: bool | None = None,
    settings: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Initialize a fari project root idempotently under an exclusive ``fari.lock``.

    Newly initialized project roots default to ``settings.lossless = true`` so
    project takes retain lossless ``audio.flac`` safe from LRU cache eviction.
    """
    root = _absolute(target)
    _check_init_target_type(root)
    _check_init_boundaries(root)

    if not os.path.lexists(root):
        root.mkdir(parents=True, exist_ok=True)
    _check_init_target_type(root)

    lock_path = root / LOCK_FILE
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o666)
    except OSError as err:
        raise LibraryError(f"{root}: cannot open {LOCK_FILE}: {err}") from err

    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise LibraryError(f"{lock_path}: expected a regular lock file")
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            _check_init_boundaries(root)
            if os.path.lexists(root / MARKER):
                return read_project_manifest(root), False
            moment = clock() if clock is not None else datetime.now(UTC)
            init_settings: dict[str, Any] = dict(settings) if settings else {}
            if lossless is not None:
                init_settings["lossless"] = bool(lossless)
            elif "lossless" not in init_settings:
                init_settings["lossless"] = True
            validated_settings = _validate_project_settings(init_settings, root)
            manifest: dict[str, Any] = {
                "schema": PROJECT_SCHEMA,
                "project_id": ids.new_id("project", at=moment if clock is not None else None),
                "created_at": utc_iso(moment),
                "settings": validated_settings,
            }
            write_json_atomic(root / MARKER, manifest, durable=True)
            return manifest, True
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def load_project_settings(root: Path) -> dict[str, Any]:
    """Load the validated ``settings`` table from ``<root>/fari.json`` (or ``{}`` if absent)."""
    if not os.path.lexists(root / MARKER):
        return {}
    doc = read_project_manifest(root)
    raw = doc.get("settings")
    if isinstance(raw, dict):
        return dict(raw)
    return {}


def save_project_settings(
    root: Path,
    updates: Mapping[str, Any],
    *,
    replace: bool = False,
) -> dict[str, Any]:
    """Update ``settings`` in an initialized project root's ``fari.json`` atomically.

    Keys mapped to ``None`` are removed when merging (``replace=False``).
    """
    resolved = _absolute(root)
    if not os.path.lexists(resolved / MARKER):
        raise LibraryError(f"no initialized fari root at {resolved}; run 'fari init'")
    with root_lock(resolved):
        doc = read_project_manifest(resolved)
        if replace:
            next_settings = {k: v for k, v in updates.items() if v is not None}
        else:
            existing = doc.get("settings")
            next_settings = dict(existing) if isinstance(existing, dict) else {}
            for key, value in updates.items():
                if value is None:
                    next_settings.pop(key, None)
                else:
                    next_settings[key] = value
        validated = _validate_project_settings(next_settings, resolved)
        doc["settings"] = validated
        write_json_atomic(resolved / MARKER, doc, durable=True)
        return dict(validated)


def load_chapters(root: Path) -> list[dict[str, str]]:
    """Return the project's ordered chapters whose readings still exist."""
    if not os.path.lexists(root / MARKER):
        return []
    raw = read_project_manifest(root).get("chapters")
    return [
        {str(k): str(v) for k, v in entry.items()}
        for entry in (raw if isinstance(raw, list) else [])
        if isinstance(entry, dict)
        and entry.get("source")
        and entry.get("reading_id")
        and (root / "readings" / str(entry["reading_id"]) / "reading.json").is_file()
    ]


def save_chapters(root: Path, chapters: list[dict[str, str]]) -> None:
    """Record the ordered chapters (source path, reading, last prepared script)."""
    with root_lock(root):
        doc = read_project_manifest(root)
        doc["chapters"] = chapters
        write_json_atomic(root / MARKER, doc, durable=True)


def find_chapter(root: Path, reference: str) -> dict[str, str] | None:
    """Match a chapter by source path, file name, or file name without its suffix."""
    ref = reference.strip()
    for label in (str, lambda src: Path(src).name, lambda src: Path(src).stem):
        matches = [ch for ch in load_chapters(root) if label(ch["source"]) == ref]
        if len(matches) > 1:
            names = ", ".join(ch["source"] for ch in matches)
            raise ValueError(f"{ref!r} matches several chapters: {names}")
        if matches:
            return matches[0]
    return None


def ensure_initialized(
    root: Path,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return the validated ``fari.json`` manifest, auto-initializing the default root."""
    if os.path.lexists(root / MARKER):
        return read_project_manifest(root)
    if _same_path(root, default_root(environ)):
        manifest, _ = init_root(root, lossless=False)
        return manifest
    raise LibraryError(f"no initialized fari root at {root}; run 'fari init'")


def effective_keep(
    root: Path,
    configured_keep: str,
    *,
    explicit_keep: str | None = None,
) -> str:
    """Resolve effective retention level: flag > project ``fari.json`` > settings."""
    if explicit_keep is not None:
        norm = str(explicit_keep).strip().lower()
        if norm not in KEEP_LEVELS:
            allowed = ", ".join(KEEP_LEVELS)
            raise ValueError(f"keep must be one of {allowed}, not {explicit_keep!r}")
        return norm
    if os.path.lexists(root / MARKER):
        doc = read_project_manifest(root)
        if doc.get("keep") is not None:
            return str(doc["keep"])
        proj_settings = doc.get("settings")
        if isinstance(proj_settings, Mapping) and proj_settings.get("keep") is not None:
            return str(proj_settings["keep"])
    norm_cfg = str(configured_keep).strip().lower()
    if norm_cfg not in KEEP_LEVELS:
        allowed = ", ".join(KEEP_LEVELS)
        raise ValueError(f"library.keep must be one of {allowed}, not {configured_keep!r}")
    return norm_cfg


def effective_lossless(
    root: Path,
    *,
    explicit_lossless: bool | None = None,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Resolve lossless audio retention: flag > project ``fari.json`` > root default.

    Initialized project roots default to ``True`` while the default library
    keeps ``False`` (24 kbps Opus + LRU cache) unless overridden in ``fari.json``.
    """
    if explicit_lossless is not None:
        return bool(explicit_lossless)
    if os.path.lexists(root / MARKER):
        doc = read_project_manifest(root)
        proj_settings = doc.get("settings")
        if isinstance(proj_settings, Mapping) and isinstance(proj_settings.get("lossless"), bool):
            return proj_settings["lossless"]
    return not is_default_root(root, environ=environ)


_CAST_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")
_CAST_ALLOWED_FIELDS = frozenset({"voices", "accent", "style", "route"})


def _format_toml_key(key: str) -> str:
    if _CAST_BARE_KEY.match(key):
        return key
    return json.dumps(key, ensure_ascii=False)


def cast_path(root: Path) -> Path:
    """Return the path to optional project-level ``cast.toml``."""
    return root / CAST_FILE


def _normalize_cast_entry(
    speaker: str,
    entry: Mapping[str, Any],
    *,
    source_label: str,
) -> dict[str, Any]:
    unknown_fields = set(entry) - _CAST_ALLOWED_FIELDS
    if unknown_fields:
        names = ", ".join(sorted(unknown_fields))
        raise LibraryError(f"{source_label}: unknown field(s) in cast.{speaker}: {names}")
    normalized: dict[str, Any] = {}
    raw_voices = entry.get("voices")
    if raw_voices is not None:
        if not isinstance(raw_voices, Mapping):
            raise LibraryError(f"{source_label}: cast.{speaker}.voices must be a table")
        voices: dict[str, str] = {}
        for fam, voice in raw_voices.items():
            if not isinstance(voice, str):
                raise LibraryError(f"{source_label}: cast.{speaker}.voices.{fam} must be text")
            fam_s, voice_s = str(fam).strip(), voice.strip()
            if fam_s and voice_s:
                voices[fam_s] = voice_s
        if voices:
            normalized["voices"] = voices
    for field_name in ("accent", "style", "route"):
        raw_val = entry.get(field_name)
        if raw_val is None:
            continue
        if not isinstance(raw_val, str):
            raise LibraryError(f"{source_label}: cast.{speaker}.{field_name} must be text")
        cleaned = raw_val.strip()
        if field_name == "accent":
            cleaned = cleaned.lower()
        if cleaned:
            normalized[field_name] = cleaned
    return normalized


def load_project_cast(root: Path) -> dict[str, dict[str, Any]]:
    """Load optional project-level ``cast.toml`` (``voices``, ``accent``, ``style``, ``route``)."""
    path = cast_path(root)
    if not path.is_file():
        return {}
    try:
        parsed = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as err:
        raise LibraryError(f"{path}: invalid TOML: {err}") from err
    if not parsed:
        return {}
    unknown_top = set(parsed) - {"cast"}
    if unknown_top:
        names = ", ".join(sorted(unknown_top))
        raise LibraryError(f"{path}: unexpected top-level section(s): {names}")
    raw_cast = parsed.get("cast", {})
    if not isinstance(raw_cast, dict):
        raise LibraryError(f"{path}: [cast] must be a table")
    out: dict[str, dict[str, Any]] = {}
    for speaker, entry in raw_cast.items():
        if not isinstance(entry, dict):
            raise LibraryError(f"{path}: cast.{speaker} must be a table")
        speaker_s = str(speaker).strip()
        if not speaker_s:
            continue
        normalized = _normalize_cast_entry(speaker_s, entry, source_label=str(path))
        if normalized:
            out[speaker_s] = normalized
    return out


def format_cast_toml(cast_data: Mapping[str, Any]) -> str:
    """Serialize validated cast entries to canonical TOML."""
    blocks: list[str] = []
    for speaker in sorted(cast_data, key=lambda s: str(s).lower()):
        entry = cast_data[speaker]
        if not isinstance(entry, Mapping):
            continue
        speaker_s = str(speaker).strip()
        if not speaker_s:
            continue
        norm = _normalize_cast_entry(speaker_s, entry, source_label="cast.toml")
        if not norm:
            continue
        key_toml = _format_toml_key(speaker_s)
        scalar_lines = [
            f"{field_name} = {json.dumps(norm[field_name], ensure_ascii=False)}"
            for field_name in ("accent", "style", "route")
            if field_name in norm
        ]
        if scalar_lines:
            blocks.append("\n".join([f"[cast.{key_toml}]", *scalar_lines]))
        voices = norm.get("voices")
        if isinstance(voices, dict) and voices:
            voice_lines = [
                f"{_format_toml_key(fam)} = {json.dumps(voices[fam], ensure_ascii=False)}"
                for fam in sorted(voices)
            ]
            blocks.append("\n".join([f"[cast.{key_toml}.voices]", *voice_lines]))
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def save_project_cast(root: Path, cast_data: Mapping[str, Any]) -> Path:
    """Atomically write (or remove when empty) project-level ``cast.toml`` under ``root_lock``."""
    return _write_project_toml(root, cast_path(root), format_cast_toml(cast_data))


def save_project_lexicon(root: Path, words: Mapping[str, str]) -> Path:
    """Atomically write (or remove when empty) project-level ``lexicon.toml``."""
    lines = [
        f"{json.dumps(str(word), ensure_ascii=False)} = {json.dumps(str(words[word]), ensure_ascii=False)}"
        for word in sorted(words, key=lambda w: str(w).lower())
    ]
    text = "\n".join(["[words]", *lines]) + "\n" if lines else ""
    return _write_project_toml(root, root / LEXICON_FILE, text)


def _write_project_toml(root: Path, path: Path, text: str) -> Path:
    with root_lock(root):
        if not text:
            path.unlink(missing_ok=True)
            return path
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=root,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
    return path


def merge_cast_pins(
    user_cast: Mapping[str, Any] | None,
    project_cast: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Merge user settings cast pins with project ``cast.toml`` (project wins per speaker)."""
    merged: dict[str, dict[str, Any]] = {}
    lower_to_key: dict[str, str] = {}
    for source in (user_cast or {}, project_cast or {}):
        if not isinstance(source, Mapping):
            continue
        for speaker, entry in source.items():
            if not isinstance(entry, Mapping):
                continue
            cleaned_speaker = str(speaker).strip()
            if not cleaned_speaker:
                continue
            raw_voices = entry.get("voices")
            has_voices = isinstance(raw_voices, Mapping) and any(
                str(f).strip() and str(v).strip() for f, v in raw_voices.items()
            )
            has_scalars = any(
                isinstance(entry.get(fn), str) and entry[fn].strip()
                for fn in ("accent", "style", "route")
            )
            if not has_voices and not has_scalars:
                continue
            key_lower = cleaned_speaker.lower()
            existing_key = lower_to_key.get(key_lower)
            if existing_key is None:
                merged[cleaned_speaker] = {}
                lower_to_key[key_lower] = cleaned_speaker
                target = merged[cleaned_speaker]
            else:
                target = merged[existing_key]
            if has_voices:
                assert isinstance(raw_voices, Mapping)
                target_voices = target.setdefault("voices", {})
                for fam, voice in raw_voices.items():
                    fam_s = str(fam).strip()
                    voice_s = str(voice).strip()
                    if fam_s and voice_s:
                        target_voices[fam_s] = voice_s
            for field_name in ("accent", "style", "route"):
                raw_val = entry.get(field_name)
                if isinstance(raw_val, str):
                    cleaned = raw_val.strip()
                    if field_name == "accent":
                        cleaned = cleaned.lower()
                    if cleaned:
                        target[field_name] = cleaned
    return merged


def load_project_lexicon(root: Path) -> dict[str, str]:
    """Load optional project-level ``lexicon.toml`` (``[words]`` word-to-respelling table)."""
    path = root / LEXICON_FILE
    if not path.is_file():
        return {}
    try:
        parsed = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as err:
        raise LibraryError(f"{path}: invalid TOML: {err}") from err
    if not parsed:
        return {}
    unknown_top = set(parsed) - {"words"}
    if unknown_top:
        names = ", ".join(sorted(unknown_top))
        raise LibraryError(f"{path}: unexpected top-level section(s): {names}")
    raw_words = parsed.get("words", {})
    if not isinstance(raw_words, dict):
        raise LibraryError(f"{path}: [words] must be a table")
    words: dict[str, str] = {}
    for word, respelling in raw_words.items():
        if not isinstance(respelling, str):
            raise LibraryError(f"{path}: words.{word} must be text")
        w, r = str(word).strip(), respelling.strip()
        if w and r:
            words[w] = r
    return words


def merge_lexicon(
    brief_lexicon: Mapping[str, str] | None,
    project_lexicon: Mapping[str, str] | None,
) -> dict[str, str]:
    """Merge prep brief lexicon with project lexicon (project entries override per word)."""
    merged: dict[str, str] = {}
    lower_to_key: dict[str, str] = {}
    for word, respelling in (brief_lexicon or {}).items():
        w, r = str(word).strip(), str(respelling).strip()
        if w and r:
            merged[w] = r
            lower_to_key[w.lower()] = w
    for word, respelling in (project_lexicon or {}).items():
        w, r = str(word).strip(), str(respelling).strip()
        if not w or not r:
            continue
        existing = lower_to_key.get(w.lower())
        if existing is not None and existing != w:
            del merged[existing]
        merged[w] = r
        lower_to_key[w.lower()] = w
    return merged


def _dir_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for root_dir, _, filenames in os.walk(path):
        for name in filenames:
            try:
                st = os.lstat(os.path.join(root_dir, name))
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
    return total


@dataclass
class Reading:
    """One reading directory under ``<root>/readings/<reading_id>``."""

    root: Path
    path: Path
    manifest: dict[str, Any]

    @property
    def id(self) -> str:
        return str(self.manifest["id"])

    @property
    def project_id(self) -> str:
        return str(self.manifest["project_id"])

    @property
    def title(self) -> str:
        if self.manifest.get("title"):
            return str(self.manifest["title"])
        if self.source_path.is_file():
            with self.source_path.open(encoding="utf-8", errors="replace") as handle:
                return title(handle.read(4096))
        return ""

    @property
    def kind(self) -> str:
        return str(self.manifest.get("kind", "speak"))

    @property
    def created_at(self) -> str:
        return str(self.manifest.get("created_at", ""))

    @property
    def caller(self) -> str | None:
        val = self.manifest.get("caller")
        return str(val) if isinstance(val, str) and val else None

    @property
    def tags(self) -> dict[str, str]:
        raw = self.manifest.get("tags")
        if not isinstance(raw, Mapping):
            return {}
        return {str(k): str(v) for k, v in raw.items()}

    @property
    def operation(self) -> dict[str, str] | None:
        raw = self.manifest.get("operation")
        if not isinstance(raw, Mapping):
            return None
        caller = raw.get("caller")
        key = raw.get("key")
        digest = raw.get("request_digest")
        if (
            isinstance(caller, str)
            and caller
            and isinstance(key, str)
            and key
            and isinstance(digest, str)
            and digest
        ):
            return {
                "caller": caller,
                "key": key,
                "request_digest": digest,
            }
        return None

    @property
    def source(self) -> str:
        return str(self.manifest.get("source", ""))

    @property
    def source_digest(self) -> str:
        return str(self.manifest.get("source_digest", ""))

    @property
    def caller(self) -> str | None:
        val = self.manifest.get("caller")
        return str(val) if isinstance(val, str) and val else None

    @property
    def tags(self) -> dict[str, str]:
        raw = self.manifest.get("tags")
        if not isinstance(raw, Mapping):
            return {}
        return {str(k): str(v) for k, v in raw.items()}

    @property
    def source_path(self) -> Path:
        return self.path / "source.txt"

    @property
    def attachments_dir(self) -> Path:
        return self.path / "attachments"

    @property
    def scripts_dir(self) -> Path:
        return self.path / "scripts"

    @property
    def takes_dir(self) -> Path:
        return self.path / "takes"

    def script_dir(self, script_id: str) -> Path:
        return self.scripts_dir / script_id

    def take_dir(self, take_id: str) -> Path:
        return self.takes_dir / take_id

    def add_script(
        self,
        script_id: str,
        *,
        created_at: str | None = None,
        parent: str | None = None,
    ) -> Path:
        entries = self.manifest.setdefault("scripts", [])
        if not any(isinstance(e, dict) and e.get("id") == script_id for e in entries):
            entries.append(
                {
                    "id": script_id,
                    "created_at": created_at or utc_iso(),
                    "parent": parent,
                }
            )
        sdir = self.script_dir(script_id)
        sdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.write_manifest()
        return sdir

    def add_take(self, take_id: str) -> None:
        takes = self.manifest.setdefault("takes", [])
        if take_id not in takes:
            takes.append(take_id)
        self.write_manifest()

    def set_source_digest(self, digest: str) -> None:
        self.manifest["source_digest"] = digest
        self.write_manifest()

    def write_manifest(self, *, update_index: bool = True) -> None:
        write_json_atomic(self.path / "reading.json", self.manifest)
        if update_index:
            upsert_reading(self.root, self)

    @classmethod
    def open(cls, root: Path, reading_id: str) -> Reading:
        return cls.open_path(root / "readings" / reading_id, root=root)

    @classmethod
    def open_path(cls, path: Path, *, root: Path | None = None) -> Reading:
        manifest = json.loads((path / "reading.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("schema") != READING_SCHEMA:
            raise LibraryError(f"{path}: invalid reading.json")
        resolved_root = path.parent.parent if root is None else root
        return cls(root=resolved_root, path=path, manifest=manifest)


@dataclass
class Take:
    """One take directory under ``<root>/readings/<reading_id>/takes/<take_id>``."""

    root: Path
    reading: Reading
    path: Path
    manifest: dict[str, Any]

    @property
    def id(self) -> str:
        return str(self.manifest["id"])

    @property
    def reading_id(self) -> str:
        return str(self.manifest["reading_id"])

    @property
    def script_id(self) -> str | None:
        val = self.manifest.get("script_id")
        return str(val) if val else None

    @property
    def keep(self) -> str:
        return str(self.manifest.get("keep", "everything"))

    @property
    def created_at(self) -> str:
        return str(self.manifest.get("created_at", ""))

    @property
    def caller(self) -> str | None:
        val = self.manifest.get("caller")
        return str(val) if isinstance(val, str) and val else None

    @property
    def tags(self) -> dict[str, str]:
        raw = self.manifest.get("tags")
        if not isinstance(raw, Mapping):
            return {}
        return {str(k): str(v) for k, v in raw.items()}

    @property
    def operation(self) -> dict[str, str] | None:
        raw = self.manifest.get("operation")
        if not isinstance(raw, Mapping):
            return None
        caller = raw.get("caller")
        key = raw.get("key")
        digest = raw.get("request_digest")
        if (
            isinstance(caller, str)
            and caller
            and isinstance(key, str)
            and key
            and isinstance(digest, str)
            and digest
        ):
            return {
                "caller": caller,
                "key": key,
                "request_digest": digest,
            }
        return None

    @property
    def state(self) -> str:
        phase = str(self.manifest.get("phase", "unknown"))
        if phase in LIVE_PHASES and not process_alive(self.manifest.get("pid")):
            return "abandoned"
        return phase

    @property
    def title(self) -> str:
        if self.manifest.get("title"):
            return str(self.manifest["title"])
        if self.reading.title:
            return self.reading.title
        speech = self.speech_path
        if speech is not None and speech.is_file():
            with speech.open(encoding="utf-8", errors="replace") as handle:
                return title(handle.read(4096))
        return ""

    @property
    def audio(self) -> Path | None:
        filename = (self.manifest.get("artifacts") or {}).get("audio")
        if filename:
            candidate = self.path / filename
            if candidate.is_file():
                return candidate
        for fallback in ("audio.opus", "audio.wav"):
            candidate = self.path / fallback
            if candidate.is_file():
                return candidate
        return None

    @property
    def lossless_audio(self) -> Path | None:
        artifacts = self.manifest.get("artifacts") or {}
        filename = artifacts.get("lossless_audio")
        if isinstance(filename, str) and filename.strip():
            candidate = self.path / filename
            if candidate.is_file():
                return candidate
        flac = self.path / "audio.flac"
        if flac.is_file():
            return flac
        audio_file = self.audio
        if audio_file is not None and audio_file.suffix.lower() == ".wav":
            return audio_file
        return None

    @property
    def speech_path(self) -> Path | None:
        candidate = self.path / "speech.txt"
        return candidate if candidate.is_file() else None

    @property
    def timeline_path(self) -> Path | None:
        candidate = self.path / "timeline.jsonl"
        return candidate if candidate.is_file() else None

    @property
    def script_path(self) -> Path | None:
        if not self.script_id:
            return None
        candidate = self.reading.script_dir(self.script_id) / "script.json"
        return candidate if candidate.is_file() else None

    @property
    def brief_path(self) -> Path | None:
        if not self.script_id:
            return None
        candidate = self.reading.script_dir(self.script_id) / "brief.json"
        return candidate if candidate.is_file() else None

    @property
    def route(self) -> str:
        synth_meta = self.manifest.get("synthesizer")
        if isinstance(synth_meta, dict) and synth_meta.get("route"):
            return str(synth_meta["route"])
        settings = self.manifest.get("settings")
        if isinstance(settings, dict):
            speech = settings.get("speech")
            if isinstance(speech, dict) and speech.get("route"):
                return str(speech["route"])
        return ""

    def artifact(self, name: str, relpath: str) -> Path:
        self.manifest.setdefault("artifacts", {})[name] = relpath
        # The index holds no artifact columns, so only the manifest changes.
        self.write_manifest(update_index=False)
        return (self.path / relpath).resolve()

    def record_batch(self, batch: Mapping[str, Any]) -> None:
        self.manifest.setdefault("batches", []).append(dict(batch))
        self.write_manifest(update_index=False)

    def phase(self, phase: str, **fields: Any) -> None:
        self.manifest["phase"] = phase
        self.manifest.update(fields)
        self.write_manifest()

    def fail(self, error: BaseException | str) -> None:
        self.phase("failed", error=str(error))

    def write_manifest(self, *, update_index: bool = True) -> None:
        write_json_atomic(self.path / "take.json", self.manifest)
        if update_index:
            upsert_take(self.root, self)

    def link_latest(self) -> Path:
        return link_latest(self.root, self.reading_id, self.id)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "reading_id": self.reading_id,
            "script_id": self.script_id,
            "state": self.state,
            "keep": self.keep,
            "audio_seconds": self.manifest.get("audio_seconds"),
            "title": self.title,
            "path": str(self.path),
        }

    @classmethod
    def open_path(cls, path: Path, *, root: Path | None = None) -> Take:
        manifest = json.loads((path / "take.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("schema") != TAKE_SCHEMA:
            raise LibraryError(f"{path}: invalid take.json")
        reading_path = path.parent.parent
        resolved_root = reading_path.parent.parent if root is None else root
        reading = Reading.open_path(reading_path, root=resolved_root)
        return cls(root=resolved_root, reading=reading, path=path, manifest=manifest)


class NullTake:
    """Stand-in used when ``keep == 'nothing'`` or an embedding caller owns ``destination``."""

    path: Path | None = None
    manifest: dict[str, Any] = {}

    def artifact(self, name: str, relpath: str) -> None:
        return None

    def record_batch(self, batch: Mapping[str, Any]) -> None:
        return None

    def phase(self, phase: str, **fields: Any) -> None:
        return None

    def fail(self, error: BaseException | str) -> None:
        return None

    def write_manifest(self, *, update_index: bool = True) -> None:
        return None


def link_latest(root: Path, reading_id: str, take_id: str) -> Path:
    """Atomically swap ``<root>/latest`` to a relative symlink targeting one take."""
    latest = root / "latest"
    relative_target = Path("readings") / reading_id / "takes" / take_id
    temporary = root / f".latest-{os.getpid()}-{secrets.token_hex(3)}"
    try:
        temporary.symlink_to(relative_target)
        os.replace(temporary, latest)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return latest


def create_reading(
    root: Path,
    *,
    kind: str,
    source: str,
    title_text: str,
    source_text: str | None = None,
    created_at: datetime | None = None,
    caller: str | None = None,
    tags: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
    update_index: bool = True,
) -> Reading:
    """Create a new reading directory and manifest in ``root``."""
    if kind not in READING_KINDS:
        allowed = ", ".join(sorted(READING_KINDS))
        raise ValueError(f"unknown reading kind {kind!r}; expected one of: {allowed}")
    project = ensure_initialized(root, environ=environ)
    moment = datetime.now(UTC) if created_at is None else created_at
    reading_id = ids.new_id("reading", at=created_at)
    reading_dir = root / "readings" / reading_id
    reading_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    digest = text_digest(source_text) if source_text is not None else text_digest("")
    clean_tags = {str(k): str(v) for k, v in sorted((tags or {}).items())}
    manifest: dict[str, Any] = {
        "schema": READING_SCHEMA,
        "id": reading_id,
        "project_id": project["project_id"],
        "title": title_text,
        "created_at": utc_iso(moment),
        "kind": kind,
        "source": source,
        "source_digest": digest,
        "caller": caller,
        "tags": clean_tags,
        "scripts": [],
        "takes": [],
    }
    reading = Reading(root=root, path=reading_dir, manifest=manifest)
    if source_text is not None:
        reading.source_path.write_text(source_text, encoding="utf-8")
    reading.write_manifest(update_index=update_index)
    return reading


def create_take(
    reading: Reading,
    *,
    script_id: str | None,
    keep: str,
    settings: dict[str, Any],
    synthesizer: dict[str, Any],
    audio_meta: dict[str, Any] | None,
    source: str,
    title_text: str,
    cast: dict[str, dict[str, str]] | None = None,
    lexicon: Mapping[str, str] | None = None,
    created_at: datetime | None = None,
    caller: str | None = None,
    tags: Mapping[str, str] | None = None,
    operation: Mapping[str, str] | None = None,
    extra_fields: Mapping[str, Any] | None = None,
    update_index: bool = True,
    update_latest: bool = True,
) -> Take:
    """Create a new take under ``reading`` and write its initial manifest."""
    if keep not in {"everything", "text"}:
        raise ValueError(f"persisted take keep must be 'everything' or 'text', not {keep!r}")
    moment = datetime.now(UTC) if created_at is None else created_at
    take_id = ids.new_id("take", at=created_at)
    take_dir = reading.take_dir(take_id)
    take_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    lex_words = {str(k): str(v) for k, v in sorted((lexicon or {}).items())}
    clean_tags = {str(k): str(v) for k, v in sorted((tags or {}).items())}
    manifest: dict[str, Any] = {
        "schema": TAKE_SCHEMA,
        "id": take_id,
        "reading_id": reading.id,
        "script_id": script_id,
        "keep": keep,
        "source": source,
        "title": title_text,
        "created_at": utc_iso(moment),
        "pid": os.getpid(),
        "phase": "created",
        "caller": caller,
        "tags": clean_tags,
        "settings": settings,
        "synthesizer": synthesizer,
        "audio": audio_meta,
        "notices": [],
        "speech_fallbacks": [],
        "usage": {},
        "cast": deepcopy(cast) if cast else {},
        "lexicon": {
            "words": lex_words,
            "digest": lexicon_digest(lex_words),
        },
        "batches": [],
        "artifacts": {},
    }
    if operation is not None:
        manifest["operation"] = {
            "caller": str(operation["caller"]),
            "key": str(operation["key"]),
            "request_digest": str(operation["request_digest"]),
        }
    if extra_fields:
        manifest.update(extra_fields)

    reading.manifest.setdefault("takes", [])
    if take_id not in reading.manifest["takes"]:
        reading.manifest["takes"].append(take_id)
    reading.write_manifest(update_index=update_index)

    take = Take(root=reading.root, reading=reading, path=take_dir, manifest=manifest)
    take.write_manifest(update_index=update_index)
    if update_latest:
        take.link_latest()
    return take


# ---------------------------------------------------------------------------
# Expendable SQLite index (library.sqlite3)
# ---------------------------------------------------------------------------


def _index_path(root: Path) -> Path:
    return root / INDEX_FILE


_ROOT_LOCK_GUARD = threading.Lock()
_ROOT_THREAD_LOCKS: dict[Path, threading.Lock] = {}
_ROOT_LOCK_STATE = threading.local()


def _thread_lock_for(root_key: Path) -> threading.Lock:
    with _ROOT_LOCK_GUARD:
        lock = _ROOT_THREAD_LOCKS.get(root_key)
        if lock is None:
            lock = threading.Lock()
            _ROOT_THREAD_LOCKS[root_key] = lock
        return lock


@contextlib.contextmanager
def root_lock(root: Path):
    """Hold an exclusive ``fcntl.flock`` on ``<root>/fari.lock`` (re-entrant per thread)."""
    root_key = _resolved_spelling(_absolute(root))
    depths: dict[Path, int] = getattr(_ROOT_LOCK_STATE, "depths", None) or {}
    _ROOT_LOCK_STATE.depths = depths
    if depths.get(root_key, 0) > 0:
        depths[root_key] += 1
        try:
            yield
        finally:
            depths[root_key] -= 1
        return

    tlock = _thread_lock_for(root_key)
    tlock.acquire()
    fd: int | None = None
    try:
        lock_path = root / LOCK_FILE
        root.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o666)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise LibraryError(f"{lock_path}: expected a regular lock file")
        fcntl.flock(fd, fcntl.LOCK_EX)
        depths[root_key] = 1
        try:
            yield
        finally:
            depths[root_key] = 0
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        if fd is not None:
            os.close(fd)
        tlock.release()


_root_lock = root_lock


def _connect_sqlite(db_path: Path, *, wal: bool = True) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    if wal:
        conn.execute("PRAGMA journal_mode = WAL")
        # In WAL mode NORMAL never corrupts the database; a power loss can drop
        # only the latest commits, which a rebuild from the manifests restores.
        conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def _is_index_valid(conn: sqlite3.Connection) -> bool:
    try:
        rows = conn.execute("SELECT schema_version FROM meta").fetchall()
        if len(rows) != 1 or int(rows[0][0]) != INDEX_SCHEMA_VERSION:
            return False
        conn.execute(
            "SELECT id, title, kind, created_at, source_digest, latest_take_id, caller, tags_json "
            "FROM readings LIMIT 1"
        ).fetchall()
        conn.execute(
            "SELECT id, reading_id, script_id, created_at, phase, keep, route, audio_seconds, bytes "
            "FROM takes LIMIT 1"
        ).fetchall()
        conn.execute(
            "SELECT caller, key, request_digest, take_id FROM operations LIMIT 1"
        ).fetchall()
        return True
    except (sqlite3.Error, TypeError, ValueError):
        return False


def _scan_manifests(root: Path) -> tuple[list[Reading], list[Take]]:
    readings_dir = root / "readings"
    readings_out: list[Reading] = []
    takes_out: list[Take] = []
    if not readings_dir.is_dir():
        return readings_out, takes_out
    for rpath in sorted(readings_dir.iterdir()):
        if not rpath.is_dir() or not (rpath / "reading.json").is_file():
            continue
        try:
            reading = Reading.open_path(rpath, root=root)
        except (OSError, ValueError, LibraryError):
            continue
        readings_out.append(reading)
        takes_dir = rpath / "takes"
        if takes_dir.is_dir():
            for tpath in sorted(takes_dir.iterdir()):
                if not tpath.is_dir() or not (tpath / "take.json").is_file():
                    continue
                try:
                    take = Take.open_path(tpath, root=root)
                except (OSError, ValueError, LibraryError):
                    continue
                takes_out.append(take)
    return readings_out, takes_out


def _encode_tags(tags: Mapping[str, str]) -> str:
    return json.dumps(
        {str(k): str(v) for k, v in sorted(tags.items())},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _decode_tags(raw: object) -> dict[str, str]:
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): str(v) for k, v in parsed.items()}


def _reading_row(reading: Reading, takes_for_reading: list[Take]) -> tuple[Any, ...]:
    latest_take_id: str | None = None
    if takes_for_reading:
        ordered = sorted(takes_for_reading, key=lambda t: (t.created_at, t.id))
        latest_take_id = ordered[-1].id
    elif reading.manifest.get("takes"):
        raw_takes = reading.manifest["takes"]
        if isinstance(raw_takes, list) and raw_takes:
            latest_take_id = str(raw_takes[-1])
    return (
        reading.id,
        reading.title,
        reading.kind,
        reading.created_at,
        reading.source_digest,
        latest_take_id,
        reading.caller,
        _encode_tags(reading.tags),
    )


def _take_row(take: Take) -> tuple[Any, ...]:
    audio_secs = take.manifest.get("audio_seconds")
    secs_val = float(audio_secs) if isinstance(audio_secs, (int, float)) else None
    return (
        take.id,
        take.reading_id,
        take.script_id,
        take.created_at,
        str(take.manifest.get("phase", "unknown")),
        take.keep,
        take.route,
        secs_val,
        _dir_bytes(take.path),
    )


def reindex(root: Path, *, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Rebuild ``library.sqlite3`` from reading and take manifests on disk."""
    project = ensure_initialized(root, environ=environ)
    db_path = _index_path(root)
    readings_found, takes_found = _scan_manifests(root)
    takes_by_reading: dict[str, list[Take]] = {}
    for take in takes_found:
        takes_by_reading.setdefault(take.reading_id, []).append(take)

    with _root_lock(root):
        tmp_db = root / f".{INDEX_FILE}.{os.getpid()}.{secrets.token_hex(3)}.tmp"
        try:
            conn = _connect_sqlite(tmp_db, wal=False)
            try:
                conn.executescript(_INDEX_SCHEMA)
                with conn:
                    conn.execute(
                        "INSERT INTO meta (schema_version) VALUES (?)",
                        (INDEX_SCHEMA_VERSION,),
                    )
                    conn.executemany(
                        "INSERT OR REPLACE INTO readings "
                        "(id, title, kind, created_at, source_digest, latest_take_id, caller, tags_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        [_reading_row(r, takes_by_reading.get(r.id, [])) for r in readings_found],
                    )
                    conn.executemany(
                        "INSERT OR REPLACE INTO takes "
                        "(id, reading_id, script_id, created_at, phase, keep, route, audio_seconds, bytes) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [_take_row(t) for t in takes_found],
                    )
                    ordered_takes = sorted(takes_found, key=lambda t: (t.created_at, t.id))
                    op_rows = [
                        (op["caller"], op["key"], op["request_digest"], t.id)
                        for t in ordered_takes
                        if (op := t.operation) is not None
                    ]
                    if op_rows:
                        conn.executemany(
                            "INSERT OR REPLACE INTO operations "
                            "(caller, key, request_digest, take_id) "
                            "VALUES (?, ?, ?, ?)",
                            op_rows,
                        )
            finally:
                conn.close()
            for suffix in ("-wal", "-shm"):
                Path(f"{db_path}{suffix}").unlink(missing_ok=True)
            os.replace(tmp_db, db_path)
            conn_wal = _connect_sqlite(db_path, wal=True)
            conn_wal.close()
        finally:
            tmp_db.unlink(missing_ok=True)

    return {
        "root": str(root),
        "project_id": project["project_id"],
        "readings": len(readings_found),
        "takes": len(takes_found),
    }


def open_index(root: Path) -> sqlite3.Connection:
    """Open ``library.sqlite3`` in WAL mode, rebuilding silently if missing, stale, or corrupt."""
    db_path = _index_path(root)
    if not db_path.is_file():
        reindex(root)
        return _connect_sqlite(db_path, wal=True)
    try:
        conn = _connect_sqlite(db_path, wal=True)
        if _is_index_valid(conn):
            return conn
        conn.close()
    except sqlite3.Error:
        pass
    reindex(root)
    return _connect_sqlite(db_path, wal=True)


_WRITERS = threading.local()


def _writer(root: Path) -> sqlite3.Connection:
    """A validated index connection kept open per thread for manifest upserts.

    Closing the last connection checkpoints the WAL with an fsync, so a reading
    that rewrites its manifests several times before first audio reuses one
    connection. A rebuilt index file (new inode) gets a fresh connection.
    """
    db_path = _index_path(root)
    cache: dict[Path, tuple[int, sqlite3.Connection]] = getattr(_WRITERS, "conns", None) or {}
    _WRITERS.conns = cache
    cached = cache.get(db_path)
    try:
        inode = db_path.stat().st_ino
    except OSError:
        inode = -1
    if cached is not None and cached[0] == inode and inode != -1:
        return cached[1]
    if cached is not None:
        cached[1].close()
        cache.pop(db_path, None)
    conn = open_index(root)
    cache[db_path] = (db_path.stat().st_ino, conn)
    return conn


def upsert_reading(root: Path, reading: Reading) -> None:
    """Upsert one reading row in ``library.sqlite3``."""
    conn = _writer(root)
    row = _reading_row(reading, [])
    existing = conn.execute(
        "SELECT latest_take_id FROM readings WHERE id = ?",
        (reading.id,),
    ).fetchone()
    latest_id = row[5] or (existing[0] if existing is not None else None)
    with conn:
        conn.execute(
            "INSERT INTO readings "
            "(id, title, kind, created_at, source_digest, latest_take_id, caller, tags_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET "
            "title = excluded.title, "
            "kind = excluded.kind, "
            "created_at = excluded.created_at, "
            "source_digest = excluded.source_digest, "
            "latest_take_id = COALESCE(excluded.latest_take_id, readings.latest_take_id), "
            "caller = excluded.caller, "
            "tags_json = excluded.tags_json",
            (row[0], row[1], row[2], row[3], row[4], latest_id, row[6], row[7]),
        )


def upsert_take(root: Path, take: Take) -> None:
    """Upsert one take row and refresh its reading's ``latest_take_id``."""
    conn = _writer(root)
    trow = _take_row(take)
    rrow = _reading_row(take.reading, [take])
    op = take.operation
    with conn:
        conn.execute(
            "INSERT INTO takes "
            "(id, reading_id, script_id, created_at, phase, keep, route, audio_seconds, bytes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET "
            "script_id = excluded.script_id, "
            "phase = excluded.phase, "
            "keep = excluded.keep, "
            "route = excluded.route, "
            "audio_seconds = excluded.audio_seconds, "
            "bytes = excluded.bytes",
            trow,
        )
        newest = conn.execute(
            "SELECT id FROM takes WHERE reading_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
            (take.reading_id,),
        ).fetchone()
        latest_id = str(newest[0]) if newest is not None else take.id
        conn.execute(
            "INSERT INTO readings "
            "(id, title, kind, created_at, source_digest, latest_take_id, caller, tags_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET "
            "title = excluded.title, "
            "kind = excluded.kind, "
            "source_digest = excluded.source_digest, "
            "latest_take_id = excluded.latest_take_id, "
            "caller = excluded.caller, "
            "tags_json = excluded.tags_json",
            (rrow[0], rrow[1], rrow[2], rrow[3], rrow[4], latest_id, rrow[6], rrow[7]),
        )
        if op is not None:
            conn.execute(
                "INSERT INTO operations (caller, key, request_digest, take_id) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(caller, key) DO UPDATE SET "
                "request_digest = excluded.request_digest, "
                "take_id = excluded.take_id",
                (op["caller"], op["key"], op["request_digest"], take.id),
            )


def find_operation_take(root: Path, caller: str, key: str) -> Take | None:
    """Return the authoritative bound take for ``(caller, key)``, rebuilding SQLite if needed."""
    if not os.path.lexists(root / MARKER):
        return None
    read_project_manifest(root)
    for attempt in range(2):
        conn = open_index(root)
        try:
            row = conn.execute(
                "SELECT o.take_id, t.reading_id "
                "FROM operations o "
                "LEFT JOIN takes t ON t.id = o.take_id "
                "WHERE o.caller = ? AND o.key = ?",
                (caller, key),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        take_id = str(row["take_id"])
        reading_id = str(row["reading_id"]) if row["reading_id"] else None
        if reading_id is not None:
            take_path = root / "readings" / reading_id / "takes" / take_id
            if (take_path / "take.json").is_file():
                try:
                    take = Take.open_path(take_path, root=root)
                except (OSError, ValueError, LibraryError):
                    take = None
                if take is not None:
                    op = take.operation
                    if op is not None and op["caller"] == caller and op["key"] == key:
                        return take
        if attempt == 0:
            reindex(root)
    return None


# ---------------------------------------------------------------------------
# Queries, listing, replay lookup, and info
# ---------------------------------------------------------------------------


def _live_state_for_take(root: Path, reading_id: str, take_id: str | None, phase: str | None) -> str:
    if not phase:
        return "empty"
    if phase in LIVE_PHASES and take_id:
        take_manifest = root / "readings" / reading_id / "takes" / take_id / "take.json"
        try:
            doc = json.loads(take_manifest.read_text(encoding="utf-8"))
            if not process_alive(doc.get("pid")):
                return "abandoned"
        except (OSError, ValueError):
            return "abandoned"
    return phase


def _script_count_for_reading(root: Path, reading_id: str) -> int:
    manifest_path = root / "readings" / reading_id / "reading.json"
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    scripts = doc.get("scripts")
    return len(scripts) if isinstance(scripts, list) else 0


_VOICE_SHORT_NAMES: dict[str, str] = {
    "local:kokoro": "Kokoro",
    "openrouter:kokoro-82m": "Kokoro",
    "openrouter:gemini-3.8-flash-lite-tts": "Gemini Flash Lite",
    "openrouter:gemini-3.8-flash-tts": "Gemini Flash",
    "gemini:gemini-3.8-flash-lite-tts": "Gemini Flash Lite",
    "gemini:gemini-3.8-flash-tts": "Gemini Flash",
    "openai:gpt-4o-mini-tts": "OpenAI",
    "openrouter:qwen3-tts": "Qwen3",
    "openrouter:eleven-v4-turbo": "Eleven v4 Turbo",
    "openrouter:eleven-v4": "Eleven v4",
    "elevenlabs:eleven-v4-turbo": "Eleven v4 Turbo",
    "elevenlabs:eleven-v4": "Eleven v4",
}

_DEFAULT_SAMPLE_RATE = 24000


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _voice_display_name(route: str, manifest: Mapping[str, Any] | None = None) -> str:
    """Return the short display name for a take's route family, matching overlay labels."""
    resolved = str(route or "").strip()
    synth_meta = manifest.get("synthesizer") if isinstance(manifest, Mapping) else None
    if not resolved and isinstance(synth_meta, Mapping):
        resolved = str(synth_meta.get("route") or "").strip()
    if not resolved and isinstance(manifest, Mapping):
        settings = manifest.get("settings")
        if isinstance(settings, Mapping):
            speech = settings.get("speech")
            if isinstance(speech, Mapping):
                resolved = str(speech.get("route") or "").strip()

    low = resolved.lower()
    if low in _VOICE_SHORT_NAMES:
        return _VOICE_SHORT_NAMES[low]

    if not low or low in {"unknown", "replay"}:
        if isinstance(synth_meta, Mapping):
            hint = " ".join(
                str(synth_meta.get(k) or "")
                for k in ("engine", "provider", "model")
            ).lower()
            if "kokoro" in hint:
                return "Kokoro"
            if "gemini" in hint:
                if "flash-lite" in hint or "flash lite" in hint:
                    return "Gemini Flash Lite"
                if "flash" in hint:
                    return "Gemini Flash"
                return "Gemini"
            if "openai" in hint or "gpt-4o" in hint:
                return "OpenAI"
            if "qwen3" in hint:
                return "Qwen3"
            if "eleven" in hint:
                return "ElevenLabs"
        return ""

    provider, tail = low.split(":", 1) if ":" in low else ("", low)
    if "kokoro" in tail or provider == "local":
        return "Kokoro" if "kokoro" in tail else tail.capitalize()
    if provider == "openai" or "gpt-4o" in tail:
        return "OpenAI"
    if "gemini" in tail or provider == "gemini":
        if "flash-lite" in tail:
            return "Gemini Flash Lite"
        if "flash" in tail:
            return "Gemini Flash"
        return "Gemini"
    if "qwen3" in tail:
        return "Qwen3"

    parts = [p for p in tail.replace("_", "-").split("-") if p]
    formatted: list[str] = []
    for part in parts:
        if part in {"tts", "gpt"}:
            formatted.append(part.upper())
        elif part.startswith("v") and len(part) > 1 and part[1].isdigit():
            formatted.append(part)
        elif any(ch.isdigit() for ch in part):
            formatted.append(part.upper() if part.endswith(("m", "b")) else part)
        else:
            formatted.append(part.capitalize())
    label = " ".join(formatted)
    if len(label) > 4 and label.endswith(" TTS"):
        label = label[:-4]
    return label or resolved


def _read_take_manifest(take_dir: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads((take_dir / "take.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _take_dir_has_audio(take_dir: Path, manifest: Mapping[str, Any] | None = None) -> bool:
    if isinstance(manifest, Mapping):
        artifacts = manifest.get("artifacts")
        if isinstance(artifacts, Mapping):
            filename = artifacts.get("audio")
            if isinstance(filename, str) and filename and (take_dir / filename).is_file():
                return True
    for fallback in ("audio.opus", "audio.wav"):
        if (take_dir / fallback).is_file():
            return True
    return False


def _reading_has_audio(
    root: Path,
    reading_id: str,
    latest_take_id: str | None,
    latest_manifest: Mapping[str, Any] | None,
) -> bool:
    takes_dir = root / "readings" / reading_id / "takes"
    if latest_take_id:
        if _take_dir_has_audio(takes_dir / latest_take_id, latest_manifest):
            return True
    if not takes_dir.is_dir():
        return False
    try:
        entries = list(takes_dir.iterdir())
    except OSError:
        return False
    for tpath in entries:
        if tpath.name == latest_take_id or not tpath.is_dir():
            continue
        doc = _read_take_manifest(tpath)
        if _take_dir_has_audio(tpath, doc):
            return True
    return False


def _timeline_audio_seconds(take_dir: Path, manifest: Mapping[str, Any] | None) -> float | None:
    timeline_path = take_dir / "timeline.jsonl"
    if not timeline_path.is_file():
        return None
    last_end_sample: int | None = None
    entry_rate: int | None = None
    try:
        with timeline_path.open(encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    item = json.loads(stripped)
                except ValueError:
                    continue
                if not isinstance(item, dict):
                    continue
                end_sample = _positive_int(item.get("end_sample"))
                if end_sample is not None:
                    last_end_sample = end_sample
                    rate = _positive_int(item.get("sample_rate"))
                    if rate is not None:
                        entry_rate = rate
    except OSError:
        return None
    if last_end_sample is None:
        return None

    sample_rate = entry_rate
    if sample_rate is None and isinstance(manifest, Mapping):
        synth_meta = manifest.get("synthesizer")
        if isinstance(synth_meta, Mapping):
            sample_rate = _positive_int(synth_meta.get("sample_rate"))
        if sample_rate is None:
            audio_meta = manifest.get("audio")
            if isinstance(audio_meta, Mapping):
                sample_rate = _positive_int(audio_meta.get("sample_rate"))
    if sample_rate is None:
        sample_rate = _DEFAULT_SAMPLE_RATE
    return round(last_end_sample / sample_rate, 3)


def _cast_speaker_count(manifest: Mapping[str, Any] | None) -> int:
    if not isinstance(manifest, Mapping):
        return 1
    raw_cast = manifest.get("cast")
    if isinstance(raw_cast, Mapping) and len(raw_cast) >= 1:
        return len(raw_cast)
    return 1


def list_readings(
    root: Path,
    *,
    limit: int | None = None,
    caller: str | None = None,
) -> list[dict[str, Any]]:
    """List readings in ``root``, newest first, with take counts and latest take status."""
    if not os.path.lexists(root / MARKER):
        return []
    read_project_manifest(root)
    conn = open_index(root)
    try:
        sql = """
            SELECT
                r.id,
                r.title,
                r.kind,
                r.created_at,
                r.latest_take_id,
                r.caller,
                r.tags_json,
                (SELECT COUNT(*) FROM takes t WHERE t.reading_id = r.id) AS take_count,
                lt.phase AS latest_phase,
                lt.audio_seconds AS latest_audio_seconds,
                lt.route AS latest_route
            FROM readings r
            LEFT JOIN takes lt ON lt.id = r.latest_take_id
        """
        params: list[Any] = []
        if caller is not None:
            sql += " WHERE r.caller = ?"
            params.append(caller)
        sql += " ORDER BY r.created_at DESC, r.id DESC"
        if limit is not None:
            if limit < 0:
                raise ValueError(f"limit must be non-negative, not {limit}")
            sql += " LIMIT ?"
            params.append(limit)
        rows = conn.execute(sql, tuple(params)).fetchall()
    finally:
        conn.close()

    results: list[dict[str, Any]] = []
    for row in rows:
        reading_id = str(row["id"])
        latest_take_id = str(row["latest_take_id"]) if row["latest_take_id"] else None
        state = _live_state_for_take(root, reading_id, latest_take_id, row["latest_phase"])
        latest_dir = (
            root / "readings" / reading_id / "takes" / latest_take_id
            if latest_take_id
            else None
        )
        latest_manifest = _read_take_manifest(latest_dir) if latest_dir is not None else None
        audio_seconds = row["latest_audio_seconds"]
        if audio_seconds is None and latest_dir is not None:
            audio_seconds = _timeline_audio_seconds(latest_dir, latest_manifest)
        route_str = str(row["latest_route"] or "")
        results.append(
            {
                "id": reading_id,
                "title": str(row["title"]),
                "kind": str(row["kind"]),
                "created_at": str(row["created_at"]),
                "take_count": int(row["take_count"]),
                "script_count": _script_count_for_reading(root, reading_id),
                "latest_take_id": latest_take_id,
                "state": state,
                "has_audio": _reading_has_audio(root, reading_id, latest_take_id, latest_manifest),
                "voice": _voice_display_name(route_str, latest_manifest),
                "speakers": _cast_speaker_count(latest_manifest),
                "audio_seconds": audio_seconds,
                "route": route_str,
                "caller": str(row["caller"]) if row["caller"] else None,
                "tags": _decode_tags(row["tags_json"]),
                "path": str(root / "readings" / reading_id),
            }
        )
    return results


def library_info(resolved: ResolvedRoot) -> dict[str, Any]:
    """Return root, project id, reading and take counts, and bytes on disk."""
    root = resolved.path
    if not os.path.lexists(root / MARKER):
        return {
            "root": str(root),
            "source": resolved.source,
            "initialized": False,
            "project_id": None,
            "readings": 0,
            "takes": 0,
            "bytes": 0,
        }
    project = read_project_manifest(root)
    conn = open_index(root)
    try:
        reading_count = int(conn.execute("SELECT COUNT(*) FROM readings").fetchone()[0])
        take_count = int(conn.execute("SELECT COUNT(*) FROM takes").fetchone()[0])
    finally:
        conn.close()
    total_bytes = _dir_bytes(root / "readings")
    return {
        "root": str(root),
        "source": resolved.source,
        "initialized": True,
        "project_id": project["project_id"],
        "created_at": project["created_at"],
        "readings": reading_count,
        "takes": take_count,
        "bytes": total_bytes,
    }


def latest_take(root: Path) -> Take | None:
    """Return the take targeted by ``<root>/latest``, or ``None`` if absent."""
    latest = root / "latest"
    if not latest.exists():
        return None
    target = latest.resolve()
    if (target / "take.json").is_file():
        return Take.open_path(target, root=root)
    return None


def _newest_take(reading: Reading) -> Take | None:
    takes_dir = reading.takes_dir
    found: list[Take] = []
    if takes_dir.is_dir():
        for tpath in sorted(takes_dir.iterdir()):
            if not tpath.is_dir() or not (tpath / "take.json").is_file():
                continue
            try:
                found.append(Take.open_path(tpath, root=reading.root))
            except (OSError, ValueError, LibraryError):
                continue
    if not found:
        return None
    found.sort(key=lambda t: (t.created_at, t.id), reverse=True)
    return found[0]


def _newest_audio_take(reading: Reading) -> Take:
    takes_dir = reading.takes_dir
    found: list[Take] = []
    if takes_dir.is_dir():
        for tpath in sorted(takes_dir.iterdir()):
            if not tpath.is_dir() or not (tpath / "take.json").is_file():
                continue
            try:
                found.append(Take.open_path(tpath, root=reading.root))
            except (OSError, ValueError, LibraryError):
                continue
    found.sort(key=lambda t: (t.created_at, t.id), reverse=True)
    for take in found:
        if take.audio is not None:
            return take
    raise FileNotFoundError(f"reading {reading.id} kept no audio")


def find_reading_for_ref(root: Path, reference: str = "latest") -> tuple[Reading, Take | None]:
    """Resolve ``latest``, a reading or take TypeID, a unique prefix, or a path.

    Unlike ``find_take_for_replay``, this succeeds for readings that kept no
    audio (such as ``keep = 'text'``). Returns ``(reading, take)`` where
    ``take`` is the directly matched take (or the ``latest`` take) and ``None``
    when ``reference`` named a reading directly.
    """
    if not reference or not reference.strip():
        raise ValueError("reference must not be empty")
    if reference == "latest":
        found = latest_take(root)
        if found is None:
            raise FileNotFoundError("no take has been kept yet")
        return found.reading, found

    candidate = Path(reference).expanduser()
    if (candidate / "take.json").is_file():
        take = Take.open_path(candidate.resolve())
        return take.reading, take
    if (candidate / "reading.json").is_file():
        reading = Reading.open_path(candidate.resolve())
        return reading, None
    chapter = find_chapter(root, reference)
    if chapter is not None:
        return Reading.open(root, chapter["reading_id"]), None

    if not os.path.lexists(root / MARKER):
        raise FileNotFoundError(f"no reading or take matches {reference!r}")

    conn = open_index(root)
    try:
        reading_ids = [
            str(row[0]) for row in conn.execute("SELECT id FROM readings ORDER BY created_at DESC, id DESC")
        ]
        take_rows = [
            (str(row[0]), str(row[1]))
            for row in conn.execute("SELECT id, reading_id FROM takes ORDER BY created_at DESC, id DESC")
        ]
    finally:
        conn.close()

    for take_id, reading_id in take_rows:
        if take_id == reference:
            take = Take.open_path(root / "readings" / reading_id / "takes" / take_id, root=root)
            return take.reading, take
    for reading_id in reading_ids:
        if reading_id == reference:
            return Reading.open(root, reading_id), None

    matches: list[tuple[str, str, str | None]] = []
    for take_id, reading_id in take_rows:
        if _id_matches_ref(take_id, reference):
            matches.append(("take", take_id, reading_id))
    for reading_id in reading_ids:
        if _id_matches_ref(reading_id, reference):
            matches.append(("reading", reading_id, None))

    if not matches:
        raise FileNotFoundError(f"no reading or take matches {reference!r}")
    if len(matches) > 1:
        names = ", ".join(item[1] for item in matches[:4])
        raise ValueError(f"{reference!r} matches {len(matches)} items: {names}")

    kind, entity_id, reading_id = matches[0]
    if kind == "take":
        assert reading_id is not None
        take = Take.open_path(root / "readings" / reading_id / "takes" / entity_id, root=root)
        return take.reading, take
    return Reading.open(root, entity_id), None


def _ordered_reading_scripts(reading: Reading) -> list[str]:
    entries = reading.manifest.get("scripts")
    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()
    if isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, Mapping) and entry.get("id"):
                sid = str(entry["id"])
                if sid not in seen:
                    seen.add(sid)
                    ordered.append((str(entry.get("created_at", "")), sid))
    if reading.scripts_dir.is_dir():
        for spath in sorted(reading.scripts_dir.iterdir()):
            if spath.is_dir() and (spath / "script.json").is_file() and spath.name not in seen:
                seen.add(spath.name)
                ordered.append(("", spath.name))
    ordered.sort(key=lambda pair: (pair[0], pair[1]))
    return [sid for _, sid in ordered]


def resolve_reading_script(
    reading: Reading,
    *,
    take: Take | None = None,
    script_ref: str | None = None,
    prefer: str = "latest_take",
) -> str:
    """Resolve one ``script_id`` belonging to ``reading``.

    ``script_ref`` selects a specific version (exact id or unique prefix).
    Otherwise ``prefer`` chooses between ``'latest_take'`` (the script used by
    the take or the reading's newest take) and ``'newest_script'`` (the newest
    version recorded on the reading).
    """
    available = _ordered_reading_scripts(reading)
    if script_ref is not None:
        ref = script_ref.strip()
        if not ref:
            raise ValueError("--script must not be empty")
        if ref in available:
            chosen = ref
        else:
            matches = [sid for sid in available if _id_matches_ref(sid, ref)]
            if not matches:
                raise FileNotFoundError(f"script {ref!r} not found in reading {reading.id}")
            if len(matches) > 1:
                names = ", ".join(matches[:4])
                raise ValueError(f"{ref!r} matches {len(matches)} scripts: {names}")
            chosen = matches[0]
        if not (reading.script_dir(chosen) / "script.json").is_file():
            raise FileNotFoundError(f"script {chosen} is missing script.json")
        return chosen

    chosen_id: str | None = None
    if prefer == "newest_script":
        if available:
            chosen_id = available[-1]
        elif take is not None and take.script_id:
            chosen_id = take.script_id
    elif prefer == "latest_take":
        if take is not None and take.script_id:
            chosen_id = take.script_id
        else:
            newest = _newest_take(reading)
            if newest is not None and newest.script_id:
                chosen_id = newest.script_id
            elif available:
                chosen_id = available[-1]
    else:
        raise ValueError(f"unknown script resolution mode: {prefer!r}")

    if not chosen_id or not (reading.script_dir(chosen_id) / "script.json").is_file():
        raise FileNotFoundError(f"reading {reading.id} has no script")
    return chosen_id


def _id_matches_ref(entity_id: str, ref: str) -> bool:
    if entity_id == ref or entity_id.startswith(ref):
        return True
    if "_" in entity_id:
        _, suffix = entity_id.rsplit("_", 1)
        if suffix.startswith(ref):
            return True
        if len(suffix) == 26 and suffix[10:].startswith(ref):
            return True
    return False


def find_take_for_ref(root: Path, reference: str = "latest") -> Take:
    """Resolve ``latest``, a reading or take TypeID, a unique prefix, or a path to a take.

    Unlike ``find_take_for_replay``, a reading reference resolves to its newest
    take regardless of whether that take retained an audio file.
    """
    reading, take = find_reading_for_ref(root, reference)
    if take is not None:
        return take
    newest = _newest_take(reading)
    if newest is None:
        raise FileNotFoundError(f"reading {reading.id} has no takes")
    return newest


def find_take_for_replay(root: Path, reference: str = "latest") -> Take:
    """Resolve ``latest``, a reading or take TypeID, a unique random prefix, or a path."""
    if not reference or not reference.strip():
        raise ValueError("replay reference must not be empty")
    if reference == "latest":
        found = latest_take(root)
        if found is None:
            raise FileNotFoundError("no take has been kept yet")
        return found

    candidate = Path(reference).expanduser()
    if (candidate / "take.json").is_file():
        return Take.open_path(candidate.resolve())
    if (candidate / "reading.json").is_file():
        reading = Reading.open_path(candidate.resolve())
        return _newest_audio_take(reading)

    if not os.path.lexists(root / MARKER):
        raise FileNotFoundError(f"no reading or take matches {reference!r}")

    conn = open_index(root)
    try:
        reading_ids = [
            str(row[0]) for row in conn.execute("SELECT id FROM readings ORDER BY created_at DESC, id DESC")
        ]
        take_rows = [
            (str(row[0]), str(row[1]))
            for row in conn.execute("SELECT id, reading_id FROM takes ORDER BY created_at DESC, id DESC")
        ]
    finally:
        conn.close()

    # Exact matches always win before prefix matching.
    for take_id, reading_id in take_rows:
        if take_id == reference:
            return Take.open_path(root / "readings" / reading_id / "takes" / take_id, root=root)
    for reading_id in reading_ids:
        if reading_id == reference:
            return _newest_audio_take(Reading.open(root, reading_id))

    matches: list[tuple[str, str, str | None]] = []
    for take_id, reading_id in take_rows:
        if _id_matches_ref(take_id, reference):
            matches.append(("take", take_id, reading_id))
    for reading_id in reading_ids:
        if _id_matches_ref(reading_id, reference):
            matches.append(("reading", reading_id, None))

    if not matches:
        raise FileNotFoundError(f"no reading or take matches {reference!r}")
    if len(matches) > 1:
        names = ", ".join(item[1] for item in matches[:4])
        raise ValueError(f"{reference!r} matches {len(matches)} items: {names}")

    kind, entity_id, reading_id = matches[0]
    if kind == "take":
        assert reading_id is not None
        return Take.open_path(root / "readings" / reading_id / "takes" / entity_id, root=root)
    return _newest_audio_take(Reading.open(root, entity_id))


def list_region_readings(root: Path) -> list[Reading]:
    """Return every reading with ``kind == 'region'`` in ``root``, newest first."""
    if not os.path.lexists(root / MARKER):
        return []
    conn = open_index(root)
    try:
        rows = conn.execute(
            "SELECT id FROM readings WHERE kind = 'region' ORDER BY created_at DESC, id DESC"
        ).fetchall()
    finally:
        conn.close()
    found: list[Reading] = []
    for row in rows:
        try:
            found.append(Reading.open(root, str(row[0])))
        except (OSError, ValueError, LibraryError):
            continue
    return found


PRUNE_STAMP_FILE = "prune-audio.stamp"
PRUNE_MIN_INTERVAL_SECONDS = 3600.0


def is_default_root(path: Path, *, environ: Mapping[str, str] | None = None) -> bool:
    """Return True when ``path`` resolves to the default library root."""
    return _same_path(path, default_root(environ))


def prune_stamp_path(environ: Mapping[str, str] | None = None) -> Path:
    """Return ``$XDG_STATE_HOME/fari/prune-audio.stamp``."""
    env = os.environ if environ is None else environ
    raw = (env.get("XDG_STATE_HOME") or "").strip()
    base = Path(raw).expanduser() if raw else (Path.home() / ".local" / "state")
    return Path(os.path.abspath(str(base / "fari" / PRUNE_STAMP_FILE)))


def _parse_utc_iso(raw: object) -> datetime | None:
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


def _take_audio_files(take: Take) -> list[Path]:
    found: dict[str, Path] = {}
    take_resolved = take.path.resolve()
    artifacts = take.manifest.get("artifacts")
    if isinstance(artifacts, dict):
        rel_audio = artifacts.get("audio")
        if isinstance(rel_audio, str) and rel_audio.strip():
            cand = take.path / rel_audio
            if _is_regular(cand):
                try:
                    cand.resolve().relative_to(take_resolved)
                except ValueError:
                    pass
                else:
                    found[cand.name] = cand
    try:
        for child in take.path.iterdir():
            if child.name.startswith("audio.") and _is_regular(child):
                found[child.name] = child
    except OSError:
        pass
    return [found[name] for name in sorted(found)]


def prune_audio(
    resolved: ResolvedRoot,
    *,
    days: int,
    dry_run: bool = False,
    now: datetime | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Remove ``audio.*`` from default-library takes older than ``days``.

    Refuses whenever ``resolved`` is not the default library root. Each pruned
    take keeps its text, script, source, and any operation receipt; its
    manifest transitions to ``keep: "text"`` with ``artifacts.audio`` removed
    and ``pruned_at`` recorded, and the SQLite index is updated.
    """
    if not is_default_root(resolved.path, environ=environ):
        raise LibraryError(
            f"refusing to prune non-default library root {resolved.path} ({resolved.source}); "
            "pruning only applies to the default library"
        )
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError(f"prune days must be >= 1, not {days!r}")

    root = resolved.path
    moment = datetime.now(UTC) if now is None else now.astimezone(UTC)
    if not os.path.lexists(root / MARKER):
        return {
            "root": str(root),
            "days": int(days),
            "dry_run": bool(dry_run),
            "pruned_takes": 0,
            "reclaimed_bytes": 0,
            "takes": [],
        }

    read_project_manifest(root)
    cutoff = moment - timedelta(days=int(days))
    _, takes = _scan_manifests(root)
    pruned: list[dict[str, Any]] = []
    total_reclaimed = 0

    for take in takes:
        if take.state in LIVE_PHASES:
            continue
        created_dt = _parse_utc_iso(take.created_at)
        if created_dt is None:
            try:
                created_dt = datetime.fromtimestamp((take.path / "take.json").stat().st_mtime, tz=UTC)
            except OSError:
                continue
        if created_dt >= cutoff:
            continue

        audio_files = _take_audio_files(take)
        if not audio_files:
            continue

        take_bytes = 0
        removed_names: list[str] = []
        for audio_file in audio_files:
            try:
                size = audio_file.stat().st_size
            except OSError:
                continue
            if not dry_run:
                try:
                    audio_file.unlink()
                except FileNotFoundError:
                    continue
            take_bytes += size
            removed_names.append(audio_file.name)

        if not removed_names:
            continue

        if not dry_run:
            take.manifest["keep"] = "text"
            artifacts = take.manifest.get("artifacts")
            if isinstance(artifacts, dict):
                artifacts.pop("audio", None)
            take.manifest["pruned_at"] = utc_iso(moment)
            take.write_manifest(update_index=True)

        total_reclaimed += take_bytes
        pruned.append(
            {
                "take_id": take.id,
                "reading_id": take.reading_id,
                "reclaimed_bytes": take_bytes,
                "removed_files": removed_names,
            }
        )

    return {
        "root": str(root),
        "days": int(days),
        "dry_run": bool(dry_run),
        "pruned_takes": len(pruned),
        "reclaimed_bytes": total_reclaimed,
        "takes": pruned,
    }


def maybe_prune_default_library(
    *,
    days: int,
    min_interval_seconds: float = PRUNE_MIN_INTERVAL_SECONDS,
    keep_logs: bool = True,
    surface: str = "cli",
    route: str = "unknown",
    run_id: str | None = None,
    now: datetime | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Prune the default library at most once per ``min_interval_seconds``, logging to telemetry."""
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        return None
    stamp = prune_stamp_path(environ)
    stamp.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = stamp.with_name(f".{stamp.name}.lock")
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        try:
            moment = datetime.now(UTC) if now is None else now.astimezone(UTC)
            now_ts = moment.timestamp() if now is not None else time.time()
            try:
                st = stamp.stat()
            except FileNotFoundError:
                st = None
            if st is not None and (now_ts - st.st_mtime) < float(min_interval_seconds):
                return None

            tmp_stamp = stamp.with_name(f".{stamp.name}.{os.getpid()}.tmp")
            try:
                tmp_stamp.write_text(utc_iso(moment) + "\n", encoding="utf-8")
                if now is not None:
                    os.utime(tmp_stamp, (now_ts, now_ts))
                os.replace(tmp_stamp, stamp)
            except BaseException:
                tmp_stamp.unlink(missing_ok=True)
                raise

            resolved = ResolvedRoot(default_root(environ), "default")
            report = prune_audio(resolved, days=days, dry_run=False, now=moment, environ=environ)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
    finally:
        os.close(lock_fd)

    if keep_logs:
        try:
            telemetry.record_library_prune(
                days=days,
                pruned_takes=int(report["pruned_takes"]),
                reclaimed_bytes=int(report["reclaimed_bytes"]),
                surface=surface,
                route=route,
                run_id=run_id,
            )
        except OSError:
            pass
    return report
