"""Content-addressed audio and preparation caches under ``$XDG_CACHE_HOME/fari``.

Both caches store immutable entries keyed by SHA-256 digests under two-character
hex prefix directories so lookups stay a single stat/open without touching
SQLite or walking the cache tree. Eviction runs after writes (off the hot emit
loop) and trims least-recently-used entries by mtime down to 90% of the cap.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import wave
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .protocol import SAMPLE_WIDTH

AUDIO_CACHE_VERSION = "fari/audio-cache-1"
PREP_CACHE_VERSION = "fari/prep-cache-1"
TIMING_CACHE_VERSION = "fari/timing-cache-1"

DEFAULT_AUDIO_MAX_MB = 2048
DEFAULT_PREP_MAX_MB = 256
DEFAULT_TIMING_MAX_MB = 64
BYTES_PER_MB = 1024 * 1024
EVICT_TARGET_RATIO = 0.9


def cache_root(environ: Mapping[str, str] | None = None) -> Path:
    """Return ``$XDG_CACHE_HOME/fari`` (defaulting to ``~/.cache/fari``)."""
    env = os.environ if environ is None else environ
    raw = (env.get("XDG_CACHE_HOME") or "").strip()
    base = Path(raw).expanduser() if raw else (Path.home() / ".cache")
    return Path(os.path.abspath(str(base / "fari")))


def audio_cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    """Return ``$XDG_CACHE_HOME/fari/audio``."""
    return cache_root(environ) / "audio"


def prep_cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    """Return ``$XDG_CACHE_HOME/fari/prep``."""
    return cache_root(environ) / "prep"


def timing_cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    """Return ``$XDG_CACHE_HOME/fari/timing``."""
    return cache_root(environ) / "timing"


def audio_entry_path(key_hex: str, environ: Mapping[str, str] | None = None) -> Path:
    """Return ``$XDG_CACHE_HOME/fari/audio/<first 2 hex>/<hex>.wav``."""
    return audio_cache_dir(environ) / key_hex[:2] / f"{key_hex}.wav"


def prep_entry_path(key_hex: str, environ: Mapping[str, str] | None = None) -> Path:
    """Return ``$XDG_CACHE_HOME/fari/prep/<first 2 hex>/<hex>.json``."""
    return prep_cache_dir(environ) / key_hex[:2] / f"{key_hex}.json"


def timing_entry_path(key_hex: str, environ: Mapping[str, str] | None = None) -> Path:
    """Return ``$XDG_CACHE_HOME/fari/timing/<first 2 hex>/<hex>.json``."""
    return timing_cache_dir(environ) / key_hex[:2] / f"{key_hex}.json"


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def audio_cache_key(sample_rate: int, render_keys: Sequence[str]) -> str:
    """Compute the SHA-256 hex key for one synthesis request batch."""
    payload = {
        "v": AUDIO_CACHE_VERSION,
        "sample_rate": int(sample_rate),
        "render_keys": [str(k) for k in render_keys],
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def prep_cache_key(
    *,
    text: str,
    should_unwrap: bool,
    backend: str,
    model: str,
    effort: str,
    entry_id: str,
    expression: str,
    dialect_name: str,
    dialect_version: int,
    is_first: bool,
    prompt_version: int,
    opening_excerpt: str | None = None,
    brief_context: Mapping[str, Any] | None = None,
) -> str:
    """Compute the SHA-256 hex key for one text-preparation chunk."""
    payload: dict[str, Any] = {
        "v": PREP_CACHE_VERSION,
        "text": text,
        "should_unwrap": bool(should_unwrap),
        "backend": str(backend),
        "model": str(model),
        "effort": str(effort),
        "entry_id": str(entry_id),
        "expression": str(expression),
        "dialect": str(dialect_name),
        "dialect_version": int(dialect_version),
        "is_first": bool(is_first),
        "prompt_version": int(prompt_version),
    }
    if opening_excerpt:
        payload["opening_excerpt_sha256"] = (
            "sha256:" + hashlib.sha256(opening_excerpt.encode("utf-8")).hexdigest()
        )
    if brief_context is not None:
        payload["brief_context_sha256"] = (
            "sha256:"
            + hashlib.sha256(_canonical_json(brief_context).encode("utf-8")).hexdigest()
        )
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def timing_cache_key(
    render_key: str,
    sample_rate: int,
    aligner_version: str,
) -> str:
    """Compute the SHA-256 hex key for one segment's relative word timings."""
    payload = {
        "v": TIMING_CACHE_VERSION,
        "render_key": str(render_key),
        "sample_rate": int(sample_rate),
        "aligner_version": str(aligner_version),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _touch_mtime(path: Path) -> None:
    try:
        os.utime(path, None)
    except OSError:
        pass


def get_audio(
    key_hex: str,
    expected_sample_rate: int,
    *,
    environ: Mapping[str, str] | None = None,
) -> bytes | None:
    """Return cached 16-bit mono PCM bytes for ``key_hex`` at ``expected_sample_rate``."""
    path = audio_entry_path(key_hex, environ)
    try:
        with path.open("rb") as handle:
            with wave.open(handle, "rb") as wav:
                if (
                    wav.getnchannels() != 1
                    or wav.getsampwidth() != SAMPLE_WIDTH
                    or wav.getframerate() != int(expected_sample_rate)
                ):
                    return None
                pcm = wav.readframes(wav.getnframes())
    except (FileNotFoundError, OSError, wave.Error, EOFError):
        return None
    if not pcm or len(pcm) % SAMPLE_WIDTH != 0:
        return None
    _touch_mtime(path)
    return pcm


def put_audio(
    key_hex: str,
    sample_rate: int,
    pcm: bytes,
    *,
    max_bytes: int | None = None,
    evict: bool = True,
    environ: Mapping[str, str] | None = None,
) -> Path | None:
    """Atomically store 16-bit mono PCM as WAV under ``key_hex``."""
    if not pcm or len(pcm) % SAMPLE_WIDTH != 0:
        return None
    path = audio_entry_path(key_hex, environ)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{key_hex}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            with wave.open(handle, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(SAMPLE_WIDTH)
                wav.setframerate(int(sample_rate))
                wav.writeframes(pcm)
            handle.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    if evict:
        cap = DEFAULT_AUDIO_MAX_MB * BYTES_PER_MB if max_bytes is None else int(max_bytes)
        evict_audio(max_bytes=cap, environ=environ)
    return path


def get_prep(
    key_hex: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Return a cached preparation payload dict for ``key_hex``, or ``None`` on miss."""
    path = prep_entry_path(key_hex, environ)
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("v") != PREP_CACHE_VERSION:
        return None
    if not isinstance(data.get("text"), str):
        return None
    _touch_mtime(path)
    return data


def put_prep(
    key_hex: str,
    record: Mapping[str, Any],
    *,
    max_bytes: int | None = None,
    evict: bool = True,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Atomically store a serialized preparation payload under ``key_hex``."""
    payload = dict(record)
    payload["v"] = PREP_CACHE_VERSION
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path = prep_entry_path(key_hex, environ)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{key_hex}.",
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
    if evict:
        cap = DEFAULT_PREP_MAX_MB * BYTES_PER_MB if max_bytes is None else int(max_bytes)
        evict_prep(max_bytes=cap, environ=environ)
    return path


def get_timing(
    key_hex: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Return a cached relative word-timing payload for ``key_hex``, or ``None`` on miss."""
    path = timing_entry_path(key_hex, environ)
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("v") != TIMING_CACHE_VERSION:
        return None
    if not isinstance(data.get("cues"), list):
        return None
    _touch_mtime(path)
    return data


def put_timing(
    key_hex: str,
    record: Mapping[str, Any],
    *,
    max_bytes: int | None = None,
    evict: bool = True,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Atomically store relative word-timing cues under ``key_hex``."""
    payload = dict(record)
    payload["v"] = TIMING_CACHE_VERSION
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path = timing_entry_path(key_hex, environ)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{key_hex}.",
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
    if evict:
        cap = DEFAULT_TIMING_MAX_MB * BYTES_PER_MB if max_bytes is None else int(max_bytes)
        evict_timing(max_bytes=cap, environ=environ)
    return path


def _iter_entries(root: Path, suffix: str) -> Iterator[tuple[Path, os.stat_result]]:
    if not root.is_dir():
        return
    try:
        buckets = list(root.iterdir())
    except OSError:
        return
    for bucket in buckets:
        if not bucket.is_dir() or bucket.name.startswith("."):
            continue
        try:
            children = list(bucket.iterdir())
        except OSError:
            continue
        for child in children:
            if child.name.startswith(".") or not child.name.endswith(suffix):
                continue
            try:
                st = child.stat()
            except OSError:
                continue
            if not os.path.isfile(child):
                continue
            yield child, st


def _evict_dir(root: Path, suffix: str, max_bytes: int) -> tuple[int, int]:
    cap = max(0, int(max_bytes))
    entries = list(_iter_entries(root, suffix))
    total_bytes = sum(st.st_size for _, st in entries)
    if total_bytes <= cap:
        return 0, 0
    target_bytes = int(cap * EVICT_TARGET_RATIO)
    entries.sort(key=lambda pair: (pair[1].st_mtime_ns, pair[0].name))
    removed_count = 0
    removed_bytes = 0
    touched_parents: set[Path] = set()
    for entry_path, st in entries:
        if total_bytes <= target_bytes:
            break
        try:
            entry_path.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            continue
        total_bytes -= st.st_size
        removed_count += 1
        removed_bytes += st.st_size
        touched_parents.add(entry_path.parent)
    for parent in touched_parents:
        try:
            parent.rmdir()
        except OSError:
            pass
    return removed_count, removed_bytes


def evict_audio(
    max_bytes: int = DEFAULT_AUDIO_MAX_MB * BYTES_PER_MB,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[int, int]:
    """Evict least-recently-used audio cache entries down to 90% of ``max_bytes``."""
    return _evict_dir(audio_cache_dir(environ), ".wav", max_bytes)


def evict_prep(
    max_bytes: int = DEFAULT_PREP_MAX_MB * BYTES_PER_MB,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[int, int]:
    """Evict least-recently-used prep cache entries down to 90% of ``max_bytes``."""
    return _evict_dir(prep_cache_dir(environ), ".json", max_bytes)


def evict_timing(
    max_bytes: int = DEFAULT_TIMING_MAX_MB * BYTES_PER_MB,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[int, int]:
    """Evict least-recently-used timing cache entries down to 90% of ``max_bytes``."""
    return _evict_dir(timing_cache_dir(environ), ".json", max_bytes)


def _dir_stats(root: Path, suffix: str) -> tuple[int, int]:
    count = 0
    total = 0
    for _, st in _iter_entries(root, suffix):
        count += 1
        total += st.st_size
    return count, total


def cache_info(
    cache_cfg: Mapping[str, Any] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Report paths, entry counts, sizes, and configured caps for audio, prep, and timing caches."""
    cfg = cache_cfg or {}
    enabled = bool(cfg.get("enabled", True))
    audio_max_mb = int(cfg.get("audio_max_mb", DEFAULT_AUDIO_MAX_MB))
    prep_max_mb = int(cfg.get("prep_max_mb", DEFAULT_PREP_MAX_MB))
    timing_max_mb = int(cfg.get("timing_max_mb", DEFAULT_TIMING_MAX_MB))
    audio_dir = audio_cache_dir(environ)
    prep_dir = prep_cache_dir(environ)
    timing_dir = timing_cache_dir(environ)
    audio_entries, audio_bytes = _dir_stats(audio_dir, ".wav")
    prep_entries, prep_bytes = _dir_stats(prep_dir, ".json")
    timing_entries, timing_bytes = _dir_stats(timing_dir, ".json")
    return {
        "enabled": enabled,
        "root": str(cache_root(environ)),
        "audio": {
            "path": str(audio_dir),
            "entries": audio_entries,
            "bytes": audio_bytes,
            "max_mb": audio_max_mb,
            "max_bytes": audio_max_mb * BYTES_PER_MB,
        },
        "prep": {
            "path": str(prep_dir),
            "entries": prep_entries,
            "bytes": prep_bytes,
            "max_mb": prep_max_mb,
            "max_bytes": prep_max_mb * BYTES_PER_MB,
        },
        "timing": {
            "path": str(timing_dir),
            "entries": timing_entries,
            "bytes": timing_bytes,
            "max_mb": timing_max_mb,
            "max_bytes": timing_max_mb * BYTES_PER_MB,
        },
    }


def _clear_dir(root: Path, suffix: str) -> tuple[int, int]:
    removed_count = 0
    removed_bytes = 0
    parents: set[Path] = set()
    for entry_path, st in list(_iter_entries(root, suffix)):
        try:
            entry_path.unlink()
        except OSError:
            continue
        removed_count += 1
        removed_bytes += st.st_size
        parents.add(entry_path.parent)
    for parent in parents:
        try:
            parent.rmdir()
        except OSError:
            pass
    return removed_count, removed_bytes


def clear_cache(
    *,
    audio: bool = True,
    prep: bool = True,
    timing: bool = False,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Delete entries from the selected cache(s) and return counts and reclaimed bytes."""
    audio_dir = audio_cache_dir(environ)
    prep_dir = prep_cache_dir(environ)
    timing_dir = timing_cache_dir(environ)
    audio_removed = _clear_dir(audio_dir, ".wav") if audio else (0, 0)
    prep_removed = _clear_dir(prep_dir, ".json") if prep else (0, 0)
    timing_removed = _clear_dir(timing_dir, ".json") if timing else (0, 0)
    result: dict[str, Any] = {
        "audio": {
            "path": str(audio_dir),
            "cleared": bool(audio),
            "removed_entries": audio_removed[0],
            "removed_bytes": audio_removed[1],
        },
        "prep": {
            "path": str(prep_dir),
            "cleared": bool(prep),
            "removed_entries": prep_removed[0],
            "removed_bytes": prep_removed[1],
        },
        "removed_entries": audio_removed[0] + prep_removed[0] + timing_removed[0],
        "removed_bytes": audio_removed[1] + prep_removed[1] + timing_removed[1],
    }
    if timing:
        result["timing"] = {
            "path": str(timing_dir),
            "cleared": True,
            "removed_entries": timing_removed[0],
            "removed_bytes": timing_removed[1],
        }
    return result
