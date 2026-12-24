"""Deleting readings: set aside for undo, then erased together with what the caches kept of them."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import cache, ids, library

TRASH_DIR = ".trash"
UNDO_SECONDS = 600.0
_WORDS = re.compile(r"\W+")


def _trash(root: Path) -> Path:
    return root / TRASH_DIR


def _is_reading_id(reference: str) -> bool:
    try:
        ids.parse_id(reference, "reading")
    except ValueError:
        return False
    return True


def _set_aside_path(root: Path, reading_id: str) -> Path | None:
    """The trash entry of ``reading_id``; its name carries the moment it was set aside."""
    ids.parse_id(reading_id, "reading")
    found = sorted(_trash(root).glob(f"{reading_id}.*"))
    return found[-1] if found else None


def _takes(reading: library.Reading) -> list[library.Take]:
    found: list[library.Take] = []
    for manifest in sorted(reading.takes_dir.glob("*/take.json")):
        try:
            found.append(library.Take.open_path(manifest.parent, root=reading.root))
        except (OSError, ValueError):
            continue
    return found


def _json_lines(path: Path) -> list[dict[str, Any]]:
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _segments(reading: library.Reading) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for path in sorted(reading.scripts_dir.glob("*/script.json")):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        raw = document.get("segments") if isinstance(document, dict) else document
        found.extend(seg for seg in raw or () if isinstance(seg, dict))
    return found


def _squeeze(text: object) -> str:
    return _WORDS.sub("", str(text or "")).lower()


def _cached_preparations(segments: list[dict[str, Any]], environ: Mapping[str, str] | None) -> set[Path]:
    """Prepared text is keyed by its request, so its entries are found by the words they hold."""
    spoken = _squeeze("".join(str(seg.get("text") or "") for seg in segments))
    found: set[Path] = set()
    if not spoken:
        return found
    for path in cache.prep_cache_dir(environ).glob("*/*.json"):
        try:
            held = _squeeze(json.loads(path.read_text(encoding="utf-8")).get("text"))
        except (OSError, ValueError, AttributeError):
            continue
        if held and held in spoken:
            found.add(path)
    return found


def cached_copies(reading: library.Reading, *, environ: Mapping[str, str] | None = None) -> set[Path]:
    """Every cache file holding audio, word timings, or prepared text of ``reading``."""
    from . import timing

    segments = _segments(reading)
    render_keys = {str(seg["render_key"]) for seg in segments if seg.get("render_key")}
    paths = _cached_preparations(segments, environ)
    rates: set[int] = set()
    for take in _takes(reading):
        for batch in take.manifest.get("batches") or ():
            key = batch.get("cache_key") if isinstance(batch, dict) else None
            if isinstance(key, str) and key:
                paths.add(cache.audio_entry_path(key, environ))
        timeline = take.timeline_path
        for row in _json_lines(timeline) if timeline is not None else ():
            if row.get("render_key"):
                render_keys.add(str(row["render_key"]))
            if isinstance(row.get("sample_rate"), int):
                rates.add(row["sample_rate"])
    for rate in rates or {24_000}:
        for key in render_keys:
            paths.add(cache.timing_entry_path(cache.timing_cache_key(key, rate, timing.ALIGNER_VERSION), environ))
    return {path for path in paths if path.is_file()}


def _drop_from_index(root: Path, reading_id: str) -> None:
    """Remove the rows and overwrite them, so the title does not linger in free pages or the WAL."""
    conn = library.open_index(root)
    try:
        conn.execute("PRAGMA secure_delete = ON")
        with conn:
            conn.execute(
                "DELETE FROM operations WHERE take_id IN (SELECT id FROM takes WHERE reading_id = ?)",
                (reading_id,),
            )
            conn.execute("DELETE FROM takes WHERE reading_id = ?", (reading_id,))
            conn.execute("DELETE FROM readings WHERE id = ?", (reading_id,))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    finally:
        conn.close()


def _point_latest(root: Path) -> str | None:
    """Aim ``latest`` at the newest remaining take, or remove it when none is left."""
    conn = library.open_index(root)
    try:
        row = conn.execute("SELECT id, reading_id FROM takes ORDER BY created_at DESC, id DESC LIMIT 1").fetchone()
    finally:
        conn.close()
    if row is None:
        (root / "latest").unlink(missing_ok=True)
        return None
    library.link_latest(root, str(row[1]), str(row[0]))
    return str(row[0])


def _summary(reading: library.Reading, state: str) -> dict[str, Any]:
    return {"id": reading.id, "title": reading.title, "state": state, "takes": len(_takes(reading))}


def _erase(root: Path, aside: Path, *, environ: Mapping[str, str] | None) -> dict[str, Any]:
    reading = library.Reading.open_path(aside, root=root)
    report = _summary(reading, "deleted")
    copies = cached_copies(reading, environ=environ)
    for path in copies:
        path.unlink(missing_ok=True)
    shutil.rmtree(aside)
    report["cache_entries"] = len(copies)
    return report


def delete_reading(
    root: Path,
    reference: str,
    *,
    set_aside: bool = False,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Delete the reading ``reference`` names, with all its takes.

    ``set_aside`` hides it and keeps it restorable for ``UNDO_SECONDS``; the next deletion, or the
    next reading fari makes, erases what has been aside for longer. Deleting a reading that is
    already aside erases it at once. A reading still being made is refused.
    """
    empty_trash(root, environ=environ)
    aside = _set_aside_path(root, reference) if _is_reading_id(reference) else None
    if aside is not None:
        return _erase(root, aside, environ=environ)
    with library.root_lock(root):
        found, _ = library.find_reading_for_ref(root, reference)
        reading = library.Reading.open(root, found.id)
        if any(take.state in library.LIVE_PHASES for take in _takes(reading)):
            raise ValueError(f"{reading.id} is still being made; stop it before deleting it")
        report = _summary(reading, "set_aside")
        _trash(root).mkdir(mode=0o700, exist_ok=True)
        aside = _trash(root) / f"{reading.id}.{int(time.time())}"
        os.rename(reading.path, aside)
        _drop_from_index(root, reading.id)
        latest = _point_latest(root)
    if not set_aside:
        report = _erase(root, aside, environ=environ)
    report["latest_take"] = latest
    return report


def restore_reading(root: Path, reading_id: str) -> dict[str, Any]:
    """Bring back a reading that was set aside."""
    with library.root_lock(root):
        aside = _set_aside_path(root, reading_id)
        if aside is None:
            raise FileNotFoundError(f"no deleted reading {reading_id!r} is left to restore")
        os.rename(aside, root / "readings" / reading_id)
        reading = library.Reading.open(root, reading_id)
        library.upsert_reading(root, reading)
        for take in _takes(reading):
            library.upsert_take(root, take)
        latest = _point_latest(root)
    return {**_summary(reading, "restored"), "latest_take": latest}


def empty_trash(
    root: Path,
    *,
    older_than: float = UNDO_SECONDS,
    now: float | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Erase readings set aside more than ``older_than`` seconds ago; returns how many."""
    moment = time.time() if now is None else now
    erased = 0
    for aside in sorted(_trash(root).glob("reading_*.*")):
        stamp = aside.name.rpartition(".")[2]
        if not stamp.isdigit() or moment - int(stamp) < older_than:
            continue
        try:
            _erase(root, aside, environ=environ)
        except (OSError, ValueError):
            shutil.rmtree(aside, ignore_errors=True)
        erased += 1
    return erased
