"""Screen captures waiting to be read, held in the runtime directory.

A capture lives in ``$XDG_RUNTIME_DIR/fari/captures/<capture id>/``: the
picture, its strips, ``capture.json``, the text as recognized (``ocr.txt``) and
the same text in paragraphs (``text.txt``). Only the newest ones are kept, and
none survives the login session.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from . import ids

KEPT = 20
RECORD = "capture.json"
RECOGNIZED = "ocr.txt"
TEXT = "text.txt"


def root() -> Path:
    configured = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    path = Path(configured) / "fari" / "captures" if configured else Path(f"/tmp/fari-captures-{os.getuid()}")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def _is_id(name: str) -> bool:
    try:
        ids.parse_id(name, "capture")
    except ValueError:
        return False
    return True


def create() -> Path:
    """Make the directory of a new capture and let go of the oldest beyond ``KEPT``."""
    base = root()
    path = base / ids.new_id("capture")
    path.mkdir(mode=0o700)
    # Identifiers sort by the time they were made.
    held = sorted(entry.name for entry in base.iterdir() if _is_id(entry.name))
    for name in held[:-KEPT]:
        shutil.rmtree(base / name, ignore_errors=True)
    return path


def held(capture_id: str) -> Path | None:
    """The directory of a capture whose picture is held, or ``None``."""
    if not _is_id(capture_id):
        return None
    path = root() / capture_id
    return path if (path / RECORD).is_file() else None


def find(capture_id: str) -> Path | None:
    """The directory of a capture whose text was recognized, or ``None`` when it is not held."""
    path = held(capture_id)
    return path if path is not None and (path / TEXT).is_file() else None
