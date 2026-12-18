"""Durable record of one spoken run."""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import audio

SCHEMA = "fari/run-2"

# Phases a run passes through while its process is alive. A run left in one by
# a process that no longer exists was cut off without a chance to say so.
LIVE_PHASES = {"created", "speaking"}


def data_root() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "fari"


def runs_root() -> Path:
    return data_root() / "runs"


def title(text: str, limit: int = 60) -> str:
    """The opening words of ``text`` on one line, cut at a word."""
    words = " ".join(text.split())
    if len(words) <= limit:
        return words
    cut = words.rfind(" ", 0, limit)
    return words[: cut if cut > 0 else limit].rstrip(" ,;:") + "…"


def process_alive(pid: object) -> bool:
    if not isinstance(pid, int):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass
class Run:
    """A retained directory holding the source text, speech text, and audio."""

    path: Path
    manifest: dict[str, Any]

    @classmethod
    def create(cls, source: str, settings: dict[str, Any], **fields: Any) -> Run:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{stamp}-{secrets.token_hex(3)}"
        path = runs_root() / run_id
        path.mkdir(mode=0o700, parents=True)
        run = cls(
            path,
            {
                "schema": SCHEMA,
                "id": run_id,
                "source": source,
                "created_at": datetime.now(UTC).isoformat(),
                "pid": os.getpid(),
                "phase": "created",
                **fields,
                "settings": settings,
                "artifacts": {},
            },
        )
        run.write_manifest()
        run.link_latest()
        return run

    def link_latest(self) -> None:
        latest = self.path.parent.parent / "latest"
        temporary = latest.with_name(f".latest-{secrets.token_hex(3)}")
        temporary.symlink_to(self.path)
        temporary.replace(latest)

    def artifact(self, name: str, filename: str) -> Path:
        self.manifest["artifacts"][name] = filename
        self.write_manifest()
        return self.path / filename

    def phase(self, phase: str, **fields: Any) -> None:
        self.manifest["phase"] = phase
        self.manifest.update(fields)
        self.write_manifest()

    def fail(self, error: BaseException | str) -> None:
        self.phase("failed", error=str(error))

    def write_manifest(self) -> None:
        target = self.path / "manifest.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(target)

    @classmethod
    def open(cls, path: Path) -> Run:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        return cls(path, manifest)

    @property
    def state(self) -> str:
        """The recorded phase, or ``abandoned`` when its process is gone."""
        phase = str(self.manifest.get("phase", "unknown"))
        if phase in LIVE_PHASES and not process_alive(self.manifest.get("pid")):
            return "abandoned"
        return phase

    @property
    def title(self) -> str:
        """The manifest's title, or one read from the text the run kept."""
        if self.manifest.get("title"):
            return str(self.manifest["title"])
        for name in ("source", "speech"):
            filename = self.manifest.get("artifacts", {}).get(name)
            if filename and (self.path / filename).is_file():
                with (self.path / filename).open(encoding="utf-8", errors="replace") as text:
                    return title(text.read(4096))
        return ""

    @property
    def audio(self) -> Path | None:
        filename = self.manifest.get("artifacts", {}).get("audio")
        path = self.path / filename if filename else None
        return path if path is not None and path.is_file() else None

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.manifest.get("id", self.path.name),
            "state": self.state,
            "audio_seconds": self.manifest.get("audio_seconds"),
            "title": self.title,
            "path": str(self.path),
        }


def runs() -> list[Run]:
    """Every retained run with a readable manifest, oldest first."""
    root = runs_root()
    found = []
    for path in sorted(root.iterdir()) if root.is_dir() else []:
        try:
            found.append(Run.open(path))
        except (OSError, ValueError):
            continue
    return found


def find(reference: str) -> Run:
    """The run ``reference`` names: ``latest``, a path, or part of an id.

    An id is long, so its timestamp prefix or its random suffix is enough when
    no other run shares it.
    """
    if reference == "latest":
        latest = data_root() / "latest"
        if not latest.exists():
            raise FileNotFoundError("no run has been retained yet")
        return Run.open(latest.resolve())
    candidate = Path(reference).expanduser()
    if (candidate / "manifest.json").is_file():
        return Run.open(candidate)
    matches = [
        run
        for run in runs()
        if run.path.name.startswith(reference) or run.path.name.endswith(reference)
    ]
    if not matches:
        raise FileNotFoundError(f"no retained run matches {reference!r}")
    if len(matches) > 1:
        names = ", ".join(run.path.name for run in matches[:4])
        raise ValueError(f"{reference!r} matches {len(matches)} runs: {names}")
    return matches[0]


def compact(run: Run, bitrate: int) -> tuple[int, int] | None:
    """Re-encode a run's WAV audio as Opus, returning its size before and after.

    The Opus file is complete and recorded in the manifest before the WAV is
    removed, so an interruption leaves one or the other, never neither. A run
    still speaking, or with no WAV, is left alone and gives ``None``.
    """
    source = run.audio
    if source is None or source.suffix != ".wav" or run.state in LIVE_PHASES:
        return None
    target = run.path / "audio.opus"
    partial = run.path / ".audio.opus.part"
    audio.encode_opus(source, partial, bitrate)
    partial.replace(target)
    before, after = source.stat().st_size, target.stat().st_size
    run.manifest["artifacts"]["audio"] = target.name
    run.manifest["audio"] = {"format": "opus", "bitrate": bitrate}
    run.manifest["compacted_at"] = datetime.now(UTC).isoformat()
    run.write_manifest()
    source.unlink()
    return before, after


class NullRun:
    """Stand-in used when retention is switched off."""

    path = None
    manifest: dict[str, Any] = {}

    def artifact(self, name: str, filename: str) -> None:
        return None

    def phase(self, phase: str, **fields: Any) -> None:
        return None

    def fail(self, error: BaseException | str) -> None:
        return None

    def write_manifest(self) -> None:
        return None
