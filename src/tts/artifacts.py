"""Durable record of one spoken run."""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def data_root() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "tts"


@dataclass
class Run:
    """A retained directory holding the source text, speech text, and audio."""

    path: Path
    manifest: dict[str, Any]

    @classmethod
    def create(cls, source: str, settings: dict[str, Any]) -> Run:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{stamp}-{secrets.token_hex(3)}"
        path = data_root() / "runs" / run_id
        path.mkdir(mode=0o700, parents=True)
        run = cls(
            path,
            {
                "schema": "tts/run-1",
                "id": run_id,
                "source": source,
                "created_at": datetime.now(UTC).isoformat(),
                "phase": "created",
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
