"""User-owned favorites and notes stored separately from catalog.toml."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Favorite:
    name: str
    route: str
    voice: str
    style: str = ""
    note: str = ""


def favorites_path() -> Path:
    root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return root / "fari" / "favorites.toml"


def load_favorites(path: Path | None = None) -> dict[str, Favorite]:
    target = favorites_path() if path is None else path
    if not target.exists():
        return {}
    raw = tomllib.loads(target.read_text(encoding="utf-8"))
    table = raw.get("favorites", {})
    if not isinstance(table, dict):
        return {}
    result: dict[str, Favorite] = {}
    for name, entry in table.items():
        if not isinstance(entry, dict):
            continue
        result[name] = Favorite(
            name=name,
            route=str(entry.get("route", "")),
            voice=str(entry.get("voice", "")),
            style=str(entry.get("style", "")),
            note=str(entry.get("note", "")),
        )
    return result


def save_favorite(favorite: Favorite, path: Path | None = None) -> Path:
    target = favorites_path() if path is None else path
    existing = load_favorites(target)
    existing[favorite.name] = favorite
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for name in sorted(existing):
        item = existing[name]
        lines.append(f'[favorites."{_escape(name)}"]')
        lines.append(f'route = "{_escape(item.route)}"')
        lines.append(f'voice = "{_escape(item.voice)}"')
        if item.style:
            lines.append(f'style = "{_escape(item.style)}"')
        if item.note:
            lines.append(f'note = "{_escape(item.note)}"')
        lines.append("")
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, target)
    return target


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
