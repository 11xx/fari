"""The annotated example config stays loadable and in step with the built-in defaults."""

from __future__ import annotations

import re
import tomllib
from copy import deepcopy
from pathlib import Path

from fari import config

EXAMPLE = Path(__file__).resolve().parents[1] / "docs" / "config.example.toml"
SETTING = re.compile(r'^# ((?:[a-z_]+|"[^"]+") = .*|\[[a-z_."\-.A-Za-z0-9:/#]+\])$')


def _uncommented() -> str:
    return "\n".join(m.group(1) if (m := SETTING.match(line)) else line for line in EXAMPLE.read_text().splitlines())


def _load(text: str, tmp_path: Path) -> dict:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    loaded, _ = config.load(path, environ={})
    return loaded


def test_untouched_example_changes_nothing(tmp_path):
    loaded = _load(EXAMPLE.read_text(), tmp_path)
    for section, values in config.DEFAULTS.items():
        assert loaded[section] == values, section


def test_every_setting_is_documented_with_its_default(tmp_path):
    text = _uncommented()
    raw = tomllib.loads(text)
    loaded = _load(text, tmp_path)
    for section, values in config.DEFAULTS.items():
        documented = {k for k in raw.get(section, {}) if k != "voices"}
        expected = {k for k in values if k != "voices"}
        assert documented == expected, f"[{section}] missing {expected - documented}, extra {documented - expected}"
        trimmed = deepcopy(loaded[section])
        trimmed.pop("voices", None)
        defaults = {k: v for k, v in values.items() if k != "voices"}
        assert trimmed == defaults, section
    for nested in config.NESTED_SECTIONS:
        assert raw.get(nested), f"no [{nested}.<name>] example"
