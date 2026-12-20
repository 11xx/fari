"""Tests for rotulus/capture-1 ingestion (`fari region ingest`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from fari import api, cli, errors, library, region


def _isolated_env(tmp_path: Path, *, root: Path | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("FARI_"):
            env.pop(key, None)
    env["XDG_DATA_HOME"] = str(tmp_path / "xdg-data")
    env["XDG_CONFIG_HOME"] = str(tmp_path / "xdg-config")
    env["XDG_STATE_HOME"] = str(tmp_path / "xdg-state")
    env["XDG_CACHE_HOME"] = str(tmp_path / "xdg-cache")
    env["AUTHINFO"] = str(tmp_path / "authinfo-missing")
    if root is not None:
        env["FARI_ROOT"] = str(root)
    return env


def _make_capture_fixture(
    cap_dir: Path,
    *,
    relative: bool = True,
    with_archive: bool = True,
    gaps: list[dict[str, Any]] | None = None,
    geometry: str = "120,80 900x600",
) -> tuple[Path, dict[str, Any]]:
    cap_dir.mkdir(parents=True, exist_ok=True)
    strips_dir = cap_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)
    s1 = strips_dir / "strip-0001.png"
    s2 = strips_dir / "strip-0002.png"
    s1.write_bytes(b"STRIP-ONE")
    s2.write_bytes(b"STRIP-TWO")

    archive_path: str | None = None
    if with_archive:
        archive = cap_dir / "archive.jxl"
        archive.write_bytes(b"ARCHIVE-JXL")
        archive_path = "archive.jxl" if relative else str(archive)

    record: dict[str, Any] = {
        "schema": "rotulus/capture-1",
        "path": archive_path,
        "format": "jxl",
        "geometry": geometry,
        "width": 900,
        "height": 1800,
        "gaps": [] if gaps is None else gaps,
        "strips": [
            {
                "index": 1,
                "path": "strips/strip-0001.png" if relative else str(s1),
                "y_start": 0,
                "y_end": 900,
                "height": 900,
                "cut_kind": "blank_row",
            },
            {
                "index": 2,
                "path": "strips/strip-0002.png" if relative else str(s2),
                "y_start": 900,
                "y_end": 1800,
                "height": 900,
                "cut_kind": "end",
            },
        ],
        "capture": {"frames": 12, "rejected_frames": 1},
    }
    json_path = cap_dir / "capture.json"
    json_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return json_path, record


def _stub_ocr(monkeypatch: pytest.MonkeyPatch, mapping: dict[str, str] | None = None) -> list[Path]:
    seen: list[Path] = []

    def _fake_tesseract(path: Path, language: str = "eng", psm: int = 6, *, tsv: bool = False) -> str:
        seen.append(path)
        if mapping and path.name in mapping:
            return mapping[path.name]
        return f"Text from {path.name}.\n"

    monkeypatch.setattr(region, "tesseract_strip", _fake_tesseract)
    return seen


def _make_fake_tesseract_bin(bin_dir: Path) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "tesseract"
    exe.write_text(
        f"""#!{sys.executable}
import sys
from pathlib import Path
img = Path(sys.argv[1])
print(f"OCR line from {{img.name}}.")
""",
        encoding="utf-8",
    )
    exe.chmod(0o755)
    return exe


def test_ingest_file_copies_archive_and_strips_and_rewrites_capture_json(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    library.init_root(proj)
    cap_dir = tmp_path / "external-capture"
    json_path, orig = _make_capture_fixture(cap_dir, relative=True, with_archive=True)
    seen = _stub_ocr(
        monkeypatch,
        {
            "strip-0001.png": "First paragraph line.\n",
            "strip-0002.png": "Second paragraph line.\n",
        },
    )

    cfg = api.default_config()
    cfg["region"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False

    payload = region.cmd_ingest(cfg, json_path, root=proj)
    assert payload["reading_id"].startswith("reading_")
    assert payload["take_id"].startswith("take_")
    assert payload["take_path"] is not None
    assert payload["geometry"] == "120,80 900x600"
    assert payload["gap_count"] == 0
    assert payload["strip_count"] == 2
    assert payload["text_chars"] == len("First paragraph line.\nSecond paragraph line.\n")
    assert payload["capture_path"] is not None

    reading_dir = proj / "readings" / payload["reading_id"]
    reading_doc = json.loads((reading_dir / "reading.json").read_text(encoding="utf-8"))
    assert reading_doc["kind"] == "region"
    assert reading_doc["source"] == "region-ingest"

    attachments = reading_dir / "attachments"
    stored_archive = attachments / "capture.jxl"
    stored_s1 = attachments / "strips" / "strip-0001.png"
    stored_s2 = attachments / "strips" / "strip-0002.png"
    assert stored_archive.read_bytes() == b"ARCHIVE-JXL"
    assert stored_s1.read_bytes() == b"STRIP-ONE"
    assert stored_s2.read_bytes() == b"STRIP-TWO"

    stored_capture = json.loads((attachments / "capture.json").read_text(encoding="utf-8"))
    assert stored_capture["schema"] == "rotulus/capture-1"
    assert stored_capture["path"] == str(stored_archive)
    assert stored_capture["geometry"] == orig["geometry"]
    assert stored_capture["capture"] == orig["capture"]
    assert stored_capture["gaps"] == []
    assert [s["path"] for s in stored_capture["strips"]] == [str(stored_s1), str(stored_s2)]
    assert seen == [stored_s1, stored_s2]
    assert (attachments / "ocr.txt").read_text(encoding="utf-8") == (
        "First paragraph line.\nSecond paragraph line.\n"
    )
    assert (reading_dir / "source.txt").read_text(encoding="utf-8") == (
        "First paragraph line.\nSecond paragraph line.\n"
    )


def test_ingest_stdin_cli_json_envelope(tmp_path):
    proj = tmp_path / "proj"
    library.init_root(proj)
    cap_dir = tmp_path / "piped-capture"
    _, record = _make_capture_fixture(cap_dir, relative=True, with_archive=False)
    fake_bin = _make_fake_tesseract_bin(tmp_path / "bin")
    env = _isolated_env(tmp_path, root=proj)
    env["PATH"] = f"{fake_bin.parent}:{env.get('PATH', '')}"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "fari",
            "--root",
            str(proj),
            "region",
            "ingest",
            "-",
            "--route",
            "fixture:silence",
            "--no-play",
            "--json",
        ],
        input=json.dumps(record),
        cwd=str(cap_dir),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == 1
    doc = json.loads(lines[0])
    assert doc["schema"] == "fari.result/1"
    assert doc["ok"] is True
    res = doc["result"]
    assert res["reading_id"].startswith("reading_")
    assert res["take_id"].startswith("take_")
    assert res["take_path"] is not None
    assert res["geometry"] == "120,80 900x600"
    assert res["gap_count"] == 0
    assert res["strip_count"] == 2
    assert res["text_chars"] > 0
    assert res["route"] == "fixture:silence"
    assert res["outcome"] == "complete"

    stored_capture = json.loads(Path(res["capture_path"]).read_text(encoding="utf-8"))
    assert stored_capture["path"] is None
    assert all(Path(s["path"]).is_file() for s in stored_capture["strips"])
    assert all(str(cap_dir) not in s["path"] for s in stored_capture["strips"])


def test_ingest_validation_errors(tmp_path):
    proj = tmp_path / "proj"
    library.init_root(proj)
    env = _isolated_env(tmp_path, root=proj)

    # Wrong schema -> exit 2
    bad_schema = tmp_path / "bad-schema.json"
    bad_schema.write_text(json.dumps({"schema": "other/1", "path": None, "strips": []}), encoding="utf-8")
    r_schema = subprocess.run(
        [sys.executable, "-m", "fari", "--root", str(proj), "region", "ingest", str(bad_schema), "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r_schema.returncode == 2
    d_schema = json.loads(r_schema.stdout)
    assert d_schema["ok"] is False
    assert d_schema["error"]["code"] == errors.UNSUPPORTED_SCHEMA

    # Invalid JSON -> exit 2
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    r_json = subprocess.run(
        [sys.executable, "-m", "fari", "--root", str(proj), "region", "ingest", str(bad_json), "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r_json.returncode == 2
    d_json = json.loads(r_json.stdout)
    assert d_json["ok"] is False
    assert d_json["error"]["code"] == errors.INVALID_REQUEST

    # Missing strip file -> exit 2
    missing_strip = tmp_path / "missing-strip.json"
    missing_strip.write_text(
        json.dumps(
            {
                "schema": "rotulus/capture-1",
                "path": None,
                "gaps": [],
                "strips": [{"index": 1, "path": "nope/strip-0001.png", "cut_kind": "end"}],
            }
        ),
        encoding="utf-8",
    )
    r_missing = subprocess.run(
        [sys.executable, "-m", "fari", "--root", str(proj), "region", "ingest", str(missing_strip), "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r_missing.returncode == 2
    d_missing = json.loads(r_missing.stdout)
    assert d_missing["ok"] is False
    assert d_missing["error"]["code"] == errors.INVALID_REQUEST
    assert "not found" in d_missing["error"]["message"].lower()


def test_ingest_gaps_refused_or_warned_and_continued(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    library.init_root(proj)
    gaps = [{"after_y": 900, "reason": "tracking-lost", "rejected_frames": 4}]
    json_path, _ = _make_capture_fixture(tmp_path / "gap-cap", gaps=gaps)
    _stub_ocr(monkeypatch)
    notices: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        region,
        "notify",
        lambda summary, body="", urgency="normal", tag=None: notices.append((summary, body, urgency)),
    )

    cfg = api.default_config()
    cfg["region"]["route"] = "fixture:silence"
    cfg["region"]["refuse_gaps"] = True
    cfg["speech"]["play"] = False

    with pytest.raises(errors.FariError) as exc_info:
        region.cmd_ingest(cfg, json_path, root=proj)
    assert exc_info.value.code == errors.INVALID_REQUEST
    assert exc_info.value.exit_code == 2
    assert library.list_readings(proj) == []

    cfg["region"]["refuse_gaps"] = False
    payload = region.cmd_ingest(cfg, json_path, root=proj)
    assert payload["gap_count"] == 1
    assert payload["reading_id"].startswith("reading_")
    assert notices and notices[0][2] == "critical"


def test_ingest_keep_nothing_is_ephemeral(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    library.init_root(proj)
    cap_dir = tmp_path / "eph-cap"
    json_path, _ = _make_capture_fixture(cap_dir, relative=True, with_archive=True)
    seen = _stub_ocr(monkeypatch)

    cfg = api.default_config()
    cfg["region"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False

    payload = region.cmd_ingest(cfg, json_path, root=proj, keep="nothing")
    assert payload["keep"] == "nothing"
    assert payload["reading_id"] is None
    assert payload["take_id"] is None
    assert payload["take_path"] is None
    assert payload["audio_path"] is None
    assert payload["capture_path"] is None
    assert payload["geometry"] == "120,80 900x600"
    assert payload["strip_count"] == 2
    assert payload["text_chars"] > 0
    assert seen == [
        (cap_dir / "strips" / "strip-0001.png").resolve(),
        (cap_dir / "strips" / "strip-0002.png").resolve(),
    ]
    assert library.list_readings(proj) == []


def test_region_ingest_cli_parser_accepts_region_flags(tmp_path):
    parser = cli.build_parser(tmp_path / "config.toml", api.default_config())
    parsed = parser.parse_args(
        [
            "region",
            "ingest",
            "-",
            "--ocr",
            "tesseract",
            "--language",
            "deu",
            "--psm",
            "3",
            "--refuse-gaps",
            "--keep",
            "text",
            "--no-play",
            "--route",
            "fixture:tone",
            "--json",
        ]
    )
    assert parsed.region_action == "ingest"
    assert parsed.capture_source == "-"
    assert parsed.ocr == "tesseract"
    assert parsed.language == "deu"
    assert parsed.psm == 3
    assert parsed.refuse_gaps is True
    assert parsed.keep == "text"
    assert parsed.no_play is True
    assert parsed.region_route == "fixture:tone"
    assert parsed.json is True
