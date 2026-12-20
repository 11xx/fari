"""Tests for one-off migration script ``scripts/migrate_runs_to_library.py``."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import wave
from datetime import UTC, datetime
from pathlib import Path

from fari import ids, library, script

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "migrate_runs_to_library.py"


def _load_migrator():
    spec = importlib.util.spec_from_file_location("migrate_runs_to_library", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24_000)
        wf.writeframes(b"\x01\x02" * 2400)


def _build_fixture_runs(source_dir: Path) -> dict[str, Path]:
    source_dir.mkdir(parents=True, exist_ok=True)

    # 1. Normal Opus run with script + brief.
    normal = source_dir / "20261218T100000Z-aaa111"
    normal.mkdir()
    (normal / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "fari/run-2",
                "id": normal.name,
                "source": "file:chapter.txt",
                "title": "Normal chapter opening.",
                "created_at": "2026-12-18T10:00:00+00:00",
                "completed_at": "2026-12-18T10:00:05+00:00",
                "phase": "complete",
                "audio_seconds": 3.5,
                "synthesizer": {"engine": "kokoro-onnx", "route": "local:kokoro", "voice": "af_heart"},
                "audio": {"format": "opus", "bitrate": 24},
                "artifacts": {
                    "source": "source.txt",
                    "speech": "speech.txt",
                    "script": "script.json",
                    "brief": "brief.json",
                    "timeline": "timeline.jsonl",
                    "audio": "audio.opus",
                },
            }
        ),
        encoding="utf-8",
    )
    (normal / "source.txt").write_text("Normal chapter opening.\n", encoding="utf-8")
    (normal / "speech.txt").write_text("Normal chapter opening.\n", encoding="utf-8")
    script.write_script(
        normal / "script.json",
        [script.Segment(id="seg-0001", render_key="sha256:abc", text="Normal chapter opening.")],
    )
    script.write_brief(
        normal / "brief.json",
        script.DocumentBrief(
            kind="fiction",
            register="calm",
            narrator="narrator",
            cast=[script.CastMember(name="narrator", is_narrator=True, voices={"kokoro": "af_heart"})],
            lexicon={"Oakhaven": "OAK-hay-ven"},
        ),
    )
    (normal / "timeline.jsonl").write_text('{"schema":"fari/timeline-1","segment_id":"seg-0001"}\n', encoding="utf-8")
    (normal / "audio.opus").write_bytes(b"OggS-fake-opus")

    # 2. Region run with capture attachments and ocr.txt.
    region_dir = source_dir / "20261219T120000Z-bbb222-region-single"
    region_dir.mkdir()
    (region_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "fari/run-2",
                "id": region_dir.name,
                "source": "region-single",
                "title": "Captured screen text.",
                "created_at": "2026-12-19T12:00:00Z",
                "phase": "complete",
                "audio_seconds": 2.0,
                "synthesizer": {"engine": "kokoro-onnx", "route": "local:kokoro", "voice": "af_heart"},
                "audio": {"format": "opus", "bitrate": 24},
                "artifacts": {"speech": "speech.txt", "audio": "audio.opus"},
            }
        ),
        encoding="utf-8",
    )
    (region_dir / "ocr.txt").write_text("Captured screen text.\n", encoding="utf-8")
    (region_dir / "speech.txt").write_text("Captured screen text.\n", encoding="utf-8")
    (region_dir / "capture.png").write_bytes(b"PNG-DATA")
    (region_dir / "capture.json").write_text('{"schema":"rotulus/capture-1"}\n', encoding="utf-8")
    (region_dir / "strips").mkdir()
    (region_dir / "strips" / "strip-0001.png").write_bytes(b"STRIP-1")
    (region_dir / "audio.opus").write_bytes(b"OggS-region-opus")

    # 3. Newer run with WAV audio (no ffmpeg when originally recorded).
    wav_dir = source_dir / "20261220T010000Z-ccc333"
    wav_dir.mkdir()
    (wav_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "fari/run-2",
                "id": wav_dir.name,
                "source": "stdin",
                "title": "WAV run title.",
                "created_at": "2026-12-20T01:00:00Z",
                "phase": "complete",
                "audio_seconds": 0.1,
                "synthesizer": {"engine": "fixture", "route": "fixture:silence", "voice": "fixture"},
                "audio": {"format": "wav"},
                "artifacts": {"source": "source.txt", "speech": "speech.txt", "audio": "audio.wav"},
            }
        ),
        encoding="utf-8",
    )
    (wav_dir / "source.txt").write_text("WAV run title.\n", encoding="utf-8")
    (wav_dir / "speech.txt").write_text("WAV run title.\n", encoding="utf-8")
    _write_wav(wav_dir / "audio.wav")

    # 4. Broken runs: invalid JSON manifest and missing manifest.
    broken_json = source_dir / "20261217T080000Z-ddd444"
    broken_json.mkdir()
    (broken_json / "manifest.json").write_text("{not valid json", encoding="utf-8")

    missing_manifest = source_dir / "20261217T090000Z-eee555"
    missing_manifest.mkdir()
    (missing_manifest / "source.txt").write_text("orphan", encoding="utf-8")

    return {
        "normal": normal,
        "region": region_dir,
        "wav": wav_dir,
        "broken_json": broken_json,
        "missing_manifest": missing_manifest,
    }


def test_migration_dry_run_writes_nothing_and_apply_migrates_fixture_runs(tmp_path):
    source_dir = tmp_path / "old-runs"
    target_root = tmp_path / "migrated-library"
    report_file = tmp_path / "migration-report.json"
    fixture = _build_fixture_runs(source_dir)

    # 1. Dry-run via CLI writes nothing to target_root and reports all runs + skips.
    dry = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--source",
            str(source_dir),
            "--root",
            str(target_root),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dry_report = json.loads(dry.stdout)
    assert dry_report["dry_run"] is True
    assert not target_root.exists()
    assert len(dry_report["migrated"]) == 3
    assert len(dry_report["skipped"]) == 2
    assert {s["old_id"] for s in dry_report["skipped"]} == {
        fixture["broken_json"].name,
        fixture["missing_manifest"].name,
    }

    # 2. --apply migrates valid runs, skips broken ones, rebuilds index, and sets latest.
    applied = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--apply",
            "--source",
            str(source_dir),
            "--root",
            str(target_root),
            "--report",
            str(report_file),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(applied.stdout)
    assert report["dry_run"] is False
    assert json.loads(report_file.read_text(encoding="utf-8")) == report
    assert len(report["migrated"]) == 3
    assert len(report["skipped"]) == 2

    by_old = {item["old_id"]: item for item in report["migrated"]}

    # Normal run: reading + script (script.json + brief.json) + take + opus audio + preserved timestamp.
    n_entry = by_old[fixture["normal"].name]
    assert ids.id_time(n_entry["reading_id"]) == datetime(2026, 12, 18, 10, 0, 0, tzinfo=UTC)
    assert ids.id_time(n_entry["take_id"]) == datetime(2026, 12, 18, 10, 0, 0, tzinfo=UTC)
    n_reading = library.Reading.open(target_root, n_entry["reading_id"])
    assert n_reading.kind == "speak"
    assert n_reading.source_path.read_text(encoding="utf-8") == "Normal chapter opening.\n"
    n_take = library.Take.open_path(n_reading.take_dir(n_entry["take_id"]), root=target_root)
    assert n_take.script_path is not None and n_take.script_path.is_file()
    assert n_take.brief_path is not None and n_take.brief_path.is_file()
    assert n_take.audio is not None and n_take.audio.name == "audio.opus"
    assert n_take.manifest["lexicon"]["words"] == {"Oakhaven": "OAK-hay-ven"}

    # Region run: kind == "region", capture files under attachments/.
    r_entry = by_old[fixture["region"].name]
    r_reading = library.Reading.open(target_root, r_entry["reading_id"])
    assert r_reading.kind == "region"
    assert (r_reading.attachments_dir / "capture.png").read_bytes() == b"PNG-DATA"
    assert (r_reading.attachments_dir / "strips" / "strip-0001.png").read_bytes() == b"STRIP-1"
    assert (r_reading.attachments_dir / "ocr.txt").read_text(encoding="utf-8") == "Captured screen text.\n"
    assert r_reading.source_path.read_text(encoding="utf-8") == "Captured screen text.\n"

    # WAV run: WAV audio preserved and newest -> latest symlink points here.
    w_entry = by_old[fixture["wav"].name]
    w_take = library.Take.open_path(
        target_root / "readings" / w_entry["reading_id"] / "takes" / w_entry["take_id"],
        root=target_root,
    )
    assert w_take.audio is not None and w_take.audio.name == "audio.wav"
    latest = library.latest_take(target_root)
    assert latest is not None and latest.id == w_entry["take_id"]
    assert not (target_root / "latest").readlink().is_absolute()

    # Index matches manifests and source runs tree is completely intact.
    listed = library.list_readings(target_root)
    assert len(listed) == 3
    assert listed[0]["id"] == w_entry["reading_id"]
    for orig_dir in fixture.values():
        assert orig_dir.is_dir()
    assert (fixture["normal"] / "audio.opus").read_bytes() == b"OggS-fake-opus"
    assert (fixture["wav"] / "audio.wav").is_file()
