"""Deleting a reading removes everything it left behind, and undo brings all of it back."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from fari import cache, deletion, ids, library, timing


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("DATA", "CACHE", "STATE", "CONFIG"):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(tmp_path / name.lower()))
    made = library.default_root()
    library.ensure_initialized(made)
    return made


def _reading(root: Path, text: str, *, phase: str = "complete") -> tuple[library.Take, list[Path]]:
    """A finished reading with an audio, a timing and a prepared-text cache entry of its own."""
    reading = library.create_reading(root, kind="speak", source="text", title_text=text, source_text=text)
    script_id = ids.new_id("script")
    segment = {"id": "s1", "text": text, "render_key": f"render-{text}"}
    (reading.script_dir(script_id)).mkdir(parents=True)
    (reading.script_dir(script_id) / "script.json").write_text(json.dumps({"segments": [segment]}))
    take = library.create_take(
        reading,
        script_id=script_id,
        keep="everything",
        settings={},
        synthesizer={},
        audio_meta=None,
        source="text",
        title_text=text,
        operation={"caller": "tests", "key": text, "request_digest": "d"},
        caller="tests",
    )
    audio_key = cache.audio_cache_key(24_000, [segment["render_key"]])
    take.record_batch({"cache_key": audio_key, "segment_ids": ["s1"]})
    row = {"segment_id": "s1", "render_key": segment["render_key"], "sample_rate": 24_000}
    take.artifact("timeline", "timeline.jsonl").write_text(json.dumps(row) + "\n")
    take.phase(phase)
    take.link_latest()
    audio = cache.put_audio(audio_key, 24_000, b"\x01\x02" * 100)
    words = cache.put_timing(
        cache.timing_cache_key(segment["render_key"], 24_000, timing.ALIGNER_VERSION), {"cues": []}
    )
    prepared = cache.put_prep(f"{abs(hash(text)):064x}", {"text": f"{text}\n"})
    assert audio is not None
    return take, [audio, words, prepared]


def _listed(root: Path) -> list[str]:
    return [entry["id"] for entry in library.list_readings(root)]


def test_delete_erases_the_reading_and_only_its_cached_copies(root: Path) -> None:
    kept, kept_files = _reading(root, "The quiet harbour wakes at dawn.")
    gone, gone_files = _reading(root, "A private letter nobody should keep.")
    report = deletion.delete_reading(root, gone.reading_id)
    assert report["state"] == "deleted" and report["cache_entries"] == 3
    assert not gone.reading.path.exists() and not any(path.exists() for path in gone_files)
    assert all(path.exists() for path in kept_files)
    assert _listed(root) == [kept.reading_id]
    assert library.latest_take(root).id == kept.id == report["latest_take"]
    assert library.find_operation_take(root, "tests", "A private letter nobody should keep.") is None
    leftovers = [p for p in root.parent.parent.rglob("*") if p.is_file() and b"private letter" in p.read_bytes()]
    assert leftovers == []


def test_set_aside_hides_at_once_and_restores_everything(root: Path) -> None:
    older, _ = _reading(root, "First one.")
    take, files = _reading(root, "Second one.")
    report = deletion.delete_reading(root, take.reading_id, set_aside=True)
    assert report["state"] == "set_aside" and _listed(root) == [older.reading_id]
    assert library.reindex(root)["readings"] == 1
    assert all(path.exists() for path in files)
    assert deletion.restore_reading(root, take.reading_id)["state"] == "restored"
    assert _listed(root) == [take.reading_id, older.reading_id]
    assert library.latest_take(root).id == take.id
    assert library.find_operation_take(root, "tests", "Second one.").id == take.id
    assert library.find_reading_for_ref(root, take.id)[0].id == take.reading_id


def test_deleting_again_or_waiting_ends_the_undo(root: Path) -> None:
    first, first_files = _reading(root, "Erase me now.")
    second, second_files = _reading(root, "Erase me later.")
    deletion.delete_reading(root, first.reading_id, set_aside=True)
    assert deletion.delete_reading(root, first.reading_id)["state"] == "deleted"
    assert not any(path.exists() for path in first_files)
    with pytest.raises(FileNotFoundError):
        deletion.restore_reading(root, first.reading_id)
    deletion.delete_reading(root, second.reading_id, set_aside=True)
    assert deletion.empty_trash(root) == 0
    aside = next((root / deletion.TRASH_DIR).iterdir())
    moment = int(aside.name.rpartition(".")[2]) + deletion.UNDO_SECONDS + 1
    assert deletion.empty_trash(root, now=moment) == 1
    assert not any(path.exists() for path in second_files) and not (root / "latest").is_symlink()


def test_a_reading_still_being_made_is_refused(root: Path) -> None:
    take, _ = _reading(root, "Still speaking.", phase="speaking")
    with pytest.raises(ValueError, match="still being made"):
        deletion.delete_reading(root, take.reading_id)
    assert _listed(root) == [take.reading_id]


@pytest.mark.parametrize("reference", ["../../etc", "reading_*", "reading_01/..", ""])
def test_odd_references_touch_nothing(root: Path, reference: str) -> None:
    take, files = _reading(root, "Stay.")
    with pytest.raises((ValueError, FileNotFoundError)):
        deletion.delete_reading(root, reference)
    with pytest.raises((ValueError, FileNotFoundError)):
        deletion.restore_reading(root, reference)
    assert take.path.is_dir() and all(path.exists() for path in files)


def test_cli_delete_and_undo(root: Path) -> None:
    take, _ = _reading(root, "From the command line.")

    def run(*argv: str) -> dict:
        done = subprocess.run(
            [sys.executable, "-m", "fari", "library", *argv, "--json"], capture_output=True, text=True, check=True
        )
        return json.loads(done.stdout)["result"]

    assert run("delete", take.reading_id, "--set-aside")["state"] == "set_aside"
    assert run("restore", take.reading_id)["title"] == "From the command line."
    assert run("delete", take.id)["state"] == "deleted"
    assert _listed(root) == []
