"""Retained runs: naming, finding, and telling a finished run from a lost one."""

import json
import shutil
import subprocess
import wave

import pytest

from fari import artifacts


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    return tmp_path


def make_run(text="The harbour was still.", **fields):
    run = artifacts.Run.create("text", {}, title=artifacts.title(text), **fields)
    run.artifact("source", "source.txt").write_text(text)
    return run


def test_a_title_is_the_opening_words_on_one_line():
    assert artifacts.title("One\n\ntwo   three") == "One two three"
    long = artifacts.title("word " * 40, limit=22)
    assert long == "word word word word…"


def test_a_run_records_its_title_and_owner(data):
    run = make_run()
    manifest = json.loads((run.path / "manifest.json").read_text())
    assert manifest["schema"] == "fari/run-2"
    assert manifest["title"] == "The harbour was still."
    assert isinstance(manifest["pid"], int)


def test_a_run_is_found_by_latest_by_either_end_of_its_id_or_by_path(data):
    first = make_run("First.")
    second = make_run("Second.")
    assert artifacts.find("latest").path == second.path
    assert artifacts.find(first.path.name[-6:]).path == first.path
    assert artifacts.find(first.path.name).path == first.path
    assert artifacts.find(str(second.path)).path == second.path


def test_a_reference_shared_by_several_runs_is_refused(data):
    make_run("First.")
    make_run("Second.")
    with pytest.raises(ValueError, match="matches 2 runs"):
        artifacts.find("20")
    with pytest.raises(FileNotFoundError):
        artifacts.find("nothing-like-it")


def test_a_run_whose_process_is_gone_reads_as_abandoned(data):
    """A killed process leaves `speaking` behind; the listing must not believe it."""
    run = make_run()
    run.phase("speaking")
    assert run.state == "speaking"
    gone = subprocess.Popen(["true"])
    gone.wait()
    run.manifest["pid"] = gone.pid
    assert run.state == "abandoned"
    run.phase("complete")
    assert run.state == "complete"


def test_a_run_without_a_recorded_title_reads_one_from_its_text(data):
    run = make_run("Words kept in the source.")
    del run.manifest["title"]
    assert run.title == "Words kept in the source."


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Opus is encoded by ffmpeg")
def test_compacting_replaces_wav_audio_with_opus(data):
    run = make_run()
    path = run.artifact("audio", "audio.wav")
    with wave.open(str(path), "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(24_000)
        recording.writeframes(b"\x00\x10" * 48_000)
    run.phase("complete")
    before, after = artifacts.compact(run, 24)
    assert after < before
    assert not path.exists()
    manifest = json.loads((run.path / "manifest.json").read_text())
    assert manifest["artifacts"]["audio"] == "audio.opus"
    assert manifest["audio"] == {"format": "opus", "bitrate": 24}
    assert (run.path / "audio.opus").read_bytes()[:4] == b"OggS"
    assert artifacts.compact(run, 24) is None


def test_a_run_still_speaking_is_not_compacted(data):
    run = make_run()
    run.artifact("audio", "audio.wav").write_bytes(b"RIFF")
    run.phase("speaking")
    assert artifacts.compact(run, 24) is None
