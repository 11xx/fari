"""One capture control: select and read at once, then scroll the same region if wanted."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from fari import captures, cli, config, deletion, library, playback, region
from test_region_capture_ux import (
    _isolated_env, _launch_supervised_region, _make_fake_tools, _read_events_until, _write_exe,
)

PLACE = "100,200 500x300"
SHORT = "The harbour opens at dawn.\nGulls argue over nets.\nA keeper counts lamps.\n"
PAGE = "Harbour news\n" + SHORT + "Boats leave for open water.\n"


def _run(action: str, env: dict[str, str], *options: str, on_event: Any = None, ack: str = "ok"):
    """Run one supervised capture, answering every event that asks the overlay to make room."""
    proc, status, pcm, ack_w = _launch_supervised_region(action, env, list(options))

    def handle(event: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(proc, event)
        if ack and event["event"] == "capture_region":
            os.write(ack_w, f"{ack}\n".encode())

    try:
        events, _ = _read_events_until(status, pcm, on_event=handle)
    finally:
        for fd in (status, pcm, ack_w):
            os.close(fd)
    _, stderr = proc.communicate(timeout=10)
    return proc.returncode, [event for event in events if event["event"] != "text"], stderr


def _finish_when_capturing(proc: subprocess.Popen[str], event: dict[str, Any]) -> None:
    if event["event"] == "capturing":
        proc.send_signal(signal.SIGUSR1)


def _root(env: dict[str, str]) -> Path:
    return Path(env["XDG_DATA_HOME"]) / "fari" / "library"


def _kept(env: dict[str, str]) -> set[str]:
    return {path.name for path in (_root(env) / "readings").glob("reading_*")}


def _calls(log: Path) -> list[list[str]]:
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return [json.loads(line[5:]) for line in lines if line.startswith("argv:")]


@pytest.fixture
def tools(tmp_path: Path) -> tuple[dict[str, str], Path]:
    bin_dir, log = _make_fake_tools(tmp_path)
    _write_exe(bin_dir / "slurp", "import sys\nsys.exit('the new flow must not need slurp')\n")
    return _isolated_env(tmp_path, bin_dir), log


def test_reading_selects_at_once_and_reports_the_place_after_the_picture(tools) -> None:
    env, log = tools
    calls_at_place: list[int] = []

    def on_event(_proc: Any, event: dict[str, Any]) -> None:
        if event["event"] == "capture_region":
            calls_at_place.append(len(_calls(log)))

    code, events, stderr = _run("read", env, on_event=on_event)
    assert code == 0, stderr
    assert calls_at_place == [1]
    assert [event["event"] for event in events][:5] == [
        "selecting", "capture_region", "capturing", "ocr", "accepted",
    ]
    assert events[-1]["event"] == "complete"
    selecting, place, free, ocr = events[:4]
    assert selecting["mode"] == "single" and "clear" not in selecting
    assert (free["mode"], free["geometry"]) == ("single", PLACE)
    assert (place["mode"], place["geometry"], place["scroll"]) == ("single", PLACE, True)
    assert (ocr["mode"], ocr["geometry"]) == ("single", PLACE)
    assert _kept(env) == {ocr["reading_id"]}
    (call,) = _calls(log)
    assert call[0] == "shot" and "--geometry" not in call and call[call.index("--format") + 1] == "jxl"
    attachments = _root(env) / "readings" / ocr["reading_id"] / "attachments"
    record = json.loads((attachments / "capture.json").read_text())
    assert Path(record["path"]).parent == attachments and Path(record["path"]).is_file()
    assert Path(record["strips"][0]["path"]).is_relative_to(attachments)


def test_a_silent_overlay_holds_the_picture_only_briefly(tools) -> None:
    env, log = tools
    seen: dict[str, float] = {}
    code, _, stderr = _run(
        "read", env, ack="", on_event=lambda _p, event: seen.setdefault(event["event"], time.monotonic())
    )
    assert code == 0, stderr
    assert 0.4 < seen["capturing"] - seen["capture_region"] < 2.0
    assert len(_calls(log)) == 1


@pytest.mark.parametrize("second_fails", [False, True])
def test_a_picture_with_the_card_in_it_is_taken_again(tools, second_fails: bool) -> None:
    env, log = tools
    if second_fails:
        env["FAKE_RETAKE_FAIL"] = "1"
    code, events, stderr = _run("read", env, "--to-text", ack="retake")
    assert code == 0, stderr
    first, second = _calls(log)
    assert "--geometry" not in first and second[second.index("--geometry") + 1] == PLACE
    assert [event["event"] for event in events] == ["selecting", "capture_region", "capturing", "ocr", "recognized"]
    used = first if second_fails else second
    assert Path(events[-1]["picture_path"]).read_text() == used[used.index("-o") + 1]


@pytest.mark.parametrize("layers", ["excluded", "included", ""], ids=["left out", "not left out", "no such option"])
def test_a_card_over_the_region_moves_only_when_it_cannot_be_left_out(tools, layers: str) -> None:
    env, log = tools
    env["FAKE_LAYERS"] = layers
    asked: list[bool] = []

    proc, status, pcm, ack_w = _launch_supervised_region("read", env, ["--to-text"])

    def answer(event: dict[str, Any]) -> None:
        if event["event"] == "capture_region":
            asked.append(event.get("clear", False))
            os.write(ack_w, b"retake\n" if event.get("clear") else b"covered\n")

    try:
        events, _ = _read_events_until(status, pcm, on_event=answer)
    finally:
        for fd in (status, pcm, ack_w):
            os.close(fd)
    _, stderr = proc.communicate(timeout=10)
    assert proc.returncode == 0, stderr
    first, bare, *last = _calls(log)
    assert "--layers" not in first
    assert (bare[bare.index("--layers") + 1], bare[bare.index("--geometry") + 1]) == ("exclude", PLACE)
    if layers == "excluded":
        assert asked == [False] and not last
    else:
        assert asked == [False, True] and "--layers" not in last[0] and last[0][last[0].index("--geometry") + 1] == PLACE
    done = events[-1]
    used = last[0] if last else bare
    assert Path(done["picture_path"]).read_text() == used[used.index("-o") + 1]
    assert done["layers"] == ("excluded" if layers == "excluded" else "included")


def _scroll_under_the_card(env: dict[str, str], *options: str, on_event: Any = _finish_when_capturing):
    asked: list[bool] = []
    proc, status, pcm, ack_w = _launch_supervised_region("scroll", env, ["--geometry", PLACE, *options])

    def answer(event: dict[str, Any]) -> None:
        if event["event"] == "capture_region":
            assert event["mode"] == "scroll"
            asked.append(event.get("clear", False))
            os.write(ack_w, b"ok\n" if event.get("clear") else b"covered\n")
        on_event(proc, event)

    try:
        events, _ = _read_events_until(status, pcm, on_event=answer)
    finally:
        for fd in (status, pcm, ack_w):
            os.close(fd)
    _, stderr = proc.communicate(timeout=10)
    return proc.returncode, events, asked, stderr


@pytest.mark.parametrize("layers", ["excluded", "included", "silent", ""])
def test_a_scroll_under_the_card_starts_again_only_when_it_shows_the_card(tools, layers: str) -> None:
    env, log = tools
    env["FAKE_LAYERS"] = layers
    code, events, asked, stderr = _scroll_under_the_card(env, "--to-text")
    assert code == 0, stderr
    calls = _calls(log)
    assert calls[0][-2:] == ["--layers", "exclude"]
    if layers == "excluded":
        assert asked == [False] and len(calls) == 1
    else:
        assert asked == [False, True] and len(calls) == 2 and "--layers" not in calls[1]
    names = [event["event"] for event in events]
    assert names == ["selecting", *["capture_region"] * len(asked), "capturing", "ocr", "recognized"]
    assert events[-1]["layers"] == ("excluded" if layers == "excluded" else "included")
    assert not list(Path(events[-1]["picture_path"]).parent.rglob("left-behind.png"))


def test_a_scroll_beside_the_card_does_not_ask_to_leave_it_out(tools) -> None:
    env, log = tools
    code, _, stderr = _run("scroll", env, "--geometry", PLACE, "--to-text", on_event=_finish_when_capturing)
    assert code == 0, stderr
    (call,) = _calls(log)
    assert "--layers" not in call


@pytest.mark.parametrize("sent, code", [(signal.SIGUSR1, 0), (signal.SIGTERM, 130)])
def test_a_signal_while_a_scroll_starts_again_is_not_lost(tools, sent: signal.Signals, code: int) -> None:
    env, log = tools
    env["FAKE_LAYERS"] = "included"

    def early(proc: subprocess.Popen[str], event: dict[str, Any]) -> None:
        if event.get("clear"):
            proc.send_signal(sent)

    done, events, _, stderr = _scroll_under_the_card(env, "--to-text", on_event=early)
    assert done == code, stderr
    assert events[-1]["event"] == ("recognized" if code == 0 else "cancelled")
    assert not list((Path(env["XDG_RUNTIME_DIR"]) / "fari" / "region").glob("ready-*"))


def test_the_places_of_lines_make_paragraphs_of_a_capture(tools) -> None:
    env, log = tools
    lines = ["Harbour news", "The harbour opens at dawn, when the boats", "come in.", "A keeper counts lamps."]
    widths, tops = [120, 400, 80, 200], [0, 40, 60, 100]
    spans, start = [], 0
    for line, width, top in zip(lines, widths, tops):
        corners = [[0, top], [width, top], [width, top + 15], [0, top + 15]]
        spans.append({"kind": "line", "range": [start, start + len(line)], "polygon": corners})
        start += len(line) + 1
    env["FAKE_ROTULUS_TEXT"] = json.dumps({
        "schema": "text-recognition/1", "image": {"sha256": "0" * 64, "width": 500, "height": 300},
        "provider": {"id": "ppocr", "version": "1", "variant": "small"}, "requested": ["en"],
        "text": "\n".join(lines), "warnings": [], "spans": spans,
    })  # fmt: skip
    whole = "Harbour news\n\nThe harbour opens at dawn, when the boats come in.\n\nA keeper counts lamps.\n"
    code, events, stderr = _run("read", env, "--to-text")
    assert code == 0, stderr
    done = events[-1]
    assert (done["reader"], done["languages"], done["warnings"]) == ("ppocr/small", ["en"], [])
    assert Path(done["text_path"]).read_text() == whole
    held = Path(done["text_path"]).parent
    assert (held / "ocr.txt").read_text() == "\n".join(lines) + "\n"
    assert json.loads((held / "recognition.json").read_text())["reader"] == "ppocr/small"
    # A reading at once speaks the same paragraphs.
    code, events, stderr = _run("read", env)
    assert code == 0, stderr
    reading = _root(env) / "readings" / next(event["reading_id"] for event in events if event["event"] == "ocr")
    assert (reading / "source.txt").read_text() == whole
    assert (reading / "attachments" / "recognition.json").is_file()


def _held(env: dict[str, str]) -> list[Path]:
    return sorted((Path(env["XDG_RUNTIME_DIR"]) / "fari" / "captures").glob("*"))


@pytest.mark.parametrize("action", ["read", "scroll"])
def test_text_is_handed_over_instead_of_read(tools, action: str) -> None:
    env, _ = tools
    env["FAKE_OCR_TEXT"] = SHORT
    code, events, stderr = _run(action, env, "--geometry", PLACE, "--to-text", on_event=(
        _finish_when_capturing if action == "scroll" else None
    ))
    assert code == 0, stderr
    assert [event["event"] for event in events][-2:] == ["ocr", "recognized"]
    done = events[-1]
    (held,) = _held(env)
    assert (done["capture"], done["geometry"], done["width"]) == (held.name, PLACE, 500)
    assert done["mode"] == ("single" if action == "read" else "scroll")
    text = Path(done["text_path"]).read_text()
    assert Path(done["text_path"]).parent == held and text.split() == SHORT.split() and done["chars"] == len(text)
    assert Path(done["picture_path"]).is_file() and Path(done["picture_path"]).parent == held
    assert held.stat().st_mode & 0o777 == 0o700 and held.parent.stat().st_mode & 0o777 == 0o700
    record = region.load_capture_record(held / "capture.json")
    assert Path(record["strips"][0]["path"]).is_relative_to(held)
    assert _kept(env) == set() and len(list(held.glob("*.jxl"))) == 1


@pytest.mark.parametrize("action", ["read", "scroll"])
def test_a_capture_without_text_is_not_held(tools, action: str) -> None:
    env, _ = tools
    env["FAKE_OCR_TEXT"] = " "
    code, events, _ = _run(action, env, "--geometry", PLACE, "--to-text", on_event=(
        _finish_when_capturing if action == "scroll" else None
    ))
    assert code == 1
    assert (events[-1]["event"], events[-1]["error_class"]) == ("failed", "EmptyOCR")
    assert _held(env) == []


def test_only_the_newest_captures_are_held(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    made = [captures.create() for _ in range(captures.KEPT + 2)]
    assert sorted(captures.root().iterdir()) == made[2:]


def _speak(env: dict[str, str], *options: str) -> tuple[dict[str, Any], str]:
    done = subprocess.run(
        [sys.executable, "-m", "fari", "speak", "Words of my own.", "--json", "--no-play", "--no-window",
         "--route", "fixture:tone", "--no-prep", *options],
        env=env, capture_output=True, text=True, timeout=20, check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)["result"], done.stderr


def _capture(env: dict[str, str], text: str) -> str:
    code, events, stderr = _run("read", {**env, "FAKE_OCR_TEXT": text}, "--to-text")
    assert code == 0, stderr
    return events[-1]["capture"]


def test_spoken_text_keeps_the_captures_it_came_from(tools) -> None:
    env, _ = tools
    first, second = _capture(env, SHORT), _capture(env, PAGE)
    result, _ = _speak(env, "--capture", first, "--capture", second)
    reading = library.Reading.open(_root(env), result["reading_id"])
    assert reading.manifest["kind"] == "region"
    assert reading.source_path.read_text().strip() == "Words of my own."
    for place, text in ((reading.attachments_dir, SHORT), (reading.attachments_dir / "capture-2", PAGE)):
        assert (place / "ocr.txt").read_text() == text
        record = region.load_capture_record(place / "capture.json")
        assert Path(record["path"]).parent == place and Path(record["strips"][0]["path"]).parent == place / "strips"
    assert len(_held(env)) == 2


def test_captures_are_not_kept_with_a_reading_that_is_not(tools) -> None:
    env, _ = tools
    _speak(env, "--capture", _capture(env, SHORT), "--keep", "nothing")
    assert _kept(env) == set()


@pytest.mark.parametrize("gone", ["capture_01kdj7q3vre0rv0k4x4zjz2c2f", "../../etc"])
def test_a_capture_that_is_gone_is_told_and_the_text_still_read(tools, gone: str) -> None:
    env, _ = tools
    result, stderr = _speak(env, "--capture", gone)
    assert any(gone in notice for notice in result["notices"])
    assert library.Reading.open(_root(env), result["reading_id"]).manifest["kind"] == "speak"


def test_the_terminal_prints_the_text_of_a_region_or_a_page(tools) -> None:
    env, log = tools
    command = [sys.executable, "-m", "fari", "region"]
    env["FAKE_OCR_TEXT"] = SHORT
    short = subprocess.run([*command, "--to-text"], env=env, capture_output=True, text=True, timeout=20, check=True)
    assert short.stdout.split() == SHORT.split()
    page = subprocess.Popen([*command, "scroll", "--geometry", PLACE, "--to-text"], env=env, stdout=-1, text=True)
    deadline = time.monotonic() + 10.0
    while "scroll_start:" not in log.read_text():
        assert time.monotonic() < deadline
        time.sleep(0.02)
    time.sleep(0.2)  # the capture installs its signal handlers right after it says it started
    subprocess.run(command, env=env, capture_output=True, timeout=20, check=True)
    assert page.communicate(timeout=10)[0].split() == SHORT.split() and page.returncode == 0
    assert _kept(env) == set()


def test_the_overlay_is_told_what_to_do_with_captured_text() -> None:
    assert config.coerce("region", "then", " Read ", "text") == "read"
    with pytest.raises(ValueError):
        config.coerce("region", "then", "both", "text")
    assert config.coerce("region", "next", " Replace ", "add") == "replace"
    with pytest.raises(ValueError):
        config.coerce("region", "next", "read", "add")
    assert playback.build_ui_snapshot(config.DEFAULTS)["settings"]["region.then"]["value"] == "text"
    assert playback.build_ui_snapshot(config.DEFAULTS)["settings"]["region.next"]["value"] == "add"


def test_a_cancelled_selection_leaves_nothing(tools) -> None:
    env, _ = tools
    env["FAKE_SELECT_CANCEL"] = "1"
    code, events, _ = _run("read", env)
    assert code == 130
    assert [event["event"] for event in events] == ["selecting", "cancelled"]
    assert _kept(env) == set()


def test_an_unkept_reading_names_no_reading(tools) -> None:
    env, _ = tools
    code, events, stderr = _run("read", env, "--keep", "nothing")
    assert code == 0, stderr
    assert "reading_id" not in next(event for event in events if event["event"] == "ocr")
    assert _kept(env) == set()


def test_another_capture_tool_selects_with_slurp_and_reports_the_same_events(tmp_path: Path) -> None:
    bin_dir, log = _make_fake_tools(tmp_path)
    (bin_dir / "rotulus").rename(bin_dir / "othershot")
    env = _isolated_env(tmp_path, bin_dir)
    env["FARI_REGION_CAPTURE_BIN"] = str(bin_dir / "othershot")
    code, events, stderr = _run("read", env)
    assert code == 0, stderr
    assert [event["event"] for event in events][:4] == ["selecting", "capture_region", "capturing", "ocr"]
    (call,) = _calls(log)
    assert call[call.index("--geometry") + 1] == PLACE


def test_reading_without_a_place_finishes_a_live_scroll(tools) -> None:
    env, log = tools
    finished: list[tuple[int, list[str]]] = []

    def finish(_proc: Any, event: dict[str, Any]) -> None:
        if event["event"] == "capturing":
            code, events, _ = _run("read", env)
            finished.append((code, [e["event"] for e in events]))

    code, events, stderr = _run("scroll", env, "--geometry", PLACE, on_event=finish)
    assert code == 0, stderr
    assert finished == [(0, ["cancelled"])]
    assert events[-1]["event"] == "complete"
    assert [call[0] for call in _calls(log)] == ["scroll"]


def _short_then_page(env: dict[str, str], page: str, *options: str, on_event: Any = _finish_when_capturing):
    code, events, stderr = _run("read", {**env, "FAKE_OCR_TEXT": SHORT})
    assert code == 0, stderr
    short = next(event["reading_id"] for event in events if event["event"] == "ocr")
    code, _, _ = _run(
        "scroll", {**env, "FAKE_OCR_TEXT": page}, "--replaces", short, *options, on_event=on_event
    )
    return short, code


def test_the_whole_page_replaces_the_short_reading(tools) -> None:
    env, _ = tools
    short, code = _short_then_page(env, PAGE, "--geometry", PLACE)
    assert code == 0
    assert short not in _kept(env) and len(_kept(env)) == 1
    assert deletion.restore_reading(_root(env), short)["state"] == "restored"


@pytest.mark.parametrize(
    "page, options",
    [
        ("A different page altogether.\n", ("--geometry", PLACE)),
        (PAGE, ("--geometry", "100,200 500x301")),
        ("  \n", ("--geometry", PLACE)),
        (PAGE, ("--geometry", PLACE, "--keep", "nothing")),
    ],
    ids=["moved page", "another region", "no text", "page not kept"],
)
def test_the_short_reading_stays_when_the_page_does_not_supersede_it(tools, page, options) -> None:
    env, _ = tools
    short, _ = _short_then_page(env, page, *options)
    assert short in _kept(env)


def test_a_cancelled_scroll_replaces_nothing(tools) -> None:
    env, _ = tools

    def cancel(proc: subprocess.Popen[str], event: dict[str, Any]) -> None:
        if event["event"] == "capturing":
            proc.send_signal(signal.SIGTERM)

    short, code = _short_then_page(env, PAGE, "--geometry", PLACE, on_event=cancel)
    assert code == 130 and short in _kept(env)


def test_the_terminal_reads_scrolls_and_finishes_without_slurp(tools) -> None:
    env, log = tools
    quiet = ("--no-play", "--no-window", "--route", "fixture:tone", "--prep", "none")

    def fari(*argv: str, text: str) -> str:
        done = subprocess.run(
            [sys.executable, "-m", "fari", "region", *argv, *quiet],
            env={**env, "FAKE_OCR_TEXT": text}, capture_output=True, text=True, timeout=20, check=True,
        )
        return done.stdout.strip()

    short = Path(fari("single", text=SHORT))
    assert _kept(env) == {short.name} and "--geometry" not in _calls(log)[0]
    page = Path(fari("scroll", "--geometry", PLACE, "--replaces", short.name, text=PAGE))
    deadline = time.monotonic() + 10.0
    while len(_calls(log)) < 2 or "scroll_start:" not in log.read_text():
        assert time.monotonic() < deadline
        time.sleep(0.02)
    time.sleep(0.2)  # the capture installs its signal handlers right after it says it started
    assert fari(text=PAGE) == str(page)
    while _kept(env) != {page.name}:
        assert time.monotonic() < deadline, _kept(env)
        time.sleep(0.02)
    session = Path(env["XDG_RUNTIME_DIR"]) / "fari" / "region" / "scroll.json"
    while session.exists():
        assert time.monotonic() < deadline
        time.sleep(0.02)


@pytest.mark.parametrize("shared, same", [(8, True), (7, False)])
def test_four_lines_in_five_make_the_same_page(shared: int, same: bool) -> None:
    lines = [f"Line number {word}." for word in "one two three four five six seven eight nine ten".split()]
    page = "\n".join(line.upper().replace(".", " |") for line in lines[:shared])
    assert region.holds_text_of("\n".join(lines), page) is same


def test_an_empty_reading_is_on_no_page() -> None:
    assert not region.holds_text_of(" \n", PAGE)


def _short_reading(root: Path, *, ocr: bool = True, source: str = "region-single") -> library.Reading:
    reading = library.create_reading(root, kind="region", source=source, title_text="Region capture")
    reading.attachments_dir.mkdir()
    record = {"geometry": PLACE, "strips": [{"index": 1, "path": "strip.png", "cut_kind": "end"}]}
    (reading.attachments_dir / "capture.json").write_text(json.dumps(record))
    if ocr:
        (reading.attachments_dir / "ocr.txt").write_text(SHORT)
    return reading


def _replace(root: Path, reading_id: str) -> bool:
    return region.replace_reading(root, reading_id, geometry=PLACE, text=PAGE, region_cfg={})


@pytest.fixture
def root() -> Path:
    made = library.default_root()
    library.ensure_initialized(made)
    return made


def test_a_reading_that_is_still_settling_is_waited_for(root: Path) -> None:
    reading = _short_reading(root)
    take = library.create_take(
        reading, script_id=None, keep="everything", settings={}, synthesizer={}, audio_meta=None,
        source="region-single", title_text="Harbour",
    )
    take.phase("speaking")
    settle = threading.Timer(0.3, lambda: take.phase("cancelled"))
    settle.start()
    assert _replace(root, reading.id)
    settle.join()
    assert not reading.path.exists()


def test_a_reading_that_never_settles_stays(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(region, "REPLACE_PATIENCE_SECONDS", 0.2)
    reading = _short_reading(root)
    library.create_take(
        reading, script_id=None, keep="everything", settings={}, synthesizer={}, audio_meta=None,
        source="region-single", title_text="Harbour",
    ).phase("speaking")
    assert not _replace(root, reading.id)
    assert reading.path.is_dir()


def test_a_reading_stopped_before_its_text_was_known_is_read_again(root: Path, monkeypatch) -> None:
    monkeypatch.setattr(region, "tesseract_strip", lambda *a, **k: SHORT)
    reading = _short_reading(root, ocr=False)
    assert _replace(root, reading.id)


def test_only_short_region_readings_are_replaced(root: Path) -> None:
    scrolled = _short_reading(root, source="region-scroll")
    assert not _replace(root, scrolled.id)
    assert not _replace(root, "../../etc") and not _replace(root, "reading_unknown")
    assert scrolled.path.is_dir()


def _scroll_command(exe: str, **settings: Any) -> list[str]:
    cfg = {**config.DEFAULTS["region"], **settings}
    return region._build_rotulus_scroll_cmd(exe, PLACE, Path("a"), "jxl", Path("r"), Path("y"), cfg)


def test_rotulus_keeps_its_own_frame_rate_and_cursor_handling() -> None:
    plain = _scroll_command("/usr/bin/rotulus")
    assert "--fps" not in plain and not [word for word in plain if "cursor" in word]
    chosen = _scroll_command("rotulus", fps=30.0, mask_cursor=False)
    assert chosen[chosen.index("--fps") + 1] == "30.0"
    assert "--no-mask-cursor" in _scroll_command("scrollshot", mask_cursor=False)


def test_an_action_is_only_implied_where_none_is_named(tmp_path: Path) -> None:
    parser = cli.build_parser(tmp_path / "config.toml", config.DEFAULTS)
    assert parser.parse_args(["region"]).region_action == "read"
    asked = parser.parse_args(["region", "--keep", "nothing", "--prep", "none"])
    assert (asked.region_action, asked.keep, asked.region_prep) == ("read", "nothing", "none")
    assert parser.parse_args(["region", "status"]).region_action == "status"
    with pytest.raises(SystemExit):
        parser.parse_args(["region", "sinlge"])


def test_doctor_needs_slurp_only_for_other_capture_tools(tools, tmp_path: Path) -> None:
    env, _ = tools
    bin_dir = tmp_path / "bin"
    (bin_dir / "slurp").unlink()
    env["PATH"] = str(bin_dir)

    def doctor() -> int:
        command = [sys.executable, "-m", "fari", "region", "doctor"]
        return subprocess.run(command, env=env, capture_output=True, check=False).returncode

    assert doctor() == 0
    env["FARI_REGION_CAPTURE_BIN"] = str(_write_exe(bin_dir / "othershot", ""))
    assert doctor() == 1


def test_tesseract_runs_on_one_thread_unless_the_user_says_otherwise(monkeypatch, tmp_path):
    seen = []

    def run(cmd, **kwargs):
        seen.append(kwargs["env"]["OMP_THREAD_LIMIT"])
        return region.subprocess.CompletedProcess(cmd, 0, b"Text", b"")

    monkeypatch.setattr(region.subprocess, "run", run)
    monkeypatch.delenv("OMP_THREAD_LIMIT", raising=False)
    region.tesseract_strip(tmp_path / "strip.png")
    monkeypatch.setenv("OMP_THREAD_LIMIT", "3")
    region.tesseract_strip(tmp_path / "strip.png")
    assert seen == ["1", "3"]
