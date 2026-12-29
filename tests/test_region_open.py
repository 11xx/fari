"""A picture that another program hands over is copied, checked and read like a capture."""

from __future__ import annotations

import json
import os
import shlex
import socket
import struct
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from fari import captures, errors, pictures, region
from test_region_capture_ux import _isolated_env, _launch_supervised_region, _make_fake_tools, _read_events_until

PNG = pictures.PNG + struct.pack(">I4sIIBBBBB", 13, b"IHDR", 640, 480, 8, 2, 0, 0, 0) + b"\0" * 5000
JXL = b"\xff\x0a" + b"\1" * 300


@pytest.fixture
def held_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    return tmp_path / "fari" / "captures"


class Overlay:
    """Listens like the overlay does and keeps what it was asked."""

    def __init__(self, env: dict[str, str], *, knows: bool = True) -> None:
        self.asked: list[dict[str, Any]] = []
        self.knows = knows
        where = Path(env["XDG_RUNTIME_DIR"]) / "fari" / "ui.sock"
        where.parent.mkdir(mode=0o700, exist_ok=True)
        self.listener = socket.socket(socket.AF_UNIX)
        self.listener.bind(str(where))
        self.listener.listen()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            with conn:
                request = json.loads(conn.recv(4096))
                self.asked.append(request)
                answer = {"ok": True, "capture": request.get("arg")} if self.knows else {"ok": True, "mode": "compose"}
                conn.sendall(json.dumps(answer).encode() + b"\n")


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    bin_dir, _ = _make_fake_tools(tmp_path)
    return _isolated_env(tmp_path, bin_dir) | {"FARI_UI_BIN": str(tmp_path / "no-overlay")}


def _open(env: dict[str, str], picture: Path | str, *options: str, **how: Any) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "fari", "region", "open", str(picture), *options]
    return subprocess.run(command, env=env, capture_output=True, text=True, timeout=20, **how)


@pytest.mark.parametrize(("name", "data"), [("page.png", PNG), ("no-ending", JXL)])
def test_a_picture_is_copied_with_a_record_of_its_own(held_in: Path, tmp_path: Path, name: str, data: bytes) -> None:
    given = tmp_path / name
    given.write_bytes(data)
    held, record = pictures.take_in(str(given))
    given.unlink()
    assert held.parent == held_in and held.stat().st_mode & 0o777 == 0o700
    assert captures.held(held.name) == held and captures.find(held.name) is None
    assert Path(record["path"]).parent == held and Path(record["path"]).read_bytes() == data
    stored = (held / captures.RECORD).read_text()
    assert name.partition(".")[0] not in stored and json.loads(stored) == record
    assert region.validate_capture_record(record)["path"] == record["path"]


def test_only_a_regular_picture_file_is_taken(held_in: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "secret-folder"
    folder.mkdir()
    (tmp_path / "secret-link").symlink_to(folder)
    os.mkfifo(tmp_path / "secret-pipe")
    (tmp_path / "secret-text").write_text("Words in no picture.\n" * 20)
    (tmp_path / "secret-empty").touch()
    (tmp_path / "secret-bomb").write_bytes(PNG[:16] + struct.pack(">II", 2**31, 2**31) + PNG[24:])
    said = {
        "secret-folder": "not a regular file",
        "secret-link": "not a regular file",
        "secret-pipe": "not a regular file",
        "secret-text": "not a PNG",
        "secret-empty": "empty",
        "secret-bomb": "too large",
        "secret-missing": "no such file",
        "secret-text/below": "no such file",
        "secret\0nul": "cannot be opened",
    }
    for name, reason in said.items():
        with pytest.raises(errors.FariError, match=reason) as refused:
            pictures.take_in(str(tmp_path / name))
        assert refused.value.exit_code == 2 and "secret" not in refused.value.message
    monkeypatch.setattr(pictures, "MOST_BYTES", 1024)
    (tmp_path / "secret-large").write_bytes(PNG)
    with pytest.raises(errors.FariError, match="too large"):
        pictures.take_in(str(tmp_path / "secret-large"))
    assert not held_in.exists() or not list(held_in.iterdir())


def test_the_overlay_gets_the_picture_and_the_file_may_go(env: dict[str, str], tmp_path: Path) -> None:
    overlay = Overlay(env)
    given = tmp_path / "page.png"
    given.write_bytes(PNG)
    done = _open(env, "page.png", "--json", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)["result"]
    assert overlay.asked == [{"verb": "open_picture", "arg": result["capture"]}]
    assert (result["overlay"], result["format"], result["width"], result["height"]) == ("running", "png", 640, 480)
    held = Path(env["XDG_RUNTIME_DIR"]) / "fari" / "captures" / result["capture"]
    assert (held / "capture.png").read_bytes() == PNG
    quiet = _open(env, given)
    assert (quiet.returncode, quiet.stdout, quiet.stderr) == (0, "", "")


@pytest.mark.parametrize("old", [False, True], ids=["not installed", "older than the command"])
def test_without_an_overlay_the_picture_is_not_held(env: dict[str, str], tmp_path: Path, old: bool) -> None:
    if old:
        Overlay(env, knows=False)
    (tmp_path / "page.png").write_bytes(PNG)
    done = _open(env, tmp_path / "page.png", "--json")
    error = json.loads(done.stdout)["error"]
    assert done.returncode == 6 and error["code"] == errors.DEPENDENCY
    assert ("restart it" if old else "not installed") in error["message"]
    assert not list((Path(env["XDG_RUNTIME_DIR"]) / "fari" / "captures").iterdir())


def test_closed_streams_and_the_root_directory_do_no_harm(env: dict[str, str], tmp_path: Path) -> None:
    overlay = Overlay(env)
    (tmp_path / "page.png").write_bytes(PNG)
    for options in ("", "--json"):
        line = shlex.join([sys.executable, "-m", "fari", "region", "open", str(tmp_path / "page.png")])
        done = subprocess.run(
            ["bash", "-c", f"exec {line} {options} 0<&- 1>&- 2>&-"], env=env, cwd="/", start_new_session=True, timeout=20
        )
        assert done.returncode == 0
        held = Path(env["XDG_RUNTIME_DIR"]) / "fari" / "captures" / overlay.asked[-1]["arg"]
        assert (held / "capture.png").read_bytes() == PNG
    broken = f"exec {sys.executable} -m fari region open /nothing/here 0<&- 1>&- 2>&-"
    assert subprocess.run(["bash", "-c", broken], env=env, cwd="/", timeout=20).returncode == 2


def test_the_overlay_is_started_when_it_is_away(env: dict[str, str], tmp_path: Path) -> None:
    script = tmp_path / "overlay"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, socket, sys\n"
        "s = socket.socket(socket.AF_UNIX); s.bind(sys.argv[sys.argv.index('--control-socket') + 1]); s.listen()\n"
        "c, _ = s.accept(); r = json.loads(c.recv(4096))\n"
        f"open({str(tmp_path / 'asked')!r}, 'w').write(json.dumps([sys.argv[1:3], r]))\n"
        "c.sendall(json.dumps({'ok': True, 'capture': r['arg']}).encode() + b'\\n')\n"
    )
    script.chmod(0o755)
    (tmp_path / "page.png").write_bytes(PNG)
    done = _open(env | {"FARI_UI_BIN": str(script)}, tmp_path / "page.png", "--json")
    assert done.returncode == 0, done.stdout
    result = json.loads(done.stdout)["result"]
    assert result["overlay"] == "started"
    started, request = json.loads((tmp_path / "asked").read_text())
    assert started == ["--mode", "open"] and request == {"verb": "open_picture", "arg": result["capture"]}


def _read_held(env: dict[str, str], capture: str, *options: str) -> tuple[int, list[dict[str, Any]], str]:
    proc, status, pcm, ack = _launch_supervised_region("read", env, ["--capture", capture, *options])
    try:
        events, _ = _read_events_until(status, pcm)
    finally:
        for fd in (status, pcm, ack):
            os.close(fd)
    _, stderr = proc.communicate(timeout=10)
    return proc.returncode, [event for event in events if event["event"] != "text"], stderr


def _hold(env: dict[str, str], tmp_path: Path) -> Path:
    Overlay(env)
    (tmp_path / "page.png").write_bytes(PNG)
    done = _open(env, tmp_path / "page.png", "--json")
    return Path(env["XDG_RUNTIME_DIR"]) / "fari" / "captures" / json.loads(done.stdout)["result"]["capture"]


def test_a_held_picture_is_recognized_without_a_place(env: dict[str, str], tmp_path: Path) -> None:
    held = _hold(env, tmp_path)
    code, events, stderr = _read_held(env, held.name, "--to-text")
    assert code == 0, stderr
    assert [event["event"] for event in events] == ["ocr", "recognized"]
    last = events[-1]
    assert last["capture"] == held.name and "geometry" not in last
    assert last["picture_path"] == str(held / "capture.png")
    assert Path(last["text_path"]).read_text().strip() == "Captured screen text."


def test_a_held_picture_read_at_once_is_kept_with_its_reading(env: dict[str, str], tmp_path: Path) -> None:
    held = _hold(env, tmp_path)
    code, events, stderr = _read_held(env, held.name)
    assert code == 0, stderr
    assert events[0]["event"] == "ocr" and events[-1]["event"] == "complete"
    kept = Path(env["XDG_DATA_HOME"]) / "fari" / "library" / "readings" / events[0]["reading_id"] / "attachments"
    assert (kept / "capture.png").read_bytes() == PNG and not held.exists()
    code, events, _ = _read_held(env, held.name)
    assert code == 2 and events[-1]["event"] == "failed"


def test_a_failed_reading_leaves_the_picture_for_another_try(env: dict[str, str], tmp_path: Path) -> None:
    held = _hold(env, tmp_path)
    code, events, _ = _read_held(env | {"FAKE_OCR_TEXT": " "}, held.name)
    assert code != 0 and events[-1]["error_class"] == "EmptyOCR" and held.is_dir()


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        ({"actions": [{"id": "fari-read-aloud", "enabled": True, "shown": True}], "refused": {}}, "on"),
        ({"actions": [{"id": "fari-read-aloud", "enabled": True, "shown": False}], "refused": {}}, "on, but"),
        ({"actions": [{"id": "fari-read-aloud", "enabled": False}], "refused": {}}, "off, switch it on"),
        ({"actions": [], "refused": {"/x/fari-read-aloud.json": "others can write"}}, "refused, others can write"),
        ({"actions": [], "refused": {}}, "not registered"),
        (None, None),
    ],
)
def test_doctor_tells_whether_rotulus_offers_its_pictures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: dict[str, Any] | None, said: str | None
) -> None:
    fake = tmp_path / "rotulus"
    reply = "exit 2" if answer is None else f"echo {shlex.quote(json.dumps(answer))}"
    fake.write_text(f'#!/bin/sh\n[ "$*" = "actions --json" ] || exit 9\n{reply}\n')
    fake.chmod(0o755)
    monkeypatch.setattr(region, "text_binary", lambda: str(fake))
    words = region.read_aloud_in_rotulus()
    assert words == "" if said is None else words.startswith(said)


@pytest.mark.parametrize("decoder", ["works", "fails", "is missing"])
def test_jpeg_xl_gets_a_png_for_readers_that_take_nothing_else(
    held_in: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: str
) -> None:
    (tmp_path / "page.jxl").write_bytes(JXL)
    held, _ = pictures.take_in(str(tmp_path / "page.jxl"))
    tools = tmp_path / "tools"
    tools.mkdir()
    if decoder != "is missing":
        (tmp_path / "decoded.png").write_bytes(PNG)
        copy = f"/bin/cat {tmp_path / 'decoded.png'} > \"$2\"\n" if decoder == "works" else "echo half > \"$2\"; exit 1\n"
        (tools / "djxl").write_text(f"#!/bin/sh\n{copy}")
        (tools / "djxl").chmod(0o755)
    monkeypatch.setenv("PATH", str(tools))
    record = pictures.load(held)
    if decoder == "works":
        assert Path(record["strips"][0]["path"]).read_bytes() == PNG and record["height"] == 480
    else:
        assert record["strips"] == [] and not (held / "page.png").exists()
    assert record["path"] == str(held / "capture.jxl")
