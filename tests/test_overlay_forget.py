"""The overlay's ghost toggle, Forget, trash and Undo, carried out by the real command line."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
FARI_UI = REPO / "gui" / "build" / "fari-ui"


class Overlay:
    def __init__(self, sock: Path) -> None:
        self.sock = sock

    def send(self, verb: str, **fields: str) -> dict[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(3.0)
            conn.connect(str(self.sock))
            conn.sendall((json.dumps({"verb": verb, **fields}) + "\n").encode())
            answer = b""
            while b"\n" not in answer and (chunk := conn.recv(8192)):
                answer += chunk
        return json.loads(answer)

    def until(self, wanted: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        deadline = time.monotonic() + 15.0
        while True:
            try:
                status = self.send("status")
                if wanted(status):
                    return status
            except OSError:
                status = {}
            assert time.monotonic() < deadline, status
            time.sleep(0.03)

    def speak(self, text: str) -> dict[str, Any]:
        self.send("speak", text=text)
        return self.until(lambda s: s["has_audio"] and not s["job_running"] and s["job_state"] == "playing")


@pytest.fixture
def overlay(runtime: Path, tmp_path: Path) -> Iterator[Overlay]:
    if not os.access(FARI_UI, os.X_OK):
        pytest.skip("gui/build/fari-ui not built")
    wrapper = tmp_path / "fari"
    wrapper.write_text(f'#!/bin/sh\nexec {sys.executable} -m fari "$@"\n')
    wrapper.chmod(0o755)
    route = {"kind": "route", "id": "fixture:tone", "label": "tone", "route": "fixture:tone", "price_per_1k": 0.0}
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"default_route": "fixture:tone", "default_prep": "none", "items": [route]}))
    sock = runtime / "forget.sock"
    env = {**os.environ, "FARI_BIN": str(wrapper), "PYTHONPATH": str(REPO / "src"), "FARI_DAEMON_ENABLED": "0"}
    env.update({f"XDG_{name}_HOME": str(tmp_path / name.lower()) for name in ("DATA", "CONFIG", "STATE", "CACHE")})
    command = [str(FARI_UI), "--mode", "open", "--no-window", "--audio-device", "null", "--linger", "60"]
    command += ["--control-socket", str(sock), "--catalog-json", str(catalog)]
    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        made = Overlay(sock)
        made.until(lambda s: s["recent_state"] == "ready")
        yield made
        with contextlib.suppress(OSError):  # the test may have stopped it already
            made.send("stop")
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def _kept(tmp_path: Path) -> list[str]:
    return sorted(path.name for path in (tmp_path / "data" / "fari" / "library" / "readings").glob("reading_*"))


def _wait_kept(tmp_path: Path, wanted: list[str]) -> None:
    deadline = time.monotonic() + 10.0
    while _kept(tmp_path) != wanted:
        assert time.monotonic() < deadline, _kept(tmp_path)
        time.sleep(0.03)


def test_the_ghost_keeps_nothing_until_it_is_switched_off(overlay: Overlay, tmp_path: Path) -> None:
    assert overlay.send("keep_nothing", arg="on")["keep_nothing"] is True
    for text in ("first secret", "second secret"):
        status = overlay.speak(text)
        assert status["unkept"] is True and status["reading_id"] == ""
    assert _kept(tmp_path) == []
    assert json.loads((tmp_path / "state" / "fari" / "ui-state.json").read_text())["keep_nothing"] is True

    overlay.send("keep_nothing", arg="off")
    status = overlay.speak("an ordinary reading")
    assert status["unkept"] is False and _kept(tmp_path) == [status["reading_id"]]


def test_forget_and_trash_delete_and_undo_restores(overlay: Overlay, tmp_path: Path) -> None:
    reading = overlay.speak("a reading to forget")["reading_id"]
    status = overlay.send("forget")
    assert (status["mode"], status["has_audio"], status["undo_offered"]) == ("compose", False, True)
    _wait_kept(tmp_path, [])

    overlay.send("undo_delete")
    _wait_kept(tmp_path, [reading])
    overlay.until(lambda s: s["recent_count"] == 1 and s["recent_state"] == "ready")

    assert overlay.send("recent_delete", arg="0")["recent_count"] == 0
    _wait_kept(tmp_path, [])
    trash = tmp_path / "data" / "fari" / "library" / ".trash"
    assert [path.name.partition(".")[0] for path in trash.iterdir()] == [reading]

    # Closing the overlay ends the offer.
    overlay.send("stop")
    deadline = time.monotonic() + 10.0
    while any(trash.iterdir()):
        assert time.monotonic() < deadline
        time.sleep(0.03)
