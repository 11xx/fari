"""The server loop, exercised without Kokoro.

``serve`` only touches Kokoro when it is asked to synthesize, so its lifetime —
binding, exclusivity, ping, stop, and idle exit — is testable on any machine.
"""

import threading

import pytest

from tts import protocol, synth, synthd


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    path = synth.socket_path()
    thread = threading.Thread(
        target=synthd.serve, args=(path, 10.0, None), daemon=True
    )
    thread.start()
    for _ in range(200):
        if path.exists():
            break
        threading.Event().wait(0.01)
    yield path, thread
    synth.stop()
    thread.join(timeout=10)


def test_a_ping_is_answered_and_the_server_stays(server):
    path, thread = server
    assert synth.connect(path) is not None
    connection = synth.connect(path)
    with connection, connection.makefile("rb") as stream:
        protocol.send_request(connection, {"command": "ping"})
        assert list(protocol.read_frames(stream)) == []
    assert thread.is_alive()


def test_stop_ends_the_server_and_removes_its_socket(server):
    path, thread = server
    assert synth.stop()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert not path.exists()


def test_stopping_nothing_is_reported_rather_than_raised(server):
    _, thread = server
    assert synth.stop()
    thread.join(timeout=10)
    assert not synth.stop()


def test_a_second_server_defers_to_the_one_holding_the_lock(server):
    path, _ = server
    assert synthd.serve(path, 10.0, None) == 0
    assert path.exists()
    assert synth.connect(path) is not None


def test_the_socket_is_private_to_its_owner(server):
    path, _ = server
    assert path.stat().st_mode & 0o077 == 0
