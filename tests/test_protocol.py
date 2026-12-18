import io
import socket

import pytest

from fari import protocol


def framed(*payloads: bytes, error: str | None = None) -> io.BytesIO:
    buffer = io.BytesIO()
    for payload in payloads:
        buffer.write(protocol.LENGTH.pack(len(payload)) + payload)
    buffer.write(protocol.LENGTH.pack(0))
    trailer = b'{"ok": true}\n' if error is None else f'{{"ok": false, "error": "{error}"}}\n'.encode()
    buffer.write(trailer)
    buffer.seek(0)
    return buffer


def test_frames_are_read_back_whole():
    assert list(protocol.read_frames(framed(b"abc", b"defg"))) == [b"abc", b"defg"]


def test_a_failing_trailer_raises_after_the_frames():
    stream = framed(b"abc", error="synthesis exploded")
    frames = protocol.read_frames(stream)
    assert next(frames) == b"abc"
    with pytest.raises(RuntimeError, match="synthesis exploded"):
        next(frames)


def test_a_truncated_frame_is_an_error():
    buffer = io.BytesIO(protocol.LENGTH.pack(10) + b"short")
    with pytest.raises(ConnectionError, match="mid-frame"):
        list(protocol.read_frames(buffer))


def test_an_implausible_frame_length_is_rejected():
    buffer = io.BytesIO(protocol.LENGTH.pack(protocol.MAX_FRAME + 1))
    with pytest.raises(ValueError, match="implausible"):
        list(protocol.read_frames(buffer))


def test_a_request_round_trips_over_a_real_socket():
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    with left, right:
        protocol.send_request(left, {"text": "hello", "voice": "af_heart"})
        protocol.send_frame(left, b"\x01\x02")
        protocol.send_trailer(left, None)
        with right.makefile("rb") as source:
            assert protocol.read_line(source)["text"] == "hello"
            assert list(protocol.read_frames(source)) == [b"\x01\x02"]
