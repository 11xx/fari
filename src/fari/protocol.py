"""Wire format shared by the synthesis daemon and its clients.

A request is one JSON line. The reply is a sequence of length-prefixed PCM
frames terminated by a zero length, then one JSON trailer line reporting
success. Framing the audio lets a client play each frame the moment it arrives
while still learning, at the end, whether synthesis completed.
"""

from __future__ import annotations

import json
import socket
import struct
from collections.abc import Iterator
from typing import IO, Any

SAMPLE_RATE = 24_000
CHANNELS = 1
SAMPLE_WIDTH = 2

LENGTH = struct.Struct("<I")
MAX_FRAME = 64 * 1024 * 1024


class SynthesisError(RuntimeError):
    """The synthesizer's own report that it could not produce the audio."""


def send_request(connection: socket.socket, request: dict[str, Any]) -> None:
    connection.sendall(json.dumps(request).encode("utf-8") + b"\n")


def read_line(source: IO[bytes]) -> dict[str, Any]:
    line = source.readline()
    if not line:
        raise ConnectionError("synthesis connection closed before a reply")
    return json.loads(line)


def send_frame(connection: socket.socket, payload: bytes) -> None:
    connection.sendall(LENGTH.pack(len(payload)) + payload)


def send_trailer(connection: socket.socket, error: str | None) -> None:
    connection.sendall(LENGTH.pack(0))
    trailer = {"ok": error is None} if error is None else {"ok": False, "error": error}
    connection.sendall(json.dumps(trailer).encode("utf-8") + b"\n")


def _read_exactly(source: IO[bytes], count: int) -> bytes:
    buffer = bytearray()
    while len(buffer) < count:
        block = source.read(count - len(buffer))
        if not block:
            raise ConnectionError("synthesis stream ended mid-frame")
        buffer += block
    return bytes(buffer)


def read_frames(source: IO[bytes]) -> Iterator[bytes]:
    """Yield PCM frames, then raise if the trailer reports a failure."""
    while True:
        size = LENGTH.unpack(_read_exactly(source, LENGTH.size))[0]
        if size == 0:
            break
        if size > MAX_FRAME:
            raise ValueError(f"synthesis frame of {size} bytes is implausible")
        yield _read_exactly(source, size)
    trailer = read_line(source)
    if not trailer.get("ok"):
        raise SynthesisError(trailer.get("error", "synthesis failed"))
