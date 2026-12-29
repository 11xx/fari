"""Pictures that other programs hand over, taken in as held captures.

The path comes from another program and may be gone a moment later, so the file
is opened once, checked on that descriptor and copied. No message names it.
"""

from __future__ import annotations

import json
import os
import resource
import shutil
import stat
import struct
import subprocess
from pathlib import Path
from typing import Any

from . import captures, errors

MOST_BYTES = 128 * 1024 * 1024
MOST_PIXELS = 400_000_000
SCHEMA = "rotulus/capture-1"
PNG = b"\x89PNG\r\n\x1a\n"
JXL_STARTS = (b"\xff\x0a", b"\x00\x00\x00\x0cJXL \r\n\x87\n")
DECODE_SECONDS = 60.0


def _refuse(message: str) -> errors.FariError:
    return errors.FariError(errors.INVALID_REQUEST, message)


def _kind_of(head: bytes) -> tuple[str, int | None, int | None]:
    """The format of a picture that starts with ``head``, with its size where the start tells it."""
    if head.startswith(JXL_STARTS):
        return "jxl", None, None
    if not head.startswith(PNG) or head[12:16] != b"IHDR" or len(head) < 24:
        raise _refuse("that file is not a PNG or JPEG XL picture")
    width, height = struct.unpack(">II", head[16:24])
    if width == 0 or height == 0:
        raise _refuse("that picture is empty")
    if width * height > MOST_PIXELS:
        raise _refuse("that picture is too large")
    return "png", width, height


def _open_regular(path: str) -> int:
    try:
        # Without O_NONBLOCK a pipe would hold the command up before it can be refused.
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOCTTY)
    except (FileNotFoundError, NotADirectoryError):
        raise _refuse("there is no such file") from None
    except (OSError, ValueError) as err:
        reason = err.strerror if isinstance(err, OSError) and err.strerror else "not a usable path"
        raise _refuse(f"that file cannot be opened: {reason}") from None
    info = os.fstat(fd)
    if stat.S_ISREG(info.st_mode) and 0 < info.st_size <= MOST_BYTES:
        return fd
    os.close(fd)
    if not stat.S_ISREG(info.st_mode):
        raise _refuse("that is not a regular file")
    if info.st_size == 0:
        raise _refuse("that file is empty")
    raise _refuse(f"that picture is too large, the limit is {MOST_BYTES // (1024 * 1024)} MB")


def take_in(path: str) -> tuple[Path, dict[str, Any]]:
    """Copy the picture at ``path`` into a new held capture and return its directory and record."""
    with open(_open_regular(path), "rb") as source:
        head = source.read(64)
        kind, width, height = _kind_of(head)
        held = captures.create()
        try:
            copy = held / f"capture.{kind}"
            size = len(head)
            with open(copy, "xb") as out:
                out.write(head)
                while chunk := source.read(1024 * 1024):
                    size += len(chunk)
                    if size > MOST_BYTES:  # it grew since it was looked at
                        raise _refuse("that picture is too large")
                    out.write(chunk)
            record: dict[str, Any] = {
                "schema": SCHEMA,
                "path": str(copy),
                "format": kind,
                "width": width,
                "height": height,
                "strips": [],
                "gaps": [],
            }
            if kind == "png":
                record["strips"] = [_whole(copy, height)]
            (held / captures.RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        except OSError as err:
            shutil.rmtree(held, ignore_errors=True)
            raise errors.FariError(errors.STORAGE, f"cannot keep that picture: {err.strerror}") from None
        except BaseException:
            shutil.rmtree(held, ignore_errors=True)
            raise
    return held, record


def _whole(picture: Path, height: int | None) -> dict[str, Any]:
    return {"index": 1, "path": str(picture), "y_start": 0, "y_end": height or 0, "cut_kind": "end"}


def load(held: Path) -> dict[str, Any]:
    """The record of a held picture, with a PNG of the page for readers that take nothing else."""
    record: dict[str, Any] = json.loads((held / captures.RECORD).read_text(encoding="utf-8"))
    if record.get("strips") or record.get("format") != "jxl":
        return record
    page = held / "page.png"
    decoder = shutil.which("djxl")
    if decoder is None:
        return record

    def limited() -> None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (4 * MOST_BYTES, 4 * MOST_BYTES))

    try:
        subprocess.run(
            [decoder, str(record["path"]), str(page)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=DECODE_SECONDS,
            check=True,
            preexec_fn=limited,
        )
        with open(page, "rb") as decoded:
            _, record["width"], record["height"] = _kind_of(decoded.read(64))
    except (OSError, subprocess.SubprocessError, errors.FariError):
        page.unlink(missing_ok=True)  # rotulus may still read the picture as it is
        return record
    record["strips"] = [_whole(page, record["height"])]
    return record
