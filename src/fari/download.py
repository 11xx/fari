"""Stream setup artifacts to private temporary files on the target filesystem."""

import hashlib
import http.client
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matches(path: Path, expected: str) -> bool:
    return not path.is_symlink() and path.is_file() and digest(path) == expected


def acquire(target: Path, expected: str, url: str | None) -> Path:
    """Reuse verified bytes, retry transient transfers and publish only a match."""
    if matches(target, expected):
        return target
    if url is None:
        raise ValueError(f"missing or corrupt archive entry {target}, run `make synth` online")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "fari"})
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
            partial = Path(output.name)
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    checksum = hashlib.sha256()
                    while block := response.read(1 << 20):
                        checksum.update(block)
                        output.write(block)
                if checksum.hexdigest() != expected:
                    raise ValueError(f"{target.name} does not match its pinned digest")
                output.flush()
                os.fsync(output.fileno())
                output.close()
                partial.replace(target)
                return target
            except urllib.error.HTTPError as error:
                if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                    raise
            except (
                urllib.error.URLError,
                ConnectionError,
                TimeoutError,
                http.client.IncompleteRead,
            ):
                if attempt == 2:
                    raise
            finally:
                partial.unlink(missing_ok=True)
        time.sleep(2**attempt)
    raise AssertionError("unreachable")
