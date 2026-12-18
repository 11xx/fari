import shutil
import tempfile
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_data_home(tmp_path, monkeypatch):
    """Keep tests from writing runs or usage receipts into the user's real data home."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))


@pytest.fixture
def runtime(monkeypatch):
    """A private runtime directory with room for a socket path.

    A socket path must fit in about a hundred bytes, which pytest's per-test
    directory under a nested TMPDIR can exceed on its own.
    """
    directory = Path(tempfile.mkdtemp(prefix="tts-", dir="/tmp"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(directory))
    yield directory
    shutil.rmtree(directory, ignore_errors=True)
