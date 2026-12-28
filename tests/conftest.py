import shutil
import socket
import tempfile
from pathlib import Path

import pytest


_connect = socket.socket.connect


def _connect_locally(self, address):
    """Refuse internet hosts, as a machine without a network would."""
    if self.family in {socket.AF_INET, socket.AF_INET6} and address[0] not in {"127.0.0.1", "::1", "localhost"}:
        raise ConnectionRefusedError(f"tests may not connect to {address[0]}")
    return _connect(self, address)


@pytest.fixture(autouse=True, scope="session")
def no_network():
    """No test reaches a provider, not even to warm a connection up."""
    patch = pytest.MonkeyPatch()
    patch.setattr(socket.socket, "connect", _connect_locally)
    yield
    patch.undo()


@pytest.fixture(autouse=True)
def isolate_data_home(tmp_path):
    """Keep tests isolated from the user's real data, config, runtime dir, and authinfo.

    The isolation uses its own MonkeyPatch rather than the test's ``monkeypatch``
    fixture, so a test that calls ``monkeypatch.undo()`` to drop its own patches
    cannot also drop the isolation and write into the user's real directories.
    """
    patch = pytest.MonkeyPatch()
    # A short path under /tmp leaves room for socket names below the length limit.
    runtime_dir = Path(tempfile.mkdtemp(prefix="fari-rt-", dir="/tmp"))
    patch.setenv("XDG_RUNTIME_DIR", str(runtime_dir))
    patch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    patch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    patch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    patch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    patch.setenv("AUTHINFO", str(tmp_path / "authinfo-missing"))
    patch.delenv("FARI_ROOT", raising=False)
    yield
    patch.undo()
    shutil.rmtree(runtime_dir, ignore_errors=True)


@pytest.fixture
def runtime(monkeypatch):
    """A private runtime directory with room for a socket path.

    A socket path must fit in about a hundred bytes, which pytest's per-test
    directory under a nested TMPDIR can exceed on its own.
    """
    directory = Path(tempfile.mkdtemp(prefix="fari-", dir="/tmp"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(directory))
    yield directory
    shutil.rmtree(directory, ignore_errors=True)
