"""Exercise live device removal and return on a private PipeWire graph.

Run with dbus-run-session -- python3 gui/tools/test-output.py after make gui.
Requires PipeWire tools and WirePlumber's policy-only profile.
"""

import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
from contextlib import contextmanager


@contextmanager
def running(*args, **kwargs):
    proc = subprocess.Popen(args, **kwargs)
    try:
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def wait_for(check):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(0.05)
    raise RuntimeError(f"Timed out waiting for {check}")


def sink(name, priority):
    subprocess.run(
        ["pw-cli", "create-node", "adapter",
         "{ factory.name=support.null-audio-sink media.class=Audio/Sink "
         f"node.name={name} priority.session={priority} "
         "object.linger=true audio.position=[ FL FR ] }"],
        check=True, timeout=3,
    )


def connected(name):
    graph = json.loads(subprocess.check_output(["pw-dump"], timeout=3))
    nodes = {item["id"]: item["info"]["props"].get("node.name")
             for item in graph if item["type"] == "PipeWire:Interface:Node"}
    for item in graph:
        if item["type"] != "PipeWire:Interface:Link":
            continue
        link = item["info"]
        if (link["state"] == "active" and nodes.get(link["output-node-id"]) == "mpv"
                and nodes.get(link["input-node-id"]) == name):
            return link["input-node-id"]
    return None


def exercise(root):
    binary = Path(__file__).resolve().parents[1] / "build/fari-ui"
    os.environ.update(GIO_USE_VFS="local", XDG_RUNTIME_DIR=str(root), PIPEWIRE_RUNTIME_DIR=str(root),
                      PIPEWIRE_REMOTE="pipewire-0", PULSE_SERVER=f"unix:{root}/pulse/native",
                      XDG_STATE_HOME=str(root), XDG_CONFIG_HOME=str(root), XDG_CACHE_HOME=str(root))
    (root / "fari").mkdir()
    (root / "fari/ui-state.json").write_text(json.dumps({"preferred_sink": "pipewire/DAC", "outputs": []}))
    header = struct.pack("<8sIHHII", b"FARIPCM1", 24000, 1, 2, 0, 48000)
    failed = subprocess.run(
        [binary, "--mode", "playback", "--no-window"],
        input=header + bytes(48004), capture_output=True, timeout=5,
    )
    assert failed.returncode == 1 and b"no shared audio output" in failed.stderr
    with running("pipewire"):
        wait_for((root / "pipewire-0").exists)
        with running("wireplumber", "-p", "policy"):
            sink("Desk", 1400)
            with tempfile.TemporaryFile(dir=root) as pcm:
                size = 24000 * 2 * 30
                pcm.write(struct.pack("<8sIHHII", b"FARIPCM1", 24000, 1, 2, 0, size))
                pcm.truncate(pcm.tell() + size + 4)
                pcm.seek(0)
                with running(binary, "--mode", "playback", "--no-window", stdin=pcm):
                    wait_for(lambda: connected("Desk"))
                    sink("DAC", 900)
                    dac = wait_for(lambda: connected("DAC"))
                    subprocess.run(["pw-cli", "destroy", str(dac)], check=True, timeout=3)
                    wait_for(lambda: connected("Desk"))
                    sink("DAC", 900)
                    wait_for(lambda: connected("DAC"))
                    print("Shared playback followed Desk -> DAC -> Desk -> DAC")


if __name__ == "__main__":
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fari"
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        exercise(Path(directory))
