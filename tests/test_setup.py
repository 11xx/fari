"""Private synthesis setup with tiny local wheels and synthetic model bytes."""

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

from fari import config, download, engine, setup, synth
from fari import runtime as diagnostics


def test_full_lock_and_pinned_assets():
    pins = setup.requirements(diagnostics.REQUIREMENTS)
    assert len(pins) == 75
    assert " @ https://" in pins["en-core-web-sm"][0]
    assert len(engine.DIGESTS) == 57
    for name, sha in engine.DIGESTS.items():
        assert name in (engine.MODEL, engine.TOKENIZER) or name.startswith("voices/")
        assert len(bytes.fromhex(sha)) == 32


def test_unhashed_pin_is_refused(tmp_path):
    lock = tmp_path / "requirements.txt"
    lock.write_text("onnxruntime==1.0\n")
    with pytest.raises(ValueError, match="SHA-256"):
        setup.requirements(lock)


def test_a_corrupt_download_cannot_replace_an_existing_file(tmp_path):
    target = tmp_path / "model"
    source = tmp_path / "source"
    target.write_bytes(b"damaged")
    source.write_bytes(b"wrong")
    sha = hashlib.sha256(b"verified").hexdigest()
    with pytest.raises(ValueError, match="digest"):
        download.acquire(target, sha, source.as_uri())
    assert target.read_bytes() == b"damaged"
    assert set(tmp_path.iterdir()) == {target, source}
    source.write_bytes(b"verified")
    assert download.acquire(target, sha, source.as_uri()).read_bytes() == b"verified"


def test_interrupted_download_is_retried_privately(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_bytes(b"ok")
    original = download.urllib.request.urlopen
    calls = []

    def flaky(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise TimeoutError
        return original(*args, **kwargs)

    monkeypatch.setattr(download.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)
    target = tmp_path / "target"
    download.acquire(target, download.digest(source), source.as_uri())
    assert len(calls) == 2
    assert target.read_bytes() == b"ok"
    assert set(tmp_path.iterdir()) == {source, target}


@pytest.mark.parametrize("asset", [engine.MODEL, engine.TOKENIZER, "voices/af_heart.bin"])
def test_speech_rejects_corrupt_cache_without_network(tmp_path, monkeypatch, asset):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))
    for name in (engine.MODEL, engine.TOKENIZER, "voices/af_heart.bin"):
        path = engine.model_root() / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"fixture")
        if name != asset:
            monkeypatch.setitem(engine.DIGESTS, name, download.digest(path))
    with pytest.raises(ValueError, match="SHA-256"):
        if asset.startswith("voices"):
            monkeypatch.setitem(sys.modules, "numpy", type("Fake", (), {"fromfile": None}))
            engine.load_voice("af_heart")
        else:
            engine.load_model("cpu")


def test_parent_env_cannot_enable_telemetry(tmp_path, runtime, monkeypatch):
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    python = tmp_path / "python"
    python.write_text(
        '#!/bin/sh\n[ "$ORT_DISABLE_TELEMETRY" = 1 ] || exit 8\n'
        'case "$*" in\n'
        "  *--once*) read -r request; printf '\\000\\000\\000\\000{\"ok\":true}\\n' ;;\n"
        "esac\n"
    )
    python.chmod(0o700)
    voice = synth.Voice("af_heart", 1.0, "a", "cpu")
    assert synth.spawn(python, synth.socket_path(), voice, 1).wait(timeout=3) == 0
    with synth._oneshot(python, voice.request("")) as stream:
        assert list(stream) == []


MODULES = {
    "setuptools": "",
    "packaging": "",
    "spacy": "",
    "en_core_web_sm": "",
    "onnxruntime": """
import os
assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
__version__ = "1.0"
def get_available_providers(): return ["CPUExecutionProvider"]
def InferenceSession(*args, **kwargs): return object()
""",
    "numpy": """
from types import SimpleNamespace
float32 = float
def fromfile(*args, **kwargs): return SimpleNamespace(reshape=lambda *shape: None)
""",
    "misaki": """
from types import SimpleNamespace
en = SimpleNamespace(G2P=lambda **kw: None)
espeak = SimpleNamespace(EspeakFallback=lambda **kw: None)
""",
}


def wheel(root: Path, module: str, code: str) -> Path:
    path = root / module.replace("_", "-") / f"{module}-1.0-py3-none-any.whl"
    path.parent.mkdir(parents=True)
    info = f"{module}-1.0.dist-info"
    with zipfile.ZipFile(path, "w") as output:
        output.writestr(f"{module}.py", code)
        output.writestr(
            f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {module}\nVersion: 1.0\n"
        )
        output.writestr(
            f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        output.writestr(f"{info}/RECORD", "")
    return path


@pytest.fixture
def archive(tmp_path, monkeypatch, runtime):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv"))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))
    archive = tmp_path / "local archive"
    lock = tmp_path / "requirements.txt"
    pins = []
    for module, code in MODULES.items():
        path = wheel(archive / "wheels", module, code)
        pins.append(f"{path.parent.name}==1.0 --hash=sha256:{download.digest(path)}\n")
    lock.write_text("".join(pins))
    monkeypatch.setattr(diagnostics, "REQUIREMENTS", lock)
    (archive / "packages").mkdir()
    (archive / "wheels").rename(archive / "packages" / download.digest(lock))
    root = tmp_path / "src"
    package = root / "fari"
    (package / "assets").mkdir(parents=True)
    for module in ("engine", "download", "breaks", "__init__"):
        shutil.copyfile(synth.package_root() / "fari" / f"{module}.py", package / f"{module}.py")
    monkeypatch.setattr(synth, "package_root", lambda: root)
    hashes = {}
    for name in (engine.MODEL, engine.TOKENIZER, "voices/af_heart.bin"):
        path = archive / engine.REVISION / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text('{"model":{"vocab":{}}}' if name == engine.TOKENIZER else "fixture")
        hashes[name] = download.digest(path)
    monkeypatch.setattr(engine, "DIGESTS", hashes)
    (package / "assets/kokoro.json").write_text(
        json.dumps({"revision": engine.REVISION, "sha256": hashes})
    )
    return archive


def test_offline_repair_rollback_and_failure(archive, monkeypatch):
    active = synth.environment()
    previous = active.with_name("synth.previous")
    setup.install("repair", archive, sys.executable)
    report = diagnostics.inspect(active / "bin/python", config.DEFAULTS["speech"])
    assert report["verification"] == "configured assets verified", report
    assert report["onnxruntime"] == "1.0"
    assert report["selected"] == ["CPUExecutionProvider"]
    (active / "marker").touch()
    setup.install("repair", archive, sys.executable)
    assert (previous / "marker").is_file()
    setup.install("rollback", archive, sys.executable)
    assert (active / "marker").is_file()
    identity = active.stat().st_ino, previous.stat().st_ino
    with monkeypatch.context() as patch:

        def fail_load(*args, **kwargs):
            raise ValueError("load failed")

        patch.setattr(diagnostics, "probe", fail_load)
        with pytest.raises(ValueError, match="load failed"):
            setup.install("repair", archive, sys.executable)
    (archive / engine.REVISION / engine.TOKENIZER).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="archive"):
        setup.install("repair", archive, sys.executable)
    next(archive.rglob("numpy-*.whl")).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="archive for numpy"):
        setup.install("repair", archive, sys.executable)
    assert identity == (active.stat().st_ino, previous.stat().st_ino)
    assert not list(active.parent.glob(".synth-*"))


def test_legacy_install_survives_an_update_and_failed_promotion(archive, monkeypatch):
    active = synth.environment()
    active.mkdir(parents=True)
    (active / "legacy").touch()
    with monkeypatch.context() as patch:

        def fail_promotion(*args):
            raise OSError("no exchange")

        patch.setattr(setup, "exchange", fail_promotion)
        with pytest.raises(OSError, match="no exchange"):
            setup.install("repair", archive, sys.executable)
    assert (active / "legacy").is_file()
    setup.install("repair", archive, sys.executable)
    assert (active.with_name("synth.previous") / "legacy").is_file()


def test_damage_does_not_displace_a_working_fallback(archive):
    active = synth.environment()
    previous = active.with_name("synth.previous")
    setup.install("repair", archive, sys.executable)
    (active / "working").touch()
    setup.install("repair", archive, sys.executable)
    (active / "kokoro" / engine.MODEL).write_bytes(b"damaged")
    setup.install("repair", archive, sys.executable)
    assert (previous / "working").exists()
    (previous / "kokoro" / engine.TOKENIZER).write_bytes(b"damaged")
    identity = active.stat().st_ino
    with pytest.raises(ValueError, match="verification"):
        setup.install("rollback", archive, sys.executable)
    assert active.stat().st_ino == identity


def test_doctor_and_status_report_private_synthesis(archive, tmp_path, monkeypatch, capsys):
    from fari import cli

    setup.install("repair", archive, sys.executable)
    monkeypatch.delenv("FARI_SYNTH_PYTHON", raising=False)
    capsys.readouterr()
    args = cli.argparse.Namespace(config_path=tmp_path / "config.toml", json=True)
    settings, _ = config.load(args.config_path, {})
    settings["speech"]["play"] = False
    settings["prep"].update(enabled=False, backend="")
    assert cli.status_cmd(args, settings) == 0
    status = json.loads(capsys.readouterr().out)["result"]
    assert status["synth"]["listening"] is False
    assert status["synth"]["runtime"]["onnxruntime"] == "1.0"
    assert status["synth"]["runtime"]["ORT_DISABLE_TELEMETRY"] == "1"
    assert status["synth"]["runtime"]["device"] == "cpu"
    assert status["resident"]["running"] is False
    assert cli.doctor(args, settings) == 0
    assert "configured assets verified" in capsys.readouterr().out
    (synth.environment() / "kokoro/voices/af_heart.bin").write_bytes(b"damaged")
    assert cli.doctor(args, settings) == 1
    assert "make synth-repair" in capsys.readouterr().out
