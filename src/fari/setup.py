"""Build a relocatable synthesis environment from a local artifact archive."""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from . import engine, runtime, synth
from .download import acquire, digest, matches

# The pinned docopt release has no wheel. Its build runs offline with the
# setuptools and packaging wheels from the same hash-checked requirements.
DOCOPT = (
    "https://files.pythonhosted.org/packages/a2/55/8f8cab2afd404cf578136ef2cc5dfb50"
    "baa1761b68c9da1fb1e4eed343c9/docopt-0.6.2.tar.gz"
)


def requirements(path: Path) -> dict[str, tuple[str, set[str]]]:
    pins = {}
    for line in path.read_text().replace("\\\n", " ").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        spec, *options = line.split("--hash=sha256:")
        hashes = {value.strip() for value in options}
        pin = re.fullmatch(r"([a-z0-9-]+)(?:==[\w.]+| @ https://\S+)", spec.strip())
        if not pin or not hashes or any(not re.fullmatch("[0-9a-f]{64}", h) for h in hashes):
            raise ValueError(f"expected exact pin and SHA-256 for {spec.strip()}")
        name = pin[1]
        if name in pins:
            raise ValueError(f"duplicate pin for {name}")
        pins[name] = spec.strip(), hashes
    if not pins:
        raise ValueError("empty synthesis requirements")
    return pins


def uv(*args: str | Path, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        [os.environ.get("UV", "uv"), "--no-config", *args],
        env=dict(os.environ, ORT_DISABLE_TELEMETRY="1"),
        check=True,
        text=True,
        **kwargs,
    )


def distributions(archive: Path, python: Path, offline: bool) -> dict[str, str]:
    """Select compatible wheels once. Offline installs need no index metadata."""
    pins = requirements(runtime.REQUIREMENTS)
    local = {}
    missing = {}
    for name, (spec, hashes) in pins.items():
        pattern = "*.tar.gz" if name == "docopt" else "*.whl"
        for path in (archive / name).glob(pattern):
            if path.is_file() and not path.is_symlink() and (sha := digest(path)) in hashes:
                local[name] = (path, sha)
                break
        else:
            if offline:
                raise ValueError(f"missing or corrupt archive for {name}, run `make synth` online")
            missing[name] = spec

    urls: dict[str, tuple[str, str]] = {}
    for name, spec in missing.items():
        if " @ " in spec or spec == "docopt==0.6.2":
            (sha,) = pins[name][1]
            urls[name] = (DOCOPT if name == "docopt" else spec.split(" @ ")[1], sha)
    wheels = [spec for name, spec in missing.items() if name not in urls]
    if wheels:
        result = uv(
            "pip",
            "compile",
            "--no-deps",
            "--no-build",
            "--python",
            python,
            "--format",
            "pylock.toml",
            "-",
            input="\n".join(wheels),
            stdout=subprocess.PIPE,
        )
        for package in tomllib.loads(result.stdout)["packages"]:
            name = package["name"]
            wheel = package["wheels"][0]
            if wheel["hashes"]["sha256"] not in pins[name][1]:
                raise ValueError(f"unrecognized wheel for {name}")
            urls[name] = wheel["url"], wheel["hashes"]["sha256"]

    def fetch(name: str) -> tuple[Path, str]:
        url, sha = urls[name]
        if urlsplit(url).scheme != "https":
            raise ValueError(f"expected an HTTPS archive for {name}")
        path = archive / name / Path(urlsplit(url).path).name
        return acquire(path, sha, url), sha

    if set(urls) != set(missing):
        raise ValueError("incomplete wheel selection")
    with ThreadPoolExecutor(max_workers=4) as pool:
        local.update(zip(missing, pool.map(fetch, missing), strict=True))
    return {
        name: f"{name} @ {path.as_uri()} --hash=sha256:{sha}\n"
        for name, (path, sha) in local.items()
    }


def assets(archive: Path, stage: Path, offline: bool) -> None:
    def copy(name: str) -> None:
        stored = archive / name
        expected = engine.DIGESTS[name]
        url = None if offline else engine.source_url(name)
        if not stored.exists():
            for root in (engine.legacy_cache(), synth.environment() / "kokoro"):
                source = root / name
                if matches(source, expected):
                    url = source.as_uri()
                    break
        acquire(stored, expected, url)
        target = stage / "kokoro" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(stored, target)
        engine.verified(name, stage / "kokoro")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(copy, engine.DIGESTS))


def build(stage: Path, archive: Path, python: str, offline: bool) -> None:
    options = ["--offline", "--no-python-downloads"] if offline else []
    uv("venv", "--quiet", "--relocatable", "--python", python, *options, stage)
    interpreter = stage / "bin/python"
    lock = digest(runtime.REQUIREMENTS)
    packages = distributions(archive / "packages" / lock, interpreter, offline)
    common = [
        "--offline",
        "--no-python-downloads",
        "--no-index",
        "--no-cache",
        "--require-hashes",
        "--link-mode",
        "copy",
        "--python",
        interpreter,
    ]
    with tempfile.TemporaryDirectory(dir=stage.parent) as scratch:
        bootstrap = Path(scratch) / "build.txt"
        bootstrap.write_text(packages["setuptools"] + packages["packaging"])
        uv("pip", "install", *common, "--no-build", "--no-deps", "-r", bootstrap)
        locked = Path(scratch) / "requirements.txt"
        locked.write_text("".join(packages.values()))
        uv("pip", "sync", *common, "--no-build-isolation", locked)
    uv("pip", "check", "--offline", "--no-python-downloads", "--python", interpreter)
    assets(archive / engine.REVISION, stage, offline)
    probe = runtime.probe(interpreter, "cpu", load=True)
    receipt = {
        "requirements_sha256": lock,
        "revision": engine.REVISION,
        "onnxruntime": probe["onnxruntime"],
        "python": probe["python"],
    }
    (stage / runtime.RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n")


def exchange(left: Path, right: Path) -> None:
    """Atomically exchange two nonempty directories on Linux."""
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise OSError("atomic synthesis updates require renameat2")
    at_fdcwd, rename_exchange = -100, 2
    if libc.renameat2(at_fdcwd, os.fsencode(left), at_fdcwd, os.fsencode(right), rename_exchange):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def promote(stage: Path, active: Path, previous: Path) -> None:
    if not active.exists():
        stage.rename(active)
        return
    keep_previous = False
    if previous.exists():
        try:
            runtime.probe(active / "bin/python", "cpu", load=True)
        except (OSError, ValueError, subprocess.SubprocessError):
            # A repair of a broken environment must preserve its working fallback.
            keep_previous = True
    exchange(stage, active)
    if keep_previous:
        return
    try:
        if previous.exists():
            exchange(stage, previous)
        else:
            stage.rename(previous)
    except OSError:
        exchange(stage, active)
        raise


def install(action: str, archive: Path, python: str) -> None:
    active = synth.environment()
    previous = active.with_name("synth.previous")
    active.parent.mkdir(parents=True, exist_ok=True)
    with (active.parent / "synth.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for directory in (active, previous):
            if archive.is_relative_to(directory.resolve()):
                raise ValueError("keep the archive outside synthesis environments")
        if action == "rollback":
            if not previous.is_dir():
                raise ValueError("no previous synthesis environment")
            runtime.probe(previous / "bin/python", "cpu", load=True)
            if active.exists():
                exchange(active, previous)
            else:
                previous.rename(active)
        else:
            with tempfile.TemporaryDirectory(prefix=".synth-", dir=active.parent) as scratch:
                stage = Path(scratch) / "runtime"
                build(stage, archive, python, action == "repair")
                promote(stage, active, previous)
        print(f"Synthesis environment: {active}")
        try:
            if synth.stop():
                print("Stopped the resident synthesizer. The next request starts a fresh process.")
        except OSError as error:
            print(f"fari setup: stop the resident daemon before use ({error})", file=sys.stderr)


def main() -> int:
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["install", "repair", "rollback"])
    parser.add_argument("--python", default="3.12")
    parser.add_argument(
        "--archive", type=Path, default=synth.environment().with_name("synth-archive")
    )
    args = parser.parse_args()
    try:
        action = args.action
        if action == "install" and os.environ.get("UV_OFFLINE", "").lower() in {"1", "true", "yes"}:
            action = "repair"
        install(action, args.archive.expanduser().resolve(), args.python)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"fari setup: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
