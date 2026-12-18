"""Inspect the selected synthesis interpreter without starting a daemon."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from . import __version__, engine, synth
from .download import digest

RECEIPT = "fari-runtime.json"
LEGACY_RECEIPT = "tts-runtime.json"
REQUIREMENTS = Path(__file__).resolve().parents[2] / "synth/requirements.txt"

# Isolated mode ignores environment-based import paths, including the caller's
# site packages. The package root is the only code added to the interpreter.
PROBE = """
import importlib.util, json, sys
sys.path.insert(0, sys.argv[1])
from fari import engine
ort = engine.runtime()
for name in ("numpy", "misaki", "spacy", "en_core_web_sm"):
    if importlib.util.find_spec(name) is None:
        raise ImportError(f"missing {name}")
if sys.argv[3] == "load":
    engine.load_model(sys.argv[2])
    engine.load_voice("af_heart")
    engine.load_g2p("a")
print(json.dumps(dict(prefix=sys.prefix, python=sys.version.split()[0],
                      onnxruntime=ort.__version__, providers=ort.get_available_providers(),
                      selected=engine.providers(sys.argv[2]))))
"""


def probe(python: Path, device: str, *, load: bool = False) -> dict:
    result = subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            PROBE,
            str(synth.package_root()),
            device,
            "load" if load else "inspect",
        ],
        env=dict(os.environ, ORT_DISABLE_TELEMETRY="1"),
        check=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=90 if load else 15,
    )
    if result.returncode:
        reason = result.stderr.strip().splitlines()
        raise ValueError(reason[-1] if reason else f"interpreter exited {result.returncode}")
    lines = result.stdout.strip().splitlines()
    if not lines:
        raise ValueError("empty synthesis interpreter response")
    report = json.loads(lines[-1])
    if (
        not isinstance(report, dict)
        or not {"prefix", "python", "onnxruntime", "providers", "selected"} <= report.keys()
    ):
        raise ValueError("incomplete synthesis interpreter response")
    return report


def inspect(python: Path | None, speech: dict) -> dict:
    device = str(speech["gen_device"])
    report = {
        "fari": __version__,
        "device": device,
        "ORT_DISABLE_TELEMETRY": "1",
        "downloads": "setup only",
        "voice": str(speech["gen_voice"]),
        "revision": engine.REVISION,
        "verification": "failed",
    }
    try:
        if python is None:
            raise ValueError("no synthesis interpreter")
        report.update(probe(python, device))
        prefix = Path(report["prefix"])
        root = engine.model_root(prefix)
        report["assets"] = str(root)
        receipt = prefix / RECEIPT
        if not receipt.is_file():
            receipt = prefix / LEGACY_RECEIPT
        if receipt.is_file():
            recorded = json.loads(receipt.read_text())
            if recorded["revision"] != engine.REVISION:
                raise ValueError("Kokoro revision mismatch")
            if recorded["onnxruntime"] != report["onnxruntime"]:
                raise ValueError("ONNX Runtime version mismatch")
            report["requirements_sha256"] = recorded["requirements_sha256"]
            if REQUIREMENTS.is_file() and digest(REQUIREMENTS) != recorded["requirements_sha256"]:
                raise ValueError("installed requirements differ from checkout")
            report["packages"] = "hash checked during setup"
        else:
            report["packages"] = "legacy or external, provenance unverified"
        required = [engine.MODEL, engine.TOKENIZER]
        required.extend(engine.voice_asset(v) for v in speech["gen_voice"].split(","))
        for name in required:
            engine.verified(name, root)
        report["verification"] = "configured assets verified"
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
        report["error"] = (
            f"{error}. Check the interpreter or run `make synth-repair` / `make synth`"
        )
    return report
