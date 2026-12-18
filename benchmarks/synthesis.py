"""Offline Kokoro benchmark. Run with the synthesis interpreter in a network namespace."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
import statistics
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fari import engine, protocol

TEXT = "A small blue boat sailed past the lighthouse.\n\nThe river curved around the quiet island."
VOICE = "af_heart"
PROVIDERS = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}


def check_provider(session, device):
    active = session.get_providers()
    if not active or active[0] != PROVIDERS[device]:
        raise RuntimeError(f"requested {device}, active providers {active}")


class OpenVinoSession:
    """Adapt the graph's first output to Engine's session interface, in a worker only."""

    def __init__(self):
        import openvino as ov

        self.model = ov.Core().compile_model(
            str(engine.model_path()), "CPU", {"INFERENCE_PRECISION_HINT": "f32"}
        )

    def run(self, outputs, inputs):
        return [self.model(inputs)[0]]


def alternate_model(device):
    vocab = json.loads((engine.model_root() / engine.TOKENIZER).read_text())["model"]["vocab"]
    if device == "cuda":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = ort.InferenceSession(
            str(engine.model_path()), sess_options=options, providers=[PROVIDERS["cuda"]]
        )
        return session, vocab
    return OpenVinoSession(), vocab


def worker(pipe, backend, count):
    """Keep the imports, model, voice and pronunciation cache local to a single trial."""
    try:
        device = "cuda" if backend == "cuda" else "cpu"
        if backend in ("openvino", "cuda"):
            engine.load_model = alternate_model
        request = dict(text=TEXT, voice=VOICE, lang="a", speed=1.0, device=device)
        model = engine.Engine()
        model.preload("a", VOICE, device)()
        if backend != "openvino":
            session, _ = model._models[device].get()
            session.disable_fallback()
            check_provider(session, device)
        for _ in range(count):
            pipe.recv()
            for frame in model.synthesize(request):
                pipe.send(frame)
            if backend != "openvino":
                check_provider(session, device)
            pipe.send(None)
    except Exception as error:
        pipe.send(f"{type(error).__name__}: {error}")
    finally:
        pipe.close()


def trial(backend, warm):
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe()
    process = context.Process(target=worker, args=(writer, backend, 1 + warm))
    result = []
    start = time.perf_counter()
    process.start()
    writer.close()
    try:
        for index in range(1 + warm):
            if index:
                start = time.perf_counter()
            reader.send(True)
            frames = []
            while True:
                if not reader.poll(120):
                    raise TimeoutError("no PCM or completion within 120 seconds")
                frame = reader.recv()
                if frame is None:
                    break
                if isinstance(frame, str):
                    raise RuntimeError(frame)
                if not frames:
                    first = time.perf_counter() - start
                frames.append(frame)
            total = time.perf_counter() - start
            if not frames or any(not f or len(f) % protocol.SAMPLE_WIDTH for f in frames):
                raise ValueError("missing or incomplete PCM")
            pcm = b"".join(frames)
            seconds = len(pcm) / (protocol.SAMPLE_RATE * protocol.SAMPLE_WIDTH)
            row = dict(
                state="warm" if index else "cold", first_audio_s=first, total_s=total,
                audio_s=seconds, audio_s_per_s=seconds / total, frames=len(frames),
                pcm_sha256=hashlib.sha256(pcm).hexdigest(),
            )
            result.append((row, pcm))
    finally:
        reader.close()
        process.join(timeout=3)
        if process.is_alive():
            process.kill()
            process.join()
        process.close()
    return result


def parity(reference, pcm):
    """Describe numerical differences without assuming that similar PCM sounds identical."""
    if not any(pcm):
        raise ValueError("silent PCM")
    delta = (len(pcm) - len(reference)) // protocol.SAMPLE_WIDTH
    rmse = None
    if not delta:
        samples = zip(struct.iter_unpack("<h", reference), struct.iter_unpack("<h", pcm))
        error = sum((a - b) ** 2 for (a,), (b,) in samples)
        rmse = math.sqrt(error / (len(pcm) // protocol.SAMPLE_WIDTH)) / 32768
    return {"identical": reference == pcm, "sample_delta": delta, "rmse_full_scale": rmse}


def measure(backend, repeats, warm, reference):
    rows = []
    for _ in range(repeats):
        for row, pcm in trial(backend, warm):
            if reference is None:
                reference = pcm
            row["vs_first_cpu"] = parity(reference, pcm)
            rows.append(row)
    medians = {
        state: {
            key: statistics.median(row[key] for row in rows if row["state"] == state)
            for key in ("first_audio_s", "total_s", "audio_s_per_s")
        }
        for state in ("cold", "warm")
    }
    return {"status": "measured", "median": medians, "samples": rows}, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warm", type=int, default=2, help="warm requests per process")
    parser.add_argument("--cuda", action="store_true", help="allow use of an available GPU")
    args = parser.parse_args()
    if min(args.repeats, args.warm) < 1:
        parser.error("--repeats and --warm must be positive")
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime as ort

    assets = {}
    for name in (engine.MODEL, engine.TOKENIZER, f"voices/{VOICE}.bin"):
        path = engine.model_root() / name
        if not path.is_file():
            parser.error(f"offline asset missing: {name}")
        with path.open("rb") as source:
            assets[name] = hashlib.file_digest(source, "sha256").hexdigest()
    if assets[engine.MODEL] != engine.MODEL_SHA256:
        parser.error("offline graph differs from the pinned model")
    providers = ort.get_available_providers()
    report = dict(
        python=sys.version.split()[0], onnxruntime=ort.__version__, providers=providers,
        text=TEXT, voice=VOICE, revision=engine.REVISION, sha256=assets,
        load_average=os.getloadavg(), repeats=args.repeats, warm=args.warm,
        threads={key: os.getenv(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
    )
    reference = None
    for backend in ("cpu", "cuda", "openvino"):
        if backend in PROVIDERS and PROVIDERS[backend] not in providers:
            report[backend] = dict(status="unavailable", reason=f"missing {PROVIDERS[backend]}")
        elif backend == "cuda" and not args.cuda:
            report[backend] = dict(status="skipped", reason="requires --cuda")
        elif backend == "openvino" and importlib.util.find_spec("openvino") is None:
            report[backend] = dict(status="unavailable", reason="openvino is not installed")
        elif backend != "cpu" and reference is None:
            report[backend] = dict(status="skipped", reason="CPU reference failed")
        else:
            try:
                report[backend], reference = measure(backend, args.repeats, args.warm, reference)
            except Exception as error:
                report[backend] = dict(status="failed", reason=f"{type(error).__name__}: {error}")
    print(json.dumps(report, indent=2))
    return int(
        report["cpu"]["status"] != "measured"
        or (args.cuda and report["cuda"]["status"] != "measured")
        or report["openvino"]["status"] == "failed"
    )


if __name__ == "__main__":
    raise SystemExit(main())
