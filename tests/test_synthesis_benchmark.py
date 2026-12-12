"""Offline comparison rules, exercised with synthetic samples and providers."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

script = Path(__file__).resolve().parents[1] / "benchmarks" / "synthesis.py"
spec = importlib.util.spec_from_file_location("synthesis", script)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_cpu_session_cannot_be_counted_as_cuda():
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    benchmark.check_provider(session, "cpu")
    with pytest.raises(RuntimeError, match="requested cuda"):
        benchmark.check_provider(session, "cuda")


def test_pcm_parity_distinguishes_value_length_and_silence():
    pcm = b"\x00\x01\x02\x00"
    assert benchmark.parity(pcm, pcm) == {
        "identical": True, "sample_delta": 0, "rmse_full_scale": 0,
    }
    changed = benchmark.parity(pcm, b"\x01\x01\x01\x00")
    assert not changed["identical"]
    assert changed["rmse_full_scale"] == 1 / 32768
    shorter = benchmark.parity(pcm, pcm[:2])
    assert shorter["sample_delta"] == -1
    assert shorter["rmse_full_scale"] is None
    with pytest.raises(ValueError, match="silent"):
        benchmark.parity(pcm, b"\x00" * 4)


def test_openvino_uses_the_same_graph_and_first_output(monkeypatch):
    calls = []
    waveform = object()

    class Core:
        def compile_model(self, path, device, options):
            calls.append((path, device, options))

            def run(inputs):
                calls.append(inputs)
                return [waveform, object()]

            return run

    monkeypatch.setitem(benchmark.sys.modules, "openvino", SimpleNamespace(Core=Core))
    inputs = {"input_ids": [0, 1, 0], "speed": [1], "style": [0]}
    assert benchmark.OpenVinoSession().run(None, inputs) == [waveform]
    assert calls == [
        (str(benchmark.engine.model_path()), "CPU", {"INFERENCE_PRECISION_HINT": "f32"}),
        inputs,
    ]


def test_unavailable_backends_have_no_cpu_measurements(tmp_path, monkeypatch, capsys):
    import hashlib
    import json

    for name in (benchmark.engine.MODEL, benchmark.engine.TOKENIZER, "voices/af_heart.bin"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"placeholder")
    monkeypatch.setattr(benchmark.engine, "model_root", lambda: tmp_path)
    monkeypatch.setattr(benchmark.engine, "MODEL_SHA256", hashlib.sha256(b"placeholder").hexdigest())
    ort = SimpleNamespace(__version__="fixture", get_available_providers=lambda: ["CPUExecutionProvider"])
    monkeypatch.setitem(benchmark.sys.modules, "onnxruntime", ort)
    monkeypatch.setattr(benchmark.sys, "argv", ["synthesis.py", "--cuda"])
    monkeypatch.setattr(benchmark.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "1")

    def measure(backend, repeats, warm, reference):
        assert backend == "cpu"
        return {"status": "measured"}, b"\x00\x01"

    monkeypatch.setattr(benchmark, "measure", measure)
    assert benchmark.main() == 1
    report = json.loads(capsys.readouterr().out)
    for backend in ("cuda", "openvino"):
        assert report[backend]["status"] == "unavailable"
        assert "samples" not in report[backend]
