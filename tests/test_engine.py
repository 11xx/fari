"""The engine's text handling and model files, exercised without onnxruntime.

Splitting text into pieces the model accepts decides where Kokoro pauses for
breath, so it follows Kokoro's own pipeline exactly; these cases pin that
behaviour where it matters.
"""

import hashlib
import importlib.abc
import importlib.util
import json
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from fari import download, engine


@dataclass
class Token:
    text: str
    phonemes: str
    whitespace: str = " "


def sentence(words: int, mark: str = ".") -> list[Token]:
    return [Token("word", "wɜɹd") for _ in range(words)] + [Token(mark, mark)]


def test_text_within_the_limit_is_one_piece():
    tokens = sentence(10)
    assert list(engine.english_pieces(tokens)) == [engine.tokens_to_phonemes(tokens)]


def test_long_text_breaks_after_a_sentence_and_loses_nothing():
    tokens = sentence(60) + sentence(60) + sentence(10)
    pieces = list(engine.english_pieces(tokens))
    assert len(pieces) > 1
    assert all(len(piece) <= engine.MAX_PHONEMES for piece in pieces)
    assert all(piece.endswith(".") for piece in pieces)
    assert " ".join(pieces) == engine.tokens_to_phonemes(sentence(60) + sentence(60) + sentence(10))


def test_a_sentence_end_is_preferred_to_a_comma():
    tokens = sentence(40) + sentence(40, ",") + sentence(40)
    first = next(engine.english_pieces(tokens))
    assert first == engine.tokens_to_phonemes(sentence(40))


def test_a_waiting_listener_gets_short_pieces_that_grow_and_lose_nothing():
    tokens = sentence(5) + sentence(12) + sentence(4) + sentence(25) + sentence(60) + sentence(60) + sentence(60)
    whole = engine.tokens_to_phonemes(tokens)
    pieces = list(engine.english_pieces(tokens, lead=True))
    assert len(pieces[0]) < 130 and pieces[0].count(".") == 2
    assert [len(p) for p in pieces[:3]] == sorted(len(p) for p in pieces[:3])
    assert all(len(p) <= engine.MAX_PHONEMES and p.endswith(".") for p in pieces)
    assert " ".join(pieces) == whole


def test_an_opening_piece_keeps_the_closing_quote():
    tokens = sentence(20) + [Token("”", "”")] + sentence(20)
    first = next(engine.english_pieces(tokens, lead=True))
    assert first.endswith(". ”")


def test_other_languages_group_whole_sentences():
    text = "Uno. " * 200
    groups = engine.sentence_groups(text)
    assert all(len(group) <= 400 for group in groups)
    assert all(group.endswith(".") for group in groups)
    assert "".join(groups).replace(".", ". ").split() == text.split()


def test_a_fetched_file_appears_only_once_verified(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    source = tmp_path / "published"
    source.write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()
    monkeypatch.setitem(engine.DIGESTS, engine.MODEL, good)
    with pytest.raises(ValueError, match="conflicting digest"):
        engine.fetch(engine.MODEL, "0" * 64, url=source.as_uri())
    source.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest"):
        engine.fetch(engine.MODEL, url=source.as_uri())
    source.write_bytes(b"weights")
    assert list((engine.model_root() / "onnx").iterdir()) == []
    path = engine.fetch("onnx/model.onnx", good, url=source.as_uri())
    assert path.read_bytes() == b"weights"
    source.unlink()
    assert engine.fetch("onnx/model.onnx", good, url=source.as_uri()) == path


def test_a_voice_kokoro_lacks_is_named(tmp_path, monkeypatch):
    """A mistyped voice says so, rather than reporting a bare HTTP 404."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    def absent(request, timeout):
        pytest.fail("unrecognized voice reached the network")

    monkeypatch.setattr(download.urllib.request, "urlopen", absent)
    with pytest.raises(ValueError, match="no voice named 'af_hart'"):
        engine.fetch_voice("af_hart")


def test_a_missing_model_names_the_command_that_fetches_it(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="make synth"):
        engine.load_model("cpu")


def test_a_failed_load_is_raised_to_whoever_waits_for_it():
    def broken():
        raise RuntimeError("no model")

    with pytest.raises(RuntimeError, match="no model"):
        engine.Loaded(broken).get()


def test_an_unknown_language_is_refused():
    with pytest.raises(ValueError, match="language code"):
        engine.load_g2p("x")


class Imports(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Stand-ins for the synthesis packages, noting any two imported at once."""

    def __init__(self, modules: dict[str, dict]) -> None:
        self.modules = modules
        self.importing: set[int] = set()
        self.overlapped = False
        self.guard = threading.Lock()

    def find_spec(self, name, path, target=None):
        return importlib.util.spec_from_loader(name, self) if name in self.modules else None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        with self.guard:
            self.importing.add(threading.get_ident())
            self.overlapped |= len(self.importing) > 1
        time.sleep(0.1)  # long enough for any other importing thread to arrive
        module.__dict__.update(self.modules[module.__name__])
        with self.guard:
            self.importing.discard(threading.get_ident())


SYNTHESIS_PACKAGES = {
    "numpy": {
        "float32": "float32",
        "fromfile": lambda path, dtype: SimpleNamespace(reshape=lambda *shape: "pack"),
        "array": lambda values, dtype: values,
    },
    "onnxruntime": {
        "get_available_providers": lambda: ["CPUExecutionProvider"],
        "InferenceSession": lambda path, providers: "session",
    },
    "misaki": {
        "en": SimpleNamespace(G2P=lambda **options: "g2p"),
        "espeak": SimpleNamespace(EspeakFallback=lambda **options: None),
    },
}


@pytest.fixture
def synthesis_packages(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    root = engine.model_root()
    (root / "voices").mkdir(parents=True)
    (root / "voices" / "af_heart.bin").write_bytes(b"")
    (root / "onnx").mkdir()
    engine.model_path().write_bytes(b"")
    (root / engine.TOKENIZER).write_text(json.dumps({"model": {"vocab": {}}}))
    for path in root.rglob("*"):
        if path.is_file():
            monkeypatch.setitem(engine.DIGESTS, str(path.relative_to(root)), download.digest(path))
    for name in SYNTHESIS_PACKAGES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    imports = Imports({**SYNTHESIS_PACKAGES, "en_core_web_sm": {}})
    monkeypatch.setattr(sys, "meta_path", [imports, *sys.meta_path])
    yield imports
    for name in SYNTHESIS_PACKAGES:
        sys.modules.pop(name, None)


def test_a_cold_engine_never_imports_on_two_threads_at_once(synthesis_packages):
    """Two first imports of numpy at once can leave it unimportable for good."""
    request = {"text": "", "lang": "a", "voice": "af_heart", "device": "cpu", "speed": 1.0}
    assert list(engine.Engine().synthesize(request)) == []
    assert set(SYNTHESIS_PACKAGES) <= set(sys.modules)
    assert not synthesis_packages.overlapped


def test_load_voice_prefers_readonly_memmap_for_nonempty_voice_files(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    root = engine.model_root()
    (root / "voices").mkdir(parents=True)
    voice_file = root / "voices" / "af_heart.bin"
    voice_file.write_bytes(b"\x00" * (256 * 4))
    monkeypatch.setitem(engine.DIGESTS, "voices/af_heart.bin", download.digest(voice_file))

    calls = []

    class FakeNumpy:
        float32 = "float32"

        @staticmethod
        def memmap(path, dtype, mode):
            calls.append(("memmap", path, mode))
            return SimpleNamespace(reshape=lambda *shape: ("memmap_pack", shape))

        @staticmethod
        def fromfile(path, dtype):
            calls.append(("fromfile", path))
            return SimpleNamespace(reshape=lambda *shape: ("fromfile_pack", shape))

    monkeypatch.setitem(sys.modules, "numpy", FakeNumpy)
    pack = engine.load_voice("af_heart")
    assert pack == ("memmap_pack", (-1, 1, 256))
    assert calls == [("memmap", voice_file, "r")]


def test_load_model_builds_and_reuses_external_data_mmap_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    root = engine.model_root()
    (root / "onnx").mkdir(parents=True)
    model_file = engine.model_path()
    model_file.write_bytes(b"fake-onnx-model")
    tok_file = root / engine.TOKENIZER
    tok_file.write_text(json.dumps({"model": {"vocab": {"a": 1}}}), encoding="utf-8")
    monkeypatch.setitem(engine.DIGESTS, engine.MODEL, download.digest(model_file))
    monkeypatch.setitem(engine.DIGESTS, engine.TOKENIZER, download.digest(tok_file))

    session_calls = []

    class FakeGraphOpt:
        ORT_DISABLE_ALL = 0
        ORT_ENABLE_ALL = 99

    class FakeSessionOptions:
        def __init__(self):
            self.graph_optimization_level = None
            self.optimized_model_filepath = ""
            self.log_severity_level = 2
            self.entries = {}

        def add_session_config_entry(self, key, value):
            self.entries[key] = value

    def fake_session(path, sess_options=None, providers=None):
        session_calls.append((path, sess_options.graph_optimization_level if sess_options else None, dict(sess_options.entries) if sess_options else {}))
        if sess_options and sess_options.optimized_model_filepath:
            out_onnx = Path(sess_options.optimized_model_filepath)
            out_onnx.write_bytes(b"opt-graph")
            ext_name = sess_options.entries["session.optimized_model_external_initializers_file_name"]
            out_onnx.with_name(ext_name).write_bytes(b"opt-weights")
        return f"session:{Path(path).name}"

    fake_ort = SimpleNamespace(
        __version__="1.31.0",
        GraphOptimizationLevel=FakeGraphOpt,
        SessionOptions=FakeSessionOptions,
        get_available_providers=lambda: ["CPUExecutionProvider"],
        InferenceSession=fake_session,
        disable_telemetry_events=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    # First call builds external-data cache then opens the mmap'd cached model.
    sess1, vocab1 = engine.load_model("cpu")
    assert vocab1 == {"a": 1}
    assert sess1 == "session:model.onnx"
    assert len(session_calls) == 2
    assert session_calls[0][1] == FakeGraphOpt.ORT_ENABLE_ALL
    assert session_calls[1][1] == FakeGraphOpt.ORT_DISABLE_ALL

    # Second call reuses the cached external-data model directly without rebuilding.
    sess2, _ = engine.load_model("cpu")
    assert sess2 == "session:model.onnx"
    assert len(session_calls) == 3
    assert session_calls[2][1] == FakeGraphOpt.ORT_DISABLE_ALL
