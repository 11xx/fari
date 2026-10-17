"""The engine's text handling and model files, exercised without onnxruntime.

Splitting text into pieces the model accepts decides where Kokoro pauses for
breath, so it follows Kokoro's own pipeline exactly; these cases pin that
behaviour where it matters.
"""

import hashlib
from dataclasses import dataclass

import pytest

from tts import engine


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
    with pytest.raises(ValueError, match="digest"):
        engine.fetch("onnx/model.onnx", "0" * 64, url=source.as_uri())
    assert list((engine.model_root() / "onnx").iterdir()) == []
    path = engine.fetch("onnx/model.onnx", good, url=source.as_uri())
    assert path.read_bytes() == b"weights"
    source.unlink()
    assert engine.fetch("onnx/model.onnx", good, url=source.as_uri()) == path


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
