"""Kokoro on onnxruntime: text to 24 kHz PCM without torch.

The model is the same 82-million-parameter Kokoro, exported to ONNX and kept on
disk. What it saves is the start: torch, transformers and the Kokoro package
together take over four seconds to import, while onnxruntime takes a tenth of
one, so a process that holds nothing can be speaking about a second after it
starts. Pronunciation still comes from misaki, as it does in Kokoro itself, and
text is split for the model the way Kokoro's own pipeline splits it.

This module runs in the synthesis environment. numpy, onnxruntime and misaki
are imported where they are used, so the rest of the package can read its
paths without carrying any of them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

REPOSITORY = "onnx-community/Kokoro-82M-v1.0-ONNX"
REVISION = "1939ad2a8e416c0acfeecc08a694d14ef25f2231"
MODEL = "onnx/model.onnx"
MODEL_SHA256 = "8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb"
TOKENIZER = "tokenizer.json"

# The longest phoneme string the model accepts in one pass.
MAX_PHONEMES = 510

# Kokoro's language codes. English goes through misaki's dictionaries; these
# go through espeak-ng.
ESPEAK_LANGUAGES = {"e": "es", "f": "fr-fr", "h": "hi", "i": "it", "p": "pt-br"}
ENGLISH = {"a": False, "b": True}  # code: british


def model_root() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "tts" / "kokoro-82m-v1.0"


def model_path() -> Path:
    return model_root() / MODEL


def source_url(name: str) -> str:
    return f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}"


def fetch(name: str, sha256: str | None = None, url: str | None = None) -> Path:
    """Download one file of the pinned model revision, unless it is present.

    The file appears under its final name only once it is complete and, where
    a digest is known, verified, so an interrupted download is never mistaken
    for a model.
    """
    target = model_root() / name
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.part")
    digest = hashlib.sha256()
    request = urllib.request.Request(url or source_url(name), headers={"User-Agent": "tts"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
        while block := response.read(1 << 20):
            digest.update(block)
            output.write(block)
    if sha256 is not None and digest.hexdigest() != sha256:
        partial.unlink()
        raise ValueError(f"{name} does not match its published digest")
    partial.replace(target)
    return target


def fetch_model() -> None:
    fetch(MODEL, MODEL_SHA256)
    fetch(TOKENIZER)


# Held while a pronunciation loader imports misaki, so loaders for two
# languages take turns; see Engine.
importing = threading.Lock()


def import_runtime() -> None:
    import numpy  # noqa: F401
    import onnxruntime  # noqa: F401


class Loaded:
    """A value built on its own thread, waited for when it is first needed.

    Given ``after``, it starts building once that load has finished, and fails
    with it.
    """

    def __init__(self, build: Callable[[], Any], after: Loaded | None = None) -> None:
        self._value: Any = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, args=(build, after), daemon=True)
        self._thread.start()

    def _run(self, build: Callable[[], Any], after: Loaded | None) -> None:
        try:
            if after is not None:
                after.get()
            self._value = build()
        except BaseException as error:  # handed to whoever asks for the value
            self._error = error

    def get(self) -> Any:
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self._value


def providers(device: str) -> list[str]:
    import onnxruntime

    available = onnxruntime.get_available_providers()
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device == "cuda":
        raise RuntimeError("CUDA was requested, but this onnxruntime has no CUDA provider")
    return ["CPUExecutionProvider"]


def load_model(device: str) -> tuple[Any, dict[str, int]]:
    path = model_path()
    tokenizer = model_root() / TOKENIZER
    if not path.exists() or not tokenizer.exists():
        raise FileNotFoundError(
            f"the Kokoro model is not in {model_root()}; `make synth` fetches it"
        )
    import onnxruntime

    vocab = json.loads(tokenizer.read_text(encoding="utf-8"))["model"]["vocab"]
    session = onnxruntime.InferenceSession(str(path), providers=providers(device))
    return session, vocab


def load_g2p(lang: str) -> Any:
    if lang in ENGLISH:
        with importing:
            from misaki import en, espeak

        british = ENGLISH[lang]
        return en.G2P(
            trf=False,
            british=british,
            fallback=espeak.EspeakFallback(british=british),
            unk="",
        )
    if lang in ESPEAK_LANGUAGES:
        with importing:
            from misaki import espeak

        return espeak.EspeakG2P(language=ESPEAK_LANGUAGES[lang])
    raise ValueError(f"unsupported Kokoro language code: {lang!r}")


def fetch_voice(name: str) -> Path:
    try:
        return fetch(f"voices/{name}.bin")
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        raise ValueError(f"Kokoro has no voice named {name!r}") from None


def load_voice(name: str) -> Any:
    """One voice's style table, or the mean of several joined by commas."""
    import numpy as np

    packs = [
        np.fromfile(fetch_voice(voice), dtype=np.float32).reshape(-1, 1, 256)
        for voice in name.split(",")
    ]
    return packs[0] if len(packs) == 1 else np.mean(np.stack(packs), axis=0)


def tokens_to_phonemes(tokens: list[Any]) -> str:
    return "".join(t.phonemes + (" " if t.whitespace else "") for t in tokens).strip()


def tokens_to_text(tokens: list[Any]) -> str:
    return "".join(t.text + t.whitespace for t in tokens).strip()


def waterfall_last(
    tokens: list[Any],
    next_count: int,
    waterfall: tuple[str, ...] = ("!.?…", ":;", ",—"),
    bumps: tuple[str, ...] = (")", "”"),
) -> int:
    """Where to end a piece: after the strongest punctuation that fits."""
    for marks in waterfall:
        cut = next(
            (i for i, t in reversed(list(enumerate(tokens))) if t.phonemes in set(marks)),
            None,
        )
        if cut is None:
            continue
        cut += 1
        if cut < len(tokens) and tokens[cut].phonemes in bumps:
            cut += 1
        if next_count - len(tokens_to_phonemes(tokens[:cut])) <= MAX_PHONEMES:
            return cut
    return len(tokens)


def english_pieces(tokens: list[Any]) -> Iterator[str]:
    """Phoneme strings short enough for one pass, split as Kokoro splits them."""
    held: list[Any] = []
    count = 0
    for token in tokens:
        token.phonemes = token.phonemes or ""
        following = token.phonemes + (" " if token.whitespace else "")
        following_count = count + len(following.rstrip())
        if following_count > MAX_PHONEMES:
            cut = waterfall_last(held, following_count)
            yield tokens_to_phonemes(held[:cut])
            held = held[cut:]
            count = len(tokens_to_phonemes(held))
            if not held:
                following = following.lstrip()
        held.append(token)
        count += len(following)
    if held:
        yield tokens_to_phonemes(held)


def sentence_groups(text: str, size: int = 400) -> list[str]:
    """Sentences gathered into pieces of about ``size`` characters."""
    parts = re.split(r"([.!?]+)", text)
    groups: list[str] = []
    current = ""
    for index in range(0, len(parts), 2):
        sentence = parts[index] + (parts[index + 1] if index + 1 < len(parts) else "")
        if len(current) + len(sentence) <= size:
            current += sentence
        else:
            if current:
                groups.append(current.strip())
            current = sentence
    if current:
        groups.append(current.strip())
    return groups or [text[i : i + size] for i in range(0, len(text), size)]


class Engine:
    """The model, pronunciation and voices one synthesis process holds.

    No two threads import at once. Two threads importing numpy for the first
    time can each find it half-initialized, and a native module left that way
    cannot be imported again for the life of the process. So numpy and
    onnxruntime are imported before any loader starts, and the pronunciation
    loaders, the only ones importing anything further, take turns.
    """

    def __init__(self) -> None:
        self._runtime = Loaded(import_runtime)
        self._models: dict[str, Loaded] = {}
        self._g2p: dict[str, Loaded] = {}
        self._voices: dict[str, Loaded] = {}
        self._lock = threading.Lock()

    def _loaded(self, table: dict[str, Loaded], key: str, build: Callable[[], Any]) -> Loaded:
        with self._lock:
            if key not in table:
                table[key] = Loaded(build, after=self._runtime)
            return table[key]

    def preload(self, lang: str, voice: str, device: str) -> Callable[[], float]:
        """Start loading everything one request needs, each on its own thread.

        The model and the pronunciation dictionaries take comparable time, so
        loading them side by side makes a cold start cost the longer of the
        two rather than their sum. The returned callable waits for all of it
        and reports how long that took.
        """
        started = time.monotonic()
        loads = [
            self._loaded(self._models, device, lambda: load_model(device)),
            self._loaded(self._g2p, lang, lambda: load_g2p(lang)),
            self._loaded(self._voices, voice, lambda: load_voice(voice)),
        ]

        def wait() -> float:
            for load in loads:
                load.get()
            return time.monotonic() - started

        return wait

    def phonemes(self, text: str, lang: str) -> Iterator[str]:
        g2p = self._loaded(self._g2p, lang, lambda: load_g2p(lang)).get()
        for paragraph in re.split(r"\n+", text.strip()):
            if not paragraph.strip():
                continue
            if lang in ENGLISH:
                _, tokens = g2p(paragraph)
                pieces: Iterator[str] = english_pieces(tokens)
            else:
                pieces = (g2p(group)[0] for group in sentence_groups(paragraph))
            for piece in pieces:
                if piece:
                    yield piece[:MAX_PHONEMES]

    def synthesize(self, request: dict) -> Iterator[bytes]:
        lang, voice, device = request["lang"], request["voice"], request["device"]
        self.preload(lang, voice, device)()
        import numpy as np

        session, vocab = self._models[device].get()
        pack = self._voices[voice].get()
        speed = np.array([float(request["speed"])], dtype=np.float32)
        for piece in self.phonemes(request["text"], lang):
            ids = [0, *(vocab[p] for p in piece if p in vocab), 0]
            audio = session.run(
                None,
                {
                    "input_ids": np.array([ids], dtype=np.int64),
                    "style": pack[len(piece) - 1],
                    "speed": speed,
                },
            )[0]
            pcm = (np.clip(audio.reshape(-1), -1.0, 1.0) * 32767).astype("<i2")
            yield pcm.tobytes()
