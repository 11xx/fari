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

import importlib.util
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from . import breaks
from .download import acquire, matches

MANIFEST = json.loads((Path(__file__).parent / "assets/kokoro.json").read_text())
DIGESTS = MANIFEST["sha256"]
REPOSITORY = "onnx-community/Kokoro-82M-v1.0-ONNX"
REVISION = MANIFEST["revision"]
MODEL = "onnx/model.onnx"
MODEL_SHA256 = DIGESTS[MODEL]
TOKENIZER = "tokenizer.json"

# The longest phoneme string the model accepts in one pass.
MAX_PHONEMES = 510
# How much speech each opening piece holds before the next sentence end may close
# it, when someone is waiting to hear the first one.
LEAD_PHONEMES = (60, 100, 140, 200, 300)
# Closing marks that stay with the sentence before them.
BUMPS = (")", "”")

# Kokoro's language codes. English goes through misaki's dictionaries; these
# go through espeak-ng.
ESPEAK_LANGUAGES = {"e": "es", "f": "fr-fr", "h": "hi", "i": "it", "p": "pt-br"}
ENGLISH = {"a": False, "b": True}  # code: british


def model_root(prefix: Path | None = None) -> Path:
    runtime = prefix or Path(sys.prefix)
    if (
        (runtime / "fari-runtime.json").exists()
        or (runtime / "tts-runtime.json").exists()
        or (runtime / "kokoro").is_dir()
    ):
        return runtime / "kokoro"
    return legacy_cache()


def legacy_cache() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "fari" / "kokoro-82m-v1.0"


def model_path() -> Path:
    return model_root() / MODEL


def source_url(name: str) -> str:
    return f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}"


def fetch(name: str, sha256: str | None = None, url: str | None = None) -> Path:
    if name not in DIGESTS:
        raise ValueError(f"unknown Kokoro asset: {name!r}")
    expected = DIGESTS[name]
    if sha256 is not None and sha256 != expected:
        raise ValueError(f"{name} has a conflicting digest")
    return acquire(model_root() / name, expected, url or source_url(name))


def verified(name: str, root: Path | None = None) -> Path:
    path = (root or model_root()) / name
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}, run `make synth`")
    if not matches(path, DIGESTS[name]):
        raise ValueError(f"{path} failed SHA-256 verification, run `make synth-repair`")
    return path


def fetch_model() -> None:
    fetch(MODEL)
    fetch(TOKENIZER)


# Held while a pronunciation loader imports misaki, so loaders for two
# languages take turns; see Engine.
importing = threading.Lock()


def runtime() -> Any:
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime

    if hasattr(onnxruntime, "disable_telemetry_events"):
        onnxruntime.disable_telemetry_events()
    return onnxruntime


def import_runtime() -> None:
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import numpy  # noqa: F401

    runtime()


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
    available = runtime().get_available_providers()
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device == "cuda":
        raise RuntimeError("CUDA was requested, but this onnxruntime has no CUDA provider")
    return ["CPUExecutionProvider"]


def _ort_cache_root() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "fari" / "kokoro-ort"


def _ort_cache_dir(device: str, ort_version: str) -> Path:
    safe_ver = re.sub(r"[^A-Za-z0-9._-]+", "_", ort_version or "unknown")
    safe_mach = re.sub(r"[^A-Za-z0-9._-]+", "_", platform.machine() or "unknown")
    safe_dev = re.sub(r"[^A-Za-z0-9._-]+", "_", device or "cpu")
    digest = DIGESTS.get(MODEL, MODEL_SHA256)[:16]
    return _ort_cache_root() / f"{digest}-{safe_ver}-{safe_mach}-{safe_dev}"


def _stat_fingerprint(path: Path) -> dict[str, int]:
    st = path.stat()
    return {
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "ctime_ns": st.st_ctime_ns,
        "ino": st.st_ino,
    }


def _open_mmap_session(onnxruntime: Any, model_file: Path, provs: list[str]) -> Any:
    opts = onnxruntime.SessionOptions()
    opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    return onnxruntime.InferenceSession(str(model_file), sess_options=opts, providers=provs)


def _cached_mmap_model(onnxruntime: Any, source: Path, device: str, provs: list[str]) -> Any | None:
    """Return an InferenceSession backed by an external-data ONNX cache so ORT mmaps weights."""
    if os.environ.get("FARI_ORT_MMAP", "1").strip().lower() in {"0", "false", "no", "off"}:
        return None
    if not (hasattr(onnxruntime, "SessionOptions") and hasattr(onnxruntime, "GraphOptimizationLevel")):
        return None
    if not source.is_file():
        return None

    ort_ver = str(getattr(onnxruntime, "__version__", "unknown"))
    cache_dir = _ort_cache_dir(device, ort_ver)
    cached_onnx = cache_dir / "model.onnx"
    cached_data = cache_dir / "model.data"
    meta_path = cache_dir / "meta.json"
    expected_digest = DIGESTS[MODEL]

    try:
        src_fp = _stat_fingerprint(source)
    except OSError:
        return None

    if cached_onnx.is_file() and cached_data.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("schema") == 1
                and meta.get("source") == str(source)
                and meta.get("sha256") == expected_digest
                and meta.get("ort_version") == ort_ver
                and meta.get("device") == device
                and meta.get("source_stat") == src_fp
                and cached_onnx.stat().st_size == meta.get("onnx_size")
                and cached_data.stat().st_size == meta.get("data_size")
            ):
                return _open_mmap_session(onnxruntime, cached_onnx, provs)
        except Exception:
            pass

    # Cache miss or stale entry: verify source SHA-256 before exporting external-data cache.
    verified(MODEL)
    try:
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{cache_dir.name}-", dir=str(cache_dir.parent)))
    except OSError:
        return None

    try:
        stage_onnx = staging / "model.onnx"
        stage_data = staging / "model.data"
        build_opts = onnxruntime.SessionOptions()
        build_opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        if hasattr(build_opts, "log_severity_level"):
            build_opts.log_severity_level = 3
        build_opts.optimized_model_filepath = str(stage_onnx)
        build_opts.add_session_config_entry("session.optimized_model_external_initializers_file_name", "model.data")
        build_opts.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes", "1024")
        builder = onnxruntime.InferenceSession(str(source), sess_options=build_opts, providers=provs)
        del builder
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        if not (stage_onnx.is_file() and stage_data.is_file()):
            shutil.rmtree(staging, ignore_errors=True)
            return None
        meta = {
            "schema": 1,
            "source": str(source),
            "sha256": expected_digest,
            "ort_version": ort_ver,
            "device": device,
            "source_stat": src_fp,
            "onnx_size": stage_onnx.stat().st_size,
            "data_size": stage_data.stat().st_size,
        }
        (staging / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        try:
            os.replace(staging, cache_dir)
        except OSError:
            shutil.rmtree(staging, ignore_errors=True)
            if not (cached_onnx.is_file() and cached_data.is_file()):
                return None
        return _open_mmap_session(onnxruntime, cached_onnx, provs)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        return None


def _has_verified_cache_entry(source: Path, device: str, expected_digest: str) -> bool:
    if os.environ.get("FARI_ORT_MMAP", "1").strip().lower() in {"0", "false", "no", "off"}:
        return False
    if not source.is_file():
        return False
    root = _ort_cache_root()
    if not root.is_dir():
        return False
    try:
        src_fp = _stat_fingerprint(source)
    except OSError:
        return False
    prefix = f"{expected_digest[:16]}-"
    for entry in root.iterdir():
        if not entry.is_dir() or not entry.name.startswith(prefix):
            continue
        cached_onnx = entry / "model.onnx"
        cached_data = entry / "model.data"
        meta_path = entry / "meta.json"
        if not (cached_onnx.is_file() and cached_data.is_file() and meta_path.is_file()):
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("schema") == 1
                and meta.get("source") == str(source)
                and meta.get("sha256") == expected_digest
                and meta.get("device") == device
                and meta.get("source_stat") == src_fp
                and cached_onnx.stat().st_size == meta.get("onnx_size")
                and cached_data.stat().st_size == meta.get("data_size")
            ):
                return True
        except Exception:
            continue
    return False


def load_model(device: str) -> tuple[Any, dict[str, int]]:
    source = model_path()
    expected_digest = DIGESTS[MODEL]
    if not _has_verified_cache_entry(source, device, expected_digest):
        source = verified(MODEL)
    tokenizer = verified(TOKENIZER)
    onnxruntime = runtime()
    provs = providers(device)

    vocab = json.loads(tokenizer.read_text(encoding="utf-8"))["model"]["vocab"]
    session = _cached_mmap_model(onnxruntime, source, device, provs)
    if session is None:
        path = verified(MODEL)
        session = onnxruntime.InferenceSession(str(path), providers=provs)
    return session, vocab


def load_g2p(lang: str) -> Any:
    if lang in ENGLISH:
        with importing:
            # Misaki can ask spaCy to download a missing language model.
            if importlib.util.find_spec("en_core_web_sm") is None:
                raise ImportError("missing en_core_web_sm, run `make synth-repair`")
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


def voice_asset(name: str) -> str:
    asset = f"voices/{name}.bin"
    if asset not in DIGESTS:
        raise ValueError(f"Kokoro has no voice named {name!r}")
    return asset


def fetch_voice(name: str) -> Path:
    return fetch(voice_asset(name))


def load_voice(name: str) -> Any:
    """One voice's style table, or the mean of several joined by commas.

    Single voices stay file-backed via read-only ``numpy.memmap`` so reloads come
    straight from the OS page cache without heap copies.
    """
    import numpy as np

    packs = []
    use_memmap = hasattr(np, "memmap")
    for voice in name.split(","):
        path = verified(voice_asset(voice))
        if use_memmap and path.stat().st_size > 0:
            pack = np.memmap(path, dtype=np.float32, mode="r").reshape(-1, 1, 256)
        else:
            pack = np.fromfile(path, dtype=np.float32).reshape(-1, 1, 256)
        packs.append(pack)
    return packs[0] if len(packs) == 1 else np.mean(np.stack(packs), axis=0)


def tokens_to_phonemes(tokens: list[Any]) -> str:
    return "".join(t.phonemes + (" " if t.whitespace else "") for t in tokens).strip()


def tokens_to_text(tokens: list[Any]) -> str:
    return "".join(t.text + t.whitespace for t in tokens).strip()


def ends_sentence(tokens: list[Any]) -> bool:
    """Whether ``tokens`` stop at the end of a sentence, closing marks included."""
    last = next((t for t in reversed(tokens) if t.phonemes and t.phonemes not in BUMPS), None)
    return last is not None and last.phonemes in set("!.?…")


def waterfall_last(
    tokens: list[Any],
    next_count: int,
    waterfall: tuple[str, ...] = ("!.?…", ":;", ",—"),
    bumps: tuple[str, ...] = BUMPS,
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


def english_pieces(tokens: list[Any], lead: bool = False) -> Iterator[str]:
    """Phoneme strings short enough for one pass, split as Kokoro splits them.

    With ``lead``, the opening pieces end at early sentence ends instead: a
    listener waits for the whole first piece, and each following one grows
    slowly enough to be ready before the last has finished playing.
    """
    targets = list(LEAD_PHONEMES) if lead else []
    held: list[Any] = []
    count = 0
    for token in tokens:
        token.phonemes = token.phonemes or ""
        if targets and count >= targets[0] and token.phonemes not in BUMPS and ends_sentence(held):
            yield tokens_to_phonemes(held)
            held, count = [], 0
            targets.pop(0)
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
    parts = re.split(r"([.!?।॥]+)", text)
    groups: list[str] = []
    current = ""
    for index in range(0, len(parts), 2):
        sentence = parts[index] + (parts[index + 1] if index + 1 < len(parts) else "")
        if len(current) + len(sentence) <= size:
            current += sentence
            continue
        if current:
            groups.append(current.strip())
        # Phonemes past the model's limit are dropped, so a longer sentence is cut too.
        while len(sentence := sentence.strip()) > size:
            cut = breaks.clause_cut(sentence, size)
            groups.append(sentence[:cut].strip())
            sentence = sentence[cut:]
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

    def phonemes(self, text: str, lang: str, lead: bool = False) -> Iterator[str]:
        g2p = self._loaded(self._g2p, lang, lambda: load_g2p(lang)).get()
        for paragraph in re.split(r"\n+", text.strip()):
            if not paragraph.strip():
                continue
            if lang in ENGLISH:
                _, tokens = g2p(paragraph)
                pieces: Iterator[str] = english_pieces(tokens, lead)
                lead = False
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
        for piece in self.phonemes(request["text"], lang, bool(request.get("lead"))):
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
