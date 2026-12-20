"""Export retained takes to FLAC, WAV, or Opus with optional per-speaker stems.

Exports assemble audio losslessly from the content-addressed audio cache when
every batch recorded on the take manifest is complete and present in the cache
at the take's sample rate. Otherwise, export falls back to the take's retained
audio file.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
import wave
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import audio, cache, errors, library, playback
from .protocol import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH

EXPORT_FORMATS: tuple[str, ...] = ("flac", "wav", "opus")
DEFAULT_FORMAT = "flac"
STEMS_SCHEMA = "fari.stems/1"
TITLE_SLUG_MAX_LEN = 48

LOSSY_OPUS_NOTICE = "exported from the saved Opus audio, so the result is not lossless"
NO_AUDIO_MESSAGE = "this take has no audio to export; run `fari script render` to make one"


def slugify(
    text: str,
    *,
    max_len: int | None = None,
    fallback: str = "untitled",
) -> str:
    """Convert ``text`` to a lowercase ASCII hyphenated slug."""
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", normalized.lower()).strip("-")
    if max_len is not None and len(slug) > max_len:
        slug = slug[:max_len].rstrip("-")
    return slug or fallback


def default_filename(take: library.Take, fmt: str) -> str:
    """Return ``<reading-title-slug>-<last-6-of-take-id>.<ext>``."""
    title_text = take.reading.title or take.title or "untitled"
    title_slug = slugify(title_text, max_len=TITLE_SLUG_MAX_LEN, fallback="untitled")
    suffix = take.id[-6:] if len(take.id) >= 6 else take.id
    return f"{title_slug}-{suffix}.{fmt}"


def resolve_output_path(
    take: library.Take,
    fmt: str,
    out: str | Path | None,
    *,
    cwd: Path | None = None,
) -> Path:
    """Resolve the target file path for an export."""
    base_cwd = Path.cwd() if cwd is None else cwd
    filename = default_filename(take, fmt)
    if out is None:
        return Path(os.path.abspath(str(base_cwd / filename)))
    raw = str(out)
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = base_cwd / candidate
    resolved = Path(os.path.abspath(str(candidate)))
    if resolved.is_dir() or raw.endswith(("/", os.sep)):
        return resolved / filename
    return resolved


def read_timeline(take: library.Take) -> list[dict[str, Any]]:
    """Read ``timeline.jsonl`` entries for ``take``, returning an empty list if absent."""
    path = take.timeline_path
    if path is None or not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if isinstance(item, dict):
                entries.append(item)
    return entries


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def take_sample_rate(
    take: library.Take,
    timeline_entries: Sequence[Mapping[str, Any]] = (),
) -> int:
    """Determine the PCM sample rate for ``take``."""
    synth_meta = take.manifest.get("synthesizer")
    if isinstance(synth_meta, Mapping):
        rate = _positive_int(synth_meta.get("sample_rate"))
        if rate is not None:
            return rate
    audio_meta = take.manifest.get("audio")
    if isinstance(audio_meta, Mapping):
        rate = _positive_int(audio_meta.get("sample_rate"))
        if rate is not None:
            return rate
    for entry in timeline_entries:
        rate = _positive_int(entry.get("sample_rate"))
        if rate is not None:
            return rate
    audio_file = take.audio
    if audio_file is not None and audio_file.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_file), "rb") as wav:
                rate = wav.getframerate()
                if rate > 0:
                    return int(rate)
        except (OSError, wave.Error, EOFError):
            pass
    return SAMPLE_RATE


def assemble_lossless_pcm(
    take: library.Take,
    sample_rate: int,
    *,
    environ: Mapping[str, str] | None = None,
) -> bytes | None:
    """Reassemble 16-bit mono PCM from cached batches when every batch is complete and cached."""
    raw_batches = take.manifest.get("batches")
    if not isinstance(raw_batches, list) or not raw_batches:
        return None
    parts: list[bytes] = []
    cursor = 0
    for batch in raw_batches:
        if not isinstance(batch, Mapping):
            return None
        if batch.get("complete", True) is not True:
            return None
        cache_key = batch.get("cache_key")
        if not isinstance(cache_key, str) or not cache_key:
            return None
        start_sample = batch.get("start_sample")
        end_sample = batch.get("end_sample")
        if (
            isinstance(start_sample, bool)
            or isinstance(end_sample, bool)
            or not isinstance(start_sample, int)
            or not isinstance(end_sample, int)
        ):
            return None
        if start_sample < cursor or end_sample <= start_sample:
            return None
        pcm = cache.get_audio(cache_key, sample_rate, environ=environ)
        expected_bytes = (end_sample - start_sample) * SAMPLE_WIDTH
        if pcm is None or len(pcm) != expected_bytes:
            return None
        if start_sample > cursor:
            parts.append(b"\x00" * ((start_sample - cursor) * SAMPLE_WIDTH))
        parts.append(pcm)
        cursor = end_sample
    if not parts:
        return None
    return b"".join(parts)


def _require_ffmpeg(purpose: str) -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise errors.DependencyError(f"ffmpeg is required {purpose}")
    return ffmpeg


def decode_pcm(path: Path, sample_rate: int) -> bytes:
    """Decode ``path`` to 16-bit mono PCM at ``sample_rate``."""
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as recording:
            src_rate = recording.getframerate()
            frames = recording.readframes(recording.getnframes())
        if src_rate != sample_rate:
            frames = playback.resample_s16le_mono(frames, src_rate, sample_rate)
        return frames
    ffmpeg = _require_ffmpeg(f"to decode {path.name}")
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(CHANNELS),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise subprocess.CalledProcessError(
            proc.returncode, cmd, output=proc.stdout, stderr=detail
        )
    return proc.stdout


def _temp_file_in(directory: Path, name_hint: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=directory,
        prefix=f".{name_hint}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        return Path(handle.name)


def _copy_file_atomic(src: Path, target: Path) -> None:
    tmp_path = _temp_file_in(target.parent, target.name)
    try:
        with src.open("rb") as reader, tmp_path.open("wb") as writer:
            shutil.copyfileobj(reader, writer)
            writer.flush()
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _write_wav(target: Path, pcm: bytes, sample_rate: int) -> None:
    tmp_path = _temp_file_in(target.parent, target.name)
    try:
        with tmp_path.open("wb") as handle:
            with wave.open(handle, "wb") as wav:
                wav.setnchannels(CHANNELS)
                wav.setsampwidth(SAMPLE_WIDTH)
                wav.setframerate(sample_rate)
                wav.writeframes(pcm)
            handle.flush()
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _write_flac(target: Path, pcm: bytes, sample_rate: int) -> None:
    ffmpeg = _require_ffmpeg("to export FLAC audio")
    expected_samples = len(pcm) // SAMPLE_WIDTH
    tmp_path = _temp_file_in(target.parent, target.name)
    try:
        encode_cmd = [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(CHANNELS),
            "-i",
            "pipe:0",
            "-c:a",
            "flac",
            "-f",
            "flac",
            "-y",
            str(tmp_path),
        ]
        enc = subprocess.run(
            encode_cmd,
            input=pcm,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if enc.returncode != 0:
            detail = enc.stderr.decode("utf-8", errors="replace").strip()
            raise subprocess.CalledProcessError(
                enc.returncode, encode_cmd, output=enc.stdout, stderr=detail
            )
        verify_cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(tmp_path),
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(CHANNELS),
            "pipe:1",
        ]
        dec = subprocess.run(
            verify_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if dec.returncode != 0:
            detail = dec.stderr.decode("utf-8", errors="replace").strip()
            raise subprocess.CalledProcessError(
                dec.returncode, verify_cmd, output=dec.stdout, stderr=detail
            )
        decoded_samples = len(dec.stdout) // SAMPLE_WIDTH
        if len(dec.stdout) % SAMPLE_WIDTH != 0 or decoded_samples != expected_samples:
            raise RuntimeError(
                f"FLAC verification failed: expected {expected_samples} samples, "
                f"decoded {decoded_samples}"
            )
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _write_opus(target: Path, pcm: bytes, sample_rate: int, bitrate: int) -> None:
    target_rate = playback.opus_safe_rate(sample_rate)
    data = (
        playback.resample_s16le_mono(pcm, sample_rate, target_rate)
        if sample_rate != target_rate
        else pcm
    )
    tmp_path = _temp_file_in(target.parent, target.name)
    try:
        cmd = audio.opus_command(
            [
                "-f",
                "s16le",
                "-ar",
                str(target_rate),
                "-ac",
                str(CHANNELS),
                "-i",
                "pipe:0",
            ],
            tmp_path,
            bitrate,
        )
        proc = subprocess.run(
            cmd,
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            detail = proc.stderr.decode("utf-8", errors="replace").strip()
            raise subprocess.CalledProcessError(
                proc.returncode, cmd, output=proc.stdout, stderr=detail
            )
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _write_pcm(
    target: Path,
    pcm: bytes,
    *,
    fmt: str,
    sample_rate: int,
    opus_bitrate: int,
) -> None:
    if fmt == "wav":
        _write_wav(target, pcm, sample_rate)
    elif fmt == "flac":
        _write_flac(target, pcm, sample_rate)
    elif fmt == "opus":
        _write_opus(target, pcm, sample_rate, opus_bitrate)
    else:
        raise errors.FariError(errors.INVALID_REQUEST, f"unsupported export format: {fmt}")


@dataclass
class _SpeakerStem:
    speaker: str
    slug: str
    filename: str
    extents: list[tuple[int, int]] = field(default_factory=list)
    segments: int = 0
    estimated: bool = False


def _plan_stems(
    timeline_entries: Sequence[Mapping[str, Any]],
    total_samples: int,
    fmt: str,
) -> list[_SpeakerStem]:
    by_speaker: dict[str, _SpeakerStem] = {}
    used_slugs: set[str] = set()

    def _allocate_slug(name: str) -> str:
        base = slugify(name, fallback="speaker")
        if base not in used_slugs:
            used_slugs.add(base)
            return base
        counter = 2
        while f"{base}-{counter}" in used_slugs:
            counter += 1
        candidate = f"{base}-{counter}"
        used_slugs.add(candidate)
        return candidate

    for entry in timeline_entries:
        raw_speaker = entry.get("speaker")
        speaker = (
            raw_speaker.strip()
            if isinstance(raw_speaker, str) and raw_speaker.strip()
            else "narrator"
        )
        stem = by_speaker.get(speaker)
        if stem is None:
            slug = _allocate_slug(speaker)
            stem = _SpeakerStem(
                speaker=speaker,
                slug=slug,
                filename=f"{slug}.{fmt}",
            )
            by_speaker[speaker] = stem
        raw_start = entry.get("start_sample", 0)
        raw_end = entry.get("end_sample", 0)
        start = max(0, min(total_samples, int(raw_start)))
        end = max(start, min(total_samples, int(raw_end)))
        stem.extents.append((start, end))
        stem.segments += 1
        if entry.get("extent") == "estimated":
            stem.estimated = True

    return list(by_speaker.values())


def export_take(
    take: library.Take,
    *,
    fmt: str = DEFAULT_FORMAT,
    out: str | Path | None = None,
    stems: bool = False,
    bitrate: int | None = None,
    default_opus_bitrate: int = 24,
    force: bool = False,
    cwd: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Export ``take`` to ``fmt`` (and optional speaker stems) and return the result payload."""
    if fmt not in EXPORT_FORMATS:
        allowed = ", ".join(EXPORT_FORMATS)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported export format {fmt!r}; expected one of: {allowed}",
        )
    if bitrate is not None and bitrate <= 0:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "opus bitrate must be greater than zero",
        )
    effective_bitrate = int(default_opus_bitrate if bitrate is None else bitrate)
    if effective_bitrate <= 0:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "opus bitrate must be greater than zero",
        )

    target_path = resolve_output_path(take, fmt, out, cwd=cwd)
    stems_dir = (
        target_path.with_name(f"{target_path.stem}.stems")
        if stems
        else None
    )

    if os.path.lexists(target_path) and not force:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"output file already exists: {target_path}; pass --force to overwrite",
        )
    if stems_dir is not None:
        if os.path.lexists(stems_dir) and not stems_dir.is_dir():
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"stems path exists and is not a directory: {stems_dir}",
            )
        if not force and stems_dir.is_dir() and any(stems_dir.iterdir()):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"stems directory already exists: {stems_dir}; pass --force to overwrite",
            )

    timeline_entries = read_timeline(take)
    sample_rate = take_sample_rate(take, timeline_entries)
    notices: list[str] = []

    pcm = assemble_lossless_pcm(take, sample_rate, environ=environ)
    audio_file: Path | None = None
    copy_opus = False
    if pcm is not None:
        source = "lossless-cache"
    else:
        audio_file = take.audio
        if audio_file is None:
            raise errors.FariError(errors.INVALID_REQUEST, NO_AUDIO_MESSAGE)
        source = "take-audio"
        copy_opus = (
            fmt == "opus"
            and bitrate is None
            and audio_file.suffix.lower() == ".opus"
        )
        if not copy_opus or stems:
            pcm = decode_pcm(audio_file, sample_rate)
        if audio_file.suffix.lower() == ".opus" and fmt in {"wav", "flac"}:
            notices.append(LOSSY_OPUS_NOTICE)

    stem_specs: list[_SpeakerStem] = []
    if stems:
        if not timeline_entries:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                "this take has no segment timeline for stems",
            )
        assert pcm is not None
        total_samples = len(pcm) // SAMPLE_WIDTH
        stem_specs = _plan_stems(timeline_entries, total_samples, fmt)

    if copy_opus:
        assert audio_file is not None
        _copy_file_atomic(audio_file, target_path)
    else:
        assert pcm is not None
        _write_pcm(
            target_path,
            pcm,
            fmt=fmt,
            sample_rate=sample_rate,
            opus_bitrate=effective_bitrate,
        )

    stems_result: dict[str, Any] | None = None
    if stems and stems_dir is not None:
        assert pcm is not None
        total_samples = len(pcm) // SAMPLE_WIDTH
        stems_dir.mkdir(parents=True, exist_ok=True)
        total_bytes = total_samples * SAMPLE_WIDTH
        for spec in stem_specs:
            buf = bytearray(total_bytes)
            for start, end in spec.extents:
                if end > start:
                    b0 = start * SAMPLE_WIDTH
                    b1 = end * SAMPLE_WIDTH
                    buf[b0:b1] = pcm[b0:b1]
            _write_pcm(
                stems_dir / spec.filename,
                bytes(buf),
                fmt=fmt,
                sample_rate=sample_rate,
                opus_bitrate=effective_bitrate,
            )
        stems_doc: dict[str, Any] = {
            "schema": STEMS_SCHEMA,
            "take_id": take.id,
            "sample_rate": sample_rate,
            "total_samples": total_samples,
            "source": source,
            "speakers": [
                {
                    "speaker": spec.speaker,
                    "file": spec.filename,
                    "segments": spec.segments,
                    "estimated": spec.estimated,
                }
                for spec in stem_specs
            ],
        }
        library.write_json_atomic(stems_dir / "stems.json", stems_doc)
        estimated_speakers = [spec.speaker for spec in stem_specs if spec.estimated]
        if estimated_speakers:
            names = ", ".join(estimated_speakers)
            notices.append(
                f"stem boundaries are estimated from packed batches for: {names}"
            )
        stems_result = {
            **stems_doc,
            "directory": str(stems_dir),
        }

    if pcm is not None:
        seconds = round((len(pcm) // SAMPLE_WIDTH) / sample_rate, 3)
    else:
        manifest_seconds = take.manifest.get("audio_seconds")
        if isinstance(manifest_seconds, (int, float)) and not isinstance(manifest_seconds, bool):
            seconds = round(float(manifest_seconds), 3)
        elif timeline_entries:
            max_end = max(int(e.get("end_sample", 0)) for e in timeline_entries)
            seconds = round(max_end / sample_rate, 3)
        else:
            seconds = 0.0

    payload: dict[str, Any] = {
        "take_id": take.id,
        "reading_id": take.reading_id,
        "format": fmt,
        "path": str(target_path),
        "source": source,
        "seconds": seconds,
        "bytes": target_path.stat().st_size,
        "notices": notices,
    }
    if stems_result is not None:
        payload["stems"] = stems_result
    return payload
