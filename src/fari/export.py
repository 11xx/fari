"""Export retained takes to FLAC, WAV, or Opus with optional per-speaker stems.

Exports assemble audio losslessly from the content-addressed audio cache when
every batch recorded on the take manifest is complete and present in the cache
at the take's sample rate. Otherwise, export falls back to the take's retained
audio file.
"""

from __future__ import annotations

import array
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import wave
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import audio, cache, errors, library, playback, provenance, script
from .protocol import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH

EXPORT_FORMATS: tuple[str, ...] = ("flac", "wav", "opus")
DEFAULT_FORMAT = "flac"
STEMS_SCHEMA = "fari.stems/1"
CHAPTERS_SCHEMA = "fari.chapters/1"
CLIPS_SCHEMA = "fari.clips/1"
SPLIT_MODES: tuple[str, ...] = ("sections", "lines")
TITLE_SLUG_MAX_LEN = 48
WAV_CHAPTERS_NOTICE = "WAV does not support embedded chapter metadata; wrote chapters.json sidecar"

DEFAULT_TRUE_PEAK_DBTP = -1.0
TRUE_PEAK_MIN_DBTP = -6.0
TRUE_PEAK_MAX_DBTP = 0.0
TRUE_PEAK_HEADROOM_DB = 0.1
LOUDNESS_MIN_LUFS = -36.0
LOUDNESS_MAX_LUFS = -5.0
SILENCE_LUFS_FLOOR = -70.0
DEFAULT_SILENCE_THRESHOLD_DB = -50.0
DEFAULT_TRIM_FADE_MS = 5.0
MAX_SAMPLE_RATE = 384000
VALID_BIT_DEPTHS: tuple[int, ...] = (16, 24)
LOUDNESS_PRESETS: dict[str, tuple[float, float]] = {
    "streaming": (-14.0, DEFAULT_TRUE_PEAK_DBTP),
    "video": (-14.0, DEFAULT_TRUE_PEAK_DBTP),
    "podcast": (-16.0, DEFAULT_TRUE_PEAK_DBTP),
    "broadcast": (-23.0, DEFAULT_TRUE_PEAK_DBTP),
}

LOSSY_OPUS_NOTICE = "exported from the saved Opus audio, so the result is not lossless"
NO_AUDIO_MESSAGE = "this take has no audio to export; run `fari script render` to make one"


@dataclass(frozen=True)
class LoudnessSpec:
    """Target programme loudness and true-peak ceiling."""

    target_lufs: float
    true_peak_dbtp: float = DEFAULT_TRUE_PEAK_DBTP
    preset: str | None = None


@dataclass(frozen=True)
class LoudnessMeasurement:
    """Pass-1 EBU R128 loudness measurement on the assembled master mix."""

    input_i: float | None
    input_tp: float | None
    input_lra: float | None
    input_thresh: float | None
    target_offset: float | None
    silent: bool
    gain_db: float


@dataclass(frozen=True)
class TrimBounds:
    """Sample bounds derived from leading and trailing silence detection."""

    start_sample: int
    end_sample: int
    total_samples: int
    trimmed_head_samples: int
    trimmed_tail_samples: int
    all_silent: bool


def _require_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise errors.FariError(errors.INVALID_REQUEST, f"{label} must be a number")
    num = float(value)
    if not math.isfinite(num):
        raise errors.FariError(errors.INVALID_REQUEST, f"{label} must be finite")
    return num


def validate_true_peak(value: float | int) -> float:
    """Validate a true-peak ceiling in dBTP."""
    tp = _require_finite_float(value, "true peak ceiling")
    if tp < TRUE_PEAK_MIN_DBTP or tp > TRUE_PEAK_MAX_DBTP:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"true peak ceiling {tp:g} dBTP is out of range "
            f"[{TRUE_PEAK_MIN_DBTP:g}, {TRUE_PEAK_MAX_DBTP:g}]",
        )
    return tp


def parse_loudness(
    value: str | float | int | None,
    *,
    true_peak: float | int | None = None,
) -> LoudnessSpec | None:
    """Parse a named loudness preset or numeric LUFS target."""
    override_tp = validate_true_peak(true_peak) if true_peak is not None else None
    if value is None:
        return None
    if isinstance(value, bool):
        raise errors.FariError(errors.INVALID_REQUEST, f"invalid loudness target: {value!r}")
    if isinstance(value, (int, float)):
        target = _require_finite_float(value, "loudness target")
        preset: str | None = None
        preset_tp = DEFAULT_TRUE_PEAK_DBTP
    elif isinstance(value, str):
        raw = value.strip().lower()
        if not raw:
            raise errors.FariError(errors.INVALID_REQUEST, "loudness target must not be empty")
        if raw in LOUDNESS_PRESETS:
            target, preset_tp = LOUDNESS_PRESETS[raw]
            preset = raw
        else:
            try:
                parsed = float(raw)
            except ValueError as exc:
                names = ", ".join(LOUDNESS_PRESETS)
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"invalid loudness target {value!r}; expected one of {names} "
                    f"or a number in [{LOUDNESS_MIN_LUFS:g}, {LOUDNESS_MAX_LUFS:g}] LUFS",
                ) from exc
            if not math.isfinite(parsed):
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"invalid loudness target {value!r}; expected a finite LUFS value",
                )
            target = parsed
            preset = None
            preset_tp = DEFAULT_TRUE_PEAK_DBTP
    else:
        raise errors.FariError(errors.INVALID_REQUEST, f"invalid loudness target: {value!r}")

    if target < LOUDNESS_MIN_LUFS or target > LOUDNESS_MAX_LUFS:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"loudness target {target:g} LUFS is out of range "
            f"[{LOUDNESS_MIN_LUFS:g}, {LOUDNESS_MAX_LUFS:g}]",
        )
    return LoudnessSpec(
        target_lufs=target,
        true_peak_dbtp=preset_tp if override_tp is None else override_tp,
        preset=preset,
    )


def validate_sample_rate(value: int, fmt: str) -> int:
    """Validate an explicit output sample rate for ``fmt``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise errors.FariError(errors.INVALID_REQUEST, f"sample rate must be an integer: {value!r}")
    if value <= 0 or value > MAX_SAMPLE_RATE:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"sample rate {value} Hz is out of range [1, {MAX_SAMPLE_RATE}]",
        )
    if fmt == "opus" and value not in playback.OPUS_VALID_RATES:
        allowed = ", ".join(str(r) for r in sorted(playback.OPUS_VALID_RATES))
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"sample rate {value} Hz is not supported for Opus; expected one of: {allowed}",
        )
    return value


def validate_bit_depth(value: int | None, fmt: str) -> int | None:
    """Validate and resolve the output PCM bit depth for ``fmt``."""
    if value is None:
        return None if fmt == "opus" else 16
    if isinstance(value, bool) or not isinstance(value, int) or value not in VALID_BIT_DEPTHS:
        allowed = ", ".join(str(b) for b in VALID_BIT_DEPTHS)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported bit depth {value!r}; expected one of: {allowed}",
        )
    if fmt == "opus":
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"--bit-depth {value} is not supported for lossy format {fmt!r}",
        )
    return value


def _validate_non_negative_ms(value: float | int, label: str) -> float:
    ms = _require_finite_float(value, label)
    if ms < 0.0:
        raise errors.FariError(errors.INVALID_REQUEST, f"{label} must be >= 0")
    return ms


def _pcm_to_samples_s16(pcm: bytes) -> array.array[int]:
    usable = len(pcm) - (len(pcm) % SAMPLE_WIDTH)
    samples = array.array("h")
    if usable > 0:
        samples.frombytes(pcm[:usable])
        if sys.byteorder != "little":
            samples.byteswap()
    return samples


def _samples_to_pcm_s16(samples: array.array[int]) -> bytes:
    if sys.byteorder != "little":
        out = array.array("h", samples)
        out.byteswap()
        return out.tobytes()
    return samples.tobytes()


def find_trim_bounds(
    pcm: bytes,
    sample_rate: int,
    *,
    threshold_db: float = DEFAULT_SILENCE_THRESHOLD_DB,
    pad_ms: float = 0.0,
) -> TrimBounds:
    """Detect leading and trailing silence bounds in mono signed 16-bit PCM.

    Returns sample bounds retaining ``pad_ms`` of existing audio around the
    first and last samples above ``threshold_db`` dBFS, clamped to the input
    buffer. All-silent input is kept intact so callers never emit empty audio
    or collapse aligned stems.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive: {sample_rate}")
    pad = _validate_non_negative_ms(pad_ms, "pad_ms")
    samples = _pcm_to_samples_s16(pcm)
    total = len(samples)
    if total == 0:
        return TrimBounds(0, 0, 0, 0, 0, True)

    threshold_amp = (10.0 ** (threshold_db / 20.0)) * 32768.0
    first_active: int | None = None
    for idx, sample in enumerate(samples):
        if abs(sample) > threshold_amp:
            first_active = idx
            break
    if first_active is None:
        return TrimBounds(0, total, total, 0, 0, True)

    last_active = first_active
    for idx in range(total - 1, first_active - 1, -1):
        if abs(samples[idx]) > threshold_amp:
            last_active = idx
            break

    pad_samples = max(0, int(round(sample_rate * pad / 1000.0)))
    start = max(0, first_active - pad_samples)
    end = min(total, last_active + 1 + pad_samples)
    return TrimBounds(
        start_sample=start,
        end_sample=end,
        total_samples=total,
        trimmed_head_samples=start,
        trimmed_tail_samples=total - end,
        all_silent=False,
    )


def apply_fade_pcm(
    pcm: bytes,
    sample_rate: int,
    fade_ms: float,
    *,
    fade_head: bool = True,
    fade_tail: bool = True,
) -> bytes:
    """Apply a raised-cosine micro-fade to mono signed 16-bit PCM boundaries."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive: {sample_rate}")
    fade = _validate_non_negative_ms(fade_ms, "fade_ms")
    if fade <= 0.0 or (not fade_head and not fade_tail):
        return pcm
    samples = _pcm_to_samples_s16(pcm)
    count = len(samples)
    if count == 0:
        return pcm
    fade_len = int(round(sample_rate * fade / 1000.0))
    if fade_len <= 0:
        return pcm
    if fade_head and fade_tail:
        fade_len = min(fade_len, count // 2)
    else:
        fade_len = min(fade_len, count)
    if fade_len <= 0:
        return pcm

    if fade_head:
        for i in range(fade_len):
            gain = 0.5 * (1.0 - math.cos(math.pi * i / fade_len))
            samples[i] = max(-32768, min(32767, int(round(samples[i] * gain))))
    if fade_tail:
        for i in range(fade_len):
            gain = 0.5 * (1.0 - math.cos(math.pi * i / fade_len))
            idx = count - 1 - i
            samples[idx] = max(-32768, min(32767, int(round(samples[idx] * gain))))
    return _samples_to_pcm_s16(samples)


def trim_pcm(
    pcm: bytes,
    sample_rate: int,
    *,
    bounds: TrimBounds | None = None,
    threshold_db: float = DEFAULT_SILENCE_THRESHOLD_DB,
    pad_ms: float = 0.0,
    fade_ms: float = DEFAULT_TRIM_FADE_MS,
) -> tuple[bytes, TrimBounds]:
    """Trim leading and trailing silence from mono s16le PCM and fade trimmed edges.

    Pass shared ``bounds`` computed from the master mix to trim per-speaker
    stems without breaking sample alignment.
    """
    resolved = (
        find_trim_bounds(pcm, sample_rate, threshold_db=threshold_db, pad_ms=pad_ms)
        if bounds is None
        else bounds
    )
    fade = _validate_non_negative_ms(fade_ms, "fade_ms")
    if resolved.total_samples == 0 or (
        resolved.trimmed_head_samples == 0 and resolved.trimmed_tail_samples == 0
    ):
        return pcm, resolved
    b0 = resolved.start_sample * SAMPLE_WIDTH
    b1 = resolved.end_sample * SAMPLE_WIDTH
    trimmed = pcm[b0:b1]
    if fade > 0.0:
        trimmed = apply_fade_pcm(
            trimmed,
            sample_rate,
            fade,
            fade_head=resolved.trimmed_head_samples > 0,
            fade_tail=resolved.trimmed_tail_samples > 0,
        )
    return trimmed, resolved


def _parse_loudnorm_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def measure_loudness(
    pcm: bytes,
    sample_rate: int,
    spec: LoudnessSpec,
) -> LoudnessMeasurement:
    """Run pass-1 ``ffmpeg`` ``loudnorm`` analysis on mono s16le master PCM."""
    if not pcm:
        return LoudnessMeasurement(None, None, None, None, None, True, 0.0)
    ffmpeg = _require_ffmpeg("to measure loudness")
    cmd = [
        ffmpeg,
        "-v",
        "info",
        "-nostats",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(CHANNELS),
        "-i",
        "pipe:0",
        "-af",
        f"loudnorm=I={spec.target_lufs:.2f}:TP={spec.true_peak_dbtp:.2f}:LRA=11.0:print_format=json",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        input=pcm,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise subprocess.CalledProcessError(
            proc.returncode, cmd, output=proc.stdout, stderr=detail
        )
    stderr_text = proc.stderr.decode("utf-8", errors="replace")
    end_idx = stderr_text.rfind("}")
    start_idx = stderr_text.rfind("{", 0, end_idx + 1) if end_idx >= 0 else -1
    if start_idx < 0 or end_idx < start_idx:
        raise RuntimeError(f"loudnorm did not emit JSON measurement: {stderr_text[-400:]}")
    raw = json.loads(stderr_text[start_idx : end_idx + 1])
    input_i = _parse_loudnorm_float(raw.get("input_i"))
    input_tp = _parse_loudnorm_float(raw.get("input_tp"))
    input_lra = _parse_loudnorm_float(raw.get("input_lra"))
    input_thresh = _parse_loudnorm_float(raw.get("input_thresh"))
    target_offset = _parse_loudnorm_float(raw.get("target_offset"))
    if input_i is None or input_i < SILENCE_LUFS_FLOOR:
        return LoudnessMeasurement(
            input_i=input_i,
            input_tp=input_tp,
            input_lra=input_lra,
            input_thresh=input_thresh,
            target_offset=target_offset,
            silent=True,
            gain_db=0.0,
        )
    return LoudnessMeasurement(
        input_i=input_i,
        input_tp=input_tp,
        input_lra=input_lra,
        input_thresh=input_thresh,
        target_offset=target_offset,
        silent=False,
        gain_db=spec.target_lufs - input_i,
    )


def _loudness_filter(measurement: LoudnessMeasurement, spec: LoudnessSpec) -> str | None:
    """Return the linear programme-gain and true-peak limiter filter string.

    Uses fixed linear gain rather than dynamic ``loudnorm`` normalization so
    master and per-speaker stems keep identical balance and sample alignment.
    A small headroom margin below ``true_peak_dbtp`` guards against inter-sample
    overshoots in the sample-peak limiter.
    """
    if measurement.silent:
        return None
    limit_db = spec.true_peak_dbtp - TRUE_PEAK_HEADROOM_DB
    limit_lin = max(0.0625, min(1.0, 10.0 ** (limit_db / 20.0)))
    return (
        f"volume={measurement.gain_db:.6f}dB,"
        f"alimiter=limit={limit_lin:.6f}:level=false:attack=5:release=50:latency=true"
    )


def _pack_s16_to_s24(pcm: bytes) -> bytes:
    """Zero-extend little-endian mono signed 16-bit PCM into 24-bit PCM."""
    usable = len(pcm) - (len(pcm) % SAMPLE_WIDTH)
    if usable <= 0:
        return b""
    out = bytearray((usable // SAMPLE_WIDTH) * 3)
    out[1::3] = pcm[0:usable:2]
    out[2::3] = pcm[1:usable:2]
    return bytes(out)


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


def _metadata_args(metadata: Mapping[str, str] | None) -> list[str]:
    if not metadata:
        return []
    args: list[str] = []
    for key, value in metadata.items():
        if key and value is not None:
            args.extend(["-metadata", f"{key}={value}"])
    return args


def _remux_opus_with_metadata(
    src: Path,
    target: Path,
    metadata: Mapping[str, str],
) -> None:
    ffmpeg = _require_ffmpeg("to embed provenance metadata in Opus audio")
    tmp_path = _temp_file_in(target.parent, target.name)
    try:
        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(src),
            "-c",
            "copy",
            "-map_metadata",
            "0",
            *_metadata_args(metadata),
            "-f",
            "opus",
            "-y",
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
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


def _write_wav(
    target: Path,
    pcm: bytes,
    source_sample_rate: int,
    *,
    output_sample_rate: int | None = None,
    bit_depth: int = 16,
    audio_filter: str | None = None,
    metadata: Mapping[str, str] | None = None,
) -> int:
    out_rate = source_sample_rate if output_sample_rate is None else output_sample_rate
    tmp_path = _temp_file_in(target.parent, target.name)
    try:
        if audio_filter is None and out_rate == source_sample_rate and not metadata:
            frames = _pack_s16_to_s24(pcm) if bit_depth == 24 else pcm
            sampwidth = 3 if bit_depth == 24 else SAMPLE_WIDTH
            with tmp_path.open("wb") as handle:
                with wave.open(handle, "wb") as wav:
                    wav.setnchannels(CHANNELS)
                    wav.setsampwidth(sampwidth)
                    wav.setframerate(out_rate)
                    wav.writeframes(frames)
                handle.flush()
            sample_count = len(pcm) // SAMPLE_WIDTH
        else:
            ffmpeg = _require_ffmpeg("to master, resample, or tag WAV audio")
            codec = "pcm_s24le" if bit_depth == 24 else "pcm_s16le"
            cmd = [
                ffmpeg,
                "-v",
                "error",
                "-f",
                "s16le",
                "-ar",
                str(source_sample_rate),
                "-ac",
                str(CHANNELS),
                "-i",
                "pipe:0",
            ]
            if audio_filter is not None:
                cmd.extend(["-af", audio_filter])
            if out_rate != source_sample_rate:
                cmd.extend(["-ar", str(out_rate)])
            cmd.extend(_metadata_args(metadata))
            cmd.extend(["-c:a", codec, "-f", "wav", "-y", str(tmp_path)])
            proc = subprocess.run(
                cmd,
                input=pcm,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if proc.returncode != 0:
                detail = proc.stderr.decode("utf-8", errors="replace").strip()
                raise subprocess.CalledProcessError(
                    proc.returncode, cmd, output=proc.stdout, stderr=detail
                )
            with wave.open(str(tmp_path), "rb") as wav:
                sample_count = wav.getnframes()
        os.replace(tmp_path, target)
        tmp_path = None
        return sample_count
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _write_flac(
    target: Path,
    pcm: bytes,
    source_sample_rate: int,
    *,
    output_sample_rate: int | None = None,
    bit_depth: int = 16,
    audio_filter: str | None = None,
    chapters_meta_path: Path | None = None,
    metadata: Mapping[str, str] | None = None,
) -> int:
    ffmpeg = _require_ffmpeg("to export FLAC audio")
    out_rate = source_sample_rate if output_sample_rate is None else output_sample_rate
    in_samples = len(pcm) // SAMPLE_WIDTH
    expected_samples = (
        in_samples
        if out_rate == source_sample_rate
        else int(round(in_samples * out_rate / source_sample_rate))
    )
    tmp_path = _temp_file_in(target.parent, target.name)
    try:
        encode_cmd = [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(source_sample_rate),
            "-ac",
            str(CHANNELS),
            "-i",
            "pipe:0",
        ]
        if chapters_meta_path is not None:
            encode_cmd.extend(["-i", str(chapters_meta_path), "-map_metadata", "1"])
        if audio_filter is not None:
            encode_cmd.extend(["-af", audio_filter])
        if out_rate != source_sample_rate:
            encode_cmd.extend(["-ar", str(out_rate)])
        if bit_depth == 24:
            encode_cmd.extend(["-sample_fmt", "s32", "-bits_per_raw_sample", "24"])
        encode_cmd.extend(_metadata_args(metadata))
        encode_cmd.extend(["-c:a", "flac", "-f", "flac", "-y", str(tmp_path)])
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
        dec_fmt = "s32le" if bit_depth == 24 else "s16le"
        dec_width = 4 if bit_depth == 24 else SAMPLE_WIDTH
        verify_cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(tmp_path),
            "-f",
            dec_fmt,
            "-ar",
            str(out_rate),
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
        decoded_samples = len(dec.stdout) // dec_width
        tolerance = 0 if out_rate == source_sample_rate else 2
        if len(dec.stdout) % dec_width != 0 or abs(decoded_samples - expected_samples) > tolerance:
            raise RuntimeError(
                f"FLAC verification failed: expected {expected_samples} samples, "
                f"decoded {decoded_samples}"
            )
        os.replace(tmp_path, target)
        tmp_path = None
        return decoded_samples
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _write_opus(
    target: Path,
    pcm: bytes,
    source_sample_rate: int,
    bitrate: int,
    *,
    output_sample_rate: int | None = None,
    audio_filter: str | None = None,
    chapters_meta_path: Path | None = None,
    metadata: Mapping[str, str] | None = None,
) -> int:
    _require_ffmpeg("to export Opus audio")
    target_rate = (
        playback.opus_safe_rate(source_sample_rate)
        if output_sample_rate is None
        else output_sample_rate
    )
    in_samples = len(pcm) // SAMPLE_WIDTH
    expected_samples = (
        in_samples
        if target_rate == source_sample_rate
        else int(round(in_samples * target_rate / source_sample_rate))
    )
    tmp_path = _temp_file_in(target.parent, target.name)
    try:
        source_args = [
            "-f",
            "s16le",
            "-ar",
            str(source_sample_rate),
            "-ac",
            str(CHANNELS),
            "-i",
            "pipe:0",
        ]
        if chapters_meta_path is not None:
            source_args.extend(["-i", str(chapters_meta_path), "-map_metadata", "1"])
        if audio_filter is not None:
            source_args.extend(["-af", audio_filter])
        if target_rate != source_sample_rate:
            source_args.extend(["-ar", str(target_rate)])
        cmd = audio.opus_command(source_args, tmp_path, bitrate)
        if metadata:
            # Place tags after codec args (before output -f opus), not before input -f s16le.
            fmt_idx = cmd.index("-f", cmd.index("-c:a"))
            cmd[fmt_idx:fmt_idx] = _metadata_args(metadata)
        proc = subprocess.run(
            cmd,
            input=pcm,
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
        return expected_samples
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _write_pcm(
    target: Path,
    pcm: bytes,
    *,
    fmt: str,
    source_sample_rate: int,
    output_sample_rate: int | None = None,
    bit_depth: int | None = None,
    opus_bitrate: int,
    audio_filter: str | None = None,
    chapters_meta_path: Path | None = None,
    metadata: Mapping[str, str] | None = None,
) -> int:
    if fmt == "wav":
        return _write_wav(
            target,
            pcm,
            source_sample_rate,
            output_sample_rate=output_sample_rate,
            bit_depth=16 if bit_depth is None else bit_depth,
            audio_filter=audio_filter,
            metadata=metadata,
        )
    if fmt == "flac":
        return _write_flac(
            target,
            pcm,
            source_sample_rate,
            output_sample_rate=output_sample_rate,
            bit_depth=16 if bit_depth is None else bit_depth,
            audio_filter=audio_filter,
            chapters_meta_path=chapters_meta_path,
            metadata=metadata,
        )
    if fmt == "opus":
        return _write_opus(
            target,
            pcm,
            source_sample_rate,
            opus_bitrate,
            output_sample_rate=output_sample_rate,
            audio_filter=audio_filter,
            chapters_meta_path=chapters_meta_path,
            metadata=metadata,
        )
    raise errors.FariError(errors.INVALID_REQUEST, f"unsupported export format: {fmt}")


def _escape_ffmetadata(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\r", " ")
        .replace("\n", "\\\n")
    )


def _format_timecode(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def _scale_sample(sample: int, src_rate: int, dst_rate: int) -> int:
    if src_rate == dst_rate:
        return int(sample)
    return int(round(sample * dst_rate / src_rate))


def _load_script_segments_map(take: library.Take) -> dict[str, script.Segment]:
    script_path = take.script_path
    if script_path is None or not script_path.is_file():
        return {}
    try:
        return {seg.id: seg for seg in script.read_script(script_path)}
    except (OSError, ValueError):
        return {}


@dataclass(frozen=True)
class _SectionSpec:
    index: int
    group: int
    title: str
    start_sample: int
    end_sample: int
    segment_ids: tuple[str, ...]
    line_ids: tuple[str, ...]
    aliases: tuple[str, ...]
    speakers: tuple[str, ...]
    estimated: bool


@dataclass(frozen=True)
class _LineClipSpec:
    index: int
    segment_id: str
    line_id: str
    alias: str
    speaker: str
    kind: str
    group: int
    group_title: str
    text: str
    start_sample: int
    end_sample: int
    boundary_source: str
    estimated: bool


def _resolve_sections(
    take: library.Take,
    timeline_entries: Sequence[Mapping[str, Any]],
    total_samples: int,
    *,
    script_by_id: Mapping[str, script.Segment] | None = None,
) -> list[_SectionSpec]:
    """Derive ordered named sections/chapters from ``timeline.jsonl`` and ``script.json``."""
    if not timeline_entries:
        return []
    seg_map = _load_script_segments_map(take) if script_by_id is None else script_by_id

    runs: list[tuple[int, list[Mapping[str, Any]]]] = []
    for entry in timeline_entries:
        seg_id = str(entry.get("segment_id", ""))
        seg = seg_map.get(seg_id)
        raw_group = entry.get("group")
        if raw_group is None or isinstance(raw_group, bool):
            group = seg.group if seg is not None else 1
        else:
            group = int(raw_group)
        if not runs or runs[-1][0] != group:
            runs.append((group, [entry]))
        else:
            runs[-1][1].append(entry)

    sections: list[_SectionSpec] = []
    for idx, (group, entries) in enumerate(runs, start=1):
        explicit_title = ""
        heading_title = ""
        seg_ids: list[str] = []
        line_ids: list[str] = []
        aliases: list[str] = []
        speakers: list[str] = []
        estimated = False
        for entry in entries:
            seg_id = str(entry.get("segment_id", ""))
            seg = seg_map.get(seg_id)
            if seg_id:
                seg_ids.append(seg_id)
            lid = str(entry.get("line_id") or (seg.line_id if seg is not None else "") or "").strip()
            if lid:
                line_ids.append(lid)
            al = str(entry.get("alias") or (seg.alias if seg is not None else "") or "").strip()
            if al:
                aliases.append(al)
            spk = str(entry.get("speaker") or (seg.speaker if seg is not None else "narrator") or "narrator").strip()
            if spk and spk not in speakers:
                speakers.append(spk)
            if entry.get("extent") == "estimated":
                estimated = True
            gt = " ".join(
                str(entry.get("group_title") or (seg.group_title if seg is not None else "") or "").split()
            ).strip()
            if gt and not explicit_title:
                explicit_title = gt
            kind = str(entry.get("kind") or (seg.kind if seg is not None else script.DEFAULT_KIND)).strip().lower()
            if kind == "heading" and not heading_title and seg is not None and seg.text.strip():
                first_line = next((ln.strip() for ln in seg.text.splitlines() if ln.strip()), "")
                if first_line:
                    heading_title = " ".join(first_line.split()).strip()

        title = explicit_title or heading_title or f"Section {idx}"
        raw_start = int(entries[0].get("start_sample", 0))
        raw_end = int(entries[-1].get("end_sample", raw_start))
        clamped_start = max(0, min(total_samples, raw_start))
        clamped_end = max(clamped_start, min(total_samples, raw_end))
        sections.append(
            _SectionSpec(
                index=idx,
                group=group,
                title=title,
                start_sample=clamped_start,
                end_sample=clamped_end,
                segment_ids=tuple(seg_ids),
                line_ids=tuple(line_ids),
                aliases=tuple(aliases),
                speakers=tuple(speakers),
                estimated=estimated,
            )
        )
    return sections


def _build_chapters_doc(
    take: library.Take,
    sections: Sequence[_SectionSpec],
    *,
    source_sample_rate: int,
    output_sample_rate: int,
    output_total_samples: int,
    trimmed_head_source: int = 0,
    trimmed_tail_source: int = 0,
    source_total_samples: int = 0,
) -> dict[str, Any]:
    """Build a ``fari.chapters/1`` marker sidecar adjusted for trimming and resampling."""
    trimmed_total_source = max(0, source_total_samples - trimmed_head_source - trimmed_tail_source)
    chapters: list[dict[str, Any]] = []
    for sec in sections:
        adj_start = max(0, min(trimmed_total_source, sec.start_sample - trimmed_head_source))
        adj_end = max(adj_start, min(trimmed_total_source, sec.end_sample - trimmed_head_source))
        out_start = max(0, min(output_total_samples, _scale_sample(adj_start, source_sample_rate, output_sample_rate)))
        out_end = max(out_start, min(output_total_samples, _scale_sample(adj_end, source_sample_rate, output_sample_rate)))
        start_s = round(out_start / output_sample_rate, 6)
        end_s = round(out_end / output_sample_rate, 6)
        chapters.append(
            {
                "index": sec.index,
                "group": sec.group,
                "title": sec.title,
                "start_sample": out_start,
                "end_sample": out_end,
                "start_seconds": start_s,
                "end_seconds": end_s,
                "duration_seconds": round(max(0.0, end_s - start_s), 6),
                "start_timecode": _format_timecode(start_s),
                "end_timecode": _format_timecode(end_s),
                "segment_ids": list(sec.segment_ids),
                "line_ids": list(sec.line_ids),
                "aliases": list(sec.aliases),
                "speakers": list(sec.speakers),
                "estimated": sec.estimated,
            }
        )
    return {
        "schema": CHAPTERS_SCHEMA,
        "take_id": take.id,
        "sample_rate": output_sample_rate,
        "total_samples": output_total_samples,
        "chapters": chapters,
    }


def _write_ffmetadata_file(chapters_doc: Mapping[str, Any], directory: Path) -> Path | None:
    """Write Xiph/Vorbis ``CHAPTERNNN`` tags in FFMETADATA format for FLAC and Opus.

    Uses ``CHAPTERNNN`` / ``CHAPTERNNNNAME`` metadata tags rather than
    ``[CHAPTER]`` blocks so both raw FLAC and Ogg Opus containers preserve
    millisecond-accurate jump points under ``ffmpeg`` ``-map_metadata 1``.
    """
    chapters = chapters_doc.get("chapters")
    if not isinstance(chapters, list) or not chapters:
        return None
    lines = [";FFMETADATA1"]
    emitted = 0
    for ch in chapters:
        if not isinstance(ch, Mapping):
            continue
        emitted += 1
        start_s = float(ch.get("start_seconds", 0.0))
        tc = str(ch.get("start_timecode") or _format_timecode(start_s))
        title = _escape_ffmetadata(str(ch.get("title", f"Section {emitted}")))
        lines.append(f"CHAPTER{emitted:03d}={tc}")
        lines.append(f"CHAPTER{emitted:03d}NAME={title}")
    if emitted == 0:
        return None
    meta_path = _temp_file_in(directory, "ffmetadata")
    meta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return meta_path


def _resolve_line_clips(
    take: library.Take,
    timeline_entries: Sequence[Mapping[str, Any]],
    total_samples: int,
    sample_rate: int,
    *,
    script_by_id: Mapping[str, script.Segment],
    environ: Mapping[str, str] | None = None,
) -> tuple[list[_LineClipSpec], list[str]]:
    """Resolve per-line clip boundaries, refining ``extent='estimated'`` via ``timing.jsonl``."""
    has_estimated = any(entry.get("extent") == "estimated" for entry in timeline_entries)
    cues_by_seg: dict[str, list[Any]] = {}
    if has_estimated:
        from . import timing as timing_mod

        timing_path = take.path / timing_mod.TIMING_FILENAME
        cues: list[Any] = []
        if timing_path.is_file():
            try:
                cues = timing_mod.read_timing(timing_path)
            except (OSError, ValueError):
                cues = []
        else:
            try:
                timing_mod.compute_take_timing(
                    take,
                    cache_enabled=True,
                    environ=environ,
                )
                if timing_path.is_file():
                    cues = timing_mod.read_timing(timing_path)
            except Exception:
                cues = []
        for cue in cues:
            cues_by_seg.setdefault(cue.segment_id, []).append(cue)

    group_titles = script.derive_group_titles(list(script_by_id.values()))
    clips: list[_LineClipSpec] = []
    unaligned_estimated: list[str] = []

    raw_items: list[dict[str, Any]] = []
    for idx, entry in enumerate(timeline_entries, start=1):
        seg_id = str(entry.get("segment_id", f"seg-{idx:04d}"))
        seg = script_by_id.get(seg_id)
        line_id = str(entry.get("line_id") or (seg.line_id if seg is not None else "") or "").strip()
        alias = str(entry.get("alias") or (seg.alias if seg is not None else "") or "").strip()
        speaker = str(entry.get("speaker") or (seg.speaker if seg is not None else "narrator") or "narrator").strip()
        kind = str(entry.get("kind") or (seg.kind if seg is not None else script.DEFAULT_KIND)).strip().lower()
        raw_group = entry.get("group")
        if raw_group is None or isinstance(raw_group, bool):
            group = seg.group if seg is not None else 1
        else:
            group = int(raw_group)
        gtitle = " ".join(
            str(
                entry.get("group_title")
                or (seg.group_title if seg is not None else "")
                or group_titles.get(group, "")
                or ""
            ).split()
        ).strip()
        text = seg.text if seg is not None else ""
        t_start = max(0, min(total_samples, int(entry.get("start_sample", 0))))
        t_end = max(t_start, min(total_samples, int(entry.get("end_sample", t_start))))
        is_est = entry.get("extent") == "estimated"
        if not is_est:
            start_s, end_s = t_start, t_end
            boundary_source = "timeline"
            estimated = False
        else:
            seg_cues = cues_by_seg.get(seg_id) or []
            if seg_cues and all(not getattr(c, "estimated", True) for c in seg_cues):
                cue_sr = int(getattr(seg_cues[0], "sample_rate", sample_rate))
                c_lo = min(int(c.start_sample) for c in seg_cues)
                c_hi = max(int(c.end_sample) for c in seg_cues)
                start_s = max(0, min(total_samples, _scale_sample(c_lo, cue_sr, sample_rate)))
                end_s = max(start_s, min(total_samples, _scale_sample(c_hi, cue_sr, sample_rate)))
                boundary_source = f"timing:{seg_cues[0].source}"
                estimated = False
            else:
                start_s, end_s = t_start, t_end
                cue_src = seg_cues[0].source if seg_cues else "proportional"
                boundary_source = f"estimated:{cue_src}"
                estimated = True
                unaligned_estimated.append(seg_id)
        raw_items.append(
            {
                "index": idx,
                "segment_id": seg_id,
                "line_id": line_id,
                "alias": alias,
                "speaker": speaker,
                "kind": kind,
                "group": group,
                "group_title": gtitle,
                "text": text,
                "start_sample": start_s,
                "end_sample": end_s,
                "boundary_source": boundary_source,
                "estimated": estimated,
            }
        )

    # Ensure monotonic non-overlapping clip bounds when aligned cues touch.
    for i in range(len(raw_items) - 1):
        cur = raw_items[i]
        nxt = raw_items[i + 1]
        if cur["end_sample"] > nxt["start_sample"]:
            mid = (cur["end_sample"] + nxt["start_sample"]) // 2
            cur["end_sample"] = max(cur["start_sample"], mid)
            nxt["start_sample"] = min(nxt["end_sample"], max(cur["end_sample"], mid))

    for item in raw_items:
        clips.append(_LineClipSpec(**item))
    return clips, unaligned_estimated


def _allocate_unique_filename(stem: str, fmt: str, used: set[str]) -> str:
    candidate = f"{stem}.{fmt}"
    if candidate not in used:
        used.add(candidate)
        return candidate
    counter = 2
    while f"{stem}-{counter}.{fmt}" in used:
        counter += 1
    unique = f"{stem}-{counter}.{fmt}"
    used.add(unique)
    return unique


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
    loudness: str | float | int | None = None,
    true_peak: float | int | None = None,
    sample_rate: int | None = None,
    bit_depth: int | None = None,
    trim_silence: bool = False,
    pad_ms: float = 0.0,
    fade_ms: float | None = None,
    chapters: bool = False,
    chapters_out: str | Path | None = None,
    split: str | None = None,
    strict_cuts: bool = False,
    embed_provenance: bool = False,
    cwd: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Export ``take`` to ``fmt`` with optional stems, chapters, and split clips."""
    if fmt not in EXPORT_FORMATS:
        allowed = ", ".join(EXPORT_FORMATS)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported export format {fmt!r}; expected one of: {allowed}",
        )
    if split is not None and split not in SPLIT_MODES:
        allowed = ", ".join(SPLIT_MODES)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported split mode {split!r}; expected one of: {allowed}",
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
    loudness_spec = parse_loudness(loudness, true_peak=true_peak)
    requested_rate = validate_sample_rate(sample_rate, fmt) if sample_rate is not None else None
    effective_bit_depth = validate_bit_depth(bit_depth, fmt)
    effective_pad_ms = _validate_non_negative_ms(pad_ms, "pad_ms")
    effective_fade_ms = (
        (DEFAULT_TRIM_FADE_MS if trim_silence else 0.0)
        if fade_ms is None
        else _validate_non_negative_ms(fade_ms, "fade_ms")
    )

    base_cwd = Path.cwd() if cwd is None else cwd
    target_path = resolve_output_path(take, fmt, out, cwd=base_cwd)
    stems_dir = (
        target_path.with_name(f"{target_path.stem}.stems")
        if stems
        else None
    )
    split_dir = (
        target_path.with_name(f"{target_path.stem}.{split}")
        if split is not None
        else None
    )
    want_chapters = bool(chapters or chapters_out is not None or split == "sections")
    resolved_chapters_out: Path | None = None
    if chapters_out is not None:
        raw_ch = Path(str(chapters_out)).expanduser()
        if not raw_ch.is_absolute():
            raw_ch = base_cwd / raw_ch
        resolved_chapters_out = Path(os.path.abspath(str(raw_ch)))
    elif chapters:
        resolved_chapters_out = target_path.with_name(f"{target_path.stem}.chapters.json")
    elif split == "sections" and split_dir is not None:
        resolved_chapters_out = split_dir / "chapters.json"

    if os.path.lexists(target_path) and not force:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"output file already exists: {target_path}; pass --force to overwrite",
        )
    if resolved_chapters_out is not None and os.path.lexists(resolved_chapters_out) and not force:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"chapters file already exists: {resolved_chapters_out}; pass --force to overwrite",
        )
    for label, dir_path in (("stems", stems_dir), ("split", split_dir)):
        if dir_path is not None:
            if os.path.lexists(dir_path) and not dir_path.is_dir():
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"{label} path exists and is not a directory: {dir_path}",
                )
            if not force and dir_path.is_dir() and any(dir_path.iterdir()):
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"{label} directory already exists: {dir_path}; pass --force to overwrite",
                )

    timeline_entries = read_timeline(take)
    source_sample_rate = take_sample_rate(take, timeline_entries)
    if requested_rate is not None:
        output_sample_rate = requested_rate
    elif fmt == "opus":
        output_sample_rate = playback.opus_safe_rate(source_sample_rate)
    else:
        output_sample_rate = source_sample_rate

    needs_reencode = (
        loudness_spec is not None
        or trim_silence
        or effective_fade_ms > 0.0
        or chapters
        or (requested_rate is not None and requested_rate != source_sample_rate)
    )
    notices: list[str] = []

    pcm = assemble_lossless_pcm(take, source_sample_rate, environ=environ)
    audio_file: Path | None = None
    copy_opus = False
    if pcm is not None:
        source = "lossless-cache"
    else:
        can_byte_copy_opus = (
            fmt == "opus"
            and bitrate is None
            and not needs_reencode
            and not stems
            and split is None
            and not want_chapters
            and take.audio is not None
            and take.audio.suffix.lower() == ".opus"
        )
        lossless_file = None if can_byte_copy_opus else take.lossless_audio
        if lossless_file is not None and lossless_file.is_file():
            audio_file = lossless_file
            source = "take-audio"
            pcm = decode_pcm(audio_file, source_sample_rate)
        else:
            audio_file = take.audio
            if audio_file is None:
                raise errors.FariError(errors.INVALID_REQUEST, NO_AUDIO_MESSAGE)
            source = "take-audio"
            copy_opus = (
                fmt == "opus"
                and bitrate is None
                and audio_file.suffix.lower() == ".opus"
                and not needs_reencode
            )
            if not copy_opus or stems or split is not None or want_chapters:
                pcm = decode_pcm(audio_file, source_sample_rate)
            if audio_file.suffix.lower() == ".opus" and fmt in {"wav", "flac"}:
                notices.append(LOSSY_OPUS_NOTICE)

    raw_total_samples = (len(pcm) // SAMPLE_WIDTH) if pcm is not None else 0
    script_by_id = _load_script_segments_map(take) if (want_chapters or split is not None) else {}
    stem_specs: list[_SpeakerStem] = []
    if stems:
        if not timeline_entries:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                "this take has no segment timeline for stems",
            )
        assert pcm is not None
        stem_specs = _plan_stems(timeline_entries, raw_total_samples, fmt)

    section_specs: list[_SectionSpec] = []
    line_clip_specs: list[_LineClipSpec] = []
    unaligned_estimated: list[str] = []
    if want_chapters or split == "sections":
        if not timeline_entries and split == "sections":
            raise errors.FariError(
                errors.INVALID_REQUEST,
                "this take has no segment timeline for sections",
            )
        section_specs = _resolve_sections(
            take, timeline_entries, raw_total_samples, script_by_id=script_by_id
        )
    if split == "lines":
        if not timeline_entries:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                "this take has no segment timeline for line clips",
            )
        line_clip_specs, unaligned_estimated = _resolve_line_clips(
            take,
            timeline_entries,
            raw_total_samples,
            source_sample_rate,
            script_by_id=script_by_id,
            environ=environ,
        )
        if unaligned_estimated:
            names = ", ".join(unaligned_estimated)
            msg = f"line clip boundaries are estimated from unaligned packed batches for: {names}"
            if strict_cuts:
                raise errors.FariError(errors.INVALID_REQUEST, msg)
            notices.append(msg)

    trim_bounds: TrimBounds | None = None
    master_pcm = pcm
    if master_pcm is not None:
        if trim_silence:
            trim_bounds = find_trim_bounds(
                master_pcm,
                source_sample_rate,
                pad_ms=effective_pad_ms,
            )
            master_pcm, trim_bounds = trim_pcm(
                master_pcm,
                source_sample_rate,
                bounds=trim_bounds,
                fade_ms=effective_fade_ms,
            )
        elif effective_fade_ms > 0.0:
            master_pcm = apply_fade_pcm(master_pcm, source_sample_rate, effective_fade_ms)

    loudness_measurement: LoudnessMeasurement | None = None
    audio_filter: str | None = None
    if loudness_spec is not None and master_pcm is not None:
        loudness_measurement = measure_loudness(master_pcm, source_sample_rate, loudness_spec)
        audio_filter = _loudness_filter(loudness_measurement, loudness_spec)

    trimmed_head_src = trim_bounds.trimmed_head_samples if trim_bounds is not None else 0
    trimmed_tail_src = trim_bounds.trimmed_tail_samples if trim_bounds is not None else 0
    est_master_out_samples = (
        _scale_sample(len(master_pcm) // SAMPLE_WIDTH, source_sample_rate, output_sample_rate)
        if master_pcm is not None
        else 0
    )

    provenance_doc: dict[str, Any] | None = None
    metadata_tags: dict[str, str] | None = None
    if embed_provenance:
        provenance_doc = provenance.build_take_provenance(take)
        metadata_tags = provenance.export_metadata_tags(provenance_doc)

    chapters_doc: dict[str, Any] | None = None
    ffmetadata_path: Path | None = None
    if want_chapters:
        chapters_doc = _build_chapters_doc(
            take,
            section_specs,
            source_sample_rate=source_sample_rate,
            output_sample_rate=output_sample_rate,
            output_total_samples=est_master_out_samples,
            trimmed_head_source=trimmed_head_src,
            trimmed_tail_source=trimmed_tail_src,
            source_total_samples=raw_total_samples,
        )
        if chapters:
            if fmt == "wav":
                notices.append(WAV_CHAPTERS_NOTICE)
            else:
                ffmetadata_path = _write_ffmetadata_file(chapters_doc, target_path.parent)

    output_samples: int | None = None
    try:
        if copy_opus:
            assert audio_file is not None
            if metadata_tags:
                _remux_opus_with_metadata(audio_file, target_path, metadata_tags)
            else:
                _copy_file_atomic(audio_file, target_path)
        else:
            assert master_pcm is not None
            output_samples = _write_pcm(
                target_path,
                master_pcm,
                fmt=fmt,
                source_sample_rate=source_sample_rate,
                output_sample_rate=output_sample_rate,
                bit_depth=effective_bit_depth,
                opus_bitrate=effective_bitrate,
                audio_filter=audio_filter,
                chapters_meta_path=ffmetadata_path,
                metadata=metadata_tags,
            )
    finally:
        if ffmetadata_path is not None:
            ffmetadata_path.unlink(missing_ok=True)

    if chapters_doc is not None and output_samples is not None and output_samples != est_master_out_samples:
        chapters_doc["total_samples"] = output_samples
        if chapters_doc["chapters"]:
            last = chapters_doc["chapters"][-1]
            if last["end_sample"] > output_samples:
                last["end_sample"] = output_samples
                last["end_seconds"] = round(output_samples / output_sample_rate, 6)
                last["duration_seconds"] = round(max(0.0, last["end_seconds"] - last["start_seconds"]), 6)
                last["end_timecode"] = _format_timecode(last["end_seconds"])

    if trim_bounds is None:
        trimmed_head_out = 0
        trimmed_tail_out = 0
    elif output_sample_rate == source_sample_rate:
        trimmed_head_out = trim_bounds.trimmed_head_samples
        trimmed_tail_out = trim_bounds.trimmed_tail_samples
    else:
        rate_scale = output_sample_rate / source_sample_rate
        trimmed_head_out = int(round(trim_bounds.trimmed_head_samples * rate_scale))
        trimmed_tail_out = int(round(trim_bounds.trimmed_tail_samples * rate_scale))

    mastering: dict[str, Any] = {
        "sample_rate": output_sample_rate,
        "bit_depth": effective_bit_depth,
        "loudness_target_lufs": loudness_spec.target_lufs if loudness_spec is not None else None,
        "true_peak_dbtp": loudness_spec.true_peak_dbtp if loudness_spec is not None else None,
        "measured_input_lufs": (
            round(loudness_measurement.input_i, 2)
            if loudness_measurement is not None and loudness_measurement.input_i is not None
            else None
        ),
        "measured_input_tp": (
            round(loudness_measurement.input_tp, 2)
            if loudness_measurement is not None and loudness_measurement.input_tp is not None
            else None
        ),
        "applied": bool(loudness_measurement is not None and not loudness_measurement.silent),
        "reason": (
            "silent"
            if loudness_measurement is not None and loudness_measurement.silent
            else None
        ),
        "applied_gain_db": (
            round(loudness_measurement.gain_db, 3)
            if loudness_measurement is not None and not loudness_measurement.silent
            else 0.0
        ),
        "trim_silence": bool(trim_silence),
        "pad_ms": effective_pad_ms,
        "fade_ms": effective_fade_ms,
        "trimmed_head_samples": trimmed_head_out,
        "trimmed_tail_samples": trimmed_tail_out,
    }

    chapters_result: dict[str, Any] | None = None
    if chapters_doc is not None and resolved_chapters_out is not None:
        resolved_chapters_out.parent.mkdir(parents=True, exist_ok=True)
        library.write_json_atomic(resolved_chapters_out, chapters_doc)
        chapters_result = {
            **chapters_doc,
            "path": str(resolved_chapters_out),
            "embedded": bool(chapters and fmt in {"flac", "opus"} and bool(chapters_doc["chapters"])),
        }

    stems_result: dict[str, Any] | None = None
    if stems and stems_dir is not None:
        assert pcm is not None
        stems_dir.mkdir(parents=True, exist_ok=True)
        total_bytes = raw_total_samples * SAMPLE_WIDTH
        stem_total_samples: int | None = output_samples
        for spec in stem_specs:
            buf = bytearray(total_bytes)
            for start, end in spec.extents:
                if end > start:
                    b0 = start * SAMPLE_WIDTH
                    b1 = end * SAMPLE_WIDTH
                    buf[b0:b1] = pcm[b0:b1]
            stem_pcm = bytes(buf)
            if trim_bounds is not None:
                stem_pcm, _ = trim_pcm(
                    stem_pcm,
                    source_sample_rate,
                    bounds=trim_bounds,
                    fade_ms=effective_fade_ms,
                )
            elif effective_fade_ms > 0.0:
                stem_pcm = apply_fade_pcm(stem_pcm, source_sample_rate, effective_fade_ms)
            written_samples = _write_pcm(
                stems_dir / spec.filename,
                stem_pcm,
                fmt=fmt,
                source_sample_rate=source_sample_rate,
                output_sample_rate=output_sample_rate,
                bit_depth=effective_bit_depth,
                opus_bitrate=effective_bitrate,
                audio_filter=audio_filter,
                metadata=metadata_tags,
            )
            if stem_total_samples is None:
                stem_total_samples = written_samples
            elif written_samples != stem_total_samples:
                raise RuntimeError(
                    f"stem {spec.filename} sample count mismatch: "
                    f"expected {stem_total_samples}, got {written_samples}"
                )
        stems_doc: dict[str, Any] = {
            "schema": STEMS_SCHEMA,
            "take_id": take.id,
            "sample_rate": output_sample_rate,
            "total_samples": int(stem_total_samples or 0),
            "source": source,
            "mastering": mastering,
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

    clips_result: dict[str, Any] | None = None
    if split is not None and split_dir is not None:
        assert pcm is not None
        split_dir.mkdir(parents=True, exist_ok=True)
        used_filenames: set[str] = set()
        clip_records: list[dict[str, Any]] = []
        total_out_samples = _scale_sample(raw_total_samples, source_sample_rate, output_sample_rate)

        if split == "sections":
            for sec in section_specs:
                stem = f"{sec.index:03d}-{slugify(sec.title, max_len=36, fallback='section')}"
                filename = _allocate_unique_filename(stem, fmt, used_filenames)
                clip_pcm = pcm[sec.start_sample * SAMPLE_WIDTH : sec.end_sample * SAMPLE_WIDTH]
                clip_trim: TrimBounds | None = None
                if trim_silence:
                    clip_pcm, clip_trim = trim_pcm(
                        clip_pcm,
                        source_sample_rate,
                        pad_ms=effective_pad_ms,
                        fade_ms=effective_fade_ms,
                    )
                elif effective_fade_ms > 0.0:
                    clip_pcm = apply_fade_pcm(clip_pcm, source_sample_rate, effective_fade_ms)
                clip_out_samples = _write_pcm(
                    split_dir / filename,
                    clip_pcm,
                    fmt=fmt,
                    source_sample_rate=source_sample_rate,
                    output_sample_rate=output_sample_rate,
                    bit_depth=effective_bit_depth,
                    opus_bitrate=effective_bitrate,
                    audio_filter=audio_filter,
                    metadata=metadata_tags,
                )
                tl_start_out = _scale_sample(sec.start_sample, source_sample_rate, output_sample_rate)
                tl_end_out = _scale_sample(sec.end_sample, source_sample_rate, output_sample_rate)
                t_head = _scale_sample(clip_trim.trimmed_head_samples, source_sample_rate, output_sample_rate) if clip_trim is not None else 0
                t_tail = _scale_sample(clip_trim.trimmed_tail_samples, source_sample_rate, output_sample_rate) if clip_trim is not None else 0
                clip_records.append(
                    {
                        "index": sec.index,
                        "group": sec.group,
                        "title": sec.title,
                        "file": filename,
                        "timeline_start_sample": tl_start_out,
                        "timeline_end_sample": tl_end_out,
                        "trimmed_head_samples": t_head,
                        "trimmed_tail_samples": t_tail,
                        "placement_start_sample": tl_start_out + t_head,
                        "output_samples": clip_out_samples,
                        "start_seconds": round(tl_start_out / output_sample_rate, 6),
                        "end_seconds": round(tl_end_out / output_sample_rate, 6),
                        "duration_seconds": round(clip_out_samples / output_sample_rate, 6),
                        "segment_ids": list(sec.segment_ids),
                        "line_ids": list(sec.line_ids),
                        "aliases": list(sec.aliases),
                        "speakers": list(sec.speakers),
                        "estimated": sec.estimated,
                    }
                )
        else:
            for lc in line_clip_specs:
                label = slugify(lc.alias or lc.speaker, max_len=24, fallback="line")
                tail_id = lc.line_id if lc.line_id else slugify(lc.segment_id, max_len=16, fallback="seg")
                stem = f"{lc.index:03d}-{label}-{tail_id}"
                filename = _allocate_unique_filename(stem, fmt, used_filenames)
                clip_pcm = pcm[lc.start_sample * SAMPLE_WIDTH : lc.end_sample * SAMPLE_WIDTH]
                clip_trim = None
                if trim_silence:
                    clip_pcm, clip_trim = trim_pcm(
                        clip_pcm,
                        source_sample_rate,
                        pad_ms=effective_pad_ms,
                        fade_ms=effective_fade_ms,
                    )
                elif effective_fade_ms > 0.0:
                    clip_pcm = apply_fade_pcm(clip_pcm, source_sample_rate, effective_fade_ms)
                clip_out_samples = _write_pcm(
                    split_dir / filename,
                    clip_pcm,
                    fmt=fmt,
                    source_sample_rate=source_sample_rate,
                    output_sample_rate=output_sample_rate,
                    bit_depth=effective_bit_depth,
                    opus_bitrate=effective_bitrate,
                    audio_filter=audio_filter,
                    metadata=metadata_tags,
                )
                tl_start_out = _scale_sample(lc.start_sample, source_sample_rate, output_sample_rate)
                tl_end_out = _scale_sample(lc.end_sample, source_sample_rate, output_sample_rate)
                t_head = _scale_sample(clip_trim.trimmed_head_samples, source_sample_rate, output_sample_rate) if clip_trim is not None else 0
                t_tail = _scale_sample(clip_trim.trimmed_tail_samples, source_sample_rate, output_sample_rate) if clip_trim is not None else 0
                clip_records.append(
                    {
                        "index": lc.index,
                        "segment_id": lc.segment_id,
                        "line_id": lc.line_id or None,
                        "alias": lc.alias or None,
                        "speaker": lc.speaker,
                        "kind": lc.kind,
                        "group": lc.group,
                        "group_title": lc.group_title or None,
                        "text": lc.text,
                        "file": filename,
                        "timeline_start_sample": tl_start_out,
                        "timeline_end_sample": tl_end_out,
                        "trimmed_head_samples": t_head,
                        "trimmed_tail_samples": t_tail,
                        "placement_start_sample": tl_start_out + t_head,
                        "output_samples": clip_out_samples,
                        "start_seconds": round(tl_start_out / output_sample_rate, 6),
                        "end_seconds": round(tl_end_out / output_sample_rate, 6),
                        "duration_seconds": round(clip_out_samples / output_sample_rate, 6),
                        "boundary_source": lc.boundary_source,
                        "estimated": lc.estimated,
                    }
                )

        clips_doc: dict[str, Any] = {
            "schema": CLIPS_SCHEMA,
            "mode": split,
            "take_id": take.id,
            "sample_rate": output_sample_rate,
            "total_samples": total_out_samples,
            "source": source,
            "mastering": mastering,
            "clips": clip_records,
        }
        library.write_json_atomic(split_dir / "clips.json", clips_doc)
        clips_result = {
            **clips_doc,
            "directory": str(split_dir),
        }

    if output_samples is not None:
        seconds = round(output_samples / output_sample_rate, 3)
    else:
        manifest_seconds = take.manifest.get("audio_seconds")
        if isinstance(manifest_seconds, (int, float)) and not isinstance(manifest_seconds, bool):
            seconds = round(float(manifest_seconds), 3)
        elif timeline_entries:
            max_end = max(int(e.get("end_sample", 0)) for e in timeline_entries)
            seconds = round(max_end / source_sample_rate, 3)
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
        "mastering": mastering,
    }
    if stems_result is not None:
        payload["stems"] = stems_result
    if chapters_result is not None:
        payload["chapters"] = chapters_result
    if clips_result is not None:
        payload["clips"] = clips_result
    if embed_provenance and provenance_doc is not None:
        payload["provenance_embedded"] = True
        payload["provenance_sha256"] = provenance.provenance_digest(provenance_doc)
    return payload
