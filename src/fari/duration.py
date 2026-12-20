"""Post-processing audio duration fitting using ffmpeg time-stretching.

Fits individual script lines or whole takes to target durations strictly in
post-processing via pitch-preserving ``rubberband`` (when compiled into local
``ffmpeg``) or chained ``atempo`` filters. Synthesis model speed parameters
are never modified.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import errors, export, library, script
from .protocol import CHANNELS, SAMPLE_WIDTH

FIT_SCHEMA = "fari.fit/1"
DEFAULT_MIN_RATIO = 0.75
DEFAULT_MAX_RATIO = 1.35
DEFAULT_TOLERANCE_MS = 25.0
MIN_ALLOWED_RATIO = 0.25
MAX_ALLOWED_RATIO = 4.0
VALID_ENGINES: tuple[str, ...] = ("auto", "rubberband", "atempo")
VALID_MISFIT_MODES: tuple[str, ...] = ("clamp", "skip", "fail")
VALID_FORMATS: tuple[str, ...] = ("wav", "flac", "opus")
DEFAULT_FORMAT = "wav"
_RUBBERBAND_RE = re.compile(r"\brubberband\b")


def _require_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise errors.FariError(errors.INVALID_REQUEST, f"{label} must be a number")
    num = float(value)
    if not math.isfinite(num):
        raise errors.FariError(errors.INVALID_REQUEST, f"{label} must be finite")
    return num


def validate_bounds(
    min_ratio: float = DEFAULT_MIN_RATIO,
    max_ratio: float = DEFAULT_MAX_RATIO,
    tolerance_ms: float = DEFAULT_TOLERANCE_MS,
) -> tuple[float, float, float]:
    """Validate tempo-ratio safety bounds and tolerance in milliseconds."""
    lo = _require_finite(min_ratio, "min_ratio")
    hi = _require_finite(max_ratio, "max_ratio")
    tol = _require_finite(tolerance_ms, "tolerance_ms")
    if not (MIN_ALLOWED_RATIO <= lo <= 1.0 <= hi <= MAX_ALLOWED_RATIO):
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"ratio bounds must satisfy {MIN_ALLOWED_RATIO} <= min_ratio <= 1.0 <= max_ratio <= {MAX_ALLOWED_RATIO}, "
            f"got min_ratio={lo:g}, max_ratio={hi:g}",
        )
    if tol < 0.0:
        raise errors.FariError(errors.INVALID_REQUEST, "tolerance_ms must be >= 0")
    return lo, hi, tol


def _validate_target_seconds(value: Any, label: str = "target_seconds") -> float:
    num = _require_finite(value, label)
    if num <= 0.0:
        raise errors.FariError(errors.INVALID_REQUEST, f"{label} must be > 0, got {num:g}")
    return num


@functools.lru_cache(maxsize=4)
def has_rubberband(ffmpeg_path: str) -> bool:
    """Return True when ``ffmpeg_path`` includes the ``rubberband`` audio filter."""
    proc = subprocess.run(
        [ffmpeg_path, "-hide_banner", "-filters"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        return False
    output = proc.stdout.decode("utf-8", errors="replace")
    return any(_RUBBERBAND_RE.search(line) for line in output.splitlines())


def resolve_engine(engine: str = "auto") -> tuple[str, str]:
    """Resolve ``(ffmpeg_path, engine_name)`` for post-processing time-stretch."""
    requested = str(engine or "auto").strip().lower()
    if requested not in VALID_ENGINES:
        allowed = ", ".join(VALID_ENGINES)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported time-stretch engine {engine!r}; expected one of: {allowed}",
        )
    ffmpeg = export._require_ffmpeg("for duration fitting")
    if requested == "rubberband":
        if not has_rubberband(ffmpeg):
            raise errors.DependencyError(
                "ffmpeg rubberband filter is not available; use --engine atempo or --engine auto"
            )
        return ffmpeg, "rubberband"
    if requested == "atempo":
        return ffmpeg, "atempo"
    return ffmpeg, ("rubberband" if has_rubberband(ffmpeg) else "atempo")


def atempo_chain(ratio: float) -> str:
    """Build an exact chained ``atempo`` filter respecting ``[0.5, 2.0]`` per stage."""
    r = _require_finite(ratio, "tempo ratio")
    if r <= 0.0:
        raise errors.FariError(errors.INVALID_REQUEST, f"tempo ratio must be > 0, got {r:g}")
    stages: list[str] = []
    remaining = r
    while remaining > 2.0:
        stages.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        stages.append("atempo=0.5")
        remaining /= 0.5
    stages.append(f"atempo={remaining:.6f}")
    return ",".join(stages)


def build_stretch_filter(ratio: float, engine: str) -> str:
    """Build the ffmpeg ``-af`` filter string for ``ratio`` and ``engine``."""
    r = _require_finite(ratio, "tempo ratio")
    if r <= 0.0:
        raise errors.FariError(errors.INVALID_REQUEST, f"tempo ratio must be > 0, got {r:g}")
    if engine == "rubberband":
        return f"rubberband=tempo={r:.6f}:pitch=1.0"
    if engine == "atempo":
        return atempo_chain(r)
    raise errors.FariError(errors.INVALID_REQUEST, f"unknown time-stretch engine: {engine!r}")


def stretch_pcm(
    pcm: bytes,
    sample_rate: int,
    ratio: float,
    *,
    engine: str = "auto",
) -> tuple[bytes, str]:
    """Time-stretch mono s16le PCM by ``ratio`` (>1 speeds up, <1 slows down)."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive: {sample_rate}")
    ffmpeg, resolved_engine = resolve_engine(engine)
    usable = len(pcm) - (len(pcm) % SAMPLE_WIDTH)
    if usable <= 0:
        return b"", resolved_engine
    payload = pcm[:usable]
    if abs(float(ratio) - 1.0) <= 1e-6:
        return payload, resolved_engine
    filt = build_stretch_filter(ratio, resolved_engine)
    cmd = [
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
        "-af",
        filt,
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(CHANNELS),
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise subprocess.CalledProcessError(
            proc.returncode, cmd, output=proc.stdout, stderr=detail
        )
    out = proc.stdout
    rem = len(out) % SAMPLE_WIDTH
    if rem:
        out = out[:-rem]
    return out, resolved_engine


def _load_take_pcm(
    take: library.Take,
    timeline_entries: Sequence[Mapping[str, Any]],
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[bytes, int, str]:
    sample_rate = export.take_sample_rate(take, timeline_entries)
    cached = export.assemble_lossless_pcm(take, sample_rate, environ=environ)
    if cached is not None:
        return cached, sample_rate, "lossless-cache"
    lossless_file = take.lossless_audio
    if lossless_file is not None and lossless_file.is_file():
        return export.decode_pcm(lossless_file, sample_rate), sample_rate, "take-audio"
    audio_file = take.audio
    if audio_file is None:
        raise errors.FariError(errors.INVALID_REQUEST, export.NO_AUDIO_MESSAGE)
    return export.decode_pcm(audio_file, sample_rate), sample_rate, "take-audio"


def _infer_format(fmt: str | None, out: str | Path | None) -> str:
    if fmt is not None:
        cleaned = str(fmt).strip().lower()
        if cleaned not in VALID_FORMATS:
            allowed = ", ".join(VALID_FORMATS)
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"unsupported fit output format {fmt!r}; expected one of: {allowed}",
            )
        return cleaned
    if out is not None:
        ext = Path(str(out)).suffix.lower().lstrip(".")
        if ext in VALID_FORMATS:
            return ext
    return DEFAULT_FORMAT


def _resolve_fit_output_path(
    take: library.Take,
    fmt: str,
    out: str | Path | None,
    *,
    cwd: Path,
) -> Path:
    default_name = f"{Path(export.default_filename(take, fmt)).stem}-fit.{fmt}"
    if out is None:
        return Path(os.path.abspath(str(cwd / default_name)))
    raw = str(out)
    expanded = Path(raw).expanduser()
    if not expanded.is_absolute():
        expanded = cwd / expanded
    if raw.endswith(os.sep) or (os.altsep and raw.endswith(os.altsep)) or expanded.is_dir():
        return Path(os.path.abspath(str(expanded / default_name)))
    return Path(os.path.abspath(str(expanded)))


def _load_targets_file(path: str | Path) -> dict[str, float]:
    target_path = Path(path).expanduser()
    if not target_path.is_file():
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"targets file not found: {target_path}",
        )
    try:
        raw = json.loads(target_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as err:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"invalid targets JSON in {target_path}: {err}",
        ) from err
    if not isinstance(raw, Mapping):
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"targets file {target_path} must contain a JSON object mapping line refs to seconds",
        )
    out: dict[str, float] = {}
    for key, val in raw.items():
        k = str(key).strip()
        if not k:
            raise errors.FariError(errors.INVALID_REQUEST, "target key cannot be empty")
        out[k] = _validate_target_seconds(val, f"target[{k!r}]")
    if not out:
        raise errors.FariError(errors.INVALID_REQUEST, f"targets file {target_path} is empty")
    return out


def _fit_one_span(
    pcm: bytes,
    sample_rate: int,
    target_seconds: float,
    *,
    line_id: str,
    segment_id: str,
    alias: str,
    engine: str,
    min_ratio: float,
    max_ratio: float,
    tolerance_ms: float,
    misfit_mode: str,
) -> tuple[bytes, dict[str, Any], dict[str, Any] | None, str]:
    usable = len(pcm) - (len(pcm) % SAMPLE_WIDTH)
    src_pcm = pcm[:usable]
    if usable == 0:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"cannot fit empty audio span for {line_id or alias or segment_id or 'take'}",
        )
    original_seconds = (usable // SAMPLE_WIDTH) / sample_rate
    required_ratio = original_seconds / target_seconds
    diff_ms = abs(original_seconds - target_seconds) * 1000.0
    _, resolved_engine = resolve_engine(engine)

    if diff_ms <= tolerance_ms:
        report: dict[str, Any] = {
            "line_id": line_id,
            "segment_id": segment_id,
            "alias": alias,
            "status": "unchanged",
            "original_seconds": round(original_seconds, 6),
            "target_seconds": round(target_seconds, 6),
            "required_ratio": round(required_ratio, 6),
            "applied_ratio": 1.0,
            "achieved_seconds": round(original_seconds, 6),
            "delta_seconds": round(original_seconds - target_seconds, 6),
        }
        return src_pcm, report, None, resolved_engine

    reason: str | None = None
    if required_ratio > max_ratio:
        reason = "too_long_for_max_ratio"
        clamped_ratio = max_ratio
    elif required_ratio < min_ratio:
        reason = "too_short_for_min_ratio"
        clamped_ratio = min_ratio
    else:
        clamped_ratio = required_ratio

    if reason is not None:
        if misfit_mode == "clamp":
            out_pcm, resolved_engine = stretch_pcm(
                src_pcm, sample_rate, clamped_ratio, engine=resolved_engine
            )
            applied_ratio = clamped_ratio
        else:
            out_pcm = src_pcm
            applied_ratio = 1.0
        achieved_seconds = (len(out_pcm) // SAMPLE_WIDTH) / sample_rate
        delta_seconds = achieved_seconds - target_seconds
        misfit_entry: dict[str, Any] = {
            "line_id": line_id,
            "segment_id": segment_id,
            "alias": alias,
            "original_seconds": round(original_seconds, 6),
            "target_seconds": round(target_seconds, 6),
            "required_ratio": round(required_ratio, 6),
            "applied_ratio": round(applied_ratio, 6),
            "achieved_seconds": round(achieved_seconds, 6),
            "delta_seconds": round(delta_seconds, 6),
            "reason": reason,
        }
        report = {
            "line_id": line_id,
            "segment_id": segment_id,
            "alias": alias,
            "status": "misfit",
            "original_seconds": round(original_seconds, 6),
            "target_seconds": round(target_seconds, 6),
            "required_ratio": round(required_ratio, 6),
            "applied_ratio": round(applied_ratio, 6),
            "achieved_seconds": round(achieved_seconds, 6),
            "delta_seconds": round(delta_seconds, 6),
            "reason": reason,
        }
        return out_pcm, report, misfit_entry, resolved_engine

    out_pcm, resolved_engine = stretch_pcm(
        src_pcm, sample_rate, required_ratio, engine=resolved_engine
    )
    achieved_seconds = (len(out_pcm) // SAMPLE_WIDTH) / sample_rate
    delta_seconds = achieved_seconds - target_seconds
    report = {
        "line_id": line_id,
        "segment_id": segment_id,
        "alias": alias,
        "status": "fitted",
        "original_seconds": round(original_seconds, 6),
        "target_seconds": round(target_seconds, 6),
        "required_ratio": round(required_ratio, 6),
        "applied_ratio": round(required_ratio, 6),
        "achieved_seconds": round(achieved_seconds, 6),
        "delta_seconds": round(delta_seconds, 6),
    }
    return out_pcm, report, None, resolved_engine


def _resolve_clip_targets(
    line_clips: Sequence[export._LineClipSpec],
    script_by_id: Mapping[str, script.Segment],
    *,
    targets: Mapping[str, float] | None,
    from_script: bool,
) -> dict[int, float]:
    resolved: dict[int, float] = {}
    if from_script:
        for idx, clip in enumerate(line_clips):
            seg = script_by_id.get(clip.segment_id)
            if seg is not None and seg.target_seconds is not None:
                resolved[idx] = _validate_target_seconds(
                    seg.target_seconds, f"segment {clip.segment_id} target_seconds"
                )
        if not resolved:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                "no segments in script.json define target_seconds for --from-script",
            )
        return resolved

    assert targets is not None
    by_line_id: dict[str, int] = {}
    by_alias: dict[str, int] = {}
    by_seg_id: dict[str, int] = {}
    for idx, clip in enumerate(line_clips):
        if clip.line_id:
            by_line_id[clip.line_id] = idx
        if clip.alias:
            by_alias[clip.alias.strip().lower()] = idx
        if clip.segment_id:
            by_seg_id[clip.segment_id] = idx

    for raw_key, raw_val in targets.items():
        key = str(raw_key).strip()
        if not key:
            raise errors.FariError(errors.INVALID_REQUEST, "target key cannot be empty")
        val = _validate_target_seconds(raw_val, f"target[{key!r}]")
        matched: int | None = None
        if key in by_line_id:
            matched = by_line_id[key]
        elif key.lower() in by_alias:
            matched = by_alias[key.lower()]
        elif key in by_seg_id:
            matched = by_seg_id[key]
        if matched is None:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"target key {key!r} did not match any line_id, alias, or segment_id in take",
            )
        if matched in resolved and abs(resolved[matched] - val) > 1e-9:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"conflicting target durations for line {line_clips[matched].segment_id}: "
                f"{resolved[matched]:g}s vs {val:g}s",
            )
        resolved[matched] = val
    return resolved


def fit_take(
    take: library.Take,
    *,
    target_seconds: float | None = None,
    targets: Mapping[str, float] | None = None,
    targets_file: str | Path | None = None,
    from_script: bool = False,
    out: str | Path | None = None,
    fmt: str | None = None,
    split: str | None = None,
    engine: str = "auto",
    min_ratio: float = DEFAULT_MIN_RATIO,
    max_ratio: float = DEFAULT_MAX_RATIO,
    tolerance_ms: float = DEFAULT_TOLERANCE_MS,
    misfit: str = "clamp",
    strict: bool = False,
    force: bool = False,
    default_opus_bitrate: int = 24,
    cwd: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fit a whole take or selected script lines to target durations via ffmpeg."""
    modes = sum(
        bool(x)
        for x in (
            target_seconds is not None,
            targets is not None or targets_file is not None,
            from_script,
        )
    )
    if modes != 1:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "specify exactly one of --target, --targets, or --from-script",
        )
    if targets is not None and targets_file is not None:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "pass either targets or targets_file, not both",
        )
    if split is not None and split != "lines":
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported --split mode {split!r}; expected 'lines'",
        )
    if split == "lines" and target_seconds is not None:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "--split lines requires --targets or --from-script",
        )

    effective_misfit = "fail" if strict else str(misfit or "clamp").strip().lower()
    if effective_misfit not in VALID_MISFIT_MODES:
        allowed = ", ".join(VALID_MISFIT_MODES)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported misfit mode {misfit!r}; expected one of: {allowed}",
        )

    lo_ratio, hi_ratio, tol_ms = validate_bounds(min_ratio, max_ratio, tolerance_ms)
    _, resolved_engine = resolve_engine(engine)
    effective_fmt = _infer_format(fmt, out)
    base_cwd = Path.cwd() if cwd is None else cwd
    target_path = _resolve_fit_output_path(take, effective_fmt, out, cwd=base_cwd)
    split_dir = target_path.with_name(f"{target_path.stem}.lines") if split == "lines" else None

    if os.path.lexists(target_path) and not force:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"output file already exists: {target_path}; pass --force to overwrite",
        )
    if split_dir is not None and os.path.lexists(split_dir) and not force:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"output directory already exists: {split_dir}; pass --force to overwrite",
        )

    timeline_entries = export.read_timeline(take)
    src_pcm, sample_rate, source_kind = _load_take_pcm(
        take, timeline_entries, environ=environ
    )
    total_samples = len(src_pcm) // SAMPLE_WIDTH
    original_total_seconds = total_samples / sample_rate if sample_rate > 0 else 0.0

    clips_report: list[dict[str, Any]] = []
    misfits: list[dict[str, Any]] = []
    split_payloads: list[tuple[export._LineClipSpec, bytes, dict[str, Any]]] = []

    if target_seconds is not None:
        validated_target = _validate_target_seconds(target_seconds, "target_seconds")
        fitted_pcm, report, misfit_entry, resolved_engine = _fit_one_span(
            src_pcm,
            sample_rate,
            validated_target,
            line_id="",
            segment_id="",
            alias="",
            engine=resolved_engine,
            min_ratio=lo_ratio,
            max_ratio=hi_ratio,
            tolerance_ms=tol_ms,
            misfit_mode=effective_misfit,
        )
        out_samples = len(fitted_pcm) // SAMPLE_WIDTH
        report["start_sample"] = 0
        report["end_sample"] = out_samples
        clips_report.append(report)
        if misfit_entry is not None:
            misfits.append(misfit_entry)
    else:
        if not timeline_entries:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                "this take has no segment timeline for per-line duration fitting",
            )
        target_map: Mapping[str, float] | None = None
        if targets_file is not None:
            target_map = _load_targets_file(targets_file)
        elif targets is not None:
            if not targets:
                raise errors.FariError(errors.INVALID_REQUEST, "targets mapping cannot be empty")
            target_map = {
                str(k).strip(): _validate_target_seconds(v, f"target[{k!r}]")
                for k, v in targets.items()
            }

        script_by_id = export._load_script_segments_map(take)
        line_clips, _ = export._resolve_line_clips(
            take,
            timeline_entries,
            total_samples,
            sample_rate,
            script_by_id=script_by_id,
            environ=environ,
        )
        idx_targets = _resolve_clip_targets(
            line_clips,
            script_by_id,
            targets=target_map,
            from_script=from_script,
        )

        out_parts: list[bytes] = []
        src_cursor = 0
        out_cursor = 0
        for idx, clip in enumerate(line_clips):
            if clip.start_sample > src_cursor:
                gap = src_pcm[src_cursor * SAMPLE_WIDTH : clip.start_sample * SAMPLE_WIDTH]
                out_parts.append(gap)
                out_cursor += len(gap) // SAMPLE_WIDTH
            seg_pcm = src_pcm[clip.start_sample * SAMPLE_WIDTH : clip.end_sample * SAMPLE_WIDTH]
            src_cursor = clip.end_sample
            seg_target = idx_targets.get(idx)
            if seg_target is None:
                seg_out = seg_pcm
                seg_len = len(seg_out) // SAMPLE_WIDTH
                seg_secs = seg_len / sample_rate if sample_rate > 0 else 0.0
                report = {
                    "line_id": clip.line_id,
                    "segment_id": clip.segment_id,
                    "alias": clip.alias,
                    "status": "unchanged",
                    "original_seconds": round(seg_secs, 6),
                    "target_seconds": None,
                    "required_ratio": 1.0,
                    "applied_ratio": 1.0,
                    "achieved_seconds": round(seg_secs, 6),
                    "delta_seconds": 0.0,
                    "start_sample": out_cursor,
                    "end_sample": out_cursor + seg_len,
                }
            else:
                seg_out, report, misfit_entry, resolved_engine = _fit_one_span(
                    seg_pcm,
                    sample_rate,
                    seg_target,
                    line_id=clip.line_id,
                    segment_id=clip.segment_id,
                    alias=clip.alias,
                    engine=resolved_engine,
                    min_ratio=lo_ratio,
                    max_ratio=hi_ratio,
                    tolerance_ms=tol_ms,
                    misfit_mode=effective_misfit,
                )
                seg_len = len(seg_out) // SAMPLE_WIDTH
                report["start_sample"] = out_cursor
                report["end_sample"] = out_cursor + seg_len
                if misfit_entry is not None:
                    misfits.append(misfit_entry)
            out_parts.append(seg_out)
            out_cursor += seg_len
            clips_report.append(report)
            if split_dir is not None:
                split_payloads.append((clip, seg_out, report))
        if src_cursor < total_samples:
            tail = src_pcm[src_cursor * SAMPLE_WIDTH : total_samples * SAMPLE_WIDTH]
            out_parts.append(tail)
            out_cursor += len(tail) // SAMPLE_WIDTH
        fitted_pcm = b"".join(out_parts)

    if effective_misfit == "fail" and misfits:
        summary = "; ".join(
            f"{m['line_id'] or m['alias'] or m['segment_id'] or 'take'} "
            f"({m['original_seconds']:.3f}s -> {m['target_seconds']:.3f}s, "
            f"ratio={m['required_ratio']:.3f}, {m['reason']})"
            for m in misfits
        )
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"duration fitting failed with {len(misfits)} misfit(s): {summary}",
        )

    out_rate = sample_rate
    if effective_fmt == "opus" and sample_rate not in export.playback.OPUS_VALID_RATES:
        out_rate = 24000 if sample_rate < 48000 else 48000

    written_bytes = export._write_pcm(
        target_path,
        fitted_pcm,
        fmt=effective_fmt,
        source_sample_rate=sample_rate,
        output_sample_rate=out_rate if out_rate != sample_rate else None,
        bit_depth=None if effective_fmt == "opus" else 16,
        opus_bitrate=int(default_opus_bitrate),
    )

    if split_dir is not None:
        split_dir.mkdir(parents=True, exist_ok=True)
        used_names: set[str] = set()
        for clip, seg_pcm, report in split_payloads:
            label_slug = export.slugify(clip.alias or clip.speaker, max_len=24, fallback="line")
            id_tag = clip.line_id or clip.segment_id
            stem = f"{clip.index:03d}-{label_slug}-{id_tag}"
            filename = export._allocate_unique_filename(stem, effective_fmt, used_names)
            clip_path = split_dir / filename
            export._write_pcm(
                clip_path,
                seg_pcm,
                fmt=effective_fmt,
                source_sample_rate=sample_rate,
                output_sample_rate=out_rate if out_rate != sample_rate else None,
                bit_depth=None if effective_fmt == "opus" else 16,
                opus_bitrate=int(default_opus_bitrate),
            )
            report["file"] = filename
        manifest_path = split_dir / "clips.json"
        tmp_manifest = manifest_path.with_suffix(".json.tmp")
        tmp_manifest.write_text(
            json.dumps(
                {
                    "schema": FIT_SCHEMA,
                    "take_id": take.id,
                    "reading_id": take.reading_id,
                    "sample_rate": sample_rate,
                    "engine": resolved_engine,
                    "clips": clips_report,
                    "misfits": misfits,
                    "ok": len(misfits) == 0,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_manifest, manifest_path)

    achieved_total_seconds = (len(fitted_pcm) // SAMPLE_WIDTH) / sample_rate if sample_rate > 0 else 0.0
    result: dict[str, Any] = {
        "schema": FIT_SCHEMA,
        "take_id": take.id,
        "reading_id": take.reading_id,
        "source": source_kind,
        "engine": resolved_engine,
        "format": effective_fmt,
        "sample_rate": sample_rate,
        "min_ratio": lo_ratio,
        "max_ratio": hi_ratio,
        "tolerance_ms": tol_ms,
        "misfit_mode": effective_misfit,
        "path": str(target_path),
        "original_seconds": round(original_total_seconds, 6),
        "achieved_seconds": round(achieved_total_seconds, 6),
        "bytes": written_bytes,
        "clips": clips_report,
        "misfits": misfits,
        "ok": len(misfits) == 0,
    }
    if target_seconds is not None:
        result["target_seconds"] = round(float(target_seconds), 6)
    if split_dir is not None:
        result["clips_directory"] = str(split_dir)
    return result


__all__ = [
    "DEFAULT_FORMAT",
    "DEFAULT_MAX_RATIO",
    "DEFAULT_MIN_RATIO",
    "DEFAULT_TOLERANCE_MS",
    "FIT_SCHEMA",
    "VALID_ENGINES",
    "VALID_FORMATS",
    "VALID_MISFIT_MODES",
    "atempo_chain",
    "build_stretch_filter",
    "fit_take",
    "has_rubberband",
    "resolve_engine",
    "stretch_pcm",
    "validate_bounds",
]
