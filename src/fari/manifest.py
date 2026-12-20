"""Per-take handoff manifest (``fari.manifest/1``) and self-contained bundle export."""

from __future__ import annotations

import os
import shutil
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import (
    casting,
    catalog,
    errors,
    export as export_mod,
    library,
    lipsync as lipsync_mod,
    provenance,
    subtitles as subtitles_mod,
    timing as timing_mod,
)

MANIFEST_SCHEMA = "fari.manifest/1"
MANIFEST_FILENAME = "manifest.json"
DEFAULT_FORMAT = export_mod.DEFAULT_FORMAT
DEFAULT_SUBTITLES = "srt"
SPLIT_CHOICES: tuple[str, ...] = ("lines", "sections", "none")


def parse_subtitle_formats(value: str | Sequence[str] | None) -> list[str]:
    """Parse and validate requested subtitle formats (comma-separated or sequence)."""
    if value is None:
        return [DEFAULT_SUBTITLES]
    if isinstance(value, str):
        raw = value.strip().lower()
        if not raw or raw == "none":
            return []
        tokens = [part.strip().lower() for part in raw.split(",")]
    else:
        tokens = [str(part).strip().lower() for part in value]
        if len(tokens) == 1 and tokens[0] in {"", "none"}:
            return []
    out: list[str] = []
    seen: set[str] = set()
    allowed = ", ".join((*subtitles_mod.SUBTITLE_FORMATS, "none"))
    for tok in tokens:
        if not tok:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"empty subtitle format in list; expected values from: {allowed}",
            )
        if tok == "none":
            if len(tokens) > 1:
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    "'none' cannot be combined with other subtitle formats",
                )
            return []
        if tok not in subtitles_mod.SUBTITLE_FORMATS:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"unsupported subtitle format {tok!r}; expected one of: {allowed}",
            )
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def resolve_out_dir(
    take: library.Take,
    out: str | Path | None,
    *,
    cwd: Path | None = None,
) -> Path:
    """Resolve the handoff bundle directory path."""
    base_cwd = Path.cwd() if cwd is None else cwd
    if out is None:
        return Path(os.path.abspath(str(base_cwd / f"{take.id}-handoff")))
    raw = Path(str(out)).expanduser()
    if not raw.is_absolute():
        raw = base_cwd / raw
    return Path(os.path.abspath(str(raw)))


def _scale_and_trim_sample(
    sample: int,
    src_rate: int,
    out_rate: int,
    trimmed_head_out: int,
    total_out_samples: int,
) -> int:
    scaled = export_mod._scale_sample(sample, src_rate, out_rate)
    adjusted = scaled - trimmed_head_out
    if adjusted < 0:
        return 0
    if total_out_samples > 0 and adjusted > total_out_samples:
        return total_out_samples
    return adjusted


def _slice_segment_timings(
    cues_by_seg: Mapping[str, Sequence[timing_mod.TimingCue]],
    segment_id: str,
    *,
    src_rate: int,
    out_rate: int,
    trimmed_head_out: int,
    total_out_samples: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    words: list[dict[str, Any]] = []
    point_cues: list[dict[str, Any]] = []
    for cue in cues_by_seg.get(segment_id, ()):
        s_out = _scale_and_trim_sample(
            cue.start_sample, src_rate, out_rate, trimmed_head_out, total_out_samples
        )
        e_out = _scale_and_trim_sample(
            cue.end_sample, src_rate, out_rate, trimmed_head_out, total_out_samples
        )
        if e_out < s_out:
            e_out = s_out
        s_sec = round(s_out / out_rate, 6) if out_rate > 0 else 0.0
        e_sec = round(e_out / out_rate, 6) if out_rate > 0 else 0.0
        if cue.kind == "word":
            words.append(
                {
                    "display": cue.display,
                    "spoken": cue.spoken,
                    "start_sample": s_out,
                    "end_sample": e_out,
                    "start_seconds": s_sec,
                    "end_seconds": e_sec,
                    "source": cue.source,
                    "estimated": bool(cue.estimated),
                }
            )
        else:
            point_cues.append(
                {
                    "cue": cue.spoken,
                    "display": cue.display,
                    "start_sample": s_out,
                    "end_sample": e_out,
                    "start_seconds": s_sec,
                    "end_seconds": e_sec,
                }
            )
    return words, point_cues


def _read_wav_frame_count(path: Path) -> int | None:
    try:
        with wave.open(str(path), "rb") as handle:
            return int(handle.getnframes())
    except (OSError, wave.Error, EOFError):
        return None


def _replace_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    src.replace(dst)


def _check_bundle_conflicts(
    out_dir: Path,
    *,
    fmt: str,
    stems: bool,
    effective_split: str | None,
    want_chapters: bool,
    subtitle_formats: Sequence[str],
    want_timing: bool,
    want_lipsync: bool,
    manifest_only: bool,
    force: bool,
) -> None:
    if os.path.lexists(out_dir) and not out_dir.is_dir():
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"handoff output path exists and is not a directory: {out_dir}",
        )
    if force:
        return
    if manifest_only:
        manifest_path = out_dir / MANIFEST_FILENAME
        if os.path.lexists(manifest_path):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"manifest already exists: {manifest_path}; pass --force to overwrite",
            )
        return

    file_targets = [
        out_dir / MANIFEST_FILENAME,
        out_dir / f"master.{fmt}",
    ]
    if want_chapters:
        file_targets.append(out_dir / "chapters.json")
    if want_timing:
        file_targets.append(out_dir / "timing.json")
    if want_lipsync:
        file_targets.append(out_dir / "lipsync.json")
    for sfmt in subtitle_formats:
        file_targets.append(out_dir / f"subtitles.{sfmt}")
    for target in file_targets:
        if os.path.lexists(target):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"output file already exists: {target}; pass --force to overwrite",
            )

    dir_targets: list[tuple[str, Path]] = []
    if stems:
        dir_targets.append(("stems", out_dir / "stems"))
        dir_targets.append(("stems", out_dir / "master.stems"))
    if effective_split is not None:
        dir_targets.append((effective_split, out_dir / effective_split))
        dir_targets.append((effective_split, out_dir / f"master.{effective_split}"))
    for label, dir_path in dir_targets:
        if os.path.lexists(dir_path) and not dir_path.is_dir():
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"{label} path exists and is not a directory: {dir_path}",
            )
        if dir_path.is_dir() and any(dir_path.iterdir()):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"{label} directory already exists: {dir_path}; pass --force to overwrite",
            )


def _lookup_cast(cast_map: Mapping[str, Any], speaker: str) -> Mapping[str, Any]:
    direct = cast_map.get(speaker)
    if isinstance(direct, Mapping):
        return direct
    needle = speaker.strip().lower()
    for key, val in cast_map.items():
        if str(key).strip().lower() == needle and isinstance(val, Mapping):
            return val
    return {}


def _build_speakers_summary(
    clips: Sequence[Mapping[str, Any]],
    prov_doc: Mapping[str, Any],
    stems_doc: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    cast_map = prov_doc.get("cast") if isinstance(prov_doc.get("cast"), Mapping) else {}
    synth_meta = prov_doc.get("synthesizer") if isinstance(prov_doc.get("synthesizer"), Mapping) else {}
    default_voice = str(synth_meta.get("voice") or "")
    default_route = str(synth_meta.get("route") or "")
    default_family = ""
    if default_route:
        spec = catalog.load_catalog().get(default_route)
        if spec is not None:
            default_family = casting.route_family(spec)

    stem_by_speaker: dict[str, Mapping[str, Any]] = {}
    if isinstance(stems_doc, Mapping):
        for entry in stems_doc.get("speakers") or ():
            if isinstance(entry, Mapping):
                spk = str(entry.get("speaker") or "narrator").strip() or "narrator"
                stem_by_speaker[spk] = entry

    by_speaker: dict[str, dict[str, Any]] = {}
    for clip in clips:
        spk = str(clip.get("speaker") or "narrator").strip() or "narrator"
        row = by_speaker.get(spk)
        if row is None:
            cast_info = _lookup_cast(cast_map, spk)
            stem_info = stem_by_speaker.get(spk)
            stem_file = f"stems/{stem_info['file']}" if (stem_info and stem_info.get("file")) else None
            row = {
                "speaker": spk,
                "family": str(cast_info.get("family") or default_family or ""),
                "voice": str(cast_info.get("voice") or default_voice or ""),
                "accent": str(cast_info.get("accent")) if cast_info.get("accent") else None,
                "stem_file": stem_file,
                "line_count": 0,
                "estimated": bool(stem_info.get("estimated", False)) if stem_info else False,
            }
            by_speaker[spk] = row
        row["line_count"] += 1
        if clip.get("estimated"):
            row["estimated"] = True

    for spk, stem_info in stem_by_speaker.items():
        if spk not in by_speaker:
            cast_info = _lookup_cast(cast_map, spk)
            by_speaker[spk] = {
                "speaker": spk,
                "family": str(cast_info.get("family") or default_family or ""),
                "voice": str(cast_info.get("voice") or default_voice or ""),
                "accent": str(cast_info.get("accent")) if cast_info.get("accent") else None,
                "stem_file": f"stems/{stem_info['file']}" if stem_info.get("file") else None,
                "line_count": 0,
                "estimated": bool(stem_info.get("estimated", False)),
            }

    if not by_speaker and isinstance(cast_map, Mapping):
        for spk, cast_info in cast_map.items():
            if not isinstance(cast_info, Mapping):
                continue
            by_speaker[str(spk)] = {
                "speaker": str(spk),
                "family": str(cast_info.get("family") or default_family or ""),
                "voice": str(cast_info.get("voice") or default_voice or ""),
                "accent": str(cast_info.get("accent")) if cast_info.get("accent") else None,
                "stem_file": None,
                "line_count": 0,
                "estimated": False,
            }

    return list(by_speaker.values())


def _build_provenance_summary(prov_doc: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": prov_doc["schema"],
        "sha256": provenance.provenance_digest(prov_doc),
        "ai_generated": bool(prov_doc["ai_generated"]),
        "disclosure": str(prov_doc["disclosure"]),
        "synthesizer": prov_doc["synthesizer"],
        "preparation": prov_doc["preparation"],
        "cast": prov_doc["cast"],
        "source": prov_doc["source"],
        "privacy": prov_doc["privacy"],
        "usage": prov_doc["usage"],
        "usage_rights": prov_doc["usage_rights"],
        "timing": prov_doc["timing"],
    }


def _build_clips_from_specs(
    line_clip_specs: Sequence[export_mod._LineClipSpec],
    *,
    src_rate: int,
    out_rate: int,
    cues_by_seg: Mapping[str, Sequence[timing_mod.TimingCue]],
    trimmed_head_out: int,
    total_out_samples: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for lc in line_clip_specs:
        tl_start_out = export_mod._scale_sample(lc.start_sample, src_rate, out_rate)
        tl_end_out = export_mod._scale_sample(lc.end_sample, src_rate, out_rate)
        output_samples = max(0, tl_end_out - tl_start_out)
        words, point_cues = _slice_segment_timings(
            cues_by_seg,
            lc.segment_id,
            src_rate=src_rate,
            out_rate=out_rate,
            trimmed_head_out=trimmed_head_out,
            total_out_samples=total_out_samples,
        )
        records.append(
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
                "file": None,
                "timeline_start_sample": tl_start_out,
                "timeline_end_sample": tl_end_out,
                "trimmed_head_samples": 0,
                "trimmed_tail_samples": 0,
                "placement_start_sample": tl_start_out,
                "output_samples": output_samples,
                "start_seconds": round(tl_start_out / out_rate, 6) if out_rate > 0 else 0.0,
                "end_seconds": round(tl_end_out / out_rate, 6) if out_rate > 0 else 0.0,
                "duration_seconds": round(output_samples / out_rate, 6) if out_rate > 0 else 0.0,
                "boundary_source": lc.boundary_source,
                "estimated": bool(lc.estimated),
                "words": words,
                "cues": point_cues,
            }
        )
    return records


def _build_sections_list(
    chapters_doc: Mapping[str, Any] | None,
    *,
    section_files_by_index: Mapping[int, str],
) -> list[dict[str, Any]]:
    if not isinstance(chapters_doc, Mapping):
        return []
    out: list[dict[str, Any]] = []
    for entry in chapters_doc.get("chapters") or ():
        if not isinstance(entry, Mapping):
            continue
        idx = int(entry.get("index", 0))
        out.append(
            {
                "index": idx,
                "group": int(entry.get("group", 1)),
                "title": str(entry.get("title", "")),
                "start_sample": int(entry.get("start_sample", 0)),
                "end_sample": int(entry.get("end_sample", 0)),
                "start_seconds": float(entry.get("start_seconds", 0.0)),
                "end_seconds": float(entry.get("end_seconds", 0.0)),
                "start_timecode": str(entry.get("start_timecode", "00:00:00.000")),
                "end_timecode": str(entry.get("end_timecode", "00:00:00.000")),
                "segment_ids": list(entry.get("segment_ids") or ()),
                "line_ids": list(entry.get("line_ids") or ()),
                "aliases": list(entry.get("aliases") or ()),
                "speakers": list(entry.get("speakers") or ()),
                "file": section_files_by_index.get(idx),
                "estimated": bool(entry.get("estimated", False)),
            }
        )
    return out


def _group_cues_by_segment(
    timing_payload: Mapping[str, Any] | None,
) -> tuple[dict[str, list[timing_mod.TimingCue]], int]:
    cues_by_seg: dict[str, list[timing_mod.TimingCue]] = {}
    if not isinstance(timing_payload, Mapping):
        return cues_by_seg, 0
    src_rate = int(timing_payload.get("sample_rate") or 0)
    for raw in timing_payload.get("cues") or ():
        if not isinstance(raw, Mapping):
            continue
        cue = timing_mod.TimingCue.from_dict(raw)
        cues_by_seg.setdefault(cue.segment_id, []).append(cue)
    return cues_by_seg, src_rate


def _timeline_total_samples(
    take: library.Take,
    timeline_entries: Sequence[Mapping[str, Any]],
    sample_rate: int,
) -> int:
    candidates = [int(entry.get("end_sample", 0)) for entry in timeline_entries]
    raw_batches = take.manifest.get("batches")
    if isinstance(raw_batches, list):
        for batch in raw_batches:
            if isinstance(batch, Mapping):
                end_s = batch.get("end_sample")
                if not isinstance(end_s, bool) and isinstance(end_s, int) and end_s >= 0:
                    candidates.append(end_s)
    if candidates:
        return max(candidates)
    secs = take.manifest.get("audio_seconds")
    if isinstance(secs, (int, float)) and not isinstance(secs, bool) and secs > 0:
        return int(round(float(secs) * sample_rate))
    return 0


def _resolve_split_mode(
    split: str | None,
    timeline_entries: Sequence[Mapping[str, Any]],
) -> str | None:
    if split is None:
        return "lines" if timeline_entries else None
    norm = str(split).strip().lower()
    if norm not in SPLIT_CHOICES:
        allowed = ", ".join(SPLIT_CHOICES)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported split mode {split!r}; expected one of: {allowed}",
        )
    if norm == "none":
        return None
    if not timeline_entries:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"this take has no segment timeline for --split {norm}",
        )
    return norm


def _fps_value(fps_frac: Any) -> float | int | None:
    if fps_frac is None:
        return None
    if fps_frac.denominator == 1:
        return int(fps_frac.numerator)
    return round(float(fps_frac), 6)


def build_handoff_manifest(
    take_or_path: library.Take | Path | str,
    *,
    fmt: str = DEFAULT_FORMAT,
    sample_rate: int | None = None,
    bit_depth: int | None = None,
    fps: str | int | float | None = None,
    include_text: bool = False,
) -> dict[str, Any]:
    """Build a ``fari.manifest/1`` document from a take's existing artifacts."""
    take = timing_mod._load_take_object(take_or_path)
    fps_frac = subtitles_mod.parse_fps(fps)
    timeline_entries = export_mod.read_timeline(take)
    source_rate = export_mod.take_sample_rate(take, timeline_entries)
    out_rate = export_mod.validate_sample_rate(sample_rate, fmt) if sample_rate is not None else source_rate
    eff_bit_depth = export_mod.validate_bit_depth(bit_depth, fmt)
    raw_total_samples = _timeline_total_samples(take, timeline_entries, source_rate)
    out_total_samples = export_mod._scale_sample(raw_total_samples, source_rate, out_rate)
    duration_seconds = round(out_total_samples / out_rate, 6) if out_rate > 0 else 0.0

    timing_path = take.path / timing_mod.TIMING_FILENAME
    cues_by_seg: dict[str, list[timing_mod.TimingCue]] = {}
    timing_rate = source_rate
    if timing_path.is_file():
        try:
            for cue in timing_mod.read_timing(timing_path):
                cues_by_seg.setdefault(cue.segment_id, []).append(cue)
                timing_rate = cue.sample_rate
        except (OSError, ValueError):
            cues_by_seg = {}

    script_by_id = export_mod._load_script_segments_map(take)
    sections_spec = (
        export_mod._resolve_sections(
            take, timeline_entries, raw_total_samples, script_by_id=script_by_id
        )
        if timeline_entries
        else []
    )
    chapters_doc = (
        export_mod._build_chapters_doc(
            take,
            sections_spec,
            source_sample_rate=source_rate,
            output_sample_rate=out_rate,
            output_total_samples=out_total_samples,
            source_total_samples=raw_total_samples,
        )
        if sections_spec
        else None
    )
    sections = _build_sections_list(chapters_doc, section_files_by_index={})

    line_clip_specs: list[export_mod._LineClipSpec] = []
    if timeline_entries:
        line_clip_specs, _ = export_mod._resolve_line_clips(
            take,
            timeline_entries,
            raw_total_samples,
            source_rate,
            script_by_id=script_by_id,
        )
    clips = _build_clips_from_specs(
        line_clip_specs,
        src_rate=timing_rate,
        out_rate=out_rate,
        cues_by_seg=cues_by_seg,
        trimmed_head_out=0,
        total_out_samples=out_total_samples,
    )
    prov_doc = provenance.build_take_provenance(take, include_text=include_text)
    speakers = _build_speakers_summary(clips, prov_doc, None)
    return {
        "schema": MANIFEST_SCHEMA,
        "take_id": take.id,
        "reading_id": take.reading_id,
        "script_id": take.script_id,
        "created_at": library.utc_iso(),
        "sample_rate": out_rate,
        "total_samples": out_total_samples,
        "duration_seconds": duration_seconds,
        "fps": _fps_value(fps_frac),
        "master": {
            "file": None,
            "format": fmt,
            "bytes": 0,
            "sample_rate": out_rate,
            "bit_depth": eff_bit_depth,
            "total_samples": out_total_samples,
            "duration_seconds": duration_seconds,
            "source": None,
            "mastering": None,
        },
        "speakers": speakers,
        "sections": sections,
        "clips": clips,
        "artifacts": {
            "stems_manifest": None,
            "clips_manifest": None,
            "chapters": None,
            "timing": None,
            "lipsync": None,
            "subtitles": [],
        },
        "provenance": _build_provenance_summary(prov_doc),
        "notices": [],
    }


def handoff_take(
    take_or_path: library.Take | Path | str,
    *,
    out: str | Path | None = None,
    fmt: str = DEFAULT_FORMAT,
    bitrate: int | None = None,
    default_opus_bitrate: int = 24,
    stems: bool = False,
    split: str | None = None,
    strict_cuts: bool = False,
    chapters: bool = True,
    subtitle_formats: str | Sequence[str] | None = None,
    subtitle_style: str = subtitles_mod.DEFAULT_STYLE,
    speakers: bool = False,
    include_cues: bool = False,
    lipsync: bool = False,
    viseme_set: str = lipsync_mod.DEFAULT_VISEME_SET,
    timing: bool = True,
    recompute_timing: bool = False,
    timing_method: str = "auto",
    loudness: str | float | int | None = None,
    true_peak: float | int | None = None,
    sample_rate: int | None = None,
    bit_depth: int | None = None,
    trim_silence: bool = False,
    pad_ms: float = 0.0,
    fade_ms: float | None = None,
    fps: str | int | float | None = None,
    embed_provenance: bool = False,
    include_text: bool = False,
    cache_enabled: bool = True,
    manifest_only: bool = False,
    force: bool = False,
    cwd: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Export a self-contained ``fari.manifest/1`` handoff bundle for ``take_or_path``."""
    take = timing_mod._load_take_object(take_or_path)
    if fmt not in export_mod.EXPORT_FORMATS:
        allowed = ", ".join(export_mod.EXPORT_FORMATS)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported export format {fmt!r}; expected one of: {allowed}",
        )
    if timing_method not in timing_mod.TIMING_METHODS:
        allowed = ", ".join(timing_mod.TIMING_METHODS)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported timing method {timing_method!r}; expected one of: {allowed}",
        )
    if viseme_set not in lipsync_mod.VISEME_SETS:
        allowed = ", ".join(lipsync_mod.VISEME_SETS)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported viseme set {viseme_set!r}; expected one of: {allowed}",
        )
    if subtitle_style not in subtitles_mod.SUBTITLE_STYLES:
        allowed = ", ".join(subtitles_mod.SUBTITLE_STYLES)
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"unsupported subtitle style {subtitle_style!r}; expected one of: {allowed}",
        )

    sub_fmts = parse_subtitle_formats(subtitle_formats)
    fps_frac = subtitles_mod.parse_fps(fps)
    timeline_entries = export_mod.read_timeline(take)

    if manifest_only:
        doc = build_handoff_manifest(
            take,
            fmt=fmt,
            sample_rate=sample_rate,
            bit_depth=bit_depth,
            fps=fps,
            include_text=include_text,
        )
        if out is None:
            return {"manifest": doc, "directory": None, "manifest_path": None}
        out_dir = resolve_out_dir(take, out, cwd=cwd)
        _check_bundle_conflicts(
            out_dir,
            fmt=fmt,
            stems=False,
            effective_split=None,
            want_chapters=False,
            subtitle_formats=(),
            want_timing=False,
            want_lipsync=False,
            manifest_only=True,
            force=force,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / MANIFEST_FILENAME
        library.write_json_atomic(manifest_path, doc)
        return {
            "manifest": doc,
            "directory": str(out_dir),
            "manifest_path": str(manifest_path),
        }

    effective_split = _resolve_split_mode(split, timeline_entries)
    want_chapters = bool(chapters and timeline_entries)
    out_dir = resolve_out_dir(take, out, cwd=cwd)
    _check_bundle_conflicts(
        out_dir,
        fmt=fmt,
        stems=stems,
        effective_split=effective_split,
        want_chapters=want_chapters,
        subtitle_formats=sub_fmts,
        want_timing=timing,
        want_lipsync=lipsync,
        manifest_only=False,
        force=force,
    )

    # Validate mastering arguments up front before writing any artifacts.
    export_mod.parse_loudness(loudness, true_peak=true_peak)
    if sample_rate is not None:
        export_mod.validate_sample_rate(sample_rate, fmt)
    export_mod.validate_bit_depth(bit_depth, fmt)

    out_dir.mkdir(parents=True, exist_ok=True)
    notices: list[str] = []

    need_timing = bool(timing or sub_fmts or lipsync or recompute_timing)
    timing_payload: dict[str, Any] | None = None
    if need_timing:
        timing_payload = timing_mod.compute_take_timing(
            take,
            method=timing_method,
            recompute=recompute_timing,
            cache_enabled=cache_enabled,
            environ=environ,
        )

    if force:
        for stale_name in ("master.stems", f"master.{effective_split}" if effective_split else ""):
            if stale_name:
                stale_path = out_dir / stale_name
                if stale_path.is_dir():
                    shutil.rmtree(stale_path)

    master_filename = f"master.{fmt}"
    master_path = out_dir / master_filename
    chapters_path = (out_dir / "chapters.json") if want_chapters else None

    export_res = export_mod.export_take(
        take,
        fmt=fmt,
        out=master_path,
        stems=stems,
        bitrate=bitrate,
        default_opus_bitrate=default_opus_bitrate,
        force=True,
        loudness=loudness,
        true_peak=true_peak,
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        trim_silence=trim_silence,
        pad_ms=pad_ms,
        fade_ms=fade_ms,
        chapters=want_chapters,
        chapters_out=chapters_path,
        split=effective_split,
        strict_cuts=strict_cuts,
        embed_provenance=embed_provenance,
        cwd=out_dir,
        environ=environ,
    )
    notices.extend(str(n) for n in (export_res.get("notices") or ()))

    mastering = dict(export_res["mastering"])
    out_rate = int(mastering["sample_rate"])
    trimmed_head_out = int(mastering.get("trimmed_head_samples") or 0)

    stems_doc: dict[str, Any] | None = None
    stems_manifest_rel: str | None = None
    if stems and isinstance(export_res.get("stems"), Mapping):
        raw_stems_dir = Path(str(export_res["stems"]["directory"]))
        final_stems_dir = out_dir / "stems"
        if raw_stems_dir != final_stems_dir and raw_stems_dir.exists():
            _replace_dir(raw_stems_dir, final_stems_dir)
        stems_doc = {k: v for k, v in export_res["stems"].items() if k != "directory"}
        stems_manifest_rel = "stems/stems.json"

    clips_doc: dict[str, Any] | None = None
    clips_manifest_rel: str | None = None
    if effective_split is not None and isinstance(export_res.get("clips"), Mapping):
        raw_clips_dir = Path(str(export_res["clips"]["directory"]))
        final_clips_dir = out_dir / effective_split
        if raw_clips_dir != final_clips_dir and raw_clips_dir.exists():
            _replace_dir(raw_clips_dir, final_clips_dir)
        clips_doc = {k: v for k, v in export_res["clips"].items() if k != "directory"}
        clips_manifest_rel = f"{effective_split}/clips.json"

    chapters_doc: dict[str, Any] | None = None
    chapters_rel: str | None = None
    if want_chapters and isinstance(export_res.get("chapters"), Mapping):
        chapters_doc = {
            k: v
            for k, v in export_res["chapters"].items()
            if k not in {"path", "embedded"}
        }
        chapters_rel = "chapters.json"

    total_out_samples: int
    if chapters_doc is not None:
        total_out_samples = int(chapters_doc["total_samples"])
    elif stems_doc is not None:
        total_out_samples = int(stems_doc["total_samples"])
    elif clips_doc is not None:
        total_out_samples = int(clips_doc["total_samples"])
    elif fmt == "wav":
        wav_frames = _read_wav_frame_count(master_path)
        total_out_samples = (
            wav_frames
            if wav_frames is not None
            else int(round(float(export_res["seconds"]) * out_rate))
        )
    else:
        total_out_samples = int(round(float(export_res["seconds"]) * out_rate))

    duration_seconds = (
        round(total_out_samples / out_rate, 6)
        if out_rate > 0 and total_out_samples > 0
        else float(export_res["seconds"])
    )

    timing_rel: str | None = None
    if timing and timing_payload is not None:
        timing_rel = "timing.json"
        library.write_json_atomic(out_dir / timing_rel, timing_payload)

    subtitle_artifacts: list[dict[str, Any]] = []
    for sfmt in sub_fmts:
        sub_filename = f"subtitles.{sfmt}"
        sub_res = subtitles_mod.export_subtitles(
            take,
            fmt=sfmt,
            style=subtitle_style,
            out=out_dir / sub_filename,
            speakers=speakers,
            include_cues=include_cues,
            fps=fps_frac,
            recompute_timing=False,
            timing_method="auto",
            cache_enabled=cache_enabled,
            force=True,
            cwd=out_dir,
            environ=environ,
        )
        sub_doc = sub_res["document"]
        for note in sub_doc.get("notices") or ():
            note_s = str(note)
            if note_s not in notices:
                notices.append(note_s)
        subtitle_artifacts.append(
            {
                "format": sfmt,
                "style": str(sub_doc["style"]),
                "file": sub_filename,
                "cue_count": len(sub_doc["cues"]),
            }
        )

    lipsync_rel: str | None = None
    if lipsync:
        lipsync_doc = lipsync_mod.compute_take_lipsync(
            take,
            viseme_set=viseme_set,
            fps=(float(fps_frac) if fps_frac is not None else None),
            recompute_timing=False,
            timing_method="auto",
            cache_enabled=cache_enabled,
            environ=environ,
        )
        lipsync_rel = "lipsync.json"
        library.write_json_atomic(out_dir / lipsync_rel, lipsync_doc)

    cues_by_seg, timing_rate = _group_cues_by_segment(timing_payload)
    source_rate = export_mod.take_sample_rate(take, timeline_entries)
    if timing_rate <= 0:
        timing_rate = source_rate

    section_files_by_index: dict[int, str] = {}
    if effective_split == "sections" and clips_doc is not None:
        for entry in clips_doc.get("clips") or ():
            if isinstance(entry, Mapping) and entry.get("file"):
                section_files_by_index[int(entry["index"])] = f"sections/{entry['file']}"
    sections = _build_sections_list(chapters_doc, section_files_by_index=section_files_by_index)

    clips: list[dict[str, Any]] = []
    if effective_split == "lines" and clips_doc is not None:
        for entry in clips_doc.get("clips") or ():
            if not isinstance(entry, Mapping):
                continue
            seg_id = str(entry.get("segment_id") or "")
            words, point_cues = _slice_segment_timings(
                cues_by_seg,
                seg_id,
                src_rate=timing_rate,
                out_rate=out_rate,
                trimmed_head_out=trimmed_head_out,
                total_out_samples=total_out_samples,
            )
            clips.append(
                {
                    "index": int(entry["index"]),
                    "segment_id": seg_id,
                    "line_id": entry.get("line_id"),
                    "alias": entry.get("alias"),
                    "speaker": str(entry.get("speaker") or "narrator"),
                    "kind": str(entry.get("kind") or "prose"),
                    "group": int(entry.get("group", 1)),
                    "group_title": entry.get("group_title"),
                    "text": str(entry.get("text") or ""),
                    "file": f"lines/{entry['file']}" if entry.get("file") else None,
                    "timeline_start_sample": int(entry.get("timeline_start_sample", 0)),
                    "timeline_end_sample": int(entry.get("timeline_end_sample", 0)),
                    "trimmed_head_samples": int(entry.get("trimmed_head_samples", 0)),
                    "trimmed_tail_samples": int(entry.get("trimmed_tail_samples", 0)),
                    "placement_start_sample": int(entry.get("placement_start_sample", 0)),
                    "output_samples": int(entry.get("output_samples", 0)),
                    "start_seconds": float(entry.get("start_seconds", 0.0)),
                    "end_seconds": float(entry.get("end_seconds", 0.0)),
                    "duration_seconds": float(entry.get("duration_seconds", 0.0)),
                    "boundary_source": str(entry.get("boundary_source") or "timeline"),
                    "estimated": bool(entry.get("estimated", False)),
                    "words": words,
                    "cues": point_cues,
                }
            )
    elif timeline_entries:
        raw_total_samples = _timeline_total_samples(take, timeline_entries, source_rate)
        script_by_id = export_mod._load_script_segments_map(take)
        line_clip_specs, _ = export_mod._resolve_line_clips(
            take,
            timeline_entries,
            raw_total_samples,
            source_rate,
            script_by_id=script_by_id,
            environ=environ,
        )
        clips = _build_clips_from_specs(
            line_clip_specs,
            src_rate=timing_rate,
            out_rate=out_rate,
            cues_by_seg=cues_by_seg,
            trimmed_head_out=trimmed_head_out,
            total_out_samples=total_out_samples,
        )

    prov_doc = provenance.build_take_provenance(take, include_text=include_text)
    speakers_summary = _build_speakers_summary(clips, prov_doc, stems_doc)

    manifest_doc: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "take_id": take.id,
        "reading_id": take.reading_id,
        "script_id": take.script_id,
        "created_at": library.utc_iso(),
        "sample_rate": out_rate,
        "total_samples": total_out_samples,
        "duration_seconds": duration_seconds,
        "fps": _fps_value(fps_frac),
        "master": {
            "file": master_filename,
            "format": fmt,
            "bytes": int(export_res["bytes"]),
            "sample_rate": out_rate,
            "bit_depth": mastering.get("bit_depth"),
            "total_samples": total_out_samples,
            "duration_seconds": duration_seconds,
            "source": str(export_res["source"]),
            "mastering": mastering,
        },
        "speakers": speakers_summary,
        "sections": sections,
        "clips": clips,
        "artifacts": {
            "stems_manifest": stems_manifest_rel,
            "clips_manifest": clips_manifest_rel,
            "chapters": chapters_rel,
            "timing": timing_rel,
            "lipsync": lipsync_rel,
            "subtitles": subtitle_artifacts,
        },
        "provenance": _build_provenance_summary(prov_doc),
        "notices": notices,
    }

    manifest_path = out_dir / MANIFEST_FILENAME
    library.write_json_atomic(manifest_path, manifest_doc)
    return {
        "manifest": manifest_doc,
        "directory": str(out_dir),
        "manifest_path": str(manifest_path),
    }


__all__ = [
    "DEFAULT_FORMAT",
    "DEFAULT_SUBTITLES",
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA",
    "SPLIT_CHOICES",
    "build_handoff_manifest",
    "handoff_take",
    "parse_subtitle_formats",
    "resolve_out_dir",
]
