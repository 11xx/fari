"""Tests for ``fari.manifest/1`` handoff bundles and the ``fari handoff`` CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from fari import api, errors, ids, library, manifest, pipeline, script


def _isolated_env(tmp_path: Path, *, root: Path | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("FARI_"):
            env.pop(key, None)
    env["XDG_DATA_HOME"] = str(tmp_path / "xdg-data")
    env["XDG_CONFIG_HOME"] = str(tmp_path / "xdg-config")
    env["XDG_STATE_HOME"] = str(tmp_path / "xdg-state")
    env["XDG_CACHE_HOME"] = str(tmp_path / "xdg-cache")
    env["AUTHINFO"] = str(tmp_path / "authinfo-missing")
    if root is not None:
        env["FARI_ROOT"] = str(root)
    return env


def _run_fari(argv: list[str], env: dict[str, str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "fari", *argv],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        check=False,
    )


def _parse_envelope(stdout: str) -> dict[str, Any]:
    lines = stdout.splitlines()
    assert len(lines) == 1, f"expected 1 JSON line, got {len(lines)}: {stdout!r}"
    doc = json.loads(lines[0])
    assert doc["schema"] == "fari.result/1"
    return doc


def _create_multi_section_take(tmp_path: Path) -> tuple[Path, library.Take]:
    proj = tmp_path / "proj"
    library.init_root(proj)
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:tone"
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = False
    cfg["speech"]["expression"] = "directed"

    lid1 = ids.new_id("line")
    lid2 = ids.new_id("line")
    lid3 = ids.new_id("line")
    segs = [
        script.Segment(
            id="seg-0001",
            render_key="",
            text="Welcome aboard the ship.",
            speaker="Narrator",
            style="calm",
            kind="heading",
            group=1,
            group_title="Opening Scene",
            line_id=lid1,
            alias="narrator-open",
        ),
        script.Segment(
            id="seg-0002",
            render_key="",
            text="Are you awake yet?",
            speaker="Alice",
            style="curious",
            cues=(script.PointCue(at=8, cue="pause"),),
            kind="dialogue",
            group=2,
            group_title="Bridge Dialogue",
            line_id=lid2,
            alias="alice-wake",
        ),
        script.Segment(
            id="seg-0003",
            render_key="",
            text="Barely, give me one second.",
            speaker="Bob",
            style="sleepy",
            cues=(script.PointCue(at=0, cue="sigh"),),
            kind="dialogue",
            group=2,
            group_title="Bridge Dialogue",
            line_id=lid3,
            alias="bob-reply",
        ),
    ]
    res = pipeline.speak_script(
        segs,
        cfg,
        root=proj,
        no_pack=True,
        source_text="--- Opening Scene\n[Narrator]\nWelcome aboard the ship.\n",
    )
    assert res.take_id is not None
    take = library.find_take_for_ref(proj, res.take_id)
    # Seed non-speech cue records directly in timing.jsonl because fixture:*
    # dialects strip unsupported point cues during synthesis.
    tl = json.loads(take.timeline_path.read_text(encoding="utf-8").splitlines()[1])
    tl2 = json.loads(take.timeline_path.read_text(encoding="utf-8").splitlines()[2])
    timing_path = take.path / "timing.jsonl"
    existing_lines = timing_path.read_text(encoding="utf-8").splitlines()
    extra_cues = [
        {
            "schema": "fari.timing/1",
            "kind": "cue",
            "display": "[pause]",
            "spoken": "pause",
            "start_sample": int(tl["start_sample"]),
            "end_sample": int(tl["start_sample"]) + 1200,
            "sample_rate": 24000,
            "start_seconds": round(int(tl["start_sample"]) / 24000, 6),
            "end_seconds": round((int(tl["start_sample"]) + 1200) / 24000, 6),
            "segment_id": "seg-0002",
            "speaker": "Alice",
            "source_span": None,
            "source": "fixture",
            "estimated": False,
            "confidence": 1.0,
            "language": "a",
        },
        {
            "schema": "fari.timing/1",
            "kind": "cue",
            "display": "[sigh]",
            "spoken": "sigh",
            "start_sample": int(tl2["start_sample"]),
            "end_sample": int(tl2["start_sample"]) + 600,
            "sample_rate": 24000,
            "start_seconds": round(int(tl2["start_sample"]) / 24000, 6),
            "end_seconds": round((int(tl2["start_sample"]) + 600) / 24000, 6),
            "segment_id": "seg-0003",
            "speaker": "Bob",
            "source_span": None,
            "source": "fixture",
            "estimated": False,
            "confidence": 1.0,
            "language": "a",
        },
    ]
    timing_path.write_text(
        "\n".join([*existing_lines, *(json.dumps(c) for c in extra_cues)]) + "\n",
        encoding="utf-8",
    )
    return proj, take


def test_handoff_full_bundle_with_scaling_fps_and_privacy(tmp_path):
    proj, take = _create_multi_section_take(tmp_path)
    env = _isolated_env(tmp_path, root=proj)
    bundle_dir = tmp_path / "bundle-full"

    proc = _run_fari(
        [
            "handoff",
            take.id,
            "--out",
            str(bundle_dir),
            "--format",
            "wav",
            "--sample-rate",
            "48000",
            "--bit-depth",
            "16",
            "--stems",
            "--split",
            "lines",
            "--subtitles",
            "srt,vtt,ass,json",
            "--subtitle-style",
            "karaoke",
            "--speakers",
            "--include-cues",
            "--lipsync",
            "--viseme-set",
            "rhubarb",
            "--fps",
            "24000/1001",
            "--json",
        ],
        env,
    )
    assert proc.returncode == 0, proc.stderr
    envelope = _parse_envelope(proc.stdout)
    assert envelope["ok"] is True
    res = envelope["result"]
    assert res["directory"] == str(bundle_dir)
    assert res["manifest_path"] == str(bundle_dir / "manifest.json")

    manifest_doc = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "directory" not in manifest_doc
    assert "manifest_path" not in manifest_doc
    assert manifest_doc["schema"] == "fari.manifest/1"
    assert manifest_doc["take_id"] == take.id
    assert manifest_doc["reading_id"] == take.reading_id
    assert manifest_doc["script_id"] == take.script_id
    assert manifest_doc["sample_rate"] == 48000
    assert manifest_doc["fps"] == pytest.approx(24000 / 1001, abs=1e-5)
    assert manifest_doc["total_samples"] > 0
    assert manifest_doc["duration_seconds"] > 0.0

    # Verify master exists and relative path is clean POSIX.
    master_rel = manifest_doc["master"]["file"]
    assert master_rel == "master.wav"
    assert (bundle_dir / master_rel).is_file()
    assert manifest_doc["master"]["sample_rate"] == 48000
    assert manifest_doc["master"]["bit_depth"] == 16
    assert manifest_doc["master"]["bytes"] == (bundle_dir / master_rel).stat().st_size

    # Verify every artifact path exists.
    artifacts = manifest_doc["artifacts"]
    for key in ("stems_manifest", "clips_manifest", "chapters", "timing", "lipsync"):
        rel = artifacts[key]
        assert rel is not None and not rel.startswith("/"), f"bad {key}: {rel!r}"
        assert (bundle_dir / rel).is_file(), f"missing {key}: {bundle_dir / rel}"

    assert [s["format"] for s in artifacts["subtitles"]] == ["srt", "vtt", "ass", "json"]
    for sub in artifacts["subtitles"]:
        assert sub["style"] == "karaoke"
        assert sub["cue_count"] > 0
        assert (bundle_dir / sub["file"]).is_file()

    # Verify speakers summary links stems and line counts.
    speakers = manifest_doc["speakers"]
    assert [s["speaker"] for s in speakers] == ["Narrator", "Alice", "Bob"]
    for spk in speakers:
        assert spk["line_count"] == 1
        assert spk["stem_file"] is not None
        assert spk["stem_file"].startswith("stems/")
        assert (bundle_dir / spk["stem_file"]).is_file()

    # Verify sections have metadata and no section clip files when split=lines.
    sections = manifest_doc["sections"]
    assert [s["title"] for s in sections] == ["Opening Scene", "Bridge Dialogue"]
    assert all(s["file"] is None for s in sections)

    # Verify clips carry line files, scaled word timings at 48 kHz, and point cues.
    timing_doc = json.loads((bundle_dir / "timing.json").read_text(encoding="utf-8"))
    timing_sr = int(timing_doc["sample_rate"])
    assert timing_sr == 24000
    scale = 48000 / timing_sr

    clips = manifest_doc["clips"]
    assert len(clips) == 3
    assert [c["alias"] for c in clips] == ["narrator-open", "alice-wake", "bob-reply"]
    for clip in clips:
        assert clip["file"] is not None and clip["file"].startswith("lines/")
        assert (bundle_dir / clip["file"]).is_file()
        assert len(clip["words"]) > 0
        assert clip["words"][-1]["end_sample"] <= manifest_doc["total_samples"]

    # Check exact sample-rate scaling from 24 kHz timing.json to 48 kHz manifest words.
    first_src_word = next(
        c for c in timing_doc["cues"] if c["segment_id"] == "seg-0001" and c["kind"] == "word"
    )
    first_out_word = clips[0]["words"][0]
    assert first_out_word["display"] == first_src_word["display"]
    assert first_out_word["start_sample"] == round(first_src_word["start_sample"] * scale)
    assert first_out_word["end_sample"] == round(first_src_word["end_sample"] * scale)

    # Non-speech point cues should be preserved and scaled to 48 kHz on Alice (pause) and Bob (sigh).
    pause_cue = next(c for c in clips[1]["cues"] if c["cue"] == "pause")
    sigh_cue = next(c for c in clips[2]["cues"] if c["cue"] == "sigh")
    assert pause_cue["end_sample"] - pause_cue["start_sample"] == 2400
    assert sigh_cue["end_sample"] - sigh_cue["start_sample"] == 1200

    # Verify lipsync.json honors fps and viseme_set.
    lipsync_doc = json.loads((bundle_dir / "lipsync.json").read_text(encoding="utf-8"))
    assert lipsync_doc["schema"] == "fari.lipsync/1"
    assert lipsync_doc["viseme_set"] == "rhubarb"
    assert lipsync_doc["fps"] == pytest.approx(24000 / 1001, abs=1e-5)

    # Verify privacy default: no source text inside provenance.source.
    prov = manifest_doc["provenance"]
    assert prov["schema"] == "fari.provenance/1"
    assert prov["sha256"].startswith("sha256:")
    assert prov["ai_generated"] is True
    assert "text" not in prov["source"]
    assert "disclosure" in prov and "usage_rights" in prov and "timing" in prov


def test_handoff_section_clips_include_text_and_force_guard(tmp_path):
    proj, take = _create_multi_section_take(tmp_path)
    env = _isolated_env(tmp_path, root=proj)
    bundle_dir = tmp_path / "bundle-sections"

    proc = _run_fari(
        [
            "handoff",
            take.id,
            "--out",
            str(bundle_dir),
            "--split",
            "sections",
            "--subtitles",
            "none",
            "--no-timing",
            "--include-text",
            "--json",
        ],
        env,
    )
    assert proc.returncode == 0, proc.stderr
    doc = _parse_envelope(proc.stdout)["result"]
    assert doc["artifacts"]["clips_manifest"] == "sections/clips.json"
    assert doc["artifacts"]["timing"] is None
    assert doc["artifacts"]["subtitles"] == []
    assert doc["artifacts"]["lipsync"] is None
    assert len(doc["sections"]) == 2
    for sec in doc["sections"]:
        assert sec["file"] is not None and sec["file"].startswith("sections/")
        assert (bundle_dir / sec["file"]).is_file()
    assert all(c["file"] is None for c in doc["clips"])
    assert "text" in doc["provenance"]["source"]
    assert "Opening Scene" in doc["provenance"]["source"]["text"]

    # Refuses overwrite without --force (exit 2).
    refused = _run_fari(
        ["handoff", take.id, "--out", str(bundle_dir), "--split", "sections", "--json"],
        env,
    )
    assert refused.returncode == 2
    err_env = _parse_envelope(refused.stdout)
    assert err_env["ok"] is False
    assert err_env["error"]["code"] == errors.INVALID_REQUEST

    # Overwrites cleanly with --force.
    forced = _run_fari(
        [
            "handoff",
            take.id,
            "--out",
            str(bundle_dir),
            "--split",
            "sections",
            "--subtitles",
            "srt",
            "--force",
            "--json",
        ],
        env,
    )
    assert forced.returncode == 0, forced.stderr
    forced_doc = _parse_envelope(forced.stdout)["result"]
    assert len(forced_doc["artifacts"]["subtitles"]) == 1
    assert (bundle_dir / "subtitles.srt").is_file()


def test_handoff_manifest_only_and_python_api_and_default_dir(tmp_path):
    proj, take = _create_multi_section_take(tmp_path)
    env = _isolated_env(tmp_path, root=proj)

    # --manifest-only without --out prints pure JSON without creating files.
    proc_only = _run_fari(["handoff", take.id, "--manifest-only", "--json"], env)
    assert proc_only.returncode == 0, proc_only.stderr
    only_doc = _parse_envelope(proc_only.stdout)["result"]
    assert only_doc["schema"] == "fari.manifest/1"
    assert only_doc["master"]["file"] is None
    assert only_doc["artifacts"]["timing"] is None
    assert len(only_doc["clips"]) == 3

    # Default --out creates <cwd>/<take_id>-handoff.
    out_cwd = tmp_path / "cwd"
    out_cwd.mkdir()
    proc_default = _run_fari(["handoff", take.id], env, cwd=out_cwd)
    assert proc_default.returncode == 0, proc_default.stderr
    expected_manifest = out_cwd / f"{take.id}-handoff" / "manifest.json"
    assert proc_default.stdout.strip() == str(expected_manifest)
    assert expected_manifest.is_file()

    # Python api.handoff wrapper matches handoff_take.
    api_out = tmp_path / "api-handoff"
    res = api.handoff(take, out=api_out, fmt="flac", split="none", subtitle_formats="vtt")
    assert res["manifest_path"] == str(api_out / "manifest.json")
    assert (api_out / "master.flac").is_file()
    assert (api_out / "subtitles.vtt").is_file()
    assert res["manifest"]["artifacts"]["clips_manifest"] is None


def test_handoff_validation_and_missing_timeline_behavior(tmp_path):
    proj = tmp_path / "proj"
    library.init_root(proj)
    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = False
    res = pipeline.speak("Single line take.", cfg, root=proj)
    assert res.take_id is not None
    take = library.find_take_for_ref(proj, res.take_id)

    # Remove timeline.jsonl to simulate a legacy take without segment timeline.
    take.timeline_path.unlink(missing_ok=True)

    # Default split gracefully skips splitting when no timeline exists.
    out_ok = tmp_path / "no-tl-default"
    bundled = manifest.handoff_take(take, out=out_ok, subtitle_formats="none")
    assert bundled["manifest"]["clips"] == []
    assert bundled["manifest"]["sections"] == []
    assert bundled["manifest"]["artifacts"]["clips_manifest"] is None
    assert bundled["manifest"]["artifacts"]["chapters"] is None

    # Explicit --split lines fails with INVALID_REQUEST when no timeline exists.
    with pytest.raises(errors.FariError) as exc:
        manifest.handoff_take(take, out=tmp_path / "no-tl-explicit", split="lines")
    assert exc.value.code == errors.INVALID_REQUEST

    # Invalid subtitle format list fails with INVALID_REQUEST.
    for bad in ("srt,", "txt", "none,srt"):
        with pytest.raises(errors.FariError) as exc:
            manifest.parse_subtitle_formats(bad)
        assert exc.value.code == errors.INVALID_REQUEST
