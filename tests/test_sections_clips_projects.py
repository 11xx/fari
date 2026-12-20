"""Tests for Slice 4: line TypeIDs, sections, chapters, split clips, no-pack, and project settings."""

from __future__ import annotations

import copy
import json
import math
import shlex
import shutil
import struct
import subprocess
import sys
import wave
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from fari import (
    adapters,
    cache,
    catalog,
    cli,
    config,
    export as export_mod,
    ids,
    library,
    pipeline,
    prep,
    script,
    script_text,
    timing as timing_mod,
)
from fari.adapters.contract import CancelToken


def _run_cli(monkeypatch, capsys, argv: list[str]) -> tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", ["fari", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    captured = capsys.readouterr()
    code = exc.value.code if isinstance(exc.value.code, int) else 0
    return code, captured.out, captured.err


def _make_fixture_spec(
    route: str = "fixture:s4-test",
    *,
    capabilities: tuple[str, ...] = ("style",),
    voices: tuple[str, ...] = ("Kore", "Puck", "Charon"),
    sample_rate: int = 24000,
) -> catalog.RouteSpec:
    return catalog.RouteSpec(
        route=route,
        adapter="fixture",
        provider="fixture",
        model="fixture-s4-1",
        sample_rate=sample_rate,
        max_chars=4000,
        chunk_chars=1200,
        first_chunk_chars=300,
        chars_per_second=15.0,
        price_unit="none",
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="zero",
            observed_on=date(2026, 12, 20),
        ),
        default_voice=voices[0],
        voices=voices,
        capabilities=capabilities,
    )


def _tone_pcm(
    sample_rate: int,
    duration_s: float,
    *,
    amplitude: float = 0.25,
    freq: float = 330.0,
) -> bytes:
    count = int(round(sample_rate * duration_s))
    amp = max(0, min(32767, int(round(amplitude * 32767))))
    samples = [int(round(amp * math.sin(2.0 * math.pi * freq * i / sample_rate))) for i in range(count)]
    return struct.pack(f"<{count}h", *samples)


def _silence_pcm(sample_rate: int, duration_s: float) -> bytes:
    return b"\x00\x00" * int(round(sample_rate * duration_s))


def _read_wav(path: Path) -> tuple[int, int, bytes]:
    with wave.open(str(path), "rb") as wav:
        return wav.getframerate(), wav.getsampwidth(), wav.readframes(wav.getnframes())


def _measure_lufs(path: Path) -> float:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    proc = subprocess.run(
        [
            ffmpeg, "-v", "info", "-nostats", "-i", str(path),
            "-af", "loudnorm=I=-14:TP=-1:LRA=11:print_format=json",
            "-f", "null", "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    text = proc.stderr.decode("utf-8", errors="replace")
    end = text.rfind("}")
    start = text.rfind("{", 0, end + 1)
    return float(json.loads(text[start : end + 1])["input_i"])


def _probe_chapters(path: Path) -> list[dict[str, Any]]:
    ffprobe = shutil.which("ffprobe")
    assert ffprobe is not None
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_chapters", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    data = json.loads(proc.stdout.decode("utf-8"))
    return list(data.get("chapters") or [])


def _decode_pcm(path: Path, sample_rate: int) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    proc = subprocess.run(
        [
            ffmpeg, "-v", "error", "-i", str(path),
            "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


class _CountingPcmAdapter:
    def __init__(self, spec: catalog.RouteSpec, pcm_chunks: list[bytes]) -> None:
        self.spec = spec
        self.route = spec.route
        self.sample_rate = spec.sample_rate
        self.voice = spec.default_voice or "Kore"
        self.source = "fixture"
        self.use_daemon = False
        self.on_retry = None
        self.last_cost_usd: float | None = 0.0
        self.requests: list[adapters.SynthesisRequest] = []
        self._chunks = list(pcm_chunks)

    def identity(self) -> dict[str, Any]:
        return {
            "engine": self.spec.adapter,
            "route": self.route,
            "model": self.spec.model,
            "voice": self.voice,
            "sample_rate": self.sample_rate,
        }

    def privacy_claims(self) -> dict[str, Any]:
        return self.spec.privacy.as_dict()

    def declared_tier(self) -> str:
        return "local"

    def cost_basis(self) -> str:
        return "local"

    def render_params(self) -> dict[str, Any]:
        return {"output": "pcm", "style": ""}

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        return

    @contextmanager
    def frames(self, request: adapters.SynthesisRequest, cancel: CancelToken | None = None):
        idx = len(self.requests)
        self.requests.append(request)

        def _gen():
            if idx < len(self._chunks):
                yield self._chunks[idx]
            else:
                yield _tone_pcm(self.sample_rate, 0.5, amplitude=0.2)

        yield _gen()


def _seed_project_take(
    monkeypatch,
    tmp_path: Path,
    segments: list[script.Segment],
    pcm_chunks: list[bytes],
    *,
    route: str = "fixture:s4-test",
    capabilities: tuple[str, ...] = ("style",),
    lossless: bool | None = None,
    no_pack: bool | None = None,
    sample_rate: int = 24000,
) -> tuple[Path, library.Reading, library.Take, _CountingPcmAdapter, dict[str, catalog.RouteSpec]]:
    proj = tmp_path / "proj"
    if not (proj / library.MARKER).exists():
        library.init_root(proj, lossless=lossless)
    spec = _make_fixture_spec(route=route, capabilities=capabilities, sample_rate=sample_rate)
    route_cat = {**catalog.load_catalog(), spec.route: spec}
    adapter = _CountingPcmAdapter(spec, pcm_chunks)
    monkeypatch.setattr(catalog, "load_catalog", lambda *a, **k: route_cat)
    monkeypatch.setattr(adapters, "resolve", lambda cfg, **kw: adapter)

    reading = library.create_reading(
        proj,
        kind="speak",
        source="inline",
        title_text="Harbor Dialogue",
        source_text="\n\n".join(s.text for s in segments),
    )
    script_id = ids.new_id("script")
    sdir = reading.add_script(script_id, parent=None)
    script.write_script(sdir / "script.json", segments)
    brief = script.DocumentBrief(
        kind="fiction",
        narrator="narrator",
        cast=[
            script.CastMember(name=sp, is_narrator=(sp.lower() == "narrator"))
            for sp in dict.fromkeys(s.speaker for s in segments)
        ],
    )
    script.write_brief(sdir / "brief.json", brief)

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["expression"] = "speakers"
    cfg["speech"]["play"] = False

    res = pipeline.render_script(
        reading,
        script_id,
        cfg,
        play=False,
        route_catalog=route_cat,
        no_pack=no_pack,
    )
    assert res.take_id is not None
    take = library.find_take_for_ref(proj, res.take_id)
    return proj, reading, take, adapter, route_cat


# ---------------------------------------------------------------------------
# 1. line_ TypeIDs, legacy compatibility, section titles, and script edit
# ---------------------------------------------------------------------------


def test_line_typeid_segment_compat_and_script_text_roundtrip(tmp_path):
    lid1 = ids.new_id("line")
    lid2 = ids.new_id("line")
    lid3 = ids.new_id("line")
    assert lid1.startswith("line_")
    ids.parse_id(lid1, prefix="line")

    # Legacy script.json without line_id/alias/group_title loads cleanly.
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(
        json.dumps(
            {
                "schema": "fari/script-2",
                "segments": [
                    {
                        "id": "seg-0001",
                        "render_key": "sha256:abc",
                        "text": "Old line.",
                        "speaker": "narrator",
                        "group": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded_legacy = script.read_script(legacy_path)
    assert loaded_legacy[0].line_id == ""
    assert loaded_legacy[0].alias == ""
    assert loaded_legacy[0].group_title == ""

    segs = [
        script.Segment(
            id="seg-0001",
            render_key="",
            text="The fog settled over the quay.",
            speaker="narrator",
            group=1,
            line_id=lid1,
            alias="intro-01",
            group_title="Opening Scene",
        ),
        script.Segment(
            id="seg-0002",
            render_key="",
            text="Is the boat ready?",
            speaker="Alice",
            kind="dialogue",
            group=1,
            line_id=lid2,
            alias="alice-01",
            group_title="Opening Scene",
        ),
        script.Segment(
            id="seg-0003",
            render_key="",
            text="Chapter Two",
            speaker="narrator",
            kind="heading",
            group=2,
            line_id=lid3,
            alias="chap-02",
        ),
    ]
    rendered = script_text.to_text(segs)
    assert "--- Opening Scene\n" in rendered
    assert f"[narrator] @intro-01 #{lid1}" in rendered
    assert f"[Alice | kind=dialogue] @alice-01 #{lid2}" in rendered
    assert "\n---\n" in rendered

    parsed = script_text.from_text(rendered)
    assert [p.line_id for p in parsed] == [lid1, lid2, lid3]
    assert [p.alias for p in parsed] == ["intro-01", "alice-01", "chap-02"]
    assert [p.group_title for p in parsed] == ["Opening Scene", "Opening Scene", ""]
    assert [p.group for p in parsed] == [1, 1, 2]
    assert script.derive_group_titles(segs) == {1: "Opening Scene", 2: "Chapter Two"}

    # Parse errors for invalid line IDs and duplicate aliases.
    with pytest.raises(script_text.ScriptParseError, match="invalid line id"):
        script_text.from_text("[Alice] #line_notvalid\nHello.\n")
    with pytest.raises(script_text.ScriptParseError, match="duplicate '@alias'"):
        script_text.from_text("[Alice] @a @b\nHello.\n")
    with pytest.raises(script_text.ScriptParseError, match="before any segment"):
        script_text.from_text("---\n[Alice]\nHello.\n")
    with pytest.raises(script_text.ScriptParseError, match="empty group"):
        script_text.from_text("--- One\n--- Two\n[Alice]\nHello.\n")
    with pytest.raises(script_text.ScriptParseError, match="trailing group separator"):
        script_text.from_text("--- One\n[Alice]\nHello.\n--- Two\n")


def test_script_edit_preserves_line_ids_on_edit_reorder_insert_and_deduplicates_copy(
    monkeypatch, capsys, tmp_path
):
    lid1 = ids.new_id("line")
    lid2 = ids.new_id("line")
    segs = [
        script.Segment(
            id="seg-0001",
            render_key="",
            text="First line spoken.",
            speaker="Alice",
            kind="dialogue",
            group=1,
            line_id=lid1,
            alias="alice-line",
            group_title="Dock",
        ),
        script.Segment(
            id="seg-0002",
            render_key="",
            text="Second line spoken.",
            speaker="Bob",
            kind="dialogue",
            group=1,
            line_id=lid2,
            alias="bob-line",
            group_title="Dock",
        ),
    ]
    proj, reading, take, _, _ = _seed_project_take(
        monkeypatch,
        tmp_path,
        segs,
        [_tone_pcm(24000, 0.3), _tone_pcm(24000, 0.3)],
    )
    tl_entries = export_mod.read_timeline(take)
    assert [e["line_id"] for e in tl_entries] == [lid1, lid2]
    assert [e["alias"] for e in tl_entries] == ["alice-line", "bob-line"]
    assert [e["group"] for e in tl_entries] == [1, 1]
    assert [e["group_title"] for e in tl_entries] == ["Dock", "Dock"]

    editor_py = tmp_path / "editor.py"
    editor_py.write_text(
        f"""
from pathlib import Path
import sys
p = Path(sys.argv[1])
p.write_text('''# fari-script/1
--- Dock Reloaded

[Bob | kind=dialogue] @bob-line #{lid2}
Second line edited carefully.

[Narrator]
Brand new inserted line.

[Alice | kind=dialogue] @alice-line #{lid1}
First line spoken.

[Alice | kind=dialogue] @alice-line #{lid1}
Copied Alice block.
''', encoding='utf-8')
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("VISUAL", raising=False)
    monkeypatch.setenv("EDITOR", f"{shlex.quote(sys.executable)} {shlex.quote(str(editor_py))}")

    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "edit", "--json"])
    assert code == 0, err
    new_script_id = json.loads(out)["result"]["script_id"]
    new_segs = script.read_script(reading.script_dir(new_script_id) / "script.json")
    assert len(new_segs) == 4
    # Reordered + edited Bob keeps lid2 and bob-line.
    assert new_segs[0].line_id == lid2
    assert new_segs[0].alias == "bob-line"
    assert new_segs[0].text == "Second line edited carefully."
    assert new_segs[0].group_title == "Dock Reloaded"
    # Inserted narrator line gets a fresh line_ TypeID and derived alias.
    assert new_segs[1].line_id.startswith("line_")
    assert new_segs[1].line_id not in {lid1, lid2}
    assert new_segs[1].alias.startswith("narrator-")
    # First Alice keeps lid1 and alice-line.
    assert new_segs[2].line_id == lid1
    assert new_segs[2].alias == "alice-line"
    # Duplicated Alice gets a fresh line_ TypeID and deduplicated alias.
    assert new_segs[3].line_id.startswith("line_")
    assert new_segs[3].line_id not in {lid1, lid2, new_segs[1].line_id}
    assert new_segs[3].alias == "alice-line-2"


# ---------------------------------------------------------------------------
# 2. Chapters embedded in FLAC/Opus (verified by ffprobe) + chapters.json
# ---------------------------------------------------------------------------


def test_chapters_embedded_in_flac_and_opus_and_sidecar_with_trim(monkeypatch, capsys, tmp_path):
    sr = 24000
    lid1, lid2, lid3 = ids.new_id("line"), ids.new_id("line"), ids.new_id("line")
    segs = [
        script.Segment(
            id="seg-0001",
            render_key="",
            text="Opening narration.",
            speaker="narrator",
            group=1,
            line_id=lid1,
            alias="open-01",
            group_title="Act 1: Harbor; #Fog=Heavy",
        ),
        script.Segment(
            id="seg-0002",
            render_key="",
            text="Chapter Two",
            speaker="narrator",
            kind="heading",
            group=2,
            line_id=lid2,
            alias="ch2-head",
        ),
        script.Segment(
            id="seg-0003",
            render_key="",
            text="Wait on the pier.",
            speaker="Alice",
            kind="dialogue",
            group=3,
            line_id=lid3,
            alias="alice-pier",
        ),
    ]
    pcm_chunks = [
        _silence_pcm(sr, 0.25) + _tone_pcm(sr, 0.75, amplitude=0.25),
        _tone_pcm(sr, 0.80, amplitude=0.25, freq=440.0),
        _tone_pcm(sr, 0.60, amplitude=0.25, freq=520.0) + _silence_pcm(sr, 0.20),
    ]
    proj, _, take, _, _ = _seed_project_take(monkeypatch, tmp_path, segs, pcm_chunks, sample_rate=sr)

    # FLAC with --chapters, --sample-rate 48000, and --trim-silence
    flac_out = tmp_path / "story.flac"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "flac", "--out", str(flac_out),
            "--sample-rate", "48000", "--trim-silence", "--chapters", "--json",
        ],
    )
    assert code == 0, err
    res_flac = json.loads(out)["result"]
    assert res_flac["chapters"]["schema"] == "fari.chapters/1"
    assert res_flac["chapters"]["embedded"] is True
    assert res_flac["chapters"]["sample_rate"] == 48000
    ch_path = Path(res_flac["chapters"]["path"])
    assert ch_path.is_file()
    ch_doc = json.loads(ch_path.read_text(encoding="utf-8"))
    assert [c["title"] for c in ch_doc["chapters"]] == [
        "Act 1: Harbor; #Fog=Heavy",
        "Chapter Two",
        "Section 3",
    ]
    assert ch_doc["chapters"][0]["line_ids"] == [lid1]
    assert ch_doc["chapters"][0]["start_sample"] == 0
    assert ch_doc["chapters"][0]["start_timecode"] == "00:00:00.000"
    assert res_flac["mastering"]["trimmed_head_samples"] > 0

    ff_chapters_flac = _probe_chapters(flac_out)
    assert len(ff_chapters_flac) == 3
    assert [c["tags"]["title"] for c in ff_chapters_flac] == [
        "Act 1: Harbor; #Fog=Heavy",
        "Chapter Two",
        "Section 3",
    ]
    assert [round(float(c["start_time"]), 3) for c in ff_chapters_flac] == [
        round(c["start_seconds"], 3) for c in ch_doc["chapters"]
    ]

    # Opus with --chapters and explicit --chapters-out
    opus_out = tmp_path / "story.opus"
    custom_ch = tmp_path / "markers.json"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "opus", "--out", str(opus_out),
            "--chapters", "--chapters-out", str(custom_ch), "--json",
        ],
    )
    assert code == 0, err
    res_opus = json.loads(out)["result"]
    assert res_opus["chapters"]["embedded"] is True
    assert custom_ch.is_file()
    opus_ch_doc = json.loads(custom_ch.read_text(encoding="utf-8"))
    ff_chapters_opus = _probe_chapters(opus_out)
    assert len(ff_chapters_opus) == 3
    assert [c["tags"]["title"] for c in ff_chapters_opus] == [
        "Act 1: Harbor; #Fog=Heavy",
        "Chapter Two",
        "Section 3",
    ]
    assert [round(float(c["start_time"]), 3) for c in ff_chapters_opus] == [
        round(c["start_seconds"], 3) for c in opus_ch_doc["chapters"]
    ]

    # Refusing to overwrite an existing chapters sidecar without --force returns exit 2.
    wav_collide = tmp_path / "story.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--out", str(wav_collide),
            "--chapters", "--json",
        ],
    )
    assert code == 2
    assert json.loads(out)["error"]["code"] == "invalid_request"

    # WAV with --chapters writes sidecar and emits notice.
    wav_out = tmp_path / "story-wav.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--out", str(wav_out),
            "--chapters", "--json",
        ],
    )
    assert code == 0, err
    res_wav = json.loads(out)["result"]
    assert res_wav["chapters"]["embedded"] is False
    assert export_mod.WAV_CHAPTERS_NOTICE in res_wav["notices"]
    assert Path(res_wav["chapters"]["path"]).is_file()


# ---------------------------------------------------------------------------
# 3. --split sections|lines with mastering, trim offsets, and stable line IDs
# ---------------------------------------------------------------------------


def test_split_sections_and_lines_with_programme_loudness_and_trim_offsets(
    monkeypatch, capsys, tmp_path
):
    sr = 24000
    lid1, lid2, lid3 = ids.new_id("line"), ids.new_id("line"), ids.new_id("line")
    segs = [
        script.Segment(
            id="seg-0001",
            render_key="",
            text="Loud shout line one.",
            speaker="Alice",
            kind="dialogue",
            group=1,
            line_id=lid1,
            alias="alice-shout",
            group_title="Intro",
        ),
        script.Segment(
            id="seg-0002",
            render_key="",
            text="Quiet whisper line two.",
            speaker="Bob",
            kind="dialogue",
            group=1,
            line_id=lid2,
            alias="bob-whisper",
            group_title="Intro",
        ),
        script.Segment(
            id="seg-0003",
            render_key="",
            text="Closing line three.",
            speaker="narrator",
            group=2,
            line_id=lid3,
            alias="outro-01",
            group_title="Outro",
        ),
    ]
    pcm_chunks = [
        _silence_pcm(sr, 0.2) + _tone_pcm(sr, 1.5, amplitude=0.35, freq=300.0) + _silence_pcm(sr, 0.1),
        _silence_pcm(sr, 0.15) + _tone_pcm(sr, 1.5, amplitude=0.05, freq=420.0) + _silence_pcm(sr, 0.2),
        _tone_pcm(sr, 1.2, amplitude=0.20, freq=360.0),
    ]
    proj, _, take, _, _ = _seed_project_take(monkeypatch, tmp_path, segs, pcm_chunks, sample_rate=sr)

    # --split lines with 48 kHz, 24-bit WAV, --loudness streaming, and --trim-silence
    lines_master = tmp_path / "dialogue.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--out", str(lines_master),
            "--split", "lines",
            "--sample-rate", "48000", "--bit-depth", "24",
            "--loudness", "streaming",
            "--trim-silence", "--pad-ms", "20", "--fade-ms", "5",
            "--json",
        ],
    )
    assert code == 0, err
    res = json.loads(out)["result"]
    assert res["mastering"]["applied"] is True
    clips_info = res["clips"]
    assert clips_info["schema"] == "fari.clips/1"
    assert clips_info["mode"] == "lines"
    assert clips_info["sample_rate"] == 48000
    clips_dir = Path(clips_info["directory"])
    assert (clips_dir / "clips.json").is_file()
    clips = clips_info["clips"]
    assert len(clips) == 3

    # Stable TypeID + alias filenames.
    assert clips[0]["file"] == f"001-alice-shout-{lid1}.wav"
    assert clips[1]["file"] == f"002-bob-whisper-{lid2}.wav"
    assert clips[2]["file"] == f"003-outro-01-{lid3}.wav"

    # Trim offsets recorded in output sample rate (48 kHz).
    c0 = clips[0]
    assert c0["trimmed_head_samples"] == pytest.approx(int(round((0.20 - 0.02) * 48000)), abs=64)
    assert c0["trimmed_tail_samples"] == pytest.approx(int(round((0.10 - 0.02) * 48000)), abs=64)
    assert c0["placement_start_sample"] == c0["timeline_start_sample"] + c0["trimmed_head_samples"]
    c0_sr, c0_width, _ = _read_wav(clips_dir / c0["file"])
    assert c0_sr == 48000
    assert c0_width == 3
    assert c0["output_samples"] == (
        c0["timeline_end_sample"] - c0["timeline_start_sample"] - c0["trimmed_head_samples"] - c0["trimmed_tail_samples"]
    )

    # Programme-wide loudness preserves relative dynamics between loud Alice and quiet Bob.
    loud_lufs = _measure_lufs(clips_dir / clips[0]["file"])
    quiet_lufs = _measure_lufs(clips_dir / clips[1]["file"])
    expected_diff = 20.0 * math.log10(0.35 / 0.05)
    assert abs((loud_lufs - quiet_lufs) - expected_diff) <= 1.0

    # --split sections also emits chapters.json inside the sections directory.
    sec_master = tmp_path / "sections.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--out", str(sec_master),
            "--split", "sections", "--json",
        ],
    )
    assert code == 0, err
    sec_res = json.loads(out)["result"]
    sec_dir = Path(sec_res["clips"]["directory"])
    assert (sec_dir / "clips.json").is_file()
    assert (sec_dir / "chapters.json").is_file()
    assert [c["file"] for c in sec_res["clips"]["clips"]] == ["001-intro.wav", "002-outro.wav"]
    assert sec_res["clips"]["clips"][0]["line_ids"] == [lid1, lid2]
    assert sec_res["clips"]["clips"][1]["line_ids"] == [lid3]


# ---------------------------------------------------------------------------
# 4. Packed-batch estimated line splitting + aligned timing.jsonl + --no-pack
# ---------------------------------------------------------------------------


def test_packed_batch_split_lines_uses_aligned_timing_warns_unaligned_and_no_pack(
    monkeypatch, capsys, tmp_path
):
    sr = 24000
    lid1, lid2 = ids.new_id("line"), ids.new_id("line")
    segs = [
        script.Segment(
            id="seg-0001",
            render_key="",
            text="Hi.",
            speaker="Alice",
            kind="dialogue",
            group=1,
            line_id=lid1,
            alias="alice-hi",
        ),
        script.Segment(
            id="seg-0002",
            render_key="",
            text="A much longer sentence spoken slowly by Bob.",
            speaker="Bob",
            kind="dialogue",
            group=1,
            line_id=lid2,
            alias="bob-long",
        ),
    ]
    # Single packed batch totaling 48000 samples (2.0s).
    proj, reading, take, adapter, route_cat = _seed_project_take(
        monkeypatch,
        tmp_path,
        segs,
        [_tone_pcm(sr, 2.0, amplitude=0.2)],
        route="fixture:s4-packed",
        capabilities=("style", "multi_speaker_2"),
        sample_rate=sr,
    )
    assert len(adapter.requests) == 1
    tl = export_mod.read_timeline(take)
    assert all(e.get("extent") == "estimated" for e in tl)

    # 1) Aligned non-estimated timing.jsonl drives exact line clip cuts (NOT proportional!).
    aligned_cues = [
        timing_mod.TimingCue(
            kind="word",
            display="Hi.",
            spoken="Hi",
            start_sample=1000,
            end_sample=18000,
            sample_rate=sr,
            segment_id="seg-0001",
            speaker="Alice",
            source_span=(0, 3),
            source="provider",
            estimated=False,
            confidence=1.0,
        ),
        timing_mod.TimingCue(
            kind="word",
            display="A",
            spoken="A",
            start_sample=22000,
            end_sample=26000,
            sample_rate=sr,
            segment_id="seg-0002",
            speaker="Bob",
            source_span=(0, 1),
            source="provider",
            estimated=False,
            confidence=1.0,
        ),
        timing_mod.TimingCue(
            kind="word",
            display="Bob.",
            spoken="Bob",
            start_sample=30000,
            end_sample=46000,
            sample_rate=sr,
            segment_id="seg-0002",
            speaker="Bob",
            source_span=(40, 44),
            source="provider",
            estimated=False,
            confidence=1.0,
        ),
    ]
    timing_mod.write_timing(take.path / timing_mod.TIMING_FILENAME, aligned_cues)
    out_aligned = tmp_path / "aligned.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--out", str(out_aligned),
            "--split", "lines", "--json",
        ],
    )
    assert code == 0, err
    res_aligned = json.loads(out)["result"]
    assert not any("unaligned" in n for n in res_aligned["notices"])
    c_alice, c_bob = res_aligned["clips"]["clips"]
    assert c_alice["timeline_start_sample"] == 1000
    assert c_alice["timeline_end_sample"] == 18000
    assert c_alice["boundary_source"] == "timing:provider"
    assert c_alice["estimated"] is False
    assert c_bob["timeline_start_sample"] == 22000
    assert c_bob["timeline_end_sample"] == 46000
    assert c_bob["boundary_source"] == "timing:provider"
    assert c_bob["estimated"] is False

    # 2) Unaligned (estimated=True) timing.jsonl emits a notice and fails with --strict-cuts.
    est_cues = [
        timing_mod.TimingCue(
            kind="word",
            display="Hi.",
            spoken="Hi",
            start_sample=0,
            end_sample=3000,
            sample_rate=sr,
            segment_id="seg-0001",
            speaker="Alice",
            source_span=(0, 3),
            source="proportional",
            estimated=True,
        ),
        timing_mod.TimingCue(
            kind="word",
            display="Bob.",
            spoken="Bob",
            start_sample=3000,
            end_sample=48000,
            sample_rate=sr,
            segment_id="seg-0002",
            speaker="Bob",
            source_span=(40, 44),
            source="proportional",
            estimated=True,
        ),
    ]
    timing_mod.write_timing(take.path / timing_mod.TIMING_FILENAME, est_cues)
    out_warn = tmp_path / "warn.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--out", str(out_warn),
            "--split", "lines", "--json",
        ],
    )
    assert code == 0, err
    res_warn = json.loads(out)["result"]
    assert any("unaligned packed batches" in n for n in res_warn["notices"])
    assert all(c["estimated"] is True for c in res_warn["clips"]["clips"])

    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--out", str(tmp_path / "strict.wav"),
            "--split", "lines", "--strict-cuts", "--json",
        ],
    )
    assert code == 2
    assert json.loads(out)["error"]["code"] == "invalid_request"

    # 3) --no-pack disables packing on fari script render and yields exact unestimated boundaries.
    adapter.requests.clear()
    adapter._chunks = [_tone_pcm(sr, 0.5), _tone_pcm(sr, 0.7)]
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "script", "render", reading.id,
            "--route", "fixture:s4-packed", "--no-pack", "--no-play", "--json",
        ],
    )
    assert code == 0, err
    unpacked_take = library.find_take_for_ref(proj, json.loads(out)["result"]["take_id"])
    assert len(adapter.requests) == 2
    unpacked_tl = export_mod.read_timeline(unpacked_take)
    assert all("extent" not in e for e in unpacked_tl)

    # 4) Project setting no_pack = true disables packing without passing the flag.
    cache.clear_cache(audio=True, prep=False)
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "project", "set", "no_pack", "true", "--json"],
    )
    assert code == 0, err
    assert json.loads(out)["result"]["settings"]["no_pack"] is True
    adapter.requests.clear()
    adapter._chunks = [_tone_pcm(sr, 0.5), _tone_pcm(sr, 0.7)]
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "script", "render", reading.id,
            "--route", "fixture:s4-packed", "--no-play", "--json",
        ],
    )
    assert code == 0, err
    assert len(adapter.requests) == 2
    unpacked_tl2 = export_mod.read_timeline(
        library.find_take_for_ref(proj, json.loads(out)["result"]["take_id"])
    )
    assert all("extent" not in e for e in unpacked_tl2)


# ---------------------------------------------------------------------------
# 5. Project settings & lossless retention default vs default library
# ---------------------------------------------------------------------------


def test_project_defaults_to_lossless_flac_survives_cache_clear_and_overrides(
    monkeypatch, capsys, tmp_path
):
    sr = 24000
    data_home = tmp_path / "data"
    cache_home = tmp_path / "cache"
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))

    # 1) Project root defaults to lossless=True and retains audio.flac alongside audio.opus.
    proj = tmp_path / "lossless-proj"
    code, out, err = _run_cli(monkeypatch, capsys, ["init", str(proj), "--json"])
    assert code == 0, err
    init_res = json.loads(out)["result"]
    assert init_res["settings"]["lossless"] is True

    raw_pcm = _tone_pcm(sr, 1.0, amplitude=0.22, freq=350.0)
    spec = _make_fixture_spec(route="fixture:s4-lossless", sample_rate=sr)
    route_cat = {**catalog.load_catalog(), spec.route: spec}
    adapter = _CountingPcmAdapter(spec, [raw_pcm])
    monkeypatch.setattr(catalog, "load_catalog", lambda *a, **k: route_cat)
    monkeypatch.setattr(adapters, "resolve", lambda cfg, **kw: adapter)

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = False

    res = pipeline.speak("Lossless project retention.", cfg, root=proj, route_catalog=route_cat)
    assert res.take_id is not None
    take = library.find_take_for_ref(proj, res.take_id)
    assert take.audio is not None and take.audio.name == "audio.opus"
    assert take.lossless_audio is not None and take.lossless_audio.name == "audio.flac"
    assert take.manifest["artifacts"]["lossless_audio"] == "audio.flac"

    # Clear LRU audio cache: export must decode audio.flac with NO lossy Opus notice.
    cache.clear_cache(audio=True, prep=False)
    wav_out = tmp_path / "after-clear.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take.id, "--format", "wav", "--out", str(wav_out), "--json"],
    )
    assert code == 0, err
    exp_res = json.loads(out)["result"]
    assert exp_res["notices"] == []
    assert export_mod.LOSSY_OPUS_NOTICE not in exp_res["notices"]
    _, _, exported_pcm = _read_wav(wav_out)
    assert exported_pcm == raw_pcm

    flac_out = tmp_path / "after-clear.flac"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take.id, "--format", "flac", "--out", str(flac_out), "--json"],
    )
    assert code == 0, err
    assert json.loads(out)["result"]["notices"] == []
    assert _decode_pcm(flac_out, sr) == raw_pcm

    # 2) Project override via `fari project set lossless false` disables audio.flac retention.
    code, out, err = _run_cli(
        monkeypatch, capsys, ["--root", str(proj), "project", "set", "lossless", "false", "--json"]
    )
    assert code == 0, err
    assert json.loads(out)["result"]["settings"]["lossless"] is False
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "project", "show", "--json"])
    assert code == 0, err
    assert json.loads(out)["result"]["settings"]["lossless"] is False

    adapter2 = _CountingPcmAdapter(spec, [raw_pcm])
    monkeypatch.setattr(adapters, "resolve", lambda cfg, **kw: adapter2)
    res_lossy = pipeline.speak("Lossy project override.", cfg, root=proj, route_catalog=route_cat)
    assert res_lossy.take_id is not None
    take_lossy = library.find_take_for_ref(proj, res_lossy.take_id)
    assert take_lossy.audio is not None and take_lossy.audio.name == "audio.opus"
    assert not (take_lossy.path / "audio.flac").exists()
    assert "lossless_audio" not in take_lossy.manifest.get("artifacts", {})

    cache.clear_cache(audio=True, prep=False)
    wav_lossy = tmp_path / "lossy-clear.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take_lossy.id, "--format", "wav", "--out", str(wav_lossy), "--json"],
    )
    assert code == 0, err
    assert json.loads(out)["result"]["notices"] == [export_mod.LOSSY_OPUS_NOTICE]

    # 3) `fari init --no-lossless` initializes with lossless=False; `project unset` removes keys.
    proj_noloss = tmp_path / "noloss-proj"
    code, out, err = _run_cli(monkeypatch, capsys, ["init", str(proj_noloss), "--no-lossless", "--json"])
    assert code == 0, err
    assert json.loads(out)["result"]["settings"]["lossless"] is False
    code, out, err = _run_cli(
        monkeypatch, capsys, ["--root", str(proj_noloss), "project", "set", "sample_rate", "48000", "--json"]
    )
    assert code == 0, err
    assert json.loads(out)["result"]["settings"]["sample_rate"] == 48000
    code, out, err = _run_cli(
        monkeypatch, capsys, ["--root", str(proj_noloss), "project", "unset", "sample_rate", "--json"]
    )
    assert code == 0, err
    assert "sample_rate" not in json.loads(out)["result"]["settings"]

    # Invalid setting values fail cleanly with exit 2.
    code, out, err = _run_cli(
        monkeypatch, capsys, ["--root", str(proj_noloss), "project", "set", "lossless", "maybe", "--json"]
    )
    assert code == 2
    assert json.loads(out)["error"]["code"] == "invalid_request"

    # 4) Default library keeps lossless=False (no audio.flac).
    adapter3 = _CountingPcmAdapter(spec, [raw_pcm])
    monkeypatch.setattr(adapters, "resolve", lambda cfg, **kw: adapter3)
    res_def = pipeline.speak("Default library reading.", cfg, route_catalog=route_cat)
    assert res_def.take_id is not None
    def_root = library.default_root()
    assert library.load_project_settings(def_root)["lossless"] is False
    def_take = library.find_take_for_ref(def_root, res_def.take_id)
    assert def_take.audio is not None and def_take.audio.name == "audio.opus"
    assert not (def_take.path / "audio.flac").exists()
