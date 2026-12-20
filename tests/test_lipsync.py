"""Tests for fari.lipsync/1 phoneme/viseme derivation and CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

from fari import api, errors, library, lipsync, script, timing


def _write_wav(path: Path, samples: int, sample_rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00" * (samples * 2))


def _make_take(
    tmp_path: Path,
    segments: list[script.Segment],
    *,
    total_samples: int = 48000,
    sample_rate: int = 24000,
    route: str = "fixture:silence",
    write_timing_file: bool = False,
    cues: list[timing.TimingCue] | None = None,
) -> library.Take:
    root = tmp_path / "lib"
    library.init_root(root)
    reading = library.create_reading(
        root,
        kind="speak",
        source="cli",
        title_text="Lipsync Test",
        source_text="\n\n".join(s.text for s in segments),
    )
    script_id = "scr_01lipsync000000000000000"
    script_dir = reading.script_dir(script_id)
    script_dir.mkdir(parents=True, exist_ok=True)
    script.write_script(script_dir / "script.json", segments)

    take = library.create_take(
        reading,
        script_id=script_id,
        keep="everything",
        settings={"speech": {"route": route}},
        synthesizer={
            "engine": route.split(":", 1)[0],
            "provider": route.split(":", 1)[0],
            "model": route,
            "voice": "test",
            "sample_rate": sample_rate,
        },
        audio_meta={"format": "wav", "sample_rate": sample_rate},
        source="cli",
        title_text="Lipsync Test",
    )
    _write_wav(take.path / "audio.wav", total_samples, sample_rate)
    take.artifact("audio", "audio.wav")
    take.artifact("script", f"../../scripts/{script_id}/script.json")

    tl_path = take.path / "timeline.jsonl"
    writer = script.TimelineWriter(tl_path)
    cursor = 0
    for idx, seg in enumerate(segments):
        end = total_samples if idx == len(segments) - 1 else cursor + total_samples // len(segments)
        writer.append(
            script.TimelineEntry(
                segment_id=seg.id,
                render_key=seg.render_key,
                sample_rate=sample_rate,
                start_sample=cursor,
                end_sample=end,
                speaker=seg.speaker,
                kind=seg.kind,
                source_span=seg.source_span,
                route=seg.route or route,
            )
        )
        cursor = end
    writer.close()
    take.artifact("timeline", "timeline.jsonl")
    take.manifest["batches"] = [
        {
            "cache_key": "",
            "start_sample": 0,
            "end_sample": total_samples,
            "segment_ids": [s.id for s in segments],
            "cached": False,
            "complete": True,
        }
    ]
    if write_timing_file and cues is not None:
        timing.write_timing(take.path / timing.TIMING_FILENAME, cues)
        take.artifact("timing", timing.TIMING_FILENAME)
    take.phase("complete", audio_seconds=round(total_samples / sample_rate, 3))
    return take


def _isolated_env(tmp_path: Path, root: Path) -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("FARI_"):
            env.pop(k, None)
    env["XDG_DATA_HOME"] = str(tmp_path / "xdg-data")
    env["XDG_CONFIG_HOME"] = str(tmp_path / "xdg-config")
    env["XDG_STATE_HOME"] = str(tmp_path / "xdg-state")
    env["XDG_CACHE_HOME"] = str(tmp_path / "xdg-cache")
    env["AUTHINFO"] = str(tmp_path / "authinfo-missing")
    env["FARI_ROOT"] = str(root)
    return env


def _run_fari(argv: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "fari", *argv],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. IPA tokenization & 9-shape viseme mapping (A..H, X)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("phoneme", "is_long", "expected"),
    [
        # X: silence / empty
        ("", False, "X"),
        ("ˈ", False, "X"),
        # A: closed bilabial
        ("p", False, "A"),
        ("b", False, "A"),
        ("m", False, "A"),
        # B: clenched / neutral consonants and close front vowels
        ("k", False, "B"),
        ("g", False, "B"),
        ("ɡ", False, "B"),
        ("s", False, "B"),
        ("z", False, "B"),
        ("t", False, "B"),
        ("d", False, "B"),
        ("n", False, "B"),
        ("ŋ", False, "B"),
        ("tʃ", False, "B"),
        ("dʒ", False, "B"),
        ("ʃ", False, "B"),
        ("ʒ", False, "B"),
        ("h", False, "B"),
        ("j", False, "B"),
        ("ɪ", False, "B"),
        ("i", False, "B"),
        ("ɨ", False, "B"),
        # C: open-mid vowels
        ("ɛ", False, "C"),
        ("æ", False, "C"),
        ("e", False, "C"),
        ("ə", False, "C"),
        ("ʌ", False, "C"),
        ("ɜ", False, "C"),
        ("a", False, "C"),
        # D: wide-open vowels
        ("ɑ", False, "D"),
        ("aː", False, "D"),
        ("a", True, "D"),
        ("aɪ", False, "D"),
        ("aʊ", False, "D"),
        # E: rounded mid vowels
        ("o", False, "E"),
        ("ɔ", False, "E"),
        ("oʊ", False, "E"),
        ("ɔɪ", False, "E"),
        ("ɒ", False, "E"),
        # F: puckered lips
        ("u", False, "F"),
        ("ʊ", False, "F"),
        ("w", False, "F"),
        ("y", False, "F"),
        ("ju", False, "F"),
        # G: upper teeth on lower lip
        ("f", False, "G"),
        ("v", False, "G"),
        # H: tongue tip / liquid
        ("l", False, "H"),
        ("r", False, "H"),
        ("ɹ", False, "H"),
        ("ɾ", False, "H"),
        ("θ", False, "H"),
        ("ð", False, "H"),
    ],
)
def test_map_phoneme_to_viseme_all_nine_shapes(phoneme: str, is_long: bool, expected: str) -> None:
    assert lipsync.map_phoneme_to_viseme(phoneme, is_long=is_long) == expected
    assert lipsync.map_phoneme_to_viseme(phoneme, is_long=is_long, viseme_set="preston-blair") == expected


def test_tokenize_ipa_strips_stress_and_preserves_length_weight() -> None:
    tokens = lipsync.tokenize_ipa_phonemes("tʃ_ˈaː_dʒ")
    assert [t.phoneme for t in tokens] == ["tʃ", "a", "dʒ"]
    assert [t.viseme for t in tokens] == ["B", "D", "B"]
    assert tokens[1].is_long is True
    assert tokens[1].weight > tokens[0].weight

    short_a = lipsync.tokenize_ipa_phonemes("ˈa")
    long_a = lipsync.tokenize_ipa_phonemes("ˈaː")
    assert short_a[0].viseme == "C"
    assert long_a[0].viseme == "D"
    assert long_a[0].weight > short_a[0].weight

    diph = lipsync.tokenize_ipa_phonemes("ˈoʊ_ju_b_ˈaɪ")
    assert [t.phoneme for t in diph] == ["oʊ", "ju", "b", "aɪ"]
    assert [t.viseme for t in diph] == ["E", "F", "A", "D"]


# ---------------------------------------------------------------------------
# 2. Weighted duration distribution & integer sample conservation
# ---------------------------------------------------------------------------


def test_weighted_duration_distribution_conserves_samples_and_favors_vowels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing, "text_to_phonemes", lambda _text, voice="en-us": "s_t_ˈɑː_p")
    records, est = lipsync.distribute_word_phonemes(
        "stop",
        1000,
        11003,  # prime span length to test rounding conservation
        24000,
        language="en-us",
    )
    assert est is False
    assert [r["phoneme"] for r in records] == ["s", "t", "ɑ", "p"]
    assert [r["viseme"] for r in records] == ["B", "B", "D", "A"]
    assert records[0]["start_sample"] == 1000
    assert records[-1]["end_sample"] == 11003
    for prev, cur in zip(records, records[1:]):
        assert prev["end_sample"] == cur["start_sample"]
        assert cur["end_sample"] > cur["start_sample"]
    total = sum(r["end_sample"] - r["start_sample"] for r in records)
    assert total == 10003
    dur_s = records[0]["end_sample"] - records[0]["start_sample"]
    dur_t = records[1]["end_sample"] - records[1]["start_sample"]
    dur_a = records[2]["end_sample"] - records[2]["start_sample"]
    dur_p = records[3]["end_sample"] - records[3]["start_sample"]
    assert dur_a > dur_s > dur_t
    assert dur_a > dur_p


def test_weighted_distribution_guarantees_min_one_sample_when_possible() -> None:
    spans = lipsync.distribute_weighted_spans(10, 15, [0.1, 0.1, 100.0, 0.1, 0.1])
    assert spans[0][0] == 10
    assert spans[-1][1] == 15
    assert all(e - s >= 1 for s, e in spans)
    assert sum(e - s for s, e in spans) == 5


# ---------------------------------------------------------------------------
# 3. Adjacent viseme coalescing & X rest insertion
# ---------------------------------------------------------------------------


def test_coalescing_and_rest_insertion_with_min_rest_ms(monkeypatch: pytest.MonkeyPatch) -> None:
    mapping = {
        "stop": "s_t_ˈɑː_p",  # B, B, D, A -> coalesced: B, D, A
        "back": "b_ˈæ_k",     # A, C, B
        "cat": "k_ˈæ_t",      # B, C, B
    }
    monkeypatch.setattr(timing, "text_to_phonemes", lambda word, voice="en-us": mapping.get(word))

    sr = 24000
    # "stop" [2400..12000] (100 ms leading silence -> X)
    # 20 ms gap [12000..12480] (< 40 ms min_rest_ms -> bridged, A+A coalesced!)
    # "back" [12480..22080]
    # 100 ms gap [22080..24480] (>= 40 ms -> explicit X rest)
    # "cat" [24480..34080]
    # trailing silence [34080..38400] (180 ms -> explicit X rest)
    cues = [
        timing.TimingCue(
            kind="word",
            display="stop",
            spoken="stop",
            start_sample=2400,
            end_sample=12000,
            sample_rate=sr,
            segment_id="seg-0001",
            speaker="alice",
            source_span=(0, 4),
            source="provider",
            estimated=False,
        ),
        timing.TimingCue(
            kind="word",
            display="back",
            spoken="back",
            start_sample=12480,
            end_sample=22080,
            sample_rate=sr,
            segment_id="seg-0001",
            speaker="alice",
            source_span=(5, 9),
            source="provider",
            estimated=False,
        ),
        timing.TimingCue(
            kind="word",
            display="cat",
            spoken="cat",
            start_sample=24480,
            end_sample=34080,
            sample_rate=sr,
            segment_id="seg-0001",
            speaker="alice",
            source_span=(10, 13),
            source="provider",
            estimated=False,
        ),
    ]
    doc = lipsync.build_lipsync(
        cues,
        take_id="take_test",
        reading_id="reading_test",
        sample_rate=sr,
        total_samples=38400,
        min_rest_ms=40.0,
    )
    assert doc["schema"] == "fari.lipsync/1"
    assert doc["estimated"] is False
    line = doc["lines"][0]
    # Full un-coalesced phonemes retain all 10 phonemes across the 3 words.
    assert [p["phoneme"] for p in line["phonemes"]] == ["s", "t", "ɑ", "p", "b", "æ", "k", "k", "æ", "t"]
    # Inside "stop", s+t (B+B) coalesced into B; across the bridged 20 ms gap,
    # p+b (A+A) coalesced into A; 100 ms gap before "cat" inserted X.
    assert [v["value"] for v in line["visemes"]] == ["B", "D", "A", "C", "B", "X", "B", "C", "B"]
    # Coalesced A carries both "p" and "b".
    assert line["visemes"][2]["phonemes"] == ["p", "b"]
    # Flat mouth_cues includes leading and trailing X rests.
    assert [m["value"] for m in doc["mouth_cues"]] == ["X", "B", "D", "A", "C", "B", "X", "B", "C", "B", "X"]
    assert doc["mouth_cues"][0]["start_sample"] == 0
    assert doc["mouth_cues"][0]["end_sample"] == 2400
    assert doc["mouth_cues"][0]["speaker"] is None
    assert doc["mouth_cues"][0]["segment_id"] is None
    assert doc["mouth_cues"][-1]["start_sample"] == 34080
    assert doc["mouth_cues"][-1]["end_sample"] == 38400
    # Interior X inherits segment speaker and segment_id.
    interior_x = doc["mouth_cues"][6]
    assert interior_x["value"] == "X"
    assert interior_x["speaker"] == "alice"
    assert interior_x["segment_id"] == "seg-0001"
    assert interior_x["start_sample"] == 22080
    assert interior_x["end_sample"] == 24480
    # Strict monotonicity and tiling across mouth_cues.
    for prev, cur in zip(doc["mouth_cues"], doc["mouth_cues"][1:]):
        assert prev["end_sample"] == cur["start_sample"]
        assert cur["end_sample"] > cur["start_sample"]


# ---------------------------------------------------------------------------
# 4. Real espeak-ng G2P (English, Spanish, French) + graceful fallback
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not timing.espeak_available(), reason="libespeak-ng not installed")
@pytest.mark.parametrize(
    ("word", "lang", "expected_visemes"),
    [
        ("hello", "en-us", {"B", "C", "H", "E"}),
        ("father", "en-us", {"G", "D", "H", "C"}),
        ("hola", "es", {"E", "H", "C"}),
        ("mundo", "es", {"A", "F", "B", "E"}),
        ("bonjour", "fr-fr", {"A", "E", "B", "F", "H"}),
        ("merci", "fr", {"A", "C", "H", "B"}),
    ],
)
def test_real_espeak_ng_g2p_multilingual(word: str, lang: str, expected_visemes: set[str]) -> None:
    tokens, g2p_source, estimated = lipsync.word_to_phonemes(word, language=lang)
    assert g2p_source == "espeak-ng"
    assert estimated is False
    assert tokens
    actual_visemes = {t.viseme for t in tokens}
    assert expected_visemes <= actual_visemes, f"{word} ({lang}): got {tokens}"


def test_graceful_orthographic_fallback_when_espeak_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing, "text_to_phonemes", lambda _text, voice="en-us": None)
    tokens, g2p_source, estimated = lipsync.word_to_phonemes("thought", language="en-us")
    assert g2p_source == "orthographic"
    assert estimated is True
    assert [t.viseme for t in tokens] == ["H", "D", "B", "B", "B"]

    cues = [
        timing.TimingCue(
            kind="word",
            display="hello",
            spoken="hello",
            start_sample=0,
            end_sample=12000,
            sample_rate=24000,
            segment_id="seg-0001",
            speaker="narrator",
            source_span=(0, 5),
            source="provider",
            estimated=False,
        )
    ]
    doc = lipsync.build_lipsync(cues, take_id="t", reading_id="r", sample_rate=24000)
    assert doc["estimated"] is True
    assert doc["lines"][0]["estimated"] is True
    assert all(p["g2p"] == "orthographic" and p["estimated"] is True for p in doc["lines"][0]["phonemes"])


# ---------------------------------------------------------------------------
# 5. Non-speech cues ({laugh}, {sigh}, {pause}) & pause rest handling
# ---------------------------------------------------------------------------


def test_non_speech_cues_preserved_and_pause_forces_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing, "text_to_phonemes", lambda word, voice="en-us": "p_ˈɑː" if word == "pa" else "m_ˈɑː")
    sr = 24000
    cues = [
        timing.TimingCue(
            kind="word",
            display="pa",
            spoken="pa",
            start_sample=0,
            end_sample=10000,
            sample_rate=sr,
            segment_id="seg-0001",
            speaker="alice",
            source_span=(0, 2),
            source="provider",
            estimated=False,
        ),
        timing.TimingCue(
            kind="cue",
            display="{pause}",
            spoken="pause",
            start_sample=10000,
            end_sample=10480,  # 20 ms pause (< 40 ms min_rest_ms) must still emit X
            sample_rate=sr,
            segment_id="seg-0001",
            speaker="alice",
            source_span=None,
            source="provider",
            estimated=False,
        ),
        timing.TimingCue(
            kind="cue",
            display="{laugh}",
            spoken="laugh",
            start_sample=10480,
            end_sample=10480,
            sample_rate=sr,
            segment_id="seg-0001",
            speaker="alice",
            source_span=None,
            source="provider",
            estimated=False,
        ),
        timing.TimingCue(
            kind="word",
            display="ma",
            spoken="ma",
            start_sample=10480,
            end_sample=20480,
            sample_rate=sr,
            segment_id="seg-0001",
            speaker="alice",
            source_span=(3, 5),
            source="provider",
            estimated=False,
        ),
        timing.TimingCue(
            kind="cue",
            display="{sigh}",
            spoken="sigh",
            start_sample=20480,
            end_sample=20480,
            sample_rate=sr,
            segment_id="seg-0001",
            speaker="alice",
            source_span=None,
            source="provider",
            estimated=False,
        ),
    ]
    doc = lipsync.build_lipsync(cues, take_id="t", reading_id="r", sample_rate=sr, min_rest_ms=40.0)
    assert [c["cue"] for c in doc["non_speech_cues"]] == ["pause", "laugh", "sigh"]
    assert [c["cue"] for c in doc["lines"][0]["cues"]] == ["pause", "laugh", "sigh"]
    assert [v["value"] for v in doc["lines"][0]["visemes"]] == ["A", "D", "X", "A", "D"]
    assert doc["lines"][0]["visemes"][2]["start_sample"] == 10000
    assert doc["lines"][0]["visemes"][2]["end_sample"] == 10480


# ---------------------------------------------------------------------------
# 6. Frame quantization (--fps) & multi-line consistency
# ---------------------------------------------------------------------------


def test_fps_quantization_and_multiline_mouth_cues_consistency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing, "text_to_phonemes", lambda w, voice="en-us": {"bob": "b_ˈɑː_b", "flew": "f_l_ˈuː"}[w])
    sr = 24000
    fps = 24.0  # exactly 1000 samples per frame
    cues = [
        timing.TimingCue(
            kind="word",
            display="bob",
            spoken="bob",
            start_sample=1234,
            end_sample=11876,
            sample_rate=sr,
            segment_id="seg-0001",
            speaker="alice",
            source_span=(0, 3),
            source="provider",
            estimated=False,
        ),
        timing.TimingCue(
            kind="word",
            display="flew",
            spoken="flew",
            start_sample=13200,
            end_sample=23900,
            sample_rate=sr,
            segment_id="seg-0002",
            speaker="bob",
            source_span=(0, 4),
            source="provider",
            estimated=False,
        ),
    ]
    doc = lipsync.build_lipsync(
        cues,
        take_id="t",
        reading_id="r",
        sample_rate=sr,
        total_samples=25000,
        fps=fps,
        min_rest_ms=40.0,
    )
    assert doc["fps"] == 24.0
    assert len(doc["lines"]) == 2
    assert [l["segment_id"] for l in doc["lines"]] == ["seg-0001", "seg-0002"]
    assert [l["speaker"] for l in doc["lines"]] == ["alice", "bob"]

    for mc in doc["mouth_cues"]:
        assert mc["start_sample"] % 1000 == 0
        assert mc["end_sample"] % 1000 == 0
        assert mc["end_sample"] > mc["start_sample"]
        assert mc["start"] == round(mc["start_sample"] / sr, 6)
        assert mc["end"] == round(mc["end_sample"] / sr, 6)
    for prev, cur in zip(doc["mouth_cues"], doc["mouth_cues"][1:]):
        assert cur["start_sample"] >= prev["end_sample"]

    # Every line's visemes[] matches the flat mouth_cues[] slice for its segment_id.
    for line in doc["lines"]:
        sid = line["segment_id"]
        flat_slice = [
            (m["start_sample"], m["end_sample"], m["value"])
            for m in doc["mouth_cues"]
            if m["segment_id"] == sid
        ]
        line_slice = [(v["start_sample"], v["end_sample"], v["value"]) for v in line["visemes"]]
        assert line_slice == flat_slice


def test_multiline_bridged_interline_gap_keeps_line_visemes_synced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing, "text_to_phonemes", lambda w, voice="en-us": "p_ˈɑː" if w == "pa" else "b_ˈiː")
    sr = 24000
    cues = [
        timing.TimingCue(
            kind="word",
            display="pa",
            spoken="pa",
            start_sample=0,
            end_sample=10000,
            sample_rate=sr,
            segment_id="seg-0001",
            speaker="alice",
            source_span=(0, 2),
            source="provider",
            estimated=False,
        ),
        timing.TimingCue(
            kind="word",
            display="bee",
            spoken="bee",
            start_sample=10240,  # 10 ms inter-line gap (< 40 ms)
            end_sample=20000,
            sample_rate=sr,
            segment_id="seg-0002",
            speaker="bob",
            source_span=(0, 3),
            source="provider",
            estimated=False,
        ),
    ]
    doc = lipsync.build_lipsync(cues, take_id="t", reading_id="r", sample_rate=sr, min_rest_ms=40.0)
    assert doc["lines"][0]["visemes"][-1]["end_sample"] == 10240
    flat_seg1 = [m for m in doc["mouth_cues"] if m["segment_id"] == "seg-0001"]
    assert flat_seg1[-1]["end_sample"] == 10240
    assert [(v["start_sample"], v["end_sample"], v["value"]) for v in doc["lines"][0]["visemes"]] == [
        (m["start_sample"], m["end_sample"], m["value"]) for m in flat_seg1
    ]


# ---------------------------------------------------------------------------
# 7. End-to-end CLI & contract checks
# ---------------------------------------------------------------------------


def test_cli_lipsync_auto_computes_timing_out_force_and_json(tmp_path: Path) -> None:
    seg1 = script.Segment(
        id="seg-0001",
        render_key="rk1",
        text="Hello world.",
        speaker="alice",
        route="fixture:silence",
        cues=(script.PointCue(at=5, cue="laugh"),),
    )
    seg2 = script.Segment(
        id="seg-0002",
        render_key="rk2",
        text="Very good!",
        speaker="bob",
        route="fixture:silence",
    )
    take = _make_take(tmp_path, [seg1, seg2], total_samples=48000, write_timing_file=False)
    assert not (take.path / timing.TIMING_FILENAME).exists()
    env = _isolated_env(tmp_path, take.root)

    # Plain stdout call auto-computes timing.jsonl and prints raw fari.lipsync/1 JSON.
    proc_stdout = _run_fari(["lipsync", take.id, "--viseme-set", "preston-blair"], env)
    assert proc_stdout.returncode == 0, proc_stdout.stderr
    assert (take.path / timing.TIMING_FILENAME).is_file()
    raw_doc = json.loads(proc_stdout.stdout)
    assert raw_doc["schema"] == "fari.lipsync/1"
    assert raw_doc["take_id"] == take.id
    assert raw_doc["reading_id"] == take.reading.id
    assert raw_doc["sample_rate"] == 24000
    assert raw_doc["total_samples"] == 48000
    assert raw_doc["viseme_set"] == "preston-blair"
    assert len(raw_doc["lines"]) == 2
    assert [c["cue"] for c in raw_doc["non_speech_cues"]] == ["laugh"]
    assert raw_doc["mouth_cues"]

    # --out PATH writes lipsync JSON and refuses overwrite without --force.
    out_file = tmp_path / "out" / "custom.json"
    proc_out = _run_fari(["lipsync", take.id, "--out", str(out_file), "--fps", "24"], env)
    assert proc_out.returncode == 0, proc_out.stderr
    assert proc_out.stdout.strip() == str(out_file.resolve())
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["schema"] == "fari.lipsync/1"
    assert saved["fps"] == 24.0
    assert "path" not in saved

    proc_refuse = _run_fari(["lipsync", take.id, "--out", str(out_file), "--json"], env)
    assert proc_refuse.returncode == 2
    err_env = json.loads(proc_refuse.stdout)
    assert err_env["schema"] == "fari.result/1"
    assert err_env["ok"] is False
    assert err_env["error"]["code"] == errors.INVALID_REQUEST

    # --force --json overwrites and wraps payload in fari.result/1 envelope.
    proc_force = _run_fari(
        [
            "lipsync",
            take.id,
            "--out",
            str(out_file),
            "--force",
            "--recompute-timing",
            "--timing-method",
            "proportional",
            "--min-rest-ms",
            "80",
            "--json",
        ],
        env,
    )
    assert proc_force.returncode == 0, proc_force.stderr
    ok_env = json.loads(proc_force.stdout)
    assert ok_env["schema"] == "fari.result/1"
    assert ok_env["ok"] is True
    assert ok_env["result"]["path"] == str(out_file.resolve())
    assert ok_env["result"]["schema"] == "fari.lipsync/1"
    # Proportional timing marks cues estimated=True, which propagates to lipsync.
    assert ok_env["result"]["estimated"] is True

    # Directory --out writes lipsync.json inside the directory.
    out_dir = tmp_path / "dir_out"
    out_dir.mkdir()
    proc_dir = _run_fari(["lipsync", take.id, "--out", str(out_dir)], env)
    assert proc_dir.returncode == 0, proc_dir.stderr
    assert (out_dir / "lipsync.json").is_file()


def test_cli_lipsync_invalid_fps_and_contract_v1_intact(tmp_path: Path) -> None:
    seg = script.Segment(id="seg-0001", render_key="rk1", text="Hi.", speaker="narrator", route="fixture:silence")
    take = _make_take(tmp_path, [seg], total_samples=12000)
    env = _isolated_env(tmp_path, take.root)

    proc = _run_fari(["lipsync", take.id, "--fps", "0", "--json"], env)
    assert proc.returncode == 2
    doc = json.loads(proc.stdout)
    assert doc["ok"] is False
    assert doc["error"]["code"] == errors.INVALID_REQUEST

    assert api.API_VERSION == 1
    assert api.API_STATUS == "stable"
