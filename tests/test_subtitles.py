"""Tests for fari.subtitles/1 builder, formatters, FPS quantization, and CLI."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from fari import api, errors, library, subtitles, timing


def _cue(
    display: str,
    start_s: float,
    end_s: float,
    *,
    sr: int = 24000,
    kind: str = "word",
    spoken: str | None = None,
    segment_id: str = "seg-0001",
    speaker: str = "narrator",
    source: str = "provider",
    estimated: bool = False,
) -> timing.TimingCue:
    return timing.TimingCue(
        kind=kind,
        display=display,
        spoken=display if spoken is None else spoken,
        start_sample=int(round(start_s * sr)),
        end_sample=int(round(end_s * sr)),
        sample_rate=sr,
        segment_id=segment_id,
        speaker=speaker,
        source_span=None,
        source=source,
        estimated=estimated,
        confidence=1.0 if not estimated else 0.5,
        language="en-us",
    )


def _isolated_env(tmp_path: Path, *, root: Path) -> dict[str, str]:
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


def _parse_envelope(stdout: str) -> dict[str, Any]:
    lines = stdout.splitlines()
    assert len(lines) == 1, f"expected 1 JSON line, got {len(lines)}: {stdout!r}"
    doc = json.loads(lines[0])
    assert doc["schema"] == "fari.result/1"
    return doc


def _parse_vtt_ts_ms(ts: str) -> int:
    m = re.fullmatch(r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})", ts)
    assert m is not None, f"bad VTT timestamp: {ts!r}"
    h, mn, s, ms = (int(g) for g in m.groups())
    return (((h * 60) + mn) * 60 + s) * 1000 + ms


def _assert_non_overlapping_monotonic(doc: dict[str, Any]) -> None:
    cues = doc["cues"]
    for i, c in enumerate(cues):
        assert c["end_sample"] >= c["start_sample"], f"cue {i} reversed: {c}"
        assert c["end_seconds"] >= c["start_seconds"]
        if i > 0:
            assert c["start_sample"] >= cues[i - 1]["end_sample"], (
                f"cue {i} overlaps cue {i - 1}: {cues[i - 1]} vs {c}"
            )
        w_prev = c["start_sample"]
        for w in c["words"]:
            assert w["start_sample"] >= w_prev
            assert w["end_sample"] >= w["start_sample"]
            assert w["end_sample"] <= c["end_sample"]
            w_prev = w["end_sample"]


# ---------------------------------------------------------------------------
# 1. Styles and formats (phrase, word, karaoke across srt, vtt, ass, json)
# ---------------------------------------------------------------------------


def test_phrase_word_and_karaoke_across_all_formats():
    cues = [
        _cue("Hello", 0.0, 0.35),
        _cue("world", 0.40, 0.80),
        _cue("today.", 0.85, 1.35),
        _cue("Second", 1.50, 1.90),
        _cue("sentence!", 1.95, 2.55),
    ]

    # Phrase (default) across SRT, VTT, ASS, JSON
    doc_phrase = subtitles.build_subtitles(cues, take_id="take_01", reading_id="reading_01")
    assert doc_phrase["schema"] == "fari.subtitles/1"
    assert doc_phrase["style"] == "phrase"
    assert doc_phrase["fps"] is None
    assert doc_phrase["estimated"] is False
    assert doc_phrase["sources"] == {"provider": 5}
    assert len(doc_phrase["cues"]) == 2
    assert doc_phrase["cues"][0]["text"] == "Hello world today."
    assert doc_phrase["cues"][1]["text"] == "Second sentence!"
    _assert_non_overlapping_monotonic(doc_phrase)

    srt_out = subtitles.format_srt(doc_phrase)
    assert srt_out == (
        "1\n"
        "00:00:00,000 --> 00:00:01,350\n"
        "Hello world today.\n"
        "\n"
        "2\n"
        "00:00:01,500 --> 00:00:02,550\n"
        "Second sentence!\n"
    )

    vtt_out = subtitles.format_vtt(doc_phrase)
    assert vtt_out.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.350\nHello world today.\n" in vtt_out
    assert "00:00:01.500 --> 00:00:02.550\nSecond sentence!\n" in vtt_out

    ass_out = subtitles.format_ass(doc_phrase)
    assert "[Script Info]" in ass_out
    assert "ScriptType: v4.00+" in ass_out
    assert "[V4+ Styles]" in ass_out
    assert "[Events]" in ass_out
    assert "Dialogue: 0,0:00:00.00,0:00:01.35,Default,narrator,0,0,0,,Hello world today." in ass_out
    assert "Dialogue: 0,0:00:01.50,0:00:02.55,Default,narrator,0,0,0,,Second sentence!" in ass_out

    json_roundtrip = json.loads(subtitles.format_json(doc_phrase))
    assert json_roundtrip == doc_phrase

    # Word style (1 word per cue and 2 words per cue)
    doc_word = subtitles.build_subtitles(cues, style="word", min_duration=0.4, min_gap=0.05)
    assert [c["text"] for c in doc_word["cues"]] == [
        "Hello",
        "world",
        "today.",
        "Second",
        "sentence!",
    ]
    _assert_non_overlapping_monotonic(doc_word)
    # Last word is extended to min_duration = 0.4; first word is clamped before word 2 start - min_gap.
    assert doc_word["cues"][0]["end_sample"] == int(round(0.35 * 24000))
    assert doc_word["cues"][1]["start_sample"] == int(round(0.40 * 24000))

    doc_word2 = subtitles.build_subtitles(cues, style="word", words_per_cue=2)
    assert [c["text"] for c in doc_word2["cues"]] == [
        "Hello world",
        "today. Second",
        "sentence!",
    ]
    _assert_non_overlapping_monotonic(doc_word2)

    # Karaoke style: ASS \kf/\k tags, VTT inline timestamps, JSON words[], SRT fallback notice
    doc_k_ass = subtitles.build_subtitles(cues, style="karaoke", fmt="ass")
    assert doc_k_ass["notices"] == []
    ass_k = subtitles.format_ass(doc_k_ass)
    assert "&H00FFFFFF,&H0000D7FF" in ass_k
    assert r"{\kf35}Hello {\k5}{\kf40}world {\k5}{\kf50}today." in ass_k
    assert r"{\kf40}Second {\k5}{\kf60}sentence!" in ass_k

    doc_k_vtt = subtitles.build_subtitles(cues, style="karaoke", fmt="vtt")
    vtt_k = subtitles.format_vtt(doc_k_vtt)
    assert "Hello <00:00:00.400>world <00:00:00.850>today." in vtt_k
    assert "Second <00:00:01.950>sentence!" in vtt_k
    # Inline VTT timestamps must stay strictly inside (cue_start, cue_end).
    for block in vtt_k.split("\n\n")[1:]:
        header, body = block.strip().splitlines()[0], "\n".join(block.strip().splitlines()[1:])
        s_ts, e_ts = header.split(" --> ")
        s_ms, e_ms = _parse_vtt_ts_ms(s_ts), _parse_vtt_ts_ms(e_ts)
        prev_ms = s_ms
        for raw_tag in re.findall(r"<(\d{2}:\d{2}:\d{2}\.\d{3})>", body):
            t_ms = _parse_vtt_ts_ms(raw_tag)
            assert prev_ms < t_ms < e_ms
            prev_ms = t_ms

    doc_k_json = subtitles.build_subtitles(cues, style="karaoke", fmt="json")
    assert len(doc_k_json["cues"][0]["words"]) == 3
    assert set(doc_k_json["cues"][0]["words"][0].keys()) == {
        "display",
        "start_sample",
        "end_sample",
        "start_seconds",
        "end_seconds",
        "source",
        "estimated",
    }

    doc_k_srt = subtitles.build_subtitles(cues, style="karaoke", fmt="srt")
    assert len(doc_k_srt["notices"]) == 1
    assert "SRT does not support inline karaoke" in doc_k_srt["notices"][0]
    srt_k = subtitles.format_srt(doc_k_srt)
    assert "Hello world today." in srt_k
    assert r"\kf" not in srt_k
    assert "<00:00:" not in srt_k


# ---------------------------------------------------------------------------
# 2. Wrapping, punctuation splits, duration/gap bounds, overlap handling
# ---------------------------------------------------------------------------


def test_wrapping_punctuation_max_duration_and_non_overlap():
    # Balanced 2-line wrap preferring punctuation break
    lines = subtitles.wrap_lines(
        ["When", "we", "arrived,", "the", "hall", "was", "quiet."],
        max_chars=24,
        max_lines=2,
    )
    assert len(lines) == 2
    assert all(len(line) <= 24 for line in lines)
    assert lines[0] == "When we arrived,"
    assert lines[1] == "the hall was quiet."

    # Punctuation splits: '.', '!', '?', ';', ':', and qualifying ','
    words_punct = [
        _cue("One", 0.0, 0.25),
        _cue("two;", 0.30, 0.55),
        _cue("three", 0.65, 0.90),
        _cue("four:", 0.95, 1.20),
        _cue("five?", 1.30, 1.60),
        _cue("six", 1.70, 1.95),
        _cue("seven", 2.00, 2.25),
        _cue("eight,", 2.30, 2.55),
        _cue("nine", 2.65, 2.90),
        _cue("ten.", 2.95, 3.20),
    ]
    doc_punct = subtitles.build_subtitles(words_punct, max_chars=42, max_lines=2, min_duration=0.4)
    assert [c["text"] for c in doc_punct["cues"]] == [
        "One two;",
        "three four:",
        "five?",
        "six seven eight,",
        "nine ten.",
    ]
    _assert_non_overlapping_monotonic(doc_punct)

    # Short comma stays grouped when below duration/length threshold
    short_comma = [
        _cue("Hi,", 0.0, 0.20),
        _cue("Alice.", 0.25, 0.65),
    ]
    doc_short = subtitles.build_subtitles(short_comma, min_duration=0.4)
    assert [c["text"] for c in doc_short["cues"]] == ["Hi, Alice."]

    # max_duration splits a long unpunctuated run
    long_run = [_cue(f"word{i}", i * 0.6, i * 0.6 + 0.55) for i in range(12)]
    doc_dur = subtitles.build_subtitles(long_run, max_chars=80, max_lines=2, max_duration=2.0)
    assert len(doc_dur["cues"]) >= 3
    for c in doc_dur["cues"]:
        assert c["end_seconds"] - c["start_seconds"] <= 2.0 + 1e-6
    _assert_non_overlapping_monotonic(doc_dur)

    # max_chars x max_lines splits a phrase cleanly
    doc_wrap = subtitles.build_subtitles(
        [_cue(f"alpha{i}", i * 0.3, i * 0.3 + 0.25) for i in range(10)],
        max_chars=16,
        max_lines=2,
        max_duration=10.0,
    )
    assert len(doc_wrap["cues"]) >= 2
    for c in doc_wrap["cues"]:
        assert len(c["lines"]) <= 2
        assert all(len(line) <= 16 for line in c["lines"])
    _assert_non_overlapping_monotonic(doc_wrap)

    # Overlapping and tightly packed input cues get de-overlapped with min_gap respected
    tight = [
        _cue("First", 0.0, 0.50),
        _cue("Second", 0.40, 0.90),
        _cue("Third", 0.91, 1.00),
    ]
    doc_tight = subtitles.build_subtitles(tight, style="word", min_duration=0.4, min_gap=0.05)
    _assert_non_overlapping_monotonic(doc_tight)
    sr = doc_tight["sample_rate"]
    for i in range(1, len(doc_tight["cues"])):
        gap = doc_tight["cues"][i]["start_sample"] - doc_tight["cues"][i - 1]["end_sample"]
        assert gap >= int(round(0.05 * sr))
    # Final cue extended to min_duration = 0.4s
    last = doc_tight["cues"][-1]
    assert last["end_sample"] - last["start_sample"] == int(round(0.4 * sr))


# ---------------------------------------------------------------------------
# 3. Display vs spoken text, escaping, and timed non-speech cues
# ---------------------------------------------------------------------------


def test_display_text_never_uses_spoken_respelling_and_escapes_markup():
    cues = [
        _cue("Worcestershire,", 0.0, 0.5, spoken="WOO-ster-sher"),
        _cue("{note}", 0.55, 0.95, spoken="note"),
        _cue("A<B&C>.", 1.0, 1.5, spoken="A less than B and C greater than"),
    ]
    doc = subtitles.build_subtitles(cues, speakers=True, fmt="ass")
    text = doc["cues"][0]["text"]
    assert "Worcestershire," in text
    assert "WOO-ster-sher" not in text
    assert "less than" not in text

    srt = subtitles.format_srt(doc)
    assert "Worcestershire," in srt
    assert "WOO-ster-sher" not in srt

    ass = subtitles.format_ass(doc)
    assert r"\{note\}" in ass
    assert "WOO-ster-sher" not in ass

    doc_vtt = subtitles.build_subtitles(cues, fmt="vtt")
    vtt = subtitles.format_vtt(doc_vtt)
    assert "A&lt;B&amp;C&gt;." in vtt
    assert "WOO-ster-sher" not in vtt


def test_non_speech_cues_omitted_by_default_and_sdh_included_with_flag():
    cues = [
        _cue("{sigh}", 0.0, 0.0, kind="cue", spoken="sigh"),
        _cue("Fine,", 0.30, 0.60),
        _cue("{pause}", 0.60, 0.60, kind="cue", spoken="pause"),
        _cue("go", 0.70, 0.90),
        _cue("{laugh}", 0.90, 0.90, kind="cue", spoken="laugh"),
        _cue("now.", 0.91, 1.30),
        _cue("{long_pause}", 1.30, 1.30, kind="cue", spoken="long_pause"),
        _cue("Done.", 1.80, 2.20),
    ]

    # Default: all non-speech cues omitted from visible captions, preserved in JSON.
    doc_default = subtitles.build_subtitles(cues, include_cues=False, fmt="json")
    all_visible = " ".join(c["text"] for c in doc_default["cues"])
    assert "[sigh]" not in all_visible
    assert "[laugh]" not in all_visible
    assert "[pause]" not in all_visible
    assert "[long_pause]" not in all_visible
    assert "{sigh}" not in all_visible
    assert len(doc_default["non_speech_cues"]) == 4
    assert all(item["included"] is False for item in doc_default["non_speech_cues"])

    # With include_cues=True: [sigh] (standalone) and [laugh] (inline) appear; pauses stay omitted.
    doc_sdh = subtitles.build_subtitles(cues, include_cues=True, fmt="json")
    sdh_visible = " ".join(c["text"] for c in doc_sdh["cues"])
    assert "[sigh]" in sdh_visible
    assert "[laugh]" in sdh_visible
    assert "[pause]" not in sdh_visible
    assert "[long_pause]" not in sdh_visible
    assert doc_sdh["cues"][0]["text"] == "[sigh]"
    by_name = {item["name"]: item["included"] for item in doc_sdh["non_speech_cues"]}
    assert by_name == {"sigh": True, "pause": False, "laugh": True, "long_pause": False}
    _assert_non_overlapping_monotonic(doc_sdh)

    # Word style with include_cues=True attaches zero-room point cue instead of 0-ms flash.
    doc_sdh_word = subtitles.build_subtitles(cues, style="word", include_cues=True, fmt="srt")
    word_texts = [c["text"] for c in doc_sdh_word["cues"]]
    assert "[sigh]" in word_texts
    assert any("[laugh]" in t for t in word_texts)
    assert all(c["end_sample"] > c["start_sample"] for c in doc_sdh_word["cues"])
    _assert_non_overlapping_monotonic(doc_sdh_word)


# ---------------------------------------------------------------------------
# 4. Speakers, FPS quantization, format inference, edge cases
# ---------------------------------------------------------------------------


def test_speakers_labels_and_splitting_across_formats():
    cues = [
        _cue("Once", 0.0, 0.3, speaker="narrator", segment_id="seg-0001"),
        _cue("upon.", 0.35, 0.8, speaker="narrator", segment_id="seg-0001"),
        _cue("Wait", 0.9, 1.2, speaker="Alice", segment_id="seg-0002"),
        _cue("here!", 1.25, 1.7, speaker="Alice", segment_id="seg-0002"),
        _cue("Okay,", 1.8, 2.1, speaker="Bob, Jr.", segment_id="seg-0003"),
        _cue("fine.", 2.15, 2.6, speaker="Bob, Jr.", segment_id="seg-0003"),
    ]

    doc_srt = subtitles.build_subtitles(cues, speakers=True, fmt="srt")
    assert [c["text"] for c in doc_srt["cues"]] == [
        "Once upon.",
        "Alice: Wait here!",
        "Bob, Jr.: Okay, fine.",
    ]

    doc_vtt = subtitles.build_subtitles(cues, speakers=True, fmt="vtt")
    vtt = subtitles.format_vtt(doc_vtt, speakers=True)
    assert "Once upon." in vtt
    assert "<v narrator>" not in vtt
    assert "<v Alice>Wait here!</v>" in vtt
    assert "<v Bob, Jr.>Okay, fine.</v>" in vtt

    # VTT built from SRT doc must not duplicate speaker prefix.
    vtt_from_srt_doc = subtitles.format_vtt(doc_srt, speakers=True)
    assert "<v Alice>Wait here!</v>" in vtt_from_srt_doc
    assert "Alice: Wait" not in vtt_from_srt_doc

    doc_ass_k = subtitles.build_subtitles(cues, style="karaoke", speakers=True, fmt="ass")
    ass_k = subtitles.format_ass(doc_ass_k, speakers=True)
    assert "Default,narrator,0,0,0,,{\\kf30}Once" in ass_k
    assert "Default,Alice,0,0,0,,Alice: {\\kf30}Wait" in ass_k
    assert "Default,Bob; Jr.,0,0,0,,Bob, Jr.: {\\kf30}Okay," in ass_k

    # Single non-narrator speaker still receives label when speakers=True.
    solo = [_cue("Ready!", 0.0, 0.5, speaker="Alice")]
    doc_solo = subtitles.build_subtitles(solo, speakers=True, fmt="srt")
    assert doc_solo["cues"][0]["text"] == "Alice: Ready!"


@pytest.mark.parametrize(
    ("raw_fps", "expected_frac", "sr"),
    [
        ("24", Fraction(24, 1), 24000),
        ("23.976", Fraction(24000, 1001), 48000),
        ("24000/1001", Fraction(24000, 1001), 48000),
        ("25", Fraction(25, 1), 48000),
        ("29.97", Fraction(30000, 1001), 48000),
        ("30000/1001", Fraction(30000, 1001), 48000),
        ("30", Fraction(30, 1), 24000),
        ("50", Fraction(50, 1), 48000),
        ("59.94", Fraction(60000, 1001), 48000),
        ("60", Fraction(60, 1), 24000),
    ],
)
def test_fps_quantization_alignment_monotonicity_and_non_overlap(raw_fps, expected_frac, sr):
    assert subtitles.parse_fps(raw_fps) == expected_frac

    # Dense cues with arbitrary sub-frame timestamps.
    cues = [
        _cue("One.", 0.013, 0.217, sr=sr),
        _cue("Two.", 0.261, 0.299, sr=sr),
        _cue("Three.", 0.351, 0.892, sr=sr),
        _cue("Four.", 0.903, 1.337, sr=sr),
    ]
    doc = subtitles.build_subtitles(cues, sample_rate=sr, fps=raw_fps, min_duration=0.4, min_gap=0.05)
    assert doc["fps"] == round(float(expected_frac), 6)
    _assert_non_overlapping_monotonic(doc)

    # Every cue boundary must match an exact rounded frame boundary sample.
    for c in doc["cues"]:
        for key in ("start_sample", "end_sample"):
            s = c[key]
            frame = round(Fraction(s, sr) * expected_frac)
            expected_sample = round(Fraction(frame * sr, 1) / expected_frac)
            assert s == expected_sample, f"fps={raw_fps} sample={s} != frame {frame} sample {expected_sample}"


def test_parse_fps_invalid_and_format_inference_and_edge_cases():
    for bad in ("0", "-24", "0/1", "24/0", "abc", "nan", "inf", "", True):
        with pytest.raises(errors.FariError) as exc:
            subtitles.parse_fps(bad)
        assert exc.value.code == errors.INVALID_REQUEST

    assert subtitles.infer_format(None, "out.vtt") == "vtt"
    assert subtitles.infer_format(None, "out.ASS") == "ass"
    assert subtitles.infer_format(None, "out.srt") == "srt"
    assert subtitles.infer_format(None, "out.json") == "json"
    assert subtitles.infer_format(None, "out.txt") == "srt"
    assert subtitles.infer_format(None, "-") == "srt"
    assert subtitles.infer_format(None, None) == "srt"
    assert subtitles.infer_format("vtt", "out.srt") == "vtt"

    # Carry-safe rounding right below 1.000s (no ",1000" or ".100")
    carry = [_cue("Hi.", 23999 / 24000, 47999 / 24000, sr=24000)]
    doc_carry = subtitles.build_subtitles(carry, min_duration=0.0)
    assert "00:00:01,000 --> 00:00:02,000" in subtitles.format_srt(doc_carry)
    assert "00:00:01.000 --> 00:00:02.000" in subtitles.format_vtt(doc_carry)
    assert "0:00:01.00,0:00:02.00" in subtitles.format_ass(doc_carry)

    # Empty cue list across all formats
    doc_empty = subtitles.build_subtitles([], take_id="take_empty")
    assert doc_empty["cues"] == []
    assert doc_empty["estimated"] is False
    assert doc_empty["sources"] == {}
    assert subtitles.format_srt(doc_empty) == ""
    assert subtitles.format_vtt(doc_empty) == "WEBVTT\n"
    assert "[Events]" in subtitles.format_ass(doc_empty)
    assert json.loads(subtitles.format_json(doc_empty))["cues"] == []

    # Invalid options rejected with INVALID_REQUEST
    with pytest.raises(errors.FariError):
        subtitles.build_subtitles([], max_chars=0)
    with pytest.raises(errors.FariError):
        subtitles.build_subtitles([], min_duration=2.0, max_duration=1.0)
    with pytest.raises(errors.FariError):
        subtitles.build_subtitles([], style="fancy")


# ---------------------------------------------------------------------------
# 5. End-to-end CLI tests on a retained take
# ---------------------------------------------------------------------------


def test_cli_subtitles_autocompute_reuse_inference_overwrite_and_json(tmp_path):
    proj = tmp_path / "proj"
    library.init_root(proj)
    env = _isolated_env(tmp_path, root=proj)

    cfg = api.default_config()
    cfg["speech"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = False
    res = api.speak_request(
        {
            "schema": "fari.speak-request/1",
            "text": "Hello brave world. Welcome back to fari.",
            "root": str(proj),
            "route": "fixture:silence",
            "keep": "everything",
        },
        config=cfg,
    )
    take_dir = Path(res["take_path"])
    timing_path = take_dir / timing.TIMING_FILENAME

    # Remove timing.jsonl to verify `fari subtitles` auto-computes it when absent.
    timing_path.unlink(missing_ok=True)
    assert not timing_path.exists()

    # 1. Default stdout SRT output auto-computes timing.jsonl
    p_srt = _run_fari(["subtitles", res["take_id"]], env)
    assert p_srt.returncode == 0, p_srt.stderr
    assert timing_path.is_file()
    assert "00:00:00,000 -->" in p_srt.stdout
    assert "Hello brave world." in p_srt.stdout
    assert "Welcome back to fari." in p_srt.stdout

    # 2. Reuse existing timing.jsonl (sentinel display text appears without recompute)
    custom_cues = [
        _cue("Sentinel", 0.0, 0.4, spoken="sent-in-el", speaker="Alice"),
        _cue("line.", 0.45, 0.9, spoken="line", speaker="Alice"),
    ]
    timing.write_timing(timing_path, custom_cues)

    p_reuse = _run_fari(
        ["subtitles", res["take_id"], "--speakers", "--format", "vtt"],
        env,
    )
    assert p_reuse.returncode == 0, p_reuse.stderr
    assert "WEBVTT" in p_reuse.stdout
    assert "<v Alice>Sentinel line.</v>" in p_reuse.stdout
    assert "sent-in-el" not in p_reuse.stdout

    # 3. Format inference from --out extension + --json envelope
    out_ass = tmp_path / "caps.ass"
    p_out = _run_fari(
        [
            "subtitles",
            res["take_id"],
            "--style",
            "karaoke",
            "--speakers",
            "--fps",
            "24",
            "--out",
            str(out_ass),
            "--json",
        ],
        env,
    )
    assert p_out.returncode == 0, p_out.stderr
    env_out = _parse_envelope(p_out.stdout)
    assert env_out["ok"] is True
    r_out = env_out["result"]
    assert r_out["path"] == str(out_ass)
    assert r_out["format"] == "ass"
    assert r_out["style"] == "karaoke"
    assert r_out["fps"] == 24.0
    assert r_out["cue_count"] == 1
    assert r_out["estimated"] is False
    assert r_out["sources"] == {"provider": 2}
    assert r_out["notices"] == []
    assert out_ass.is_file()
    ass_text = out_ass.read_text(encoding="utf-8")
    assert r"{\kf" in ass_text
    assert "Alice: " in ass_text

    # 4. Overwrite refused without --force (exit 2), allowed with --force
    p_refuse = _run_fari(["subtitles", res["take_id"], "--out", str(out_ass), "--json"], env)
    assert p_refuse.returncode == 2
    env_refuse = _parse_envelope(p_refuse.stdout)
    assert env_refuse["ok"] is False
    assert env_refuse["error"]["code"] == errors.INVALID_REQUEST

    p_force = _run_fari(
        ["subtitles", res["take_id"], "--out", str(out_ass), "--force"],
        env,
    )
    assert p_force.returncode == 0, p_force.stderr
    assert p_force.stdout.strip() == str(out_ass)

    # 5. --json without --out returns full fari.subtitles/1 payload + formatted content
    p_json = _run_fari(
        ["subtitles", res["take_id"], "--style", "karaoke", "--format", "srt", "--json"],
        env,
    )
    assert p_json.returncode == 0, p_json.stderr
    env_json = _parse_envelope(p_json.stdout)
    assert env_json["ok"] is True
    rj = env_json["result"]
    assert rj["schema"] == "fari.subtitles/1"
    assert rj["format"] == "srt"
    assert rj["style"] == "karaoke"
    assert "Sentinel line." in rj["content"]
    assert len(rj["notices"]) == 1
    assert len(rj["cues"]) == 1
    assert len(rj["cues"][0]["words"]) == 2

    # 6. --recompute-timing + --timing-method proportional replaces sentinel cues
    p_recomp = _run_fari(
        [
            "subtitles",
            res["take_id"],
            "--recompute-timing",
            "--timing-method",
            "proportional",
            "--format",
            "json",
            "--json",
        ],
        env,
    )
    assert p_recomp.returncode == 0, p_recomp.stderr
    r_rec = _parse_envelope(p_recomp.stdout)["result"]
    assert r_rec["estimated"] is True
    assert "proportional" in r_rec["sources"]
    assert "Sentinel" not in r_rec["content"]
    assert "Hello brave world." in r_rec["content"]
    # Also verify formatted content parses back as fari.subtitles/1 JSON
    parsed_content = json.loads(r_rec["content"])
    assert parsed_content["schema"] == "fari.subtitles/1"

    # 7. --out - writes subtitles to stdout in human mode
    p_dash = _run_fari(["subtitles", res["take_id"], "--out", "-", "--format", "srt"], env)
    assert p_dash.returncode == 0, p_dash.stderr
    assert "Hello brave world." in p_dash.stdout

    # 8. Invalid --fps returns exit 2 JSON error envelope
    p_bad_fps = _run_fari(["subtitles", res["take_id"], "--fps", "0", "--json"], env)
    assert p_bad_fps.returncode == 2
    env_bad = _parse_envelope(p_bad_fps.stdout)
    assert env_bad["ok"] is False
    assert env_bad["error"]["code"] == errors.INVALID_REQUEST
