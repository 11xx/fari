"""Tests for fari.timing/1 schema, alignment chain, render-key cache, and CLI."""

from __future__ import annotations

import base64
import io
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any

import pytest

from fari import cache, catalog, cli, config, credentials, library, script, timing
from fari.adapters import elevenlabs
from fari.adapters.contract import SynthesisRequest


def _make_tone_pcm(duration_s: float, sample_rate: int = 24000, freq: float = 440.0, amp: int = 8000) -> bytes:
    count = max(1, int(round(duration_s * sample_rate)))
    return b"".join(
        struct.pack("<h", int(amp * math.sin(2.0 * math.pi * freq * i / sample_rate)))
        for i in range(count)
    )


def _make_silence_pcm(duration_s: float, sample_rate: int = 24000) -> bytes:
    count = max(0, int(round(duration_s * sample_rate)))
    return b"\x00" * (count * 2)


def _write_wav(path: Path, pcm: bytes, sample_rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)


def _make_take(
    tmp_path: Path,
    segments: list[script.Segment],
    *,
    pcm: bytes,
    sample_rate: int = 24000,
    route: str = "fixture:tone",
    keep: str = "everything",
    batches: list[dict[str, Any]] | None = None,
    timeline_entries: list[script.TimelineEntry] | None = None,
    lexicon: dict[str, str] | None = None,
    audio_ext: str = "wav",
    cache_batch: bool = False,
) -> library.Take:
    root = tmp_path / "lib"
    library.init_root(root)
    reading = library.create_reading(
        root,
        kind="speak",
        source="cli",
        title_text="Timing Test",
        source_text="\n\n".join(s.text for s in segments),
    )
    script_id = "scr_01testscript000000000000"
    script_dir = reading.script_dir(script_id)
    script_dir.mkdir(parents=True, exist_ok=True)
    script.write_script(script_dir / "script.json", segments)
    total_samples = len(pcm) // 2

    take = library.create_take(
        reading,
        script_id=script_id,
        keep="everything" if keep == "nothing" else keep,
        settings={"speech": {"route": route}},
        synthesizer={
            "engine": route.split(":", 1)[0],
            "provider": route.split(":", 1)[0],
            "model": route,
            "voice": "test",
            "sample_rate": sample_rate,
        },
        audio_meta={"format": audio_ext, "sample_rate": sample_rate},
        source="cli",
        title_text="Timing Test",
        lexicon=lexicon or {},
    )
    if keep == "nothing":
        take.manifest["keep"] = "nothing"
    audio_name = f"audio.{audio_ext}"
    if keep == "everything":
        _write_wav(take.path / audio_name, pcm, sample_rate)
        take.artifact("audio", audio_name)
    take.artifact("script", f"../../scripts/{script_id}/script.json")

    tl_path = take.path / "timeline.jsonl"
    writer = script.TimelineWriter(tl_path)
    if timeline_entries is not None:
        for entry in timeline_entries:
            writer.append(entry)
    elif len(segments) == 1:
        seg = segments[0]
        writer.append(
            script.TimelineEntry(
                segment_id=seg.id,
                render_key=seg.render_key,
                sample_rate=sample_rate,
                start_sample=0,
                end_sample=total_samples,
                speaker=seg.speaker,
                kind=seg.kind,
                source_span=seg.source_span,
                route=seg.route or route,
            )
        )
    else:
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
                    extent="estimated",
                )
            )
            cursor = end
    writer.close()
    take.artifact("timeline", "timeline.jsonl")

    if batches is not None:
        take.manifest["batches"] = batches
    elif cache_batch:
        ckey = cache.audio_cache_key(sample_rate, [s.render_key for s in segments])
        cache.put_audio(ckey, sample_rate, pcm)
        take.manifest["batches"] = [
            {
                "cache_key": ckey,
                "start_sample": 0,
                "end_sample": total_samples,
                "segment_ids": [s.id for s in segments],
                "cached": False,
                "complete": True,
            }
        ]
    else:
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
    take.phase("complete", audio_seconds=round(total_samples / sample_rate, 3))
    return take


def _char_alignment_for(text: str, *, start_s: float = 0.0, step_s: float = 0.05) -> dict[str, Any]:
    chars = list(text)
    starts = [round(start_s + i * step_s, 6) for i in range(len(chars))]
    ends = [round(start_s + (i + 1) * step_s, 6) for i in range(len(chars))]
    return {
        "characters": chars,
        "character_start_times_seconds": starts,
        "character_end_times_seconds": ends,
    }


def test_timing_cue_schema_roundtrip_and_validation(tmp_path: Path) -> None:
    cues = [
        timing.TimingCue(
            kind="word",
            display="Pneuma,",
            spoken="NOO-muh",
            start_sample=0,
            end_sample=12000,
            sample_rate=24000,
            segment_id="seg-0001",
            speaker="narrator",
            source_span=(0, 7),
            source="espeak_dtw",
            estimated=False,
            confidence=0.84216,
            language="en-us",
        ),
        timing.TimingCue(
            kind="cue",
            display="{laugh}",
            spoken="laugh",
            start_sample=12000,
            end_sample=13200,
            sample_rate=24000,
            segment_id="seg-0001",
            speaker="narrator",
            source_span=None,
            source="provider",
            estimated=False,
            confidence=1.0,
            language="en-us",
        ),
    ]
    out = tmp_path / "timing.jsonl"
    timing.write_timing(out, cues)
    loaded = timing.read_timing(out)
    assert len(loaded) == 2
    assert loaded[0].display == "Pneuma,"
    assert loaded[0].spoken == "NOO-muh"
    assert loaded[0].source_span == (0, 7)
    assert loaded[0].start_seconds == 0.0
    assert loaded[0].end_seconds == 0.5
    assert loaded[0].confidence == 0.8422
    assert loaded[1].kind == "cue"
    assert loaded[1].source_span is None
    assert loaded[1].end_seconds == 0.55

    raw_line = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert raw_line["schema"] == timing.TIMING_SCHEMA == "fari.timing/1"
    assert raw_line["source_span"] == [0, 7]

    bad = dict(raw_line)
    bad["schema"] = "fari.timing/99"
    with pytest.raises(ValueError, match="unsupported timing schema"):
        timing.TimingCue.from_dict(bad)

    bad2 = dict(raw_line)
    bad2["estimated"] = "no"
    with pytest.raises(ValueError, match="estimated must be a bool"):
        timing.TimingCue.from_dict(bad2)

    bad3 = dict(raw_line)
    bad3["end_sample"] = -1
    with pytest.raises(ValueError):
        timing.TimingCue.from_dict(bad3)


def test_elevenlabs_parse_alignment_stream_and_adapter_opt_in() -> None:
    pcm1 = _make_tone_pcm(0.05, 24000)
    pcm2 = _make_tone_pcm(0.05, 24000)
    chunk1 = json.dumps(
        {
            "audio_base64": base64.b64encode(pcm1).decode("ascii"),
            "alignment": _char_alignment_for("Hi ", start_s=0.0, step_s=0.04),
            "normalized_alignment": _char_alignment_for("Hi ", start_s=0.0, step_s=0.04),
        }
    )
    chunk2 = json.dumps(
        {
            "audio_base64": base64.b64encode(pcm2).decode("ascii"),
            "alignment": _char_alignment_for("there", start_s=0.12, step_s=0.04),
            "normalized_alignment": _char_alignment_for("there", start_s=0.12, step_s=0.04),
        }
    )
    pcm_out, merged = elevenlabs.parse_alignment_stream([chunk1, "", chunk2])
    assert pcm_out == pcm1 + pcm2
    assert merged is not None
    assert "".join(merged["alignment"]["characters"]) == "Hi there"
    assert len(merged["alignment"]["character_start_times_seconds"]) == 8

    # Mocked persistent HTTP client to verify opt-in with-timestamps streaming
    # and backward-compatible raw PCM default.
    spec = catalog.load_catalog()["elevenlabs:eleven-v4"]
    cred = credentials.ResolvedCredential(
        provider="elevenlabs",
        secret="xi-test-key",
        source="env",
        fingerprint="testfp0000000000",
        declared_tier="paid",
        declared_capabilities=("tts",),
    )

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._buf = io.BytesIO(body)

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

    class _FakeClient:
        def __init__(self, body: bytes) -> None:
            self._body = body
            self.last_path = ""
            self.on_retry = None

        from contextlib import contextmanager

        @contextmanager
        def request_stream(self, method: str, path: str, **kwargs: Any):
            self.last_path = path
            yield (200, _FakeResp(self._body))

        def close(self) -> None:
            pass

    seg = script.Segment(id="seg-0001", render_key="rk1", text="Hi there", route=spec.route)
    req = SynthesisRequest(segments=(seg,), voice=spec.default_voice, lang="a")

    raw_client = _FakeClient(pcm1)
    adapter_raw = elevenlabs.ElevenLabsAdapter(spec, cred, client=raw_client)  # type: ignore[arg-type]
    with adapter_raw.frames(req) as stream:
        assert b"".join(stream) == pcm1
    assert "/stream?" in raw_client.last_path
    assert "with-timestamps" not in raw_client.last_path
    assert adapter_raw.last_alignment is None

    ts_body = (chunk1 + "\n" + chunk2 + "\n").encode("utf-8")
    ts_client = _FakeClient(ts_body)
    adapter_ts = elevenlabs.ElevenLabsAdapter(spec, cred, client=ts_client)  # type: ignore[arg-type]
    with adapter_ts.frames_with_timestamps(req) as stream:
        assert b"".join(stream) == pcm1 + pcm2
    assert "/stream/with-timestamps?" in ts_client.last_path
    assert adapter_ts.last_alignment is not None
    assert "".join(adapter_ts.last_alignment["alignment"]["characters"]) == "Hi there"


def test_elevenlabs_alignment_strips_tags_and_maps_cues_and_dialogue() -> None:
    # Single-speaker with delivery tag, inline [laughs] cue, and escaped <tag>.
    seg = script.Segment(
        id="seg-0001",
        render_key="rk1",
        text="Hello <world>!",
        style="warmly",
        cues=(script.PointCue(at=6, cue="laugh"),),
        route="elevenlabs:eleven-v4",
    )
    rendered = "[warmly] Hello [laughs] (world)!"
    payload = {"alignment": _char_alignment_for(rendered, start_s=0.0, step_s=0.05)}
    cues = timing.align_elevenlabs_alignment([seg], payload, sample_rate=24000)
    words = [c for c in cues if c.kind == "word"]
    pts = [c for c in cues if c.kind == "cue"]
    assert [w.display for w in words] == ["Hello", "<world>!"]
    assert [w.source_span for w in words] == [(0, 5), (6, 14)]
    assert all(w.source == "provider" and not w.estimated and w.confidence == 1.0 for w in words)
    assert len(pts) == 1
    assert pts[0].display == "{laugh}"
    assert pts[0].spoken == "laugh"
    assert pts[0].source_span is None
    assert pts[0].start_sample < pts[0].end_sample
    assert pts[0].start_sample >= words[0].end_sample
    assert pts[0].end_sample <= words[1].start_sample

    # Multi-speaker dialogue using voice_segments.
    s1 = script.Segment(id="seg-0001", render_key="rk1", speaker="Mara", text="Wait here.", route="elevenlabs:eleven-v4")
    s2 = script.Segment(id="seg-0002", render_key="rk2", speaker="Eli", text="I am ready.", route="elevenlabs:eleven-v4")
    full = "Wait here.I am ready."
    dlg_payload = {
        "alignment": _char_alignment_for(full, start_s=0.0, step_s=0.10),
        "voice_segments": [
            {
                "voice_id": "v1",
                "dialogue_input_index": 0,
                "character_start_index": 0,
                "character_end_index": 10,
                "start_time_seconds": 0.0,
                "end_time_seconds": 1.0,
            },
            {
                "voice_id": "v2",
                "dialogue_input_index": 1,
                "character_start_index": 10,
                "character_end_index": 21,
                "start_time_seconds": 1.0,
                "end_time_seconds": 2.1,
            },
        ],
    }
    dlg_cues = timing.align_elevenlabs_alignment([s1, s2], dlg_payload, sample_rate=24000)
    assert [c.display for c in dlg_cues] == ["Wait", "here.", "I", "am", "ready."]
    assert [c.speaker for c in dlg_cues] == ["Mara", "Mara", "Eli", "Eli", "Eli"]
    assert dlg_cues[1].end_sample == 24000
    assert dlg_cues[2].start_sample == 24000


def test_elevenlabs_normalized_alignment_expansion_fallback() -> None:
    seg = script.Segment(
        id="seg-0001",
        render_key="rk-num",
        text="In 42 days.",
        route="elevenlabs:eleven-v4",
    )
    payload = {"normalized_alignment": _char_alignment_for("In forty two days.", start_s=0.0, step_s=0.05)}
    cues = timing.align_elevenlabs_alignment([seg], payload, sample_rate=24000)
    assert [c.display for c in cues] == ["In", "42", "days."]
    assert cues[0].start_sample < cues[1].start_sample < cues[2].start_sample
    assert cues[0].source == "provider"


@pytest.mark.skipif(not timing.espeak_available(), reason="libespeak-ng not installed")
def test_espeak_dtw_aligns_real_espeak_audio_and_lexicon() -> None:
    synth = timing._ESPEAK.synthesize("Hello world, testing timing.", voice="en-us", wpm=175)
    assert synth is not None
    pcm, sr, _ = synth
    seg = script.Segment(
        id="seg-0001",
        render_key="rk-espeak",
        text="Hello world, testing timing.",
        speaker="narrator",
        lang="a",
        cues=(script.PointCue(at=12, cue="pause"),),
    )
    res = timing.align_espeak_dtw([seg], pcm, sr)
    assert res is not None
    cues, conf = res
    assert conf > 0.35
    words = [c for c in cues if c.kind == "word"]
    pts = [c for c in cues if c.kind == "cue"]
    assert [w.display for w in words] == ["Hello", "world,", "testing", "timing."]
    assert [w.spoken for w in words] == ["Hello", "world", "testing", "timing"]
    assert all(w.source == "espeak_dtw" and not w.estimated and w.language == "en-us" for w in words)
    # Monotonic non-overlapping spans inside audio bounds.
    total_samples = len(pcm) // 2
    prev_end = 0
    for w in words:
        assert w.start_sample >= prev_end
        assert w.end_sample >= w.start_sample
        assert w.end_sample <= total_samples
        prev_end = w.end_sample
    assert len(pts) == 1
    assert pts[0].display == "{pause}"
    assert pts[0].source_span is None

    # Display vs spoken divergence with lexicon respelling.
    seg_lex = script.Segment(
        id="seg-0002",
        render_key="rk-lex",
        text="Read Pneuma carefully.",
        lang="a",
    )
    synth_lex = timing._ESPEAK.synthesize("Read NOO-muh carefully.", voice="en-us", wpm=175)
    assert synth_lex is not None
    res_lex = timing.align_espeak_dtw(
        [seg_lex],
        synth_lex[0],
        synth_lex[1],
        lexicon={"Pneuma": "NOO-muh"},
    )
    assert res_lex is not None
    lex_words = [c for c in res_lex[0] if c.kind == "word"]
    assert [w.display for w in lex_words] == ["Read", "Pneuma", "carefully."]
    assert [w.spoken for w in lex_words] == ["Read", "NOO-muh", "carefully"]


@pytest.mark.skipif(not timing.espeak_available(), reason="libespeak-ng not installed")
def test_espeak_dtw_packed_multispeaker_batch() -> None:
    s1 = script.Segment(id="seg-0001", render_key="rk-a", speaker="Mara", text="Good morning friend.", lang="a")
    s2 = script.Segment(id="seg-0002", render_key="rk-b", speaker="Eli", text="Let us walk together.", lang="a")
    synth = timing._ESPEAK.synthesize(
        "Good morning friend Let us walk together", voice="en-us", wpm=175
    )
    assert synth is not None
    pcm, sr, _ = synth
    cues = timing.align_segments(
        [s1, s2],
        pcm,
        sr,
        start_sample=0,
        end_sample=len(pcm) // 2,
        method="espeak_dtw",
    )
    assert [c.display for c in cues] == ["Good", "morning", "friend.", "Let", "us", "walk", "together."]
    assert [c.speaker for c in cues] == ["Mara", "Mara", "Mara", "Eli", "Eli", "Eli", "Eli"]
    assert [c.segment_id for c in cues] == [
        "seg-0001", "seg-0001", "seg-0001",
        "seg-0002", "seg-0002", "seg-0002", "seg-0002",
    ]
    assert cues[2].end_sample <= cues[3].start_sample
    assert all(c.source == "espeak_dtw" for c in cues)


def test_phonotope_pause_mocked_and_envelope_pause_and_proportional(tmp_path: Path) -> None:
    sr = 16000
    pcm = _make_tone_pcm(0.25, sr) + _make_silence_pcm(0.30, sr) + _make_tone_pcm(0.25, sr)
    seg = script.Segment(id="seg-0001", render_key="rk-p", text="alpha beta gamma delta")

    # Mock phonotope executable emitting partition.json.
    fake_bin = tmp_path / "fake-phonotope"
    fake_bin.write_text(
        """#!/usr/bin/env python3
import json, sys
from pathlib import Path
out_dir = Path(sys.argv[sys.argv.index("--out") + 1])
out_dir.mkdir(parents=True, exist_ok=True)
part = {
  "schema": "phonotope-partition/1",
  "partition": [
    {"labels": [{"label": "other", "maximum": 1.0, "mean": 1.0, "pass_id": "energy"}], "span": {"start": 0, "end": 4000}},
    {"labels": [{"label": "silence", "maximum": 1.0, "mean": 1.0, "pass_id": "energy"}], "span": {"start": 4000, "end": 8800}},
    {"labels": [{"label": "other", "maximum": 1.0, "mean": 1.0, "pass_id": "energy"}], "span": {"start": 8800, "end": 12800}},
  ]
}
(out_dir / "partition.json").write_text(json.dumps(part), encoding="utf-8")
print(json.dumps({"status": "ok"}))
""",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    ph_cues = timing.align_segments(
        [seg],
        pcm,
        sr,
        start_sample=0,
        end_sample=len(pcm) // 2,
        method="pause",
        phonotope_exe=str(fake_bin),
    )
    assert len(ph_cues) == 4
    assert all(c.source == "phonotope_pause" and c.estimated for c in ph_cues)
    # First two words fit in [0, 4000), last two in [8800, 12800).
    assert ph_cues[1].end_sample <= 4000
    assert ph_cues[2].start_sample >= 8800

    # Envelope fallback when phonotope is unavailable.
    env_cues = timing.align_segments(
        [seg],
        pcm,
        sr,
        start_sample=0,
        end_sample=len(pcm) // 2,
        method="pause",
        phonotope_exe="",
    )
    assert len(env_cues) == 4
    assert all(c.source == "envelope_pause" and c.estimated for c in env_cues)
    assert env_cues[1].end_sample <= 4400
    assert env_cues[2].start_sample >= 8400

    # Proportional fallback.
    prop_cues = timing.align_segments(
        [seg],
        None,
        sr,
        start_sample=1000,
        end_sample=11000,
        method="proportional",
    )
    assert len(prop_cues) == 4
    assert all(c.source == "proportional" and c.estimated for c in prop_cues)
    assert prop_cues[0].start_sample == 1000
    assert prop_cues[-1].end_sample == 11000


def test_render_key_cache_and_privacy_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_home = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    seg = script.Segment(
        id="seg-0001",
        render_key="sha256:abc123",
        text="Cache me softly.",
        route="fixture:silence",
    )
    pcm = _make_silence_pcm(1.0, 24000)
    take1 = _make_take(tmp_path / "r1", [seg], pcm=pcm, route="fixture:silence")

    res1 = timing.compute_take_timing(take1, cache_enabled=True)
    assert res1["computed_segments"] == 1
    assert res1["cached_segments"] == 0
    assert res1["sources"] == {"fixture": 3}
    assert res1["estimated_count"] == 0
    assert take1.manifest["artifacts"]["timing"] == "timing.jsonl"
    assert (take1.path / "timing.jsonl").is_file()
    assert cache.cache_info()["timing"]["entries"] == 1

    # Second take with same render_key and a different segment_id hits cache!
    seg2 = script.Segment(
        id="seg-0099",
        render_key="sha256:abc123",
        text="Cache me softly.",
        speaker="Alt",
        route="fixture:silence",
    )
    take2 = _make_take(tmp_path / "r2", [seg2], pcm=pcm, route="fixture:silence")
    res2 = timing.compute_take_timing(take2, cache_enabled=True)
    assert res2["cached_segments"] == 1
    assert res2["computed_segments"] == 0
    loaded = timing.read_timing(take2.path / "timing.jsonl")
    assert all(c.segment_id == "seg-0099" and c.speaker == "Alt" for c in loaded)

    # cache_enabled=False bypasses cache.
    take3 = _make_take(tmp_path / "r3", [seg2], pcm=pcm, route="fixture:silence")
    res3 = timing.compute_take_timing(take3, cache_enabled=False)
    assert res3["cached_segments"] == 0
    assert res3["computed_segments"] == 1

    # keep="nothing" never writes timing cache or take artifact.
    seg_priv = script.Segment(
        id="seg-0001",
        render_key="sha256:private",
        text="Secret words.",
        route="fixture:silence",
    )
    take_priv = _make_take(tmp_path / "r4", [seg_priv], pcm=pcm, route="fixture:silence", keep="nothing")
    res_priv = timing.compute_take_timing(take_priv, cache_enabled=True)
    assert res_priv["computed_segments"] == 1
    assert "timing" not in (take_priv.manifest.get("artifacts") or {})
    assert cache.cache_info()["timing"]["entries"] == 1  # unchanged


def test_cli_timing_json_and_recompute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    seg = script.Segment(
        id="seg-0001",
        render_key="sha256:cli01",
        text="One two three.",
        route="fixture:silence",
    )
    take = _make_take(tmp_path, [seg], pcm=_make_silence_pcm(0.9, 24000), route="fixture:silence")
    from copy import deepcopy

    cfg = deepcopy(config.DEFAULTS)
    cfg["library"]["root"] = str(take.root)

    parser = cli.build_parser(tmp_path / "cfg" / "config.toml", cfg)
    args = parser.parse_args(["--root", str(take.root), "timing", take.id, "--method", "auto", "--json"])
    rc = cli.timing_cmd(args, cfg)
    assert rc == 0
    out = capsys.readouterr().out.strip()
    env = json.loads(out)
    assert env["schema"] == "fari.result/1"
    assert env["ok"] is True
    assert env["result"]["schema"] == "fari.timing/1"
    assert env["result"]["word_count"] == 3
    assert env["result"]["sources"] == {"fixture": 3}

    # Second run reuses timing.jsonl directly.
    args2 = parser.parse_args(["--root", str(take.root), "timing", take.id, "--json"])
    rc2 = cli.timing_cmd(args2, cfg)
    assert rc2 == 0
    env2 = json.loads(capsys.readouterr().out.strip())
    assert env2["result"]["reused_file"] is True

    # --recompute --method proportional forces recomputation.
    args3 = parser.parse_args(["--root", str(take.root), "timing", take.id, "--recompute", "--method", "proportional", "--json"])
    rc3 = cli.timing_cmd(args3, cfg)
    assert rc3 == 0
    env3 = json.loads(capsys.readouterr().out.strip())
    assert env3["result"]["reused_file"] is False
    assert env3["result"]["sources"] == {"proportional": 3}
    assert env3["result"]["estimated_count"] == 3


def test_resolve_espeak_voice_multilingual_and_bcp47() -> None:
    assert timing.resolve_espeak_voice("a") == "en-us"
    assert timing.resolve_espeak_voice("b") == "en-gb"
    assert timing.resolve_espeak_voice("e") == "es"
    assert timing.resolve_espeak_voice("f") == "fr-fr"
    assert timing.resolve_espeak_voice("i") == "it"
    assert timing.resolve_espeak_voice("p") == "pt-br"
    assert timing.resolve_espeak_voice("j") == "ja"
    assert timing.resolve_espeak_voice("z") == "cmn"
    assert timing.resolve_espeak_voice("h") == "hi"
    assert timing.resolve_espeak_voice("de") == "de"
    assert timing.resolve_espeak_voice("es_419") == "es-419"
    assert timing.resolve_espeak_voice("") == "en-us"


def test_real_phonotope_pause_if_installed() -> None:
    import shutil

    if not shutil.which("phonotope"):
        pytest.skip("phonotope not installed")
    sr = 16000
    pcm = _make_tone_pcm(0.25, sr) + _make_silence_pcm(0.30, sr) + _make_tone_pcm(0.25, sr)
    seg = script.Segment(id="seg-0001", render_key="rk-real-ph", text="alpha beta gamma delta")
    cues = timing.align_segments(
        [seg], pcm, sr, start_sample=0, end_sample=len(pcm) // 2, method="pause"
    )
    assert len(cues) == 4
    assert all(c.source == "phonotope_pause" and c.estimated for c in cues)
    assert cues[1].end_sample <= 4400
    assert cues[2].start_sample >= 8400


@pytest.mark.skipif(not timing.espeak_available(), reason="libespeak-ng not installed")
def test_compute_take_timing_packed_batch_splits_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    s1 = script.Segment(
        id="seg-0001",
        render_key="sha256:pack1",
        speaker="Mara",
        text="We arrived early.",
        route="openrouter:gemini-3.8-flash-tts",
    )
    s2 = script.Segment(
        id="seg-0002",
        render_key="sha256:pack2",
        speaker="Eli",
        text="The gate was still locked tight.",
        route="openrouter:gemini-3.8-flash-tts",
    )
    synth = timing._ESPEAK.synthesize(
        "We arrived early The gate was still locked tight", voice="en-us", wpm=175
    )
    assert synth is not None
    pcm, sr, _ = synth
    take = _make_take(
        tmp_path,
        [s1, s2],
        pcm=pcm,
        sample_rate=sr,
        route="openrouter:gemini-3.8-flash-tts",
    )
    res = timing.compute_take_timing(take, cache_enabled=True)
    assert res["word_count"] == 9
    assert res["sources"] == {"espeak_dtw": 9}
    assert res["estimated_count"] == 0
    loaded = timing.read_timing(take.path / "timing.jsonl")
    assert [c.segment_id for c in loaded] == [
        "seg-0001", "seg-0001", "seg-0001",
        "seg-0002", "seg-0002", "seg-0002", "seg-0002", "seg-0002", "seg-0002",
    ]
    assert loaded[2].end_sample <= loaded[3].start_sample
    assert loaded[3].source_span == (0, 3)
