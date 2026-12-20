"""Tests for Slice 3 export mastering: loudness, sample rate, bit depth, and trim/pad/fade."""

from __future__ import annotations

import copy
import json
import math
import struct
import subprocess
import sys
import threading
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
    errors,
    export as export_mod,
    library,
    pipeline,
    prep,
    protocol,
    script,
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
    route: str = "fixture:mastering-test",
    *,
    sample_rate: int = 24000,
    capabilities: tuple[str, ...] = ("style",),
    voices: tuple[str, ...] = ("Kore", "Puck"),
) -> catalog.RouteSpec:
    return catalog.RouteSpec(
        route=route,
        adapter="fixture",
        provider="fixture",
        model="fixture-master-1",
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


class _PcmFixtureAdapter:
    """Deterministic fixture adapter returning caller-supplied PCM chunks in order."""

    def __init__(self, spec: catalog.RouteSpec, chunks: list[bytes]) -> None:
        self.spec = spec
        self.route = spec.route
        self.sample_rate = spec.sample_rate
        self.voice = spec.default_voice or "Kore"
        self.source = "fixture"
        self.use_daemon = False
        self.on_retry = None
        self.last_cost_usd: float | None = 0.0
        self._chunks = list(chunks)
        self._lock = threading.Lock()
        self._idx = 0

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
        with self._lock:
            pcm = self._chunks[self._idx]
            self._idx += 1

        def _gen():
            yield pcm

        yield _gen()


def _speech_like_pcm(
    sample_rate: int,
    duration_s: float,
    *,
    amplitude: float = 0.12,
    f0: float = 220.0,
) -> bytes:
    count = int(round(sample_rate * duration_s))
    samples: list[int] = []
    for i in range(count):
        t = i / sample_rate
        env = 0.35 + 0.65 * max(0.0, math.sin(2.0 * math.pi * 3.0 * t)) ** 2
        sig = amplitude * env * (
            0.6 * math.sin(2.0 * math.pi * f0 * t)
            + 0.3 * math.sin(2.0 * math.pi * (2.0 * f0) * t)
            + 0.2 * math.sin(2.0 * math.pi * (3.0 * f0) * t)
        )
        samples.append(max(-32768, min(32767, int(round(sig * 32767.0)))))
    return struct.pack(f"<{len(samples)}h", *samples)


def _tone_pcm(sample_rate: int, duration_s: float, *, amplitude: float, freq: float = 330.0) -> bytes:
    count = int(round(sample_rate * duration_s))
    samples = [
        max(-32768, min(32767, int(round(amplitude * 32767.0 * math.sin(2.0 * math.pi * freq * i / sample_rate)))))
        for i in range(count)
    ]
    return struct.pack(f"<{len(samples)}h", *samples)


def _seed_take_with_chunks(
    monkeypatch,
    tmp_path: Path,
    chunks: list[bytes],
    *,
    speakers: list[str] | None = None,
    sample_rate: int = 24000,
    keep: str = "everything",
    lossless: bool = True,
) -> tuple[Path, library.Take]:
    proj = tmp_path / "proj"
    if not (proj / library.MARKER).exists():
        library.init_root(proj, lossless=lossless)

    speaker_list = speakers if speakers is not None else ["narrator"] * len(chunks)
    assert len(speaker_list) == len(chunks)

    spec = _make_fixture_spec(sample_rate=sample_rate)
    route_cat = {**catalog.load_catalog(), spec.route: spec}
    adapter = _PcmFixtureAdapter(spec, chunks)

    monkeypatch.setattr(catalog, "load_catalog", lambda *a, **k: route_cat)
    monkeypatch.setattr(adapters, "resolve", lambda cfg, **kw: adapter)

    cast_members = [script.CastMember(name="narrator", is_narrator=True)]
    seen = {"narrator"}
    for name in speaker_list:
        if name not in seen:
            seen.add(name)
            cast_members.append(script.CastMember(name=name, voice_hint="clear"))

    brief = script.DocumentBrief(
        kind="fiction",
        register="narrative",
        narrator="narrator",
        cast=cast_members,
    )
    segments = tuple(
        prep.PreparedSegment(
            speaker=name,
            delivery="",
            kind="prose" if name == "narrator" else "dialogue",
            text=f"Line number {i + 1} spoken by {name}.",
            cues=(),
        )
        for i, name in enumerate(speaker_list)
    )

    def _fake_prepare(text: str, *args: Any, **kwargs: Any) -> prep.Preparation:
        return prep.Preparation(
            text="\n\n".join(s.text for s in segments),
            title="Mastering Test Take",
            requested_backend="openrouter",
            applied_backend="openrouter",
            accepted=True,
            model="fake/model",
            segments=segments,
            brief=brief,
        )

    monkeypatch.setattr(prep, "prepare", _fake_prepare)
    monkeypatch.setattr(prep, "available", lambda backend, *a, **k: True)
    monkeypatch.setattr(
        prep,
        "resolve_prep_targets",
        lambda cfg: (
            prep.PrepTarget(
                backend="openrouter",
                model="fake/model",
                effort="lowest",
                entry_id="openrouter:fake/model",
            ),
            None,
            "",
        ),
    )
    monkeypatch.setattr(pipeline, "_check_prep_policies", lambda *a, **k: {})
    monkeypatch.setattr(prep, "prep_config_errors", lambda cfg: [])

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "speakers"
    cfg["speech"]["wait"] = False
    cfg["prep"]["enabled"] = True
    cfg["prep"]["max_in_flight"] = 1
    cfg["library"]["keep"] = keep

    res = pipeline.speak(
        "Mastering Test Take",
        cfg,
        source="inline",
        play=False,
        root=str(proj),
        route_catalog=route_cat,
    )
    assert res.take_id is not None
    take = library.find_take_for_ref(proj, res.take_id)
    return proj, take


def _ffprobe_stream(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_fmt,bits_per_raw_sample,sample_rate,channels,duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    return data["streams"][0]


def _measure_file_loudness(path: Path) -> dict[str, float]:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "info",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "loudnorm=I=-16.0:TP=-1.0:LRA=11.0:print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    text = proc.stderr
    end_idx = text.rfind("}")
    start_idx = text.rfind("{", 0, end_idx + 1)
    raw = json.loads(text[start_idx : end_idx + 1])
    return {
        "input_i": float(raw["input_i"]),
        "input_tp": float(raw["input_tp"]),
    }


def _decode_s32(path: Path, sample_rate: int) -> list[int]:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "s32le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return list(struct.unpack(f"<{len(proc.stdout) // 4}i", proc.stdout))


# ---------------------------------------------------------------------------
# 1. Option parsing and validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected_lufs", "expected_tp", "expected_preset"),
    [
        ("streaming", -14.0, -1.0, "streaming"),
        ("VIDEO", -14.0, -1.0, "video"),
        ("Podcast", -16.0, -1.0, "podcast"),
        ("broadcast", -23.0, -1.0, "broadcast"),
        ("  streaming  ", -14.0, -1.0, "streaming"),
        ("-14", -14.0, -1.0, None),
        ("-16.5", -16.5, -1.0, None),
        (-20, -20.0, -1.0, None),
        (-12.25, -12.25, -1.0, None),
    ],
)
def test_parse_loudness_presets_and_numeric(raw, expected_lufs, expected_tp, expected_preset):
    spec = export_mod.parse_loudness(raw)
    assert spec is not None
    assert spec.target_lufs == expected_lufs
    assert spec.true_peak_dbtp == expected_tp
    assert spec.preset == expected_preset


def test_parse_loudness_none_and_true_peak_override():
    assert export_mod.parse_loudness(None) is None
    spec = export_mod.parse_loudness("podcast", true_peak=-2.5)
    assert spec is not None
    assert spec.target_lufs == -16.0
    assert spec.true_peak_dbtp == -2.5
    assert spec.preset == "podcast"


@pytest.mark.parametrize(
    "bad_value",
    ["", "   ", "loud", "-40", "-4.9", "-inf", "inf", "nan", True, False, [], -100.0, 0.0],
)
def test_parse_loudness_rejects_invalid_values(bad_value):
    with pytest.raises(errors.FariError) as exc:
        export_mod.parse_loudness(bad_value)
    assert exc.value.code == errors.INVALID_REQUEST


@pytest.mark.parametrize("bad_tp", [-6.1, 0.1, float("nan"), float("inf"), True])
def test_validate_true_peak_rejects_invalid_values(bad_tp):
    with pytest.raises(errors.FariError) as exc:
        export_mod.validate_true_peak(bad_tp)
    assert exc.value.code == errors.INVALID_REQUEST


def test_validate_sample_rate_and_bit_depth():
    assert export_mod.validate_sample_rate(48000, "wav") == 48000
    assert export_mod.validate_sample_rate(44100, "flac") == 44100
    for rate in (8000, 12000, 16000, 24000, 48000):
        assert export_mod.validate_sample_rate(rate, "opus") == rate
    for bad_rate in (0, -16000, 400000, True, "48000"):
        with pytest.raises(errors.FariError) as exc:
            export_mod.validate_sample_rate(bad_rate, "wav")  # type: ignore[arg-type]
        assert exc.value.code == errors.INVALID_REQUEST
    with pytest.raises(errors.FariError) as exc:
        export_mod.validate_sample_rate(44100, "opus")
    assert exc.value.code == errors.INVALID_REQUEST

    assert export_mod.validate_bit_depth(None, "wav") == 16
    assert export_mod.validate_bit_depth(None, "flac") == 16
    assert export_mod.validate_bit_depth(None, "opus") is None
    assert export_mod.validate_bit_depth(16, "wav") == 16
    assert export_mod.validate_bit_depth(24, "flac") == 24
    for bad_depth in (8, 32, 0, True):
        with pytest.raises(errors.FariError) as exc:
            export_mod.validate_bit_depth(bad_depth, "wav")
        assert exc.value.code == errors.INVALID_REQUEST
    for opus_depth in (16, 24):
        with pytest.raises(errors.FariError) as exc:
            export_mod.validate_bit_depth(opus_depth, "opus")
        assert exc.value.code == errors.INVALID_REQUEST


# ---------------------------------------------------------------------------
# 2. Sample rate (48 kHz) and bit depth (16/24) for WAV, FLAC, and Opus
# ---------------------------------------------------------------------------


def test_export_48khz_and_24bit_wav_and_flac_and_opus_rejection(monkeypatch, tmp_path, capsys):
    pcm = _speech_like_pcm(24000, 1.5, amplitude=0.15)
    proj, take = _seed_take_with_chunks(monkeypatch, tmp_path, [pcm])

    # Default export leaves mastering off and keeps native 24 kHz / 16-bit.
    default_wav = tmp_path / "default.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take.id, "--format", "wav", "--out", str(default_wav), "--json"],
    )
    assert code == 0, err
    res_def = json.loads(out)["result"]
    assert res_def["mastering"] == {
        "sample_rate": 24000,
        "bit_depth": 16,
        "loudness_target_lufs": None,
        "true_peak_dbtp": None,
        "measured_input_lufs": None,
        "measured_input_tp": None,
        "applied": False,
        "reason": None,
        "applied_gain_db": 0.0,
        "trim_silence": False,
        "pad_ms": 0.0,
        "fade_ms": 0.0,
        "trimmed_head_samples": 0,
        "trimmed_tail_samples": 0,
    }
    with wave.open(str(default_wav), "rb") as w:
        assert w.getframerate() == 24000
        assert w.getsampwidth() == 2

    # 48 kHz / 24-bit WAV verified with wave.
    wav48 = tmp_path / "out-48k-24b.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--sample-rate", "48000", "--bit-depth", "24",
            "--out", str(wav48), "--json",
        ],
    )
    assert code == 0, err
    res_w48 = json.loads(out)["result"]
    assert res_w48["mastering"]["sample_rate"] == 48000
    assert res_w48["mastering"]["bit_depth"] == 24
    with wave.open(str(wav48), "rb") as w:
        assert w.getframerate() == 48000
        assert w.getsampwidth() == 3
        assert w.getnframes() == len(pcm)

    # 48 kHz / 24-bit FLAC verified with ffprobe.
    flac48 = tmp_path / "out-48k-24b.flac"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "flac", "--sample-rate", "48000", "--bit-depth", "24",
            "--out", str(flac48), "--json",
        ],
    )
    assert code == 0, err
    res_f48 = json.loads(out)["result"]
    assert res_f48["mastering"]["sample_rate"] == 48000
    assert res_f48["mastering"]["bit_depth"] == 24
    probe = _ffprobe_stream(flac48)
    assert probe["codec_name"] == "flac"
    assert int(probe["sample_rate"]) == 48000
    assert int(probe["bits_per_raw_sample"]) == 24

    # 24-bit WAV at native sample rate (no resampling) uses pure-Python packing cleanly.
    wav24_nat = tmp_path / "out-24k-24b.wav"
    res_nat = export_mod.export_take(take, fmt="wav", out=wav24_nat, bit_depth=24)
    assert res_nat["mastering"]["sample_rate"] == 24000
    assert res_nat["mastering"]["bit_depth"] == 24
    with wave.open(str(wav24_nat), "rb") as w:
        assert w.getframerate() == 24000
        assert w.getsampwidth() == 3
        assert w.getnframes() == len(pcm) // 2

    # 24-bit Opus rejected cleanly with invalid_request (exit 2).
    bad_opus = tmp_path / "bad.opus"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "opus", "--bit-depth", "24",
            "--out", str(bad_opus), "--json",
        ],
    )
    assert code == 2
    env = json.loads(out)
    assert env["ok"] is False
    assert env["error"]["code"] == "invalid_request"
    assert not bad_opus.exists()

    # Non-Opus sample rate rejected cleanly with invalid_request (exit 2).
    bad_rate_opus = tmp_path / "bad-rate.opus"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "opus", "--sample-rate", "44100",
            "--out", str(bad_rate_opus), "--json",
        ],
    )
    assert code == 2
    assert json.loads(out)["error"]["code"] == "invalid_request"
    assert not bad_rate_opus.exists()


# ---------------------------------------------------------------------------
# 3. Loudness normalization, true-peak limiting, and silent audio handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arg", "target_lufs"),
    [
        ("streaming", -14.0),
        ("podcast", -16.0),
        ("broadcast", -23.0),
        ("-18.5", -18.5),
    ],
)
def test_real_ffmpeg_loudness_normalization_hits_target_and_respects_peak(
    monkeypatch, tmp_path, capsys, arg, target_lufs
):
    pcm = _speech_like_pcm(24000, 3.0, amplitude=0.08)
    proj, take = _seed_take_with_chunks(monkeypatch, tmp_path, [pcm])

    out_wav = tmp_path / f"norm-{arg}.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--loudness", arg, "--true-peak", "-1.0",
            "--sample-rate", "48000", "--bit-depth", "24",
            "--out", str(out_wav), "--json",
        ],
    )
    assert code == 0, err
    m = json.loads(out)["result"]["mastering"]
    assert m["loudness_target_lufs"] == target_lufs
    assert m["true_peak_dbtp"] == -1.0
    assert m["applied"] is True
    assert m["reason"] is None
    assert m["measured_input_lufs"] is not None
    assert m["measured_input_tp"] is not None
    assert abs(m["applied_gain_db"] - (target_lufs - m["measured_input_lufs"])) < 0.05

    measured = _measure_file_loudness(out_wav)
    assert abs(measured["input_i"] - target_lufs) <= 0.5
    assert measured["input_tp"] <= -1.0


def test_loudness_true_peak_ceiling_holds_on_high_crest_transient(monkeypatch, tmp_path):
    sr = 24000
    base = list(struct.unpack(f"<{sr * 2}h", _tone_pcm(sr, 2.0, amplitude=0.05, freq=300.0)))
    spike_len = sr // 20
    for i in range(sr // 2, sr // 2 + spike_len):
        base[i] = int(0.90 * 32767.0 * math.sin(2.0 * math.pi * 1000.0 * i / sr))
    pcm = struct.pack(f"<{len(base)}h", *base)

    proj, take = _seed_take_with_chunks(monkeypatch, tmp_path, [pcm])
    out_flac = tmp_path / "crest.flac"
    res = export_mod.export_take(
        take,
        fmt="flac",
        out=out_flac,
        loudness="streaming",
        true_peak=-1.5,
        bit_depth=24,
    )
    assert res["mastering"]["applied"] is True
    measured = _measure_file_loudness(out_flac)
    assert measured["input_tp"] <= -1.5


def test_loudness_skips_all_zero_and_near_silent_audio(monkeypatch, tmp_path, capsys):
    sr = 24000
    zeros = b"\x00" * (sr * 2 * protocol.SAMPLE_WIDTH)
    tiny_noise = struct.pack(f"<{sr * 2}h", *([1 if i % 2 == 0 else -1 for i in range(sr * 2)]))

    for label, pcm in [("zeros", zeros), ("noise", tiny_noise)]:
        cache.clear_cache(audio=True, prep=False)
        proj, take = _seed_take_with_chunks(monkeypatch, tmp_path / label, [pcm])
        out_wav = tmp_path / f"{label}.wav"
        code, out, err = _run_cli(
            monkeypatch,
            capsys,
            [
                "--root", str(proj), "export", take.id,
                "--format", "wav", "--loudness", "podcast",
                "--out", str(out_wav), "--json",
            ],
        )
        assert code == 0, err
        m = json.loads(out)["result"]["mastering"]
        assert m["loudness_target_lufs"] == -16.0
        assert m["applied"] is False
        assert m["reason"] == "silent"
        assert m["applied_gain_db"] == 0.0
        assert m["measured_input_lufs"] is None
        with wave.open(str(out_wav), "rb") as w:
            assert w.readframes(w.getnframes()) == pcm


def test_measure_loudness_skips_below_silence_floor(monkeypatch):
    def _fake_run(*_args, **_kwargs):
        payload = json.dumps(
            {
                "input_i": "-72.50",
                "input_tp": "-60.00",
                "input_lra": "0.00",
                "input_thresh": "-70.00",
                "target_offset": "0.00",
            }
        )
        return subprocess.CompletedProcess([], 0, stdout=b"", stderr=payload.encode("utf-8"))

    monkeypatch.setattr(subprocess, "run", _fake_run)
    spec = export_mod.parse_loudness("podcast")
    assert spec is not None
    meas = export_mod.measure_loudness(b"\x01\x00" * 1000, 24000, spec)
    assert meas.silent is True
    assert meas.gain_db == 0.0
    assert meas.input_i == -72.5
    assert meas.input_tp == -60.0


def test_opus_fallback_with_loudness_reencodes_instead_of_byte_copy(monkeypatch, tmp_path):
    pcm = _speech_like_pcm(24000, 2.5, amplitude=0.06)
    proj, take = _seed_take_with_chunks(monkeypatch, tmp_path, [pcm], lossless=False)
    assert take.audio is not None and take.audio.name == "audio.opus"
    orig_opus_bytes = take.audio.read_bytes()
    cache.clear_cache(audio=True, prep=False)

    out_opus = tmp_path / "norm.opus"
    res = export_mod.export_take(take, fmt="opus", out=out_opus, loudness="podcast")
    assert res["source"] == "take-audio"
    assert res["mastering"]["applied"] is True
    assert res["mastering"]["bit_depth"] is None
    assert out_opus.read_bytes() != orig_opus_bytes
    assert out_opus.read_bytes()[:4] == b"OggS"
    measured = _measure_file_loudness(out_opus)
    assert abs(measured["input_i"] - (-16.0)) <= 1.0


# ---------------------------------------------------------------------------
# 4. Programme-wide stems loudness preserves relative dynamics and alignment
# ---------------------------------------------------------------------------


def test_stems_loudness_preserves_speaker_balance_and_alignment(monkeypatch, tmp_path, capsys):
    sr = 24000
    loud_a = _tone_pcm(sr, 2.0, amplitude=0.35, freq=300.0)
    quiet_b = _tone_pcm(sr, 2.0, amplitude=0.05, freq=420.0)
    proj, take = _seed_take_with_chunks(
        monkeypatch,
        tmp_path,
        [loud_a, quiet_b],
        speakers=["Alice", "Bob"],
        sample_rate=sr,
    )

    # Measure original baseline stems without loudness.
    base_wav = tmp_path / "base.wav"
    res_base = export_mod.export_take(take, fmt="wav", out=base_wav, stems=True)
    base_dir = Path(res_base["stems"]["directory"])
    base_a = _measure_file_loudness(base_dir / "alice.wav")["input_i"]
    base_b = _measure_file_loudness(base_dir / "bob.wav")["input_i"]
    orig_diff_db = base_a - base_b
    assert orig_diff_db == pytest.approx(20.0 * math.log10(0.35 / 0.05), abs=0.5)

    # Export with --stems --loudness -16.
    norm_wav = tmp_path / "norm.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--stems", "--loudness", "-16",
            "--bit-depth", "24", "--out", str(norm_wav), "--json",
        ],
    )
    assert code == 0, err
    res = json.loads(out)["result"]
    m = res["mastering"]
    assert m["applied"] is True
    assert m["loudness_target_lufs"] == -16.0

    stems_dir = Path(res["stems"]["directory"])
    stems_doc = json.loads((stems_dir / "stems.json").read_text(encoding="utf-8"))
    assert stems_doc["mastering"] == m

    master_meas = _measure_file_loudness(norm_wav)
    norm_a = _measure_file_loudness(stems_dir / "alice.wav")["input_i"]
    norm_b = _measure_file_loudness(stems_dir / "bob.wav")["input_i"]
    assert abs(master_meas["input_i"] - (-16.0)) <= 0.5
    assert (norm_a - norm_b) == pytest.approx(orig_diff_db, abs=0.4)
    assert (norm_b - base_b) == pytest.approx(m["applied_gain_db"], abs=0.4)

    # All stems and master have identical duration and sum cleanly.
    master_samples = _decode_s32(norm_wav, sr)
    alice_samples = _decode_s32(stems_dir / "alice.wav", sr)
    bob_samples = _decode_s32(stems_dir / "bob.wav", sr)
    assert len(master_samples) == len(alice_samples) == len(bob_samples) == stems_doc["total_samples"]
    max_err = max(
        abs(master_samples[i] - (alice_samples[i] + bob_samples[i]))
        for i in range(len(master_samples))
    )
    assert max_err / (2**31) < 1e-4


# ---------------------------------------------------------------------------
# 5. Trim / pad / micro-fade helpers and stem alignment
# ---------------------------------------------------------------------------


def test_trim_helpers_bounds_clamping_fade_and_all_silent():
    sr = 1000
    head_sil = b"\x00\x00" * 200
    active = _tone_pcm(sr, 0.3, amplitude=0.25, freq=100.0)  # 300 samples
    tail_sil = b"\x00\x00" * 250
    pcm = head_sil + active + tail_sil
    total = 200 + 300 + 250

    bounds = export_mod.find_trim_bounds(pcm, sr, pad_ms=50.0)
    assert not bounds.all_silent
    assert bounds.total_samples == total
    # First non-zero sample in active sine wave is index 1 (sin(0)==0), last is 299.
    assert bounds.start_sample == 201 - 50
    assert bounds.end_sample == 200 + 299 + 1 + 50
    assert bounds.trimmed_head_samples == bounds.start_sample
    assert bounds.trimmed_tail_samples == total - bounds.end_sample

    # Padding larger than available silence clamps cleanly to [0, total].
    clamped = export_mod.find_trim_bounds(pcm, sr, pad_ms=1000.0)
    assert clamped.start_sample == 0
    assert clamped.end_sample == total
    assert clamped.trimmed_head_samples == 0
    assert clamped.trimmed_tail_samples == 0

    # Micro-fade produces zero endpoints and avoids discontinuity.
    trimmed, _ = export_mod.trim_pcm(pcm, sr, bounds=bounds, fade_ms=10.0)
    out_samples = struct.unpack(f"<{len(trimmed) // 2}h", trimmed)
    assert out_samples[0] == 0
    assert out_samples[-1] == 0

    # Fade on a short clip clamps safely when 2 * fade_len > sample count.
    tiny = _tone_pcm(sr, 0.01, amplitude=0.5, freq=100.0)  # 10 samples
    faded_tiny = export_mod.apply_fade_pcm(tiny, sr, fade_ms=50.0)
    tiny_samples = struct.unpack(f"<{len(faded_tiny) // 2}h", faded_tiny)
    assert len(tiny_samples) == 10
    assert tiny_samples[0] == 0
    assert tiny_samples[-1] == 0

    # All-silent input stays intact.
    silence = b"\x00\x00" * 100
    sil_out, sil_bounds = export_mod.trim_pcm(silence, sr, pad_ms=10.0, fade_ms=5.0)
    assert sil_bounds.all_silent is True
    assert sil_bounds.trimmed_head_samples == 0
    assert sil_bounds.trimmed_tail_samples == 0
    assert sil_out == silence


def test_export_trim_silence_reports_output_rate_samples_and_keeps_stems_aligned(
    monkeypatch, tmp_path, capsys
):
    sr = 24000
    lead_sil = b"\x00\x00" * 4800  # 200 ms
    trail_sil = b"\x00\x00" * 7200  # 300 ms
    # Use constant non-zero plateau at boundaries so trimmed head/tail fade is directly observable.
    seg_a = struct.pack(f"<{12000}h", *([6000] * 12000))
    seg_b = struct.pack(f"<{12000}h", *([4000] * 12000))
    proj, take = _seed_take_with_chunks(
        monkeypatch,
        tmp_path,
        [lead_sil + seg_a, seg_b + trail_sil],
        speakers=["Alice", "Bob"],
        sample_rate=sr,
    )

    out_wav = tmp_path / "trimmed-48k.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--stems",
            "--trim-silence", "--pad-ms", "25", "--fade-ms", "5",
            "--sample-rate", "48000",
            "--out", str(out_wav), "--json",
        ],
    )
    assert code == 0, err
    res = json.loads(out)["result"]
    m = res["mastering"]
    assert m["trim_silence"] is True
    assert m["pad_ms"] == 25.0
    assert m["fade_ms"] == 5.0
    assert m["sample_rate"] == 48000
    # 25 ms at 24 kHz is 600 samples -> head trimmed = 4200 (8400 @ 48 kHz), tail trimmed = 6600 (13200 @ 48 kHz).
    assert m["trimmed_head_samples"] == 8400
    assert m["trimmed_tail_samples"] == 13200

    # Verify native-rate trim with default fade_ms (5.0) directly shows raised-cosine zero endpoints.
    nat_wav = tmp_path / "trimmed-24k.wav"
    res_nat = export_mod.export_take(
        take,
        fmt="wav",
        out=nat_wav,
        stems=True,
        trim_silence=True,
        pad_ms=0.0,
    )
    assert res_nat["mastering"]["fade_ms"] == export_mod.DEFAULT_TRIM_FADE_MS
    assert res_nat["mastering"]["trimmed_head_samples"] == 4800
    assert res_nat["mastering"]["trimmed_tail_samples"] == 7200
    with wave.open(str(nat_wav), "rb") as w:
        nat_samples = struct.unpack(f"<{w.getnframes()}h", w.readframes(w.getnframes()))
    assert nat_samples[0] == 0
    assert nat_samples[-1] == 0
    # Smooth onset ramp across 5 ms (120 samples).
    assert 0 < nat_samples[60] < nat_samples[119]

    # Verify stems stayed identical duration and match trimmed master at 48 kHz.
    stems_dir = Path(res["stems"]["directory"])
    stems_doc = json.loads((stems_dir / "stems.json").read_text(encoding="utf-8"))
    assert stems_doc["sample_rate"] == 48000
    assert stems_doc["mastering"] == m
    with wave.open(str(out_wav), "rb") as wm:
        master_frames = wm.getnframes()
    assert master_frames == stems_doc["total_samples"]
    for sp in stems_doc["speakers"]:
        with wave.open(str(stems_dir / sp["file"]), "rb") as ws:
            assert ws.getframerate() == 48000
            assert ws.getnframes() == master_frames
