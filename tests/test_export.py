"""Tests for L8 exports: manifest batch records, lossless/fallback export, and stems."""

from __future__ import annotations

import copy
import json
import os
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
    export as export_mod,
    library,
    pipeline,
    prep,
    protocol,
    script,
)
from fari.adapters.contract import CancelToken


# ---------------------------------------------------------------------------
# Helpers & fakes
# ---------------------------------------------------------------------------


def _run_cli(monkeypatch, capsys, argv: list[str]) -> tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", ["fari", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    captured = capsys.readouterr()
    code = exc.value.code if isinstance(exc.value.code, int) else 0
    return code, captured.out, captured.err


def _make_fixture_spec(
    route: str = "fixture:export-test",
    *,
    sample_rate: int = 24000,
    capabilities: tuple[str, ...] = ("style",),
    voices: tuple[str, ...] = ("Kore", "Puck", "Charon"),
    max_chars: int = 4000,
) -> catalog.RouteSpec:
    return catalog.RouteSpec(
        route=route,
        adapter="fixture",
        provider="fixture",
        model="fixture-export-1",
        sample_rate=sample_rate,
        max_chars=max_chars,
        chunk_chars=1200,
        first_chunk_chars=300,
        chars_per_second=15.0,
        price_unit="none",
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="zero",
            observed_on=date(2026, 12, 18),
        ),
        default_voice=voices[0],
        voices=voices,
        capabilities=capabilities,
    )


class _DeterministicFixtureAdapter:
    """Fixture adapter emitting distinct, non-silent deterministic PCM per batch."""

    def __init__(
        self,
        spec: catalog.RouteSpec,
        *,
        fail_on_call: int | None = None,
        partial_before_fail: bool = False,
        samples_per_batch: int = 4800,
    ) -> None:
        self.spec = spec
        self.route = spec.route
        self.sample_rate = spec.sample_rate
        self.voice = spec.default_voice or "Kore"
        self.source = "fixture"
        self.use_daemon = False
        self.on_retry = None
        self.last_cost_usd: float | None = 0.0
        self.fail_on_call = fail_on_call
        self.partial_before_fail = partial_before_fail
        self.samples_per_batch = samples_per_batch
        self._lock = threading.Lock()
        self.requests: list[adapters.SynthesisRequest] = []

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
            call_num = len(self.requests) + 1
            self.requests.append(request)

        def _gen():
            amp = 400 + (call_num * 317) % 900
            samples = [
                int(amp * ((i % 19) - 9) / 9)
                for i in range(self.samples_per_batch)
            ]
            pcm = struct.pack(f"<{len(samples)}h", *samples)
            if self.fail_on_call is not None and call_num == self.fail_on_call:
                if self.partial_before_fail:
                    yield pcm[: len(pcm) // 2]
                raise protocol.SynthesisError(f"synthetic failure on call {call_num}")
            yield pcm

        yield _gen()


def _read_wav_pcm(path: Path) -> tuple[int, bytes]:
    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == protocol.SAMPLE_WIDTH
        return wav.getframerate(), wav.readframes(wav.getnframes())


def _decode_with_ffmpeg(path: Path, sample_rate: int = 24000) -> bytes:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "s16le",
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
    return proc.stdout


def _seed_two_speaker_take(
    monkeypatch,
    tmp_path: Path,
    *,
    packed: bool = False,
    keep: str = "everything",
    clip: str = "",
    title_source: str = "Chapter One: The Midnight Harbor",
    fail_on_call: int | None = None,
    partial_before_fail: bool = False,
    samples_per_batch: int = 4800,
    lossless: bool = True,
) -> tuple[Path, library.Take, _DeterministicFixtureAdapter, dict[str, catalog.RouteSpec]]:
    proj = tmp_path / "proj"
    if not (proj / library.MARKER).exists():
        library.init_root(proj, lossless=lossless)

    caps = ("style", "multi_speaker_2") if packed else ("style",)
    route_name = "fixture:export-packed" if packed else "fixture:export-unpacked"
    spec = _make_fixture_spec(route=route_name, capabilities=caps)
    route_cat = {**catalog.load_catalog(), spec.route: spec}
    adapter = _DeterministicFixtureAdapter(
        spec,
        fail_on_call=fail_on_call,
        partial_before_fail=partial_before_fail,
        samples_per_batch=samples_per_batch,
    )

    monkeypatch.setattr(catalog, "load_catalog", lambda *a, **k: route_cat)
    monkeypatch.setattr(adapters, "resolve", lambda cfg, **kw: adapter)

    brief = script.DocumentBrief(
        kind="fiction",
        register="narrative",
        narrator="narrator",
        cast=[
            script.CastMember(name="narrator", is_narrator=True),
            script.CastMember(name="Alice", voice_hint="female, clear"),
        ],
    )
    segments_tuple = (
        prep.PreparedSegment(
            speaker="narrator",
            delivery="",
            kind="prose",
            text="The harbor bells rang out across the fog.",
            cues=(),
        ),
        prep.PreparedSegment(
            speaker="Alice",
            delivery="quietly",
            kind="dialogue",
            text="Did you hear the ferry come in?",
            cues=(),
        ),
        prep.PreparedSegment(
            speaker="narrator",
            delivery="",
            kind="prose",
            text="Nobody answered from the stone pier.",
            cues=(),
        ),
        prep.PreparedSegment(
            speaker="Alice",
            delivery="firmly",
            kind="dialogue",
            text="Then we leave before sunrise.",
            cues=(),
        ),
    )

    def _fake_prepare(text: str, *args: Any, **kwargs: Any) -> prep.Preparation:
        return prep.Preparation(
            text="\n\n".join(s.text for s in segments_tuple),
            title=title_source,
            requested_backend="openrouter",
            applied_backend="openrouter",
            accepted=True,
            model="fake/model",
            segments=segments_tuple,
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
    cfg["speech"]["clip"] = clip
    cfg["speech"]["wait"] = False
    cfg["prep"]["enabled"] = True
    cfg["prep"]["max_in_flight"] = 1
    cfg["library"]["keep"] = keep

    if fail_on_call is not None:
        with pytest.raises(protocol.SynthesisError):
            pipeline.speak(
                title_source,
                cfg,
                source="inline",
                play=False,
                root=str(proj),
                route_catalog=route_cat,
            )
        take = library.latest_take(proj)
        assert take is not None
        return proj, take, adapter, route_cat

    res = pipeline.speak(
        title_source,
        cfg,
        source="inline",
        play=False,
        root=str(proj),
        route_catalog=route_cat,
    )
    assert res.take_id is not None
    take = library.find_take_for_ref(proj, res.take_id)
    return proj, take, adapter, route_cat


# ---------------------------------------------------------------------------
# 1. Batch records & lossless exports (WAV, FLAC, Opus)
# ---------------------------------------------------------------------------


def test_lossless_export_wav_flac_opus_and_batch_manifest(monkeypatch, tmp_path, capsys):
    proj, take, _, route_cat = _seed_two_speaker_take(monkeypatch, tmp_path, packed=False)

    # Verify manifest recorded batches in emit order with complete=True.
    batches = take.manifest["batches"]
    assert len(batches) == 4
    cursor = 0
    expected_pcm_parts: list[bytes] = []
    for batch in batches:
        assert batch["complete"] is True
        assert batch["cached"] is False
        gap = batch["start_sample"] - cursor
        if cursor:
            assert gap == pytest.approx(10800, abs=10)
        else:
            assert gap == 0
        expected_pcm_parts.append(bytes(gap * 2))
        assert batch["end_sample"] > batch["start_sample"]
        assert len(batch["segment_ids"]) == 1
        cached_pcm = cache.get_audio(batch["cache_key"], 24000)
        assert cached_pcm is not None
        expected_pcm_parts.append(cached_pcm)
        cursor = batch["end_sample"]
    expected_pcm = b"".join(expected_pcm_parts)

    # Also verify script render records batches with cached=True on cache hits.
    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = take.route
    cfg["speech"]["expression"] = "speakers"
    cfg["library"]["keep"] = "everything"
    assert take.script_id is not None
    rerender = pipeline.render_script(
        take.reading,
        take.script_id,
        cfg,
        play=False,
        route_catalog=route_cat,
    )
    assert rerender.take_id is not None
    rerender_take = library.find_take_for_ref(proj, rerender.take_id)
    assert len(rerender_take.manifest["batches"]) == 4
    assert all(b["cached"] is True and b["complete"] is True for b in rerender_take.manifest["batches"])

    # Export to WAV: lossless-cache and byte-identical PCM to concatenated cache WAVs.
    wav_out = tmp_path / "exports" / "out.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take.id, "--format", "wav", "--out", str(wav_out), "--json"],
    )
    assert code == 0, err
    env_wav = json.loads(out)
    assert env_wav["schema"] == "fari.result/1"
    assert env_wav["ok"] is True
    res_wav = env_wav["result"]
    assert res_wav["take_id"] == take.id
    assert res_wav["reading_id"] == take.reading_id
    assert res_wav["format"] == "wav"
    assert res_wav["path"] == str(wav_out)
    assert res_wav["source"] == "lossless-cache"
    assert res_wav["notices"] == []
    assert res_wav["bytes"] == wav_out.stat().st_size
    assert res_wav["seconds"] == round(len(expected_pcm) / (2 * 24000), 3)
    assert "stems" not in res_wav

    sr, wav_pcm = _read_wav_pcm(wav_out)
    assert sr == 24000
    assert wav_pcm == expected_pcm

    # Export to FLAC (default format): lossless-cache and decodes to identical PCM samples.
    flac_out = tmp_path / "exports" / "out.flac"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take.id, "--out", str(flac_out), "--json"],
    )
    assert code == 0, err
    env_flac = json.loads(out)
    assert env_flac["ok"] is True
    res_flac = env_flac["result"]
    assert res_flac["format"] == "flac"
    assert res_flac["source"] == "lossless-cache"
    assert res_flac["notices"] == []
    assert _decode_with_ffmpeg(flac_out, 24000) == expected_pcm

    # Export to Opus at explicit --bitrate: encoded from lossless-cache at requested bitrate.
    opus_low = tmp_path / "exports" / "out-16k.opus"
    opus_high = tmp_path / "exports" / "out-96k.opus"
    code1, out1, err1 = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "opus", "--bitrate", "16",
            "--out", str(opus_low), "--json",
        ],
    )
    assert code1 == 0, err1
    res_o1 = json.loads(out1)["result"]
    assert res_o1["format"] == "opus"
    assert res_o1["source"] == "lossless-cache"
    assert res_o1["notices"] == []
    assert opus_low.read_bytes()[:4] == b"OggS"

    code2, out2, err2 = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "opus", "--bitrate", "96",
            "--out", str(opus_high), "--json",
        ],
    )
    assert code2 == 0, err2
    res_o2 = json.loads(out2)["result"]
    assert res_o2["source"] == "lossless-cache"
    assert opus_high.read_bytes()[:4] == b"OggS"
    assert opus_high.stat().st_size > opus_low.stat().st_size


# ---------------------------------------------------------------------------
# 2. Cache-cleared fallback to take-audio and Opus byte-copy
# ---------------------------------------------------------------------------


def test_export_after_clearing_cache_falls_back_to_take_audio(monkeypatch, tmp_path, capsys):
    proj, take, _, _ = _seed_two_speaker_take(monkeypatch, tmp_path, packed=False, lossless=False)
    assert take.audio is not None and take.audio.name == "audio.opus"
    take_opus_bytes = take.audio.read_bytes()

    cache.clear_cache(audio=True, prep=False)

    # WAV export uses take-audio with lossy notice.
    wav_out = tmp_path / "fallback.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take.id, "--format", "wav", "--out", str(wav_out), "--json"],
    )
    assert code == 0, err
    res_wav = json.loads(out)["result"]
    assert res_wav["source"] == "take-audio"
    assert res_wav["notices"] == [export_mod.LOSSY_OPUS_NOTICE]
    sr, pcm = _read_wav_pcm(wav_out)
    assert sr == 24000
    assert len(pcm) > 0

    # FLAC export uses take-audio with lossy notice.
    flac_out = tmp_path / "fallback.flac"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take.id, "--format", "flac", "--out", str(flac_out), "--json"],
    )
    assert code == 0, err
    res_flac = json.loads(out)["result"]
    assert res_flac["source"] == "take-audio"
    assert res_flac["notices"] == [export_mod.LOSSY_OPUS_NOTICE]
    assert _decode_with_ffmpeg(flac_out, 24000) == pcm

    # Human output (without --json) prints the path to stdout and notice line to stderr.
    wav_human = tmp_path / "fallback-human.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take.id, "--format", "wav", "--out", str(wav_human)],
    )
    assert code == 0
    assert out.strip() == str(wav_human)
    assert export_mod.LOSSY_OPUS_NOTICE in err

    # Opus without --bitrate copies take's audio.opus byte-for-byte with no lossy notice.
    opus_copy = tmp_path / "copy.opus"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take.id, "--format", "opus", "--out", str(opus_copy), "--json"],
    )
    assert code == 0, err
    res_copy = json.loads(out)["result"]
    assert res_copy["source"] == "take-audio"
    assert res_copy["notices"] == []
    assert opus_copy.read_bytes() == take_opus_bytes
    assert res_copy["bytes"] == len(take_opus_bytes)

    # Opus WITH --bitrate re-encodes instead of byte-copying.
    opus_reenc = tmp_path / "reenc.opus"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "opus", "--bitrate", "64",
            "--out", str(opus_reenc), "--json",
        ],
    )
    assert code == 0, err
    res_reenc = json.loads(out)["result"]
    assert res_reenc["source"] == "take-audio"
    assert opus_reenc.read_bytes() != take_opus_bytes
    assert opus_reenc.read_bytes()[:4] == b"OggS"


# ---------------------------------------------------------------------------
# 3. Keep `text` take: lossless from cache, invalid_request after cache clear
# ---------------------------------------------------------------------------


def test_keep_text_take_exports_from_cache_and_errors_when_cleared(monkeypatch, tmp_path, capsys):
    # First seed the audio cache via a separate keep="everything" reading.
    proj_prime, _, _, _ = _seed_two_speaker_take(
        monkeypatch, tmp_path / "prime", keep="everything"
    )
    assert proj_prime.is_dir()

    # Now create a keep="text" reading that hits the audio cache and keeps no audio.opus.
    proj, take, _, _ = _seed_two_speaker_take(monkeypatch, tmp_path / "text-only", keep="text")
    assert take.keep == "text"
    assert take.audio is None
    assert len(take.manifest["batches"]) == 4
    assert all(b["cached"] is True and b["complete"] is True for b in take.manifest["batches"])

    # Resolve by reading ID (not just take ID) to verify newest-take resolution for text takes.
    wav_out = tmp_path / "text-take.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.reading_id,
            "--format", "wav", "--out", str(wav_out), "--json",
        ],
    )
    assert code == 0, err
    res = json.loads(out)["result"]
    assert res["take_id"] == take.id
    assert res["source"] == "lossless-cache"
    assert wav_out.is_file()

    # After clearing the cache, export refuses with invalid_request (exit 2).
    cache.clear_cache(audio=True, prep=False)
    wav_out2 = tmp_path / "text-take-miss.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.reading_id,
            "--format", "wav", "--out", str(wav_out2), "--json",
        ],
    )
    assert code == 2
    env = json.loads(out)
    assert env["ok"] is False
    assert env["error"]["code"] == "invalid_request"
    assert env["error"]["message"] == export_mod.NO_AUDIO_MESSAGE
    assert not wav_out2.exists()


# ---------------------------------------------------------------------------
# 4. Stems: exact sample alignment, sum equals full export, estimated & slugs
# ---------------------------------------------------------------------------


def test_stems_exact_sum_and_metadata(monkeypatch, tmp_path, capsys):
    proj, take, _, _ = _seed_two_speaker_take(monkeypatch, tmp_path, packed=False)

    wav_out = tmp_path / "story.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--out", str(wav_out), "--stems", "--json",
        ],
    )
    assert code == 0, err
    res = json.loads(out)["result"]
    assert res["source"] == "lossless-cache"
    assert res["notices"] == []
    stems_dir = tmp_path / "story.stems"
    assert stems_dir.is_dir()

    stems_json_path = stems_dir / "stems.json"
    assert stems_json_path.is_file()
    stems_doc = json.loads(stems_json_path.read_text(encoding="utf-8"))
    assert stems_doc["schema"] == "fari.stems/1"
    assert stems_doc["take_id"] == take.id
    assert stems_doc["sample_rate"] == 24000
    assert stems_doc["source"] == "lossless-cache"
    assert res["stems"] == {**stems_doc, "directory": str(stems_dir)}

    speakers = stems_doc["speakers"]
    assert [s["speaker"] for s in speakers] == ["narrator", "Alice"]
    assert [s["file"] for s in speakers] == ["narrator.wav", "alice.wav"]
    assert [s["segments"] for s in speakers] == [2, 2]
    assert [s["estimated"] for s in speakers] == [False, False]

    full_sr, full_pcm = _read_wav_pcm(wav_out)
    assert full_sr == 24000
    total_samples = len(full_pcm) // 2
    assert stems_doc["total_samples"] == total_samples
    full_samples = struct.unpack(f"<{total_samples}h", full_pcm)

    summed = [0] * total_samples
    for sp in speakers:
        stem_path = stems_dir / sp["file"]
        assert stem_path.is_file()
        s_sr, s_pcm = _read_wav_pcm(stem_path)
        assert s_sr == 24000
        assert len(s_pcm) == len(full_pcm)
        s_samples = struct.unpack(f"<{total_samples}h", s_pcm)
        assert any(v != 0 for v in s_samples)
        for i, val in enumerate(s_samples):
            summed[i] += val

    assert tuple(summed) == full_samples


def test_stems_packed_batches_set_estimated_with_notice(monkeypatch, tmp_path, capsys):
    proj, take, _, _ = _seed_two_speaker_take(monkeypatch, tmp_path, packed=True)

    # Confirm the packed run actually produced estimated timeline entries.
    entries = export_mod.read_timeline(take)
    assert any(e.get("extent") == "estimated" for e in entries)

    wav_out = tmp_path / "packed.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--out", str(wav_out), "--stems", "--json",
        ],
    )
    assert code == 0, err
    res = json.loads(out)["result"]
    stems_info = res["stems"]
    assert all(sp["estimated"] is True for sp in stems_info["speakers"])
    assert any("narrator" in n and "Alice" in n for n in res["notices"])

    # Even with packed estimated boundaries, summing stems still reproduces full WAV sample-for-sample.
    _, full_pcm = _read_wav_pcm(wav_out)
    total_samples = len(full_pcm) // 2
    full_samples = struct.unpack(f"<{total_samples}h", full_pcm)
    summed = [0] * total_samples
    stems_dir = Path(stems_info["directory"])
    for sp in stems_info["speakers"]:
        _, s_pcm = _read_wav_pcm(stems_dir / sp["file"])
        assert len(s_pcm) == len(full_pcm)
        for i, val in enumerate(struct.unpack(f"<{total_samples}h", s_pcm)):
            summed[i] += val
    assert tuple(summed) == full_samples


def test_stems_slug_deduplication_and_empty_speaker_to_narrator(monkeypatch, tmp_path, capsys):
    proj, take, _, _ = _seed_two_speaker_take(monkeypatch, tmp_path, packed=False)

    # Rewrite timeline.jsonl with colliding speaker slugs and an empty/missing speaker.
    orig_entries = export_mod.read_timeline(take)
    assert len(orig_entries) == 4
    custom_speakers = ["", "Dr. Smith", "Dr Smith", "Dr_Smith"]
    new_lines: list[str] = []
    for entry, spk in zip(orig_entries, custom_speakers):
        updated = dict(entry)
        if spk == "":
            updated.pop("speaker", None)
        else:
            updated["speaker"] = spk
        new_lines.append(json.dumps(updated))
    assert take.timeline_path is not None
    take.timeline_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    flac_out = tmp_path / "slugs.flac"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "flac", "--out", str(flac_out), "--stems", "--json",
        ],
    )
    assert code == 0, err
    res = json.loads(out)["result"]
    stems_info = res["stems"]
    assert [(s["speaker"], s["file"]) for s in stems_info["speakers"]] == [
        ("narrator", "narrator.flac"),
        ("Dr. Smith", "dr-smith.flac"),
        ("Dr Smith", "dr-smith-2.flac"),
        ("Dr_Smith", "dr-smith-3.flac"),
    ]
    stems_dir = Path(stems_info["directory"])
    full_decoded = _decode_with_ffmpeg(flac_out, 24000)
    total_samples = len(full_decoded) // 2
    assert stems_info["total_samples"] == total_samples
    for sp in stems_info["speakers"]:
        stem_decoded = _decode_with_ffmpeg(stems_dir / sp["file"], 24000)
        assert len(stem_decoded) == len(full_decoded)


def test_lossless_export_fills_gaps_between_batches_with_silence(monkeypatch, tmp_path):
    proj, take, _, _ = _seed_two_speaker_take(monkeypatch, tmp_path, packed=False)

    # Introduce a 400-sample gap between batch 0 and batch 1 in take.json.
    batches = copy.deepcopy(take.manifest["batches"])
    original_gap = batches[1]["start_sample"] - batches[0]["end_sample"]
    gap = 400
    for idx in range(1, len(batches)):
        batches[idx]["start_sample"] += gap
        batches[idx]["end_sample"] += gap
    take.manifest["batches"] = batches
    take.write_manifest(update_index=False)

    reloaded = library.find_take_for_ref(proj, take.id)
    wav_out = tmp_path / "gapped.wav"
    res = export_mod.export_take(reloaded, fmt="wav", out=wav_out)
    assert res["source"] == "lossless-cache"

    _, pcm = _read_wav_pcm(wav_out)
    b0_end = batches[0]["end_sample"]
    b1_start = batches[1]["start_sample"]
    assert b1_start - b0_end == original_gap + gap
    assert pcm[b0_end * 2 : b1_start * 2] == bytes((original_gap + gap) * 2)
    assert len(pcm) // 2 == batches[-1]["end_sample"]


# ---------------------------------------------------------------------------
# 5. Overwrite protection, --out directory, default name, PATH ffmpeg stub
# ---------------------------------------------------------------------------


def test_overwrite_refused_without_force_and_allowed_with_force(monkeypatch, tmp_path, capsys):
    proj, take, _, _ = _seed_two_speaker_take(monkeypatch, tmp_path, packed=False)

    wav_out = tmp_path / "existing.wav"
    wav_out.write_bytes(b"original-sentinel")

    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take.id, "--format", "wav", "--out", str(wav_out), "--json"],
    )
    assert code == 2
    env = json.loads(out)
    assert env["ok"] is False
    assert env["error"]["code"] == "invalid_request"
    assert wav_out.read_bytes() == b"original-sentinel"

    # With --force, overwrite succeeds atomically.
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--out", str(wav_out), "--force", "--json",
        ],
    )
    assert code == 0, err
    assert json.loads(out)["ok"] is True
    assert wav_out.read_bytes()[:4] == b"RIFF"


def test_default_out_name_truncation_and_directory_out(monkeypatch, tmp_path, capsys):
    long_title = (
        "An Extraordinarily Long Reading Title That Definitely Exceeds Forty Eight Characters"
    )
    proj, take, _, _ = _seed_two_speaker_take(
        monkeypatch,
        tmp_path,
        packed=False,
        title_source=long_title,
    )

    work_cwd = tmp_path / "cwd-out"
    work_cwd.mkdir()
    monkeypatch.chdir(work_cwd)

    # Default --out writes into cwd with default format flac and <= 48 char title slug.
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", "latest", "--json"],
    )
    assert code == 0, err
    res = json.loads(out)["result"]
    out_path = Path(res["path"])
    assert out_path.parent == work_cwd
    assert out_path.suffix == ".flac"
    stem = out_path.stem
    assert stem.endswith(f"-{take.id[-6:]}")
    title_part = stem[: -(len(take.id[-6:]) + 1)]
    assert 1 <= len(title_part) <= 48
    assert not title_part.endswith("-")
    assert out_path.is_file()

    # --out naming an existing directory places the default filename inside it.
    target_dir = tmp_path / "dest-dir"
    target_dir.mkdir()
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--out", str(target_dir), "--json",
        ],
    )
    assert code == 0, err
    res_dir = json.loads(out)["result"]
    dir_out_path = Path(res_dir["path"])
    assert dir_out_path.parent == target_dir
    assert dir_out_path.name == f"{title_part}-{take.id[-6:]}.wav"
    assert dir_out_path.is_file()


def test_missing_ffmpeg_maps_to_dependency_exit_6_via_path_stub(monkeypatch, tmp_path, capsys):
    proj, take, _, _ = _seed_two_speaker_take(monkeypatch, tmp_path, packed=False)
    assert take.audio is not None
    take_opus_bytes = take.audio.read_bytes()

    # Empty PATH stub directory containing no ffmpeg binary.
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))

    # FLAC export fails with dependency (exit 6).
    flac_out = tmp_path / "no-ffmpeg.flac"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "flac", "--out", str(flac_out), "--json",
        ],
    )
    assert code == 6
    env = json.loads(out)
    assert env["schema"] == "fari.result/1"
    assert env["ok"] is False
    assert env["error"]["code"] == "dependency"
    assert "ffmpeg" in env["error"]["message"].lower()
    assert not flac_out.exists()

    # Opus encoding from lossless-cache also fails with dependency (exit 6).
    opus_enc = tmp_path / "no-ffmpeg-enc.opus"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "opus", "--out", str(opus_enc), "--json",
        ],
    )
    assert code == 6
    assert json.loads(out)["error"]["code"] == "dependency"

    # After clearing the cache, Opus byte-copy still succeeds without ffmpeg.
    cache.clear_cache(audio=True, prep=False)
    opus_copy = tmp_path / "no-ffmpeg-copy.opus"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "opus", "--out", str(opus_copy), "--json",
        ],
    )
    assert code == 0, err
    assert opus_copy.read_bytes() == take_opus_bytes

    # Decoding audio.opus to WAV without ffmpeg fails with dependency (exit 6).
    wav_dec = tmp_path / "no-ffmpeg-dec.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "wav", "--out", str(wav_dec), "--json",
        ],
    )
    assert code == 6
    assert json.loads(out)["error"]["code"] == "dependency"


def test_ref_variants_and_invalid_bitrate(monkeypatch, tmp_path, capsys):
    proj, take, _, _ = _seed_two_speaker_take(monkeypatch, tmp_path, packed=False)
    random_prefix = take.id.split("_", 1)[1][10:18]

    for idx, ref in enumerate([random_prefix, str(take.path), str(take.reading.path)]):
        out_file = tmp_path / f"ref-{idx}.wav"
        code, out, err = _run_cli(
            monkeypatch,
            capsys,
            ["--root", str(proj), "export", ref, "--format", "wav", "--out", str(out_file), "--json"],
        )
        assert code == 0, err
        assert json.loads(out)["result"]["take_id"] == take.id

    # Invalid bitrate <= 0 fails with invalid_request (exit 2).
    bad_out = tmp_path / "bad-bitrate.opus"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root", str(proj), "export", take.id,
            "--format", "opus", "--bitrate", "0", "--out", str(bad_out), "--json",
        ],
    )
    assert code == 2
    assert json.loads(out)["error"]["code"] == "invalid_request"


# ---------------------------------------------------------------------------
# 6. Clipped and partial/failed batches record complete=False and force take-audio
# ---------------------------------------------------------------------------


def test_clipped_batch_marks_complete_false_and_forces_take_audio(monkeypatch, tmp_path, capsys):
    # Each batch is 4800 samples (0.2s at 24kHz). Clip at 0.3s clips batch 2 mid-batch.
    proj, take, _, _ = _seed_two_speaker_take(
        monkeypatch,
        tmp_path,
        packed=False,
        clip="0.3s",
        samples_per_batch=4800,
        lossless=False,
    )

    batches = take.manifest["batches"]
    assert len(batches) == 2
    assert batches[0]["complete"] is True
    assert batches[1]["complete"] is False

    wav_out = tmp_path / "clipped.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take.id, "--format", "wav", "--out", str(wav_out), "--json"],
    )
    assert code == 0, err
    res = json.loads(out)["result"]
    assert res["source"] == "take-audio"
    assert res["notices"] == [export_mod.LOSSY_OPUS_NOTICE]


def test_partial_failed_batch_marks_complete_false_and_forces_take_audio(monkeypatch, tmp_path, capsys):
    proj, take, _, _ = _seed_two_speaker_take(
        monkeypatch,
        tmp_path,
        packed=False,
        fail_on_call=2,
        partial_before_fail=True,
        samples_per_batch=4800,
        lossless=False,
    )

    batches = take.manifest["batches"]
    assert len(batches) == 2
    assert batches[0]["complete"] is True
    assert batches[1]["complete"] is False
    assert batches[1]["end_sample"] > batches[1]["start_sample"]

    wav_out = tmp_path / "partial.wav"
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "export", take.id, "--format", "wav", "--out", str(wav_out), "--json"],
    )
    assert code == 0, err
    res = json.loads(out)["result"]
    assert res["source"] == "take-audio"
    assert res["notices"] == [export_mod.LOSSY_OPUS_NOTICE]
