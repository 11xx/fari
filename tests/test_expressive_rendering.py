"""End-to-end rendering tests for clean, speakers, and directed expression levels."""

from __future__ import annotations

import copy
import json
import struct
import threading
import time
from contextlib import contextmanager
from datetime import date
from typing import Any

from fari import (
    adapters,
    api,
    casting,
    catalog,
    config,
    library,
    pipeline,
    prep,
    protocol,
    script,
    status as status_mod,
    synth,
)
from fari.adapters.contract import CancelToken, SynthesisRequest


class RecordingKokoroSynth:
    """Fake Kokoro synthesizer recording per-segment voice, lang, and text."""

    def __init__(self) -> None:
        self.voice = synth.Voice("af_heart", 1.0, "a", "cpu")
        self.use_daemon = False
        self.source = "oneshot"
        self.calls: list[dict[str, Any]] = []

    def ping(self) -> bool:
        return False

    @contextmanager
    def frames(
        self,
        text: str,
        on_closer=None,
        *,
        voice: str | None = None,
        lang: str | None = None,
        speed: float | None = None,
        device: str | None = None,
    ):
        call_idx = len(self.calls) + 1
        self.calls.append(
            {
                "text": text,
                "voice": voice or self.voice.voice,
                "lang": lang or self.voice.lang,
                "speed": speed if speed is not None else self.voice.speed,
                "device": device or self.voice.device,
            }
        )
        # Distinct non-zero marker sample value per call so pauses (0) stand out cleanly.
        marker = struct.pack("<h", call_idx * 100) * 2400
        yield iter((marker,))


def _install_kokoro_voices(voices: list[str]):
    root = synth.environment() / "kokoro" / "voices"
    root.mkdir(parents=True, exist_ok=True)
    for vid in voices:
        (root / f"{vid}.bin").write_bytes(b"\x00" * 16)


def test_clean_expression_reproduces_single_narrator_request_byte_for_byte(tmp_path, monkeypatch):
    fake_synth = RecordingKokoroSynth()
    monkeypatch.setattr(synth, "build", lambda speech, daemon: fake_synth)

    seen_prompts: list[str] = []

    def fake_openrouter(text, model, timeout, api_key=None, effort="lowest", pin=None, on_response=None, instruction=None):
        seen_prompts.append(instruction if instruction is not None else prep.JSON_SHAPE)
        assert instruction is None
        return text

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_openrouter)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = "local:kokoro"
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "clean"
    cfg["prep"]["enabled"] = True
    cfg["prep"]["backend"] = "openrouter"

    text = 'The dock was quiet. "We leave at dawn," Mara said.'
    result = pipeline.speak(text, cfg)

    assert seen_prompts == [prep.JSON_SHAPE]
    assert len(result.segments) == 1
    assert result.segments[0].speaker == "narrator"
    assert result.segments[0].style == ""
    assert result.segments[0].cues == ()
    assert result.brief is None
    assert result.run_path is not None
    assert not (result.run_path / "brief.json").exists()
    assert fake_synth.calls == [
        {"text": text + "\n", "voice": "af_heart", "lang": "a", "speed": 1.0, "device": "cpu"}
    ]


def test_directed_kokoro_renders_per_segment_voices_pause_silence_timeline_and_merged_brief(
    tmp_path, monkeypatch
):
    _install_kokoro_voices(["af_heart", "bf_emma", "am_adam", "bm_george"])
    fake_synth = RecordingKokoroSynth()
    monkeypatch.setattr(synth, "build", lambda speech, daemon: fake_synth)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")

    chunk1 = 'The lantern swayed. "Hold steady," Mara whispered.'
    chunk2 = '"Wait. Did you hear that?" Torin asked.'
    chunk3 = '"Move inside now," Bram ordered.'

    def fake_openrouter(text, model, timeout, **kwargs):
        if "The lantern swayed." in text:
            return prep.PrepOutput(
                text=json.dumps(
                    {
                        "title": "Lantern Watch",
                        "brief": {
                            "kind": "short fiction",
                            "register": "tense audiobook",
                            "narrator": "narrator",
                            "cast": [
                                {"name": "narrator", "voice_hint": ""},
                                {"name": "Mara", "voice_hint": "female, British"},
                            ],
                            "lexicon": {"Oakhaven": "OAK-hay-ven"},
                        },
                        "segments": [
                            {
                                "speaker": "narrator",
                                "delivery": "ordinary narration",
                                "kind": "prose",
                                "text": "The lantern swayed.",
                                "cues": [],
                            },
                            {
                                "speaker": "Mara",
                                "delivery": "quiet, tense",
                                "kind": "dialogue",
                                "text": '"Hold steady,"',
                                "cues": [{"at": 6, "cue": "sigh"}],
                            },
                            {
                                "speaker": "narrator",
                                "delivery": "",
                                "kind": "prose",
                                "text": "Mara whispered.",
                                "cues": [],
                            },
                        ],
                    }
                )
            )
        if "Did you hear that?" in text:
            return prep.PrepOutput(
                text=json.dumps(
                    {
                        "brief": {
                            "cast": [{"name": "Torin", "voice_hint": "male, deep"}],
                            "lexicon": {},
                        },
                        "segments": [
                            {
                                "speaker": "Torin",
                                "delivery": "this delivery is far too long and must be blanked",
                                "kind": "dialogue",
                                "text": '"Wait. Did you hear that?"',
                                "cues": [
                                    {"at": 6, "cue": "pause"},
                                    {"at": 10, "cue": "gasp"},
                                ],
                            },
                            {
                                "speaker": "narrator",
                                "delivery": "",
                                "kind": "prose",
                                "text": "Torin asked.",
                                "cues": [],
                            },
                        ],
                    }
                )
            )
        return prep.PrepOutput(
            text=json.dumps(
                {
                    "brief": {
                        "cast": [{"name": "Bram", "voice_hint": "male, British"}],
                        "lexicon": {"Bram": "BRAHM"},
                    },
                    "segments": [
                        {
                            "speaker": "Bram",
                            "delivery": "sharp, urgent",
                            "kind": "dialogue",
                            "text": '"Move inside now,"',
                            "cues": [],
                        },
                        {
                            "speaker": "narrator",
                            "delivery": "",
                            "kind": "prose",
                            "text": "Bram ordered.",
                            "cues": [],
                        },
                    ],
                }
            )
        )

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_openrouter)

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = "local:kokoro"
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "directed"
    cfg["library"]["keep"] = "everything"
    cfg["prep"].update(
        enabled=True,
        backend="openrouter",
        first_chunk_chars=60,
        chunk_chars=60,
        concurrency=2,
        max_in_flight=2,
    )
    cfg["cast"] = {"Mara": {"voices": {"kokoro": "bf_emma"}}}

    result = pipeline.speak(f"{chunk1}\n\n{chunk2}\n\n{chunk3}", cfg)
    assert result.run_path is not None
    assert result.notices == []

    # 7 ordered segments across 3 chunks.
    assert len(result.segments) == 7
    assert [s.speaker for s in result.segments] == [
        "narrator",
        "Mara",
        "narrator",
        "Torin",
        "narrator",
        "Bram",
        "narrator",
    ]
    # Ordinary narration and >6 word delivery were linted to empty; valid deliveries kept.
    assert result.segments[0].style == ""
    assert result.segments[1].style == "quiet, tense"
    assert result.segments[3].style == ""
    assert result.segments[5].style == "sharp, urgent"
    # Non-pause cues dropped on Kokoro; pause cue preserved.
    assert result.segments[1].cues == ()
    assert result.segments[3].cues == (script.PointCue(at=6, cue="pause"),)

    # Kokoro received per-segment voice and inferred language (bf_emma -> b, am_adam -> a).
    mara_call = next(c for c in fake_synth.calls if "Hold steady" in c["text"])
    assert mara_call["voice"] == "bf_emma"
    assert mara_call["lang"] == "b"

    # Torin's segment with a pause at offset 6 was split into two synth calls around 300ms silence.
    torin_calls = [c for c in fake_synth.calls if c["text"] in {'"Wait.', 'Did you hear that?"'}]
    assert [c["text"] for c in torin_calls] == ['"Wait.', 'Did you hear that?"']
    assert torin_calls[0]["voice"] == torin_calls[1]["voice"] == "am_adam"
    assert torin_calls[0]["lang"] == "a"

    # Timeline has one entry per segment; Torin's entry spans 2400 + 7200 (300ms pause) + 2400 samples.
    timeline_lines = [
        json.loads(line)
        for line in (result.run_path / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(timeline_lines) == 7
    torin_entry = timeline_lines[3]
    assert torin_entry["speaker"] == "Torin"
    assert (torin_entry["end_sample"] - torin_entry["start_sample"]) == 2400 + 7200 + 2400

    # brief.json stored beside script.json with merged chunk 3 speaker and cast voices.
    take = library.Take.open_path(result.run_path)
    assert take.brief_path is not None
    brief_data = json.loads(take.brief_path.read_text(encoding="utf-8"))
    assert brief_data["schema"] == "fari/brief-1"
    cast_by_name = {m["name"]: m for m in brief_data["cast"]}
    assert set(cast_by_name) == {"narrator", "Mara", "Torin", "Bram"}
    assert cast_by_name["narrator"]["voices"]["kokoro"] == "af_heart"
    assert cast_by_name["Mara"]["voices"]["kokoro"] == "bf_emma"
    assert cast_by_name["Torin"]["voices"]["kokoro"] == "am_adam"
    assert cast_by_name["Bram"]["voices"]["kokoro"] == "bm_george"
    assert brief_data["lexicon"] == {"Oakhaven": "OAK-hay-ven", "Bram": "BRAHM"}


def test_validation_failure_falls_back_with_notice_in_pipeline(tmp_path, monkeypatch):
    fake_synth = RecordingKokoroSynth()
    monkeypatch.setattr(synth, "build", lambda speech, daemon: fake_synth)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")

    def inventing_prep(text, model, timeout, **kwargs):
        return prep.PrepOutput(
            text=json.dumps(
                {
                    "brief": {"kind": "prose", "register": "calm", "cast": [], "lexicon": {}},
                    "segments": [
                        {
                            "speaker": "narrator",
                            "delivery": "calm",
                            "kind": "prose",
                            "text": "Completely invented replacement sentence with many added words.",
                            "cues": [],
                        }
                    ],
                }
            )
        )

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", inventing_prep)

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = "local:kokoro"
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "directed"
    cfg["prep"].update(enabled=True, backend="openrouter")

    status_events: list[dict[str, Any]] = []
    emitter = status_mod.StatusEmitter(sink=status_events.append)
    source = "The harbour was still at first light."
    result = pipeline.speak(source, cfg, status=emitter)

    assert "Prep changed the wording, reading this part plainly" in result.notices
    notice_events = [ev for ev in status_events if ev["event"] == "notice"]
    assert any(ev["message"] == "Prep changed the wording, reading this part plainly" for ev in notice_events)
    assert len(result.segments) == 1
    assert result.segments[0].speaker == "narrator"
    assert result.segments[0].text == source


def test_s9_render_window_preserves_order_and_voices_for_multi_segment_chunks(tmp_path, monkeypatch):
    spec = catalog.RouteSpec(
        route="openrouter:test-multi-seg",
        adapter="openai_speech",
        provider="openrouter",
        model="google/gemini-3.8-flash-lite-tts",
        base_url="https://example.invalid/v1",
        auth_host="example.invalid",
        env_vars=("OPENROUTER_API_KEY",),
        sample_rate=24000,
        max_chars=4000,
        chunk_chars=200,
        first_chunk_chars=200,
        chars_per_second=15.0,
        price_unit="per_char",
        standard_price=0.00001,
        price_observed_on=date(2026, 12, 18),
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="zero",
            observed_on=date(2026, 12, 18),
        ),
        default_voice="Kore",
        voices=("Kore", "Puck", "Leda", "Charon"),
    )

    received_requests: list[SynthesisRequest] = []
    lock = threading.Lock()
    seg2_done = threading.Event()

    class OutOfOrderCloudAdapter:
        def __init__(self) -> None:
            self.spec = spec
            self.route = spec.route
            self.sample_rate = spec.sample_rate
            self.source = "cloud:openrouter"
            self.use_daemon = False
            self.on_retry = None
            self.last_cost_usd = 0.0001

        def identity(self) -> dict[str, Any]:
            return {
                "engine": "openai_speech",
                "provider": "openrouter",
                "model": spec.model,
                "voice": "Kore",
                "sample_rate": spec.sample_rate,
            }

        def privacy_claims(self) -> dict[str, Any]:
            return {"training": "none", "retention": "zero"}

        def declared_tier(self) -> str:
            return "paid"

        def cost_basis(self) -> str:
            return "metered"

        def render_params(self) -> dict[str, Any]:
            return {"provider": "openrouter", "output": "pcm"}

        def ping(self) -> bool:
            return True

        @contextmanager
        def frames(self, request: SynthesisRequest, cancel: CancelToken | None = None):
            seg = request.segments[0]
            with lock:
                received_requests.append(request)
            # Make seg-0001 finish AFTER seg-0002 to prove out-of-order completion emits in order.
            if seg.id == "seg-0001":
                seg2_done.wait(timeout=2.0)
            elif seg.id == "seg-0002":
                seg2_done.set()
            # Encode segment ordinal into PCM so we can verify exact output audio order.
            seq_num = int(seg.id.split("-")[1])
            samples = 12000  # 0.5s at 24kHz (passes plausibility check for short lines)
            pcm = struct.pack("<h", seq_num * 100) * samples
            yield iter((pcm,))

    cloud_adapter = OutOfOrderCloudAdapter()
    monkeypatch.setattr(adapters, "resolve", lambda cfg, **kw: cloud_adapter)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")

    def fake_openrouter(text, model, timeout, **kwargs):
        return prep.PrepOutput(
            text=json.dumps(
                {
                    "brief": {
                        "kind": "dialogue",
                        "register": "crisp",
                        "narrator": "narrator",
                        "cast": [
                            {"name": "narrator", "voice_hint": ""},
                            {"name": "Mara", "voice_hint": "female, youthful"},
                            {"name": "Torin", "voice_hint": "male, upbeat"},
                        ],
                        "lexicon": {},
                    },
                    "segments": [
                        {"speaker": "narrator", "delivery": "", "kind": "prose", "text": "Rain tapped the glass.", "cues": []},
                        {"speaker": "Mara", "delivery": "tense, quick", "kind": "dialogue", "text": '"Check the latch."', "cues": [{"at": 5, "cue": "pause"}]},
                        {"speaker": "Torin", "delivery": "calm, low", "kind": "dialogue", "text": '"It is bolted."', "cues": []},
                    ],
                }
            )
        )

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_openrouter)

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "directed"
    cfg["speech"]["max_in_flight"] = 3
    cfg["library"]["keep"] = "everything"
    monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))
    cfg["prep"].update(enabled=True, backend="openrouter")
    cfg["cast"] = {
        "Mara": {"voices": {"gemini": "Leda"}},
        "Torin": {"voices": {"gemini": "Puck"}},
    }

    result = pipeline.speak(
        'Rain tapped the glass. "Check the latch." "It is bolted."',
        cfg,
        today=date(2026, 12, 18),
        route_catalog={spec.route: spec},
    )
    assert result.run_path is not None
    # Emitted segments and timeline are strictly in order seg-0001, seg-0002, seg-0003.
    assert [s.id for s in result.segments] == ["seg-0001", "seg-0002", "seg-0003"]
    assert [t.segment_id for t in result.timeline] == ["seg-0001", "seg-0002", "seg-0003"]
    assert [t.speaker for t in result.timeline] == ["narrator", "Mara", "Torin"]
    # Plain dialect drops delivery (request.style stays empty) and cues, while passing per-speaker voices.
    by_id = {req.segments[0].id: req for req in received_requests}
    assert by_id["seg-0001"].voice == "Kore"
    assert by_id["seg-0002"].voice == "Leda"
    assert by_id["seg-0003"].voice == "Puck"
    assert all(req.style == "" for req in received_requests)
    assert all(seg.cues == () for seg in result.segments)
    # Retained audio has seg-0001 samples first, then seg-0002, then seg-0003.
    import wave

    with wave.open(str(result.run_path / "audio.wav"), "rb") as wf:
        raw_pcm = wf.readframes(wf.getnframes())
    s1 = struct.unpack_from("<h", raw_pcm, 0)[0]
    s2 = struct.unpack_from("<h", raw_pcm, 12000 * protocol.SAMPLE_WIDTH)[0]
    s3 = struct.unpack_from("<h", raw_pcm, 24000 * protocol.SAMPLE_WIDTH)[0]
    assert (s1, s2, s3) == (100, 200, 300)
