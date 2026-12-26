"""S7b acceptance tests: Gemini, OpenAI, and ElevenLabs expressive dialects, grouping, escaping, fallback, and hints."""

from __future__ import annotations

import base64
import copy
import http.server
import json
import struct
import threading
import wave
from contextlib import contextmanager
from datetime import date
from typing import Any

import pytest

from fari import (
    catalog,
    config,
    credentials,
    library,
    pipeline,
    playback,
    prep,
    protocol,
    script,
    synth,
)


def _start_mock_server(handler_cls):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def _gemini_json_response(pcm: bytes, *, in_tokens: int = 80, out_tokens: int = 320) -> bytes:
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "audio/L16;codec=pcm;rate=24000",
                                "data": base64.b64encode(pcm).decode("ascii"),
                            }
                        }
                    ]
                }
            }
        ],
        "usageMetadata": {
            "promptTokenCount": in_tokens,
            "candidatesTokenCount": out_tokens,
        },
    }
    return json.dumps(payload).encode("utf-8")


def _route_with_base_url(
    routes: dict[str, catalog.RouteSpec],
    route_id: str,
    base_url: str,
    **overrides: Any,
) -> catalog.RouteSpec:
    orig = routes[route_id]
    data = {**orig.__dict__, "base_url": base_url, **overrides}
    return catalog.RouteSpec(**data)


def test_gemini_direct_two_speaker_run_three_speaker_split_per_turn_style_angle_tags_and_lexicon(
    tmp_path, monkeypatch
):
    """Verify exact Gemini request bodies across a two-speaker run, three-speaker split,
    single-speaker run, per-turn style, angle tags, escaping, and matched lexicon guide."""
    received: list[dict[str, Any]] = []
    lock = threading.Lock()
    req_counter = [0]

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                req_counter[0] += 1
                ordinal = req_counter[0]
                received.append({"path": self.path, "body": body})
            # Return plausible audio duration (~2.5s at 24 kHz) with distinct marker per request.
            pcm = struct.pack("<h", ordinal * 100) * (24000 * 3)
            blob = _gemini_json_response(pcm)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    server, base_url = _start_mock_server(Handler)
    try:
        routes = catalog.load_catalog()
        routes["gemini:gemini-3.8-flash-tts"] = _route_with_base_url(
            routes,
            "gemini:gemini-3.8-flash-tts",
            base_url,
            first_chunk_chars=2000,
            chunk_chars=2000,
        )

        # 5 segments across 3 speakers (Pneuma, Xyris, Pneuma | Orin, Xyris) plus a trailing
        # 1-speaker split (Vael, Vael with mood shift) -> 3 Gemini HTTP requests total:
        #   Req 1: [Pneuma, Xyris, Pneuma] (2 speakers, multiSpeakerVoiceConfig)
        #   Req 2: [Orin, Xyris]           (2 speakers, multiSpeakerVoiceConfig)
        #   Req 3: [Vael, Vael]            (1 speaker, voiceConfig, 2 parts with per-turn style)
        source_text = (
            'The note [sic] named Pneuma and Vec<T>. '
            '"Pneuma!" Xyris called |mm-hmm|. '
            'I held my breath. '
            '"Stand back," Orin warned. '
            '"Wait for me," Xyris answered. '
            'Vael stepped into the archway. '
            'The lantern flickered out.'
        )

        def fake_openrouter(text, model, timeout, **kwargs):
            return prep.PrepOutput(
                text=json.dumps(
                    {
                        "title": "Archway Watch",
                        "brief": {
                            "kind": "literary fantasy",
                            "register": "intimate audiobook",
                            "narrator": "Pneuma",
                            "cast": [
                                {"name": "Pneuma", "voice_hint": "female, firm"},
                                {"name": "Xyris", "voice_hint": "female, youthful"},
                                {"name": "Orin", "voice_hint": "male, gravelly"},
                                {"name": "Vael", "voice_hint": "male, calm"},
                            ],
                            "lexicon": {
                                "Pneuma": "NOO-muh",
                                "Xyris": "ZYE-riss",
                                "Psyche": "SYE-kee",
                            },
                        },
                        "segments": [
                            {
                                "speaker": "Pneuma",
                                "delivery": "",
                                "kind": "prose",
                                "text": "The note [sic] named Pneuma and Vec<T>.",
                                "cues": [],
                            },
                            {
                                "speaker": "Xyris",
                                "delivery": "urgent, breathless",
                                "kind": "dialogue",
                                "text": '"Pneuma!" Xyris called |mm-hmm|.',
                                "cues": [
                                    {"at": 9, "cue": "gasp"},
                                    {"at": 32, "cue": "pause"},
                                ],
                            },
                            {
                                "speaker": "Pneuma",
                                "delivery": "whispered, shaken",
                                "kind": "prose",
                                "text": "I held my breath.",
                                "cues": [{"at": 0, "cue": "sigh"}],
                            },
                            {
                                "speaker": "Orin",
                                "delivery": "sharp, stern",
                                "kind": "dialogue",
                                "text": '"Stand back," Orin warned.',
                                "cues": [],
                            },
                            {
                                "speaker": "Xyris",
                                "delivery": "pleading, quiet",
                                "kind": "dialogue",
                                "text": '"Wait for me," Xyris answered.',
                                "cues": [{"at": 14, "cue": "pause"}],
                            },
                            {
                                "speaker": "Vael",
                                "delivery": "steady, measured",
                                "kind": "prose",
                                "text": "Vael stepped into the archway.",
                                "cues": [],
                            },
                            {
                                "speaker": "Vael",
                                "delivery": "hushed, uneasy",
                                "kind": "prose",
                                "text": "The lantern flickered out.",
                                "cues": [{"at": 26, "cue": "sigh"}],
                            },
                        ],
                    }
                )
            )

        monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_openrouter)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
        monkeypatch.setenv("GEMINI_API_KEY", "gm-test-key")

        cfg = copy.deepcopy(config.DEFAULTS)
        cfg["speech"]["route"] = "gemini:gemini-3.8-flash-tts"
        cfg["speech"]["play"] = False
        cfg["speech"]["local_fallback"] = False
        cfg["speech"]["expression"] = "directed"
        cfg["speech"]["max_in_flight"] = 1
        cfg["library"]["keep"] = "everything"
        cfg["routing"]["zdr"] = False
        cfg["prep"].update(enabled=True, backend="openrouter")
        cfg["keys"] = {
            "gemini": {
                "tier": "paid",
                "key_fingerprint": credentials.fingerprint("gm-test-key"),
            }
        }
        cfg["cast"] = {
            "Xyris": {"voices": {"gemini": "Leda"}},
            "Orin": {"voices": {"gemini": "Algenib"}},
            "Vael": {"voices": {"gemini": "Charon"}},
        }

        result = pipeline.speak(source_text, cfg, today=date(2026, 12, 19), route_catalog=routes)
        assert result.run_path is not None
        assert len(received) == 3

        # Request 1: two-speaker run [Pneuma, Xyris, Pneuma] with multiSpeakerVoiceConfig.
        req1 = received[0]["body"]
        assert req1["generationConfig"]["speechConfig"] == {
            "multiSpeakerVoiceConfig": {
                "speakerVoiceConfigs": [
                    {"speaker": "Pneuma", "voiceConfig": {"voice": "Kore"}},
                    {"speaker": "Xyris", "voiceConfig": {"voice": "Leda"}},
                ]
            }
        }
        assert req1["contents"][0]["parts"] == [
            {
                "text": "The note (sic) named Pneuma and Vec(T).",
                "speechMetadata": {"speaker": "Pneuma", "style": "intimate audiobook; Pronounce Pneuma as NOO-muh"},
            },
            {
                "text": '"Pneuma!" <gasp> Xyris called (mm-hmm). <short pause>',
                "speechMetadata": {
                    "speaker": "Xyris",
                    "style": "urgent, breathless; Pronounce Pneuma as NOO-muh; Pronounce Xyris as ZYE-riss",
                },
            },
            {
                "text": "<sigh> I held my breath.",
                "speechMetadata": {"speaker": "Pneuma", "style": "whispered, shaken"},
            },
        ]
        # Psyche is in brief.lexicon but absent from the text, so never appended anywhere.
        assert "Psyche" not in json.dumps(received)

        # Request 2: three-speaker split starts a fresh two-speaker run [Orin, Xyris].
        req2 = received[1]["body"]
        assert req2["generationConfig"]["speechConfig"] == {
            "multiSpeakerVoiceConfig": {
                "speakerVoiceConfigs": [
                    {"speaker": "Orin", "voiceConfig": {"voice": "Algenib"}},
                    {"speaker": "Xyris", "voiceConfig": {"voice": "Leda"}},
                ]
            }
        }
        assert req2["contents"][0]["parts"] == [
            {
                "text": '"Stand back," Orin warned.',
                "speechMetadata": {"speaker": "Orin", "style": "sharp, stern"},
            },
            {
                "text": '"Wait for me," <short pause> Xyris answered.',
                "speechMetadata": {
                    "speaker": "Xyris",
                    "style": "pleading, quiet; Pronounce Xyris as ZYE-riss",
                },
            },
        ]

        # Request 3: one-speaker run [Vael, Vael] uses single-voice config with per-turn parts.
        req3 = received[2]["body"]
        assert req3["generationConfig"]["speechConfig"] == {
            "voiceConfig": {"voice": "Charon"}
        }
        assert req3["contents"][0]["parts"] == [
            {
                "text": "Vael stepped into the archway.",
                "speechMetadata": {"style": "steady, measured"},
            },
            {
                "text": "The lantern flickered out. <sigh>",
                "speechMetadata": {"style": "hushed, uneasy"},
            },
        ]

        # Segment.text in script.json stays pure verbatim spoken text (no escaping, no angle tags).
        take = library.Take.open_path(result.run_path)
        assert take.script_path is not None
        saved_script = script.read_script(take.script_path)
        assert len(saved_script) == 7
        assert saved_script[0].text == "The note [sic] named Pneuma and Vec<T>."
        assert saved_script[1].text == '"Pneuma!" Xyris called |mm-hmm|.'
        assert "<gasp>" not in saved_script[1].text

        # Timeline has 7 per-segment entries, all marked estimated because each came from a packed request.
        timeline_rows = [
            json.loads(line)
            for line in (result.run_path / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(timeline_rows) == 7
        assert [row["segment_id"] for row in timeline_rows] == [f"seg-{i:04d}" for i in range(1, 8)]
        assert all(row.get("extent") == "estimated" for row in timeline_rows)
        # Monotonic contiguous spans within each packed request.
        for a, b in zip(timeline_rows, timeline_rows[1:]):
            assert a["end_sample"] == b["start_sample"]
        assert timeline_rows[0]["start_sample"] == 0
        assert timeline_rows[-1]["end_sample"] == 3 * 3 * 24000
    finally:
        server.shutdown()
        server.server_close()


def test_elevenlabs_dialogue_char_cap_context_and_escaping(tmp_path, monkeypatch):
    """Verify ElevenLabs direct packs multi-speaker segments within 2,000 rendered chars,
    escapes literal brackets/pipes, adds square-bracket delivery and cues, caps previous/future_text
    at 100 chars, and never chains request ids."""
    received: list[dict[str, Any]] = []
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                received.append({"path": self.path, "body": body})
            # Plausible PCM for long segments (~70s at 15 chars/s for ~1000-1800 chars).
            inputs = body.get("inputs")
            total_chars = (
                sum(len(i["text"]) for i in inputs)
                if isinstance(inputs, list)
                else len(body.get("text", ""))
            )
            samples = max(24000, int((total_chars / 15.0) * 24000))
            pcm = struct.pack("<h", 300) * samples
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)

    server, base_url = _start_mock_server(Handler)
    try:
        routes = catalog.load_catalog()
        routes["elevenlabs:eleven-v4"] = _route_with_base_url(
            routes,
            "elevenlabs:eleven-v4",
            base_url,
            first_chunk_chars=5000,
            chunk_chars=5000,
            max_chars=5000,
        )

        # Build 4 segments totaling ~2,700 chars so the 2,000-char dialogue cap forces 2 requests.
        pad_a = " ".join(["harbour"] * 115)  # ~920 chars
        pad_b = " ".join(["lantern"] * 115)  # ~920 chars
        pad_c = " ".join(["seawall"] * 115)  # ~920 chars
        seg1_text = f"Note [1] [sic] {pad_a}."
        seg2_text = f"Check Vec<T> and |mm-hmm| {pad_b}."
        seg3_text = f"Move along {pad_c}."
        seg4_text = "Stay low near the pier."
        source_text = "\n\n".join([seg1_text, seg2_text, seg3_text, seg4_text])

        def fake_openrouter(text, model, timeout, **kwargs):
            return prep.PrepOutput(
                text=json.dumps(
                    {
                        "title": "Pier Crossing",
                        "brief": {
                            "kind": "drama",
                            "register": "tense",
                            "narrator": "narrator",
                            "cast": [
                                {"name": "narrator", "voice_hint": ""},
                                {"name": "Mara", "voice_hint": "female, warm"},
                                {"name": "Torin", "voice_hint": "male, deep"},
                            ],
                            "lexicon": {"Oakhaven": "OAK-hay-ven"},
                        },
                        "segments": [
                            {
                                "speaker": "narrator",
                                "delivery": "",
                                "kind": "prose",
                                "text": seg1_text,
                                "cues": [],
                            },
                            {
                                "speaker": "Mara",
                                "delivery": "whispers",
                                "kind": "dialogue",
                                "text": seg2_text,
                                "cues": [{"at": 0, "cue": "sigh"}],
                            },
                            {
                                "speaker": "Torin",
                                "delivery": "urgent, low",
                                "kind": "dialogue",
                                "text": seg3_text,
                                "cues": [{"at": 10, "cue": "pause"}],
                            },
                            {
                                "speaker": "Mara",
                                "delivery": "amused",
                                "kind": "dialogue",
                                "text": seg4_text,
                                "cues": [{"at": len(seg4_text), "cue": "laugh"}],
                            },
                        ],
                    }
                )
            )

        monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_openrouter)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
        monkeypatch.setenv("ELEVENLABS_API_KEY", "sk_el_test_key_0001")

        cfg = copy.deepcopy(config.DEFAULTS)
        cfg["speech"]["route"] = "elevenlabs:eleven-v4"
        cfg["speech"]["play"] = False
        cfg["speech"]["local_fallback"] = False
        cfg["speech"]["expression"] = "directed"
        cfg["speech"]["max_in_flight"] = 1
        cfg["library"]["keep"] = "everything"
        cfg["routing"]["zdr"] = False
        cfg["routing"]["training"] = "allow"
        cfg["routing"]["max_cost_usd"] = 1.0
        cfg["prep"].update(enabled=True, backend="openrouter", first_chunk_chars=5000, chunk_chars=5000)
        cfg["keys"] = {
            "api.elevenlabs.io": {
                "tier": "free",
                "key_fingerprint": credentials.fingerprint("sk_el_test_key_0001"),
                "capabilities": ["tts"],
            }
        }
        cfg["cast"] = {
            "Mara": {"voices": {"elevenlabs": "Alice"}},
            "Torin": {"voices": {"elevenlabs": "George"}},
        }

        result = pipeline.speak(source_text, cfg, today=date(2026, 12, 19), route_catalog=routes)
        assert result.run_path is not None
        assert len(received) == 2

        # Both requests hit /text-to-dialogue/stream and stay <= 2,000 rendered chars.
        for req in received:
            assert req["path"] == "/text-to-dialogue/stream?output_format=pcm_24000"
            body = req["body"]
            assert body["model_id"] == "eleven_v4"
            assert "previous_request_ids" not in body
            assert "next_text" not in body
            assert "instructions" not in body
            assert sum(len(inp["text"]) for inp in body["inputs"]) <= 2000

        body1 = received[0]["body"]
        assert len(body1["inputs"]) == 2
        assert body1["inputs"][0]["voice_id"] == routes["elevenlabs:eleven-v4"].resolve_voice_id("Sarah")
        assert "(1) (sic)" in body1["inputs"][0]["text"]
        assert "[1]" not in body1["inputs"][0]["text"]
        assert body1["inputs"][1]["voice_id"] == routes["elevenlabs:eleven-v4"].resolve_voice_id("Alice")
        assert body1["inputs"][1]["text"].startswith("[whispers] [sighs] Check Vec(T) and (mm-hmm)")
        assert "previous_text" not in body1
        assert "future_text" in body1 and len(body1["future_text"]) <= 100
        assert "Move along" in body1["future_text"]

        body2 = received[1]["body"]
        assert len(body2["inputs"]) == 2
        assert body2["inputs"][0]["voice_id"] == routes["elevenlabs:eleven-v4"].resolve_voice_id("George")
        assert body2["inputs"][0]["text"].startswith("[urgent, low] Move along [pauses]")
        assert body2["inputs"][1]["voice_id"] == routes["elevenlabs:eleven-v4"].resolve_voice_id("Alice")
        assert body2["inputs"][1]["text"] == "[amused] Stay low near the pier. [laughs]"
        assert "previous_text" in body2 and len(body2["previous_text"]) <= 100
        assert "future_text" not in body2

        # Lexicon recorded in brief.json and NOT injected into ElevenLabs text.
        take = library.Take.open_path(result.run_path)
        assert take.brief_path is not None
        brief_json = json.loads(take.brief_path.read_text(encoding="utf-8"))
        assert brief_json["lexicon"] == {"Oakhaven": "OAK-hay-ven"}
        assert "OAK-hay-ven" not in json.dumps(received)
    finally:
        server.shutdown()
        server.server_close()


def test_openai_instructions_per_segment_and_openrouter_fronts(tmp_path, monkeypatch):
    """Verify OpenAI sends one request per segment with instructions and no cues/lexicon,
    OpenRouter ElevenLabs sends inline tags without instructions, and OpenRouter Gemini
    sends single-speaker instructions plus angle tags."""
    received: list[dict[str, Any]] = []
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                received.append({"path": self.path, "body": body})
            pcm = struct.pack("<h", 200) * (24000 * 2)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)

    server, base_url = _start_mock_server(Handler)
    try:
        source_text = 'The harbour was still. "Check the lock [sic]," Mara said.'

        def fake_openrouter(text, model, timeout, **kwargs):
            return prep.PrepOutput(
                text=json.dumps(
                    {
                        "title": "Harbour Lock",
                        "brief": {
                            "kind": "drama",
                            "register": "tense",
                            "narrator": "narrator",
                            "cast": [
                                {"name": "narrator", "voice_hint": ""},
                                {"name": "Mara", "voice_hint": "female, crisp"},
                            ],
                            "lexicon": {"Mara": "MAH-ruh"},
                        },
                        "segments": [
                            {
                                "speaker": "narrator",
                                "delivery": "",
                                "kind": "prose",
                                "text": "The harbour was still.",
                                "cues": [],
                            },
                            {
                                "speaker": "Mara",
                                "delivery": "quiet, tense",
                                "kind": "dialogue",
                                "text": '"Check the lock [sic]," Mara said.',
                                "cues": [{"at": 0, "cue": "sigh"}],
                            },
                        ],
                    }
                )
            )

        monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_openrouter)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-oa-test-key")

        # 1. Direct OpenAI: 1 request per segment, instructions on directed turns only, no inline cues/lexicon.
        routes = catalog.load_catalog()
        routes["openai:gpt-4o-mini-tts"] = _route_with_base_url(
            routes, "openai:gpt-4o-mini-tts", base_url
        )
        cfg = copy.deepcopy(config.DEFAULTS)
        cfg["speech"]["route"] = "openai:gpt-4o-mini-tts"
        cfg["speech"]["play"] = False
        cfg["speech"]["local_fallback"] = False
        cfg["speech"]["expression"] = "directed"
        cfg["speech"]["max_in_flight"] = 1
        cfg["routing"]["zdr"] = False
        cfg["prep"].update(enabled=True, backend="openrouter")
        cfg["keys"] = {
            "openai": {
                "tier": "paid",
                "key_fingerprint": credentials.fingerprint("sk-oa-test-key"),
            }
        }
        cfg["cast"] = {"Mara": {"voices": {"openai": "nova"}}}

        res_oa = pipeline.speak(source_text, cfg, today=date(2026, 12, 19), route_catalog=routes)
        assert len(received) == 2
        assert received[0]["body"]["voice"] == "coral"
        assert received[0]["body"]["input"] == "The harbour was still."
        assert "instructions" not in received[0]["body"]
        assert received[1]["body"]["voice"] == "nova"
        assert received[1]["body"]["input"] == '"Check the lock [sic]," Mara said.'
        assert received[1]["body"]["instructions"] == "quiet, tense"
        assert "MAH-ruh" not in received[1]["body"]["instructions"]
        # Single-segment requests have exact (non-estimated) timeline extents.
        assert all(t.extent == "" for t in res_oa.timeline)

        # 2. OpenRouter ElevenLabs: inline tags + escaping, NO instructions field, 1 request per segment.
        received.clear()
        routes["openrouter:eleven-v4"] = _route_with_base_url(
            routes, "openrouter:eleven-v4", base_url
        )
        cfg_or_el = copy.deepcopy(cfg)
        cfg_or_el["speech"]["route"] = "openrouter:eleven-v4"
        cfg_or_el["cast"] = {"Mara": {"voices": {"elevenlabs": "alice"}}}
        pipeline.speak(source_text, cfg_or_el, today=date(2026, 12, 19), route_catalog=routes)
        assert len(received) == 2
        assert all("instructions" not in r["body"] for r in received)
        assert received[1]["body"]["input"] == '[quiet, tense] [sighs] "Check the lock (sic)," Mara said.'

        # 3. OpenRouter Gemini: single-speaker per segment, instructions + angle tags + escaping + lexicon.
        received.clear()
        routes["openrouter:gemini-3.8-flash-tts"] = _route_with_base_url(
            routes, "openrouter:gemini-3.8-flash-tts", base_url
        )
        cfg_or_gm = copy.deepcopy(cfg)
        cfg_or_gm["speech"]["route"] = "openrouter:gemini-3.8-flash-tts"
        cfg_or_gm["cast"] = {"Mara": {"voices": {"gemini": "Leda"}}}
        pipeline.speak(source_text, cfg_or_gm, today=date(2026, 12, 19), route_catalog=routes)
        assert len(received) == 2
        assert received[1]["body"]["voice"] == "Leda"
        assert received[1]["body"]["input"] == '<sigh> "Check the lock (sic)," Mara said.'
        assert received[1]["body"]["instructions"] == "quiet, tense; Pronounce Mara as MAH-ruh"
    finally:
        server.shutdown()
        server.server_close()


def test_s9_window_packed_order_and_mid_run_fallback_reissues_by_segment(tmp_path, monkeypatch):
    """Verify packed Gemini runs complete out-of-order through the S9 window in strict script order,
    and mid-run availability failure re-issues remaining packed segments on the fallback route's dialect."""
    gemini_reqs: list[dict[str, Any]] = []
    openai_reqs: list[dict[str, Any]] = []
    lock = threading.Lock()
    slot2_finished = threading.Event()

    class GeminiOrderHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            parts = body["contents"][0]["parts"]
            first_text = parts[0]["text"]
            with lock:
                gemini_reqs.append(body)
            if "First pair" in first_text:
                # Delay slot 1 until slot 2 completes so S9 must reorder.
                slot2_finished.wait(timeout=3.0)
                pcm = struct.pack("<h", 111) * (24000 * 2)
            else:
                slot2_finished.set()
                pcm = struct.pack("<h", 222) * (24000 * 2)
            blob = _gemini_json_response(pcm)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    server_order, url_order = _start_mock_server(GeminiOrderHandler)
    try:
        routes = catalog.load_catalog()
        routes["gemini:gemini-3.8-flash-tts"] = _route_with_base_url(
            routes,
            "gemini:gemini-3.8-flash-tts",
            url_order,
            first_chunk_chars=2000,
            chunk_chars=2000,
        )

        source_text = (
            "First pair alpha. First pair beta. "
            "Second pair gamma. Second pair delta."
        )

        def fake_prep(text, model, timeout, **kwargs):
            return prep.PrepOutput(
                text=json.dumps(
                    {
                        "brief": {
                            "kind": "dialogue",
                            "register": "crisp",
                            "narrator": "Alice",
                            "cast": [
                                {"name": "Alice", "voice_hint": "female"},
                                {"name": "Bob", "voice_hint": "male"},
                                {"name": "Carol", "voice_hint": "female"},
                                {"name": "Dave", "voice_hint": "male"},
                            ],
                            "lexicon": {},
                        },
                        "segments": [
                            {"speaker": "Alice", "delivery": "calm", "kind": "dialogue", "text": "First pair alpha.", "cues": []},
                            {"speaker": "Bob", "delivery": "quick", "kind": "dialogue", "text": "First pair beta.", "cues": []},
                            {"speaker": "Carol", "delivery": "low", "kind": "dialogue", "text": "Second pair gamma.", "cues": []},
                            {"speaker": "Dave", "delivery": "firm", "kind": "dialogue", "text": "Second pair delta.", "cues": []},
                        ],
                    }
                )
            )

        monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_prep)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        monkeypatch.setenv("GEMINI_API_KEY", "gm-test")

        cfg = copy.deepcopy(config.DEFAULTS)
        cfg["speech"]["route"] = "gemini:gemini-3.8-flash-tts"
        cfg["speech"]["play"] = False
        cfg["speech"]["local_fallback"] = False
        cfg["speech"]["expression"] = "directed"
        cfg["speech"]["max_in_flight"] = 3
        cfg["library"]["keep"] = "everything"
        monkeypatch.setattr(pipeline.audio, "retained_format", lambda req: ("wav", None))
        cfg["routing"]["zdr"] = False
        cfg["prep"].update(enabled=True, backend="openrouter")
        cfg["keys"] = {
            "gemini": {"tier": "paid", "key_fingerprint": credentials.fingerprint("gm-test")}
        }

        res = pipeline.speak(source_text, cfg, today=date(2026, 12, 19), route_catalog=routes)
        assert res.run_path is not None
        # 4 segments packed into 2 S9 slots (2 HTTP requests).
        assert len(gemini_reqs) == 2
        assert [s.id for s in res.segments] == ["seg-0001", "seg-0002", "seg-0003", "seg-0004"]
        assert [t.segment_id for t in res.timeline] == ["seg-0001", "seg-0002", "seg-0003", "seg-0004"]
        assert all(t.extent == "estimated" for t in res.timeline)

        # Verify audio order: slot 1 (111) precedes slot 2 (222) despite out-of-order completion.
        with wave.open(str(res.run_path / "audio.wav"), "rb") as wf:
            raw_pcm = wf.readframes(wf.getnframes())
        first_sample = struct.unpack_from("<h", raw_pcm, 0)[0]
        second_slot_sample = struct.unpack_from("<h", raw_pcm, 24000 * 2 * protocol.SAMPLE_WIDTH)[0]
        assert (first_sample, second_slot_sample) == (111, 222)
    finally:
        server_order.shutdown()
        server_order.server_close()

    # Part 2: Mid-run fallback from Gemini (slot 2 HTTP 500) to OpenAI re-issues Carol & Dave by segment.
    class GeminiFailSlot2Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            first_text = body["contents"][0]["parts"][0]["text"]
            if "Second pair" in first_text:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"upstream failure"}}')
                return
            pcm = struct.pack("<h", 111) * (24000 * 2)
            blob = _gemini_json_response(pcm)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    class OpenAIFallbackHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                openai_reqs.append(body)
            pcm = struct.pack("<h", 333) * (24000 * 2)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(pcm)))
            self.end_headers()
            self.wfile.write(pcm)

    srv_gm, url_gm = _start_mock_server(GeminiFailSlot2Handler)
    srv_oa, url_oa = _start_mock_server(OpenAIFallbackHandler)
    try:
        routes = catalog.load_catalog()
        routes["gemini:gemini-3.8-flash-tts"] = _route_with_base_url(
            routes,
            "gemini:gemini-3.8-flash-tts",
            url_gm,
            first_chunk_chars=2000,
            chunk_chars=2000,
        )
        routes["openai:gpt-4o-mini-tts"] = _route_with_base_url(
            routes, "openai:gpt-4o-mini-tts", url_oa
        )
        monkeypatch.setenv("OPENAI_API_KEY", "sk-oa-fb-key")

        cfg_fb = copy.deepcopy(cfg)
        cfg_fb["cache"]["enabled"] = False
        cfg_fb["speech"]["fallback_route"] = "openai:gpt-4o-mini-tts"
        cfg_fb["speech"]["max_in_flight"] = 2
        cfg_fb["keys"]["openai"] = {
            "tier": "paid",
            "key_fingerprint": credentials.fingerprint("sk-oa-fb-key"),
        }
        cfg_fb["cast"] = {
            "Carol": {"voices": {"openai": "nova"}},
            "Dave": {"voices": {"openai": "onyx"}},
        }

        res_fb = pipeline.speak(source_text, cfg_fb, today=date(2026, 12, 19), route_catalog=routes)
        assert any("Continuing on openai:gpt-4o-mini-tts" in n for n in res_fb.notices)
        # First 2 segments rendered on Gemini (packed -> estimated); remaining 2 re-issued individually on OpenAI.
        assert [s.route for s in res_fb.segments] == [
            "gemini:gemini-3.8-flash-tts",
            "gemini:gemini-3.8-flash-tts",
            "openai:gpt-4o-mini-tts",
            "openai:gpt-4o-mini-tts",
        ]
        assert [t.extent for t in res_fb.timeline] == ["estimated", "estimated", "", ""]
        assert len(openai_reqs) == 2
        by_input = {r["input"]: r for r in openai_reqs}
        assert by_input["Second pair gamma."]["voice"] == "nova"
        assert by_input["Second pair gamma."]["instructions"] == "low"
        assert by_input["Second pair delta."]["voice"] == "onyx"
        assert by_input["Second pair delta."]["instructions"] == "firm"
    finally:
        srv_gm.shutdown()
        srv_gm.server_close()
        srv_oa.shutdown()
        srv_oa.server_close()


def test_expression_hints_describe_each_route_accurately(tmp_path):
    def _hints_for(toml_body: str) -> dict[str, str]:
        cfg_path = tmp_path / "config.toml"
        cfg_path.write_text(toml_body, encoding="utf-8")
        env = {
            "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
            "XDG_STATE_HOME": str(tmp_path / "state"),
            "XDG_DATA_HOME": str(tmp_path / "data"),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            "XDG_RUNTIME_DIR": str(tmp_path / "run"),
        }
        loaded, _ = config.load(cfg_path, env)
        snap = playback.build_ui_snapshot(loaded, config_path=cfg_path, environ=env)
        hints = snap["cast"]["expression_hints"]
        for text in hints.values():
            assert "\u2014" not in text and "\u00b7" not in text
        return hints

    # Gemini + Kokoro local fallback: exact copy matching S7b spec.
    h_gm_kokoro = _hints_for(
        '[speech]\nroute = "gemini:gemini-3.8-flash-tts"\nlocal_fallback = true\n'
    )
    assert (
        h_gm_kokoro["directed"]
        == "Each speaker gets their own voice, and Gemini plays the mood of each line. "
        "Kokoro keeps the voices and reads the mood plainly."
    )

    # OpenAI without local fallback.
    h_oa_only = _hints_for(
        '[speech]\nroute = "openai:gpt-4o-mini-tts"\nlocal_fallback = false\n'
    )
    assert (
        h_oa_only["directed"]
        == "Each speaker gets their own voice, and OpenAI plays the mood of each line."
    )

    # ElevenLabs + Kokoro local fallback.
    h_el_kokoro = _hints_for(
        '[speech]\nroute = "elevenlabs:eleven-v4"\nlocal_fallback = true\n'
    )
    assert (
        h_el_kokoro["directed"]
        == "Each speaker gets their own voice, and ElevenLabs plays the mood of each line. "
        "Kokoro keeps the voices and reads the mood plainly."
    )

    # OpenRouter ElevenLabs + Kokoro local fallback.
    h_or_el = _hints_for(
        '[speech]\nroute = "openrouter:eleven-v4"\nlocal_fallback = true\n'
    )
    assert (
        h_or_el["directed"]
        == "Each speaker gets their own voice, and ElevenLabs plays the mood of each line. "
        "Kokoro keeps the voices and reads the mood plainly."
    )

    # Local Kokoro alone.
    h_kokoro = _hints_for('[speech]\nroute = "local:kokoro"\n')
    assert (
        h_kokoro["directed"]
        == "Each speaker gets their own voice, with pauses where the scene needs them. "
        "Kokoro reads the mood plainly."
    )
