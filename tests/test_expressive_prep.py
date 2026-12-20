"""Tests for dialect profiles, expressive prep prompts, JSON parsing, and brief merging."""

from __future__ import annotations

import json
import threading
import time

from fari import dialects, prep, script


def test_dialect_profiles_load_from_toml():
    kokoro = dialects.load_dialect("kokoro")
    plain = dialects.load_dialect("plain")
    assert kokoro.id == "kokoro"
    assert kokoro.cues == ("pause",)
    assert kokoro.honors_delivery is False
    assert len(kokoro.examples) == 2

    assert plain.id == "plain"
    assert plain.cues == ()
    assert plain.honors_delivery is False
    assert len(plain.examples) == 2

    assert dialects.dialect_for_route("local:kokoro").id == "kokoro"
    assert dialects.dialect_for_route("gemini:gemini-3.8-flash-lite-tts").id == "plain"


def test_clean_mode_preserves_request_bodies_byte_for_byte():
    chunk = "The harbour was still at first light."
    assert prep.build_openrouter_body(chunk, "deepseek/deepseek-v4.1-flash-1214") == {
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "provider": {"zdr": True, "data_collection": "deny", "sort": "latency"},
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": prep.JSON_SHAPE},
            {"role": "user", "content": chunk},
        ],
        "reasoning": {"enabled": False},
    }
    assert prep.build_groq_body(chunk, "openai/gpt-oss-20b")["messages"][0]["content"] == prep.JSON_SHAPE
    assert prep.build_openai_body(chunk, "gpt-4o-mini")["messages"][0]["content"] == prep.JSON_SHAPE
    gm = prep.build_gemini_body(chunk, "gemini-3.5-flash-lite")
    assert gm["systemInstruction"]["parts"][0]["text"] == prep.INSTRUCTION + prep.TITLE_INSTRUCTION
    assert prep.build_pi_argv("")[-1] == prep.INSTRUCTION


def test_extract_first_json_object_from_fenced_harness_output():
    raw = (
        "Here is the script:\n```json\n"
        '{"brief": {"kind": "drama", "register": "tense", "cast": [{"name": "Mara", "voice_hint": "female, crisp"}], "lexicon": {}}, '
        '"segments": [{"speaker": "Mara", "delivery": "sharp, hurried", "kind": "dialogue", "text": "Move now.", "cues": []}]}\n'
        "```\nDone."
    )
    segs, brief, _ = prep.parse_expressive_payload(raw, expression="directed")
    assert len(segs) == 1
    assert segs[0].speaker == "Mara"
    assert segs[0].delivery == "sharp, hurried"
    assert segs[0].text == "Move now."
    assert brief is not None
    assert brief.cast[0].name == "Mara"
    assert brief.cast[0].voice_hint == "female, crisp"


def test_speakers_mode_clears_delivery_and_cues():
    raw = json.dumps(
        {
            "brief": {"kind": "scene", "register": "calm", "cast": [], "lexicon": {}},
            "segments": [
                {
                    "speaker": "Mara",
                    "delivery": "urgent, breathless",
                    "kind": "dialogue",
                    "text": "Wait for me.",
                    "cues": [{"at": 4, "cue": "pause"}],
                }
            ],
        }
    )
    segs, _, _ = prep.parse_expressive_payload(raw, expression="speakers")
    assert segs[0].delivery == ""
    assert segs[0].cues == ()


def test_prepare_stream_waits_for_chunk1_brief_and_merges_chunk3_speaker(monkeypatch):
    events: list[tuple[str, int]] = []
    seen_inputs: list[str] = []
    chunk1_done = threading.Event()

    def fake_openrouter(text, model, timeout, api_key=None, effort="lowest", pin=None, on_response=None, instruction=None):
        seen_inputs.append(text)
        if "Chunk one text." in text:
            events.append(("start", 1))
            time.sleep(0.05)
            events.append(("end", 1))
            chunk1_done.set()
            return prep.PrepOutput(
                text=json.dumps(
                    {
                        "title": "Harbour Watch",
                        "brief": {
                            "kind": "short fiction",
                            "register": "calm audiobook",
                            "narrator": "narrator",
                            "cast": [
                                {"name": "narrator", "voice_hint": ""},
                                {"name": "Mara", "voice_hint": "female, warm"},
                            ],
                            "lexicon": {"Oakhaven": "OAK-hay-ven"},
                        },
                        "segments": [
                            {"speaker": "narrator", "delivery": "", "kind": "prose", "text": "Chunk one text.", "cues": []}
                        ],
                    }
                )
            )
        assert chunk1_done.is_set(), "chunk after 1 must wait for chunk 1 brief"
        if "Chunk two text." in text:
            events.append(("start", 2))
            assert "Oakhaven" in text
            return prep.PrepOutput(
                text=json.dumps(
                    {
                        "brief": {"cast": [], "lexicon": {}},
                        "segments": [
                            {"speaker": "Mara", "delivery": "steady, quiet", "kind": "dialogue", "text": "Chunk two text.", "cues": []}
                        ],
                    }
                )
            )
        events.append(("start", 3))
        return prep.PrepOutput(
            text=json.dumps(
                {
                    "brief": {
                        "cast": [{"name": "Torin", "voice_hint": "male, deep"}],
                        "lexicon": {"Vael": "VAYL"},
                    },
                    "segments": [
                        {"speaker": "Torin", "delivery": "rough, hushed", "kind": "dialogue", "text": "Chunk three text.", "cues": []}
                    ],
                }
            )
        )

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_openrouter)
    chunks = ["Chunk one text.", "Chunk two text.", "Chunk three text."]
    results = list(
        prep.prepare_stream(
            chunks,
            "openrouter",
            "deepseek/deepseek-v4.1-flash-1214",
            concurrency=3,
            max_in_flight=3,
            expression="directed",
            dialect="kokoro",
            opening_excerpt="Opening excerpt for Oakhaven scene.",
        )
    )
    assert len(results) == 3
    # Chunk 1 finished before chunk 2 or 3 started.
    end1_pos = events.index(("end", 1))
    assert events.index(("start", 2)) > end1_pos
    assert events.index(("start", 3)) > end1_pos
    # Opening excerpt appeared only in chunk 1 input.
    assert "Opening excerpt for Oakhaven scene." in seen_inputs[0]
    assert "Opening excerpt for Oakhaven scene." not in seen_inputs[1]
    # Final merged brief includes Mara from chunk 1 and Torin + Vael from chunk 3.
    final_brief = results[-1].brief
    assert final_brief is not None
    assert [m.name for m in final_brief.cast] == ["narrator", "Mara", "Torin"]
    assert final_brief.voice_hint_for("Torin") == "male, deep"
    assert final_brief.lexicon == {"Oakhaven": "OAK-hay-ven", "Vael": "VAYL"}
    assert results[0].title == "Harbour Watch"
