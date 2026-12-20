"""Tests for fari/script-2 neutral script and fari/brief-1 document brief."""

from __future__ import annotations

import json

import pytest

from fari import script


def test_script2_round_trip_and_canonical_cue_render_key(tmp_path):
    cues_a = (script.PointCue(at=12, cue="pause"), script.PointCue(at=4, cue="sigh"))
    cues_b = ({"at": 4, "cue": "SIGH"}, {"at": 12, "cue": "pause"}, {"at": 4, "cue": "sigh"})
    key_a = script.render_key(
        route="local:kokoro",
        model="kokoro",
        model_revision="v1.0",
        sample_rate=24000,
        lang="a",
        voice_spec="af_heart",
        render_params={"gen_speed": 1.0},
        style="quiet, hesitant",
        cues=cues_a,
        text="Wait. Did you hear it?",
    )
    key_b = script.render_key(
        route="local:kokoro",
        model="kokoro",
        model_revision="v1.0",
        sample_rate=24000,
        lang="a",
        voice_spec="af_heart",
        render_params={"gen_speed": 1.0},
        style="quiet, hesitant",
        cues=cues_b,
        text="Wait. Did you hear it?",
    )
    assert key_a == key_b

    seg = script.Segment(
        id="seg-0001",
        render_key=key_a,
        text="Wait. Did you hear it?",
        speaker="Mara",
        lang="a",
        style="quiet, hesitant",
        cues=cues_a,
        kind="dialogue",
        source_span=(0, 22),
        route="local:kokoro",
    )
    out_path = tmp_path / "script.json"
    script.write_script(out_path, [seg])

    raw = json.loads(out_path.read_text(encoding="utf-8"))
    assert raw["schema"] == "fari/script-2"
    assert raw["segments"][0]["style"] == "quiet, hesitant"
    assert raw["segments"][0]["cues"] == [
        {"at": 4, "cue": "sigh"},
        {"at": 12, "cue": "pause"},
    ]

    loaded = script.read_script(out_path)
    assert loaded == [seg]


def test_point_cue_rejects_invalid_entries():
    with pytest.raises(ValueError):
        script.PointCue.from_dict({"at": -1, "cue": "pause"})
    with pytest.raises(ValueError):
        script.PointCue.from_dict({"at": 3, "cue": ""})
    with pytest.raises(TypeError):
        script.normalize_cues(["pause"])  # type: ignore[list-item]


def test_document_brief_round_trip_and_merge(tmp_path):
    first = script.DocumentBrief(
        kind="short fiction",
        register="close third-person audiobook",
        narrator="narrator",
        cast=[
            script.CastMember(name="narrator", is_narrator=True, voices={"kokoro": "af_heart"}),
            script.CastMember(name="Mara", voice_hint="female, warm"),
        ],
        lexicon={"Oakhaven": "OAK-hay-ven"},
    )
    later = script.DocumentBrief(
        kind="ignored override",
        cast=[
            script.CastMember(name="mara", voice_hint="ignored because already set"),
            script.CastMember(name="Torin", voice_hint="male, gravelly"),
        ],
        lexicon={"Oakhaven": "ignored", "Vael": "VAYL"},
    )
    first.merge(later)

    assert first.kind == "short fiction"
    assert [m.name for m in first.cast] == ["narrator", "Mara", "Torin"]
    assert first.voice_hint_for("Mara") == "female, warm"
    assert first.voice_hint_for("Torin") == "male, gravelly"
    assert first.lexicon == {"Oakhaven": "OAK-hay-ven", "Vael": "VAYL"}
    assert first.prompt_context()["narrator"] == "narrator"

    brief_path = tmp_path / "brief.json"
    script.write_brief(brief_path, first)
    raw = json.loads(brief_path.read_text(encoding="utf-8"))
    assert raw["schema"] == "fari/brief-1"
    loaded = script.read_brief(brief_path)
    assert loaded == first
