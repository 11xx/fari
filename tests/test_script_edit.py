"""Tests for L7 script editing: groups, fari-script/1 text round-trip, edit, show, and render."""

from __future__ import annotations

import copy
import json
import os
import random
import shlex
import stat
import struct
import sys
import threading
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from fari import (
    adapters,
    catalog,
    cli,
    config,
    contract,
    dialects,
    library,
    pipeline,
    prep,
    protocol,
    script,
    script_text,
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


def _make_packed_fixture_spec(
    route: str = "fixture:packed-test",
    *,
    voices: tuple[str, ...] = ("Kore", "Puck", "Charon", "Fenrir"),
    max_chars: int = 4000,
) -> catalog.RouteSpec:
    return catalog.RouteSpec(
        route=route,
        adapter="fixture",
        provider="fixture",
        model="fixture-packed-1",
        sample_rate=24000,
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
        capabilities=("style", "multi_speaker_2"),
    )


class _BatchCountingFixtureAdapter:
    """Fixture adapter that records every SynthesisRequest batch and produces deterministic PCM."""

    def __init__(self, spec: catalog.RouteSpec, *, voice: str | None = None) -> None:
        self.spec = spec
        self.route = spec.route
        self.sample_rate = spec.sample_rate
        self.voice = voice or spec.default_voice or "Kore"
        self.source = "fixture"
        self.use_daemon = False
        self.on_retry = None
        self.last_cost_usd: float | None = 0.0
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
            self.requests.append(request)

        def _gen():
            total_chars = max(1, sum(len(s.text) for s in request.segments))
            samples = max(2400, min(self.sample_rate * 2, total_chars * 80))
            amp = 300 + (sum(ord(ch) for ch in request.text) % 250)
            pcm = struct.pack("<h", amp) * samples
            yield pcm

        yield _gen()


def _write_fake_editor(tmp_path: Path, body: str) -> Path:
    editor_py = tmp_path / "fake_editor.py"
    editor_py.write_text(body, encoding="utf-8")
    return editor_py


def _editor_cmd_str(script_path: Path, *extra_args: str) -> str:
    return " ".join(shlex.quote(tok) for tok in (sys.executable, str(script_path), *extra_args))


def _seed_three_group_reading(
    monkeypatch,
    tmp_path: Path,
    *,
    voices: tuple[str, ...] = ("Kore", "Puck", "Charon", "Fenrir"),
) -> tuple[Path, library.Reading, str, _BatchCountingFixtureAdapter, dict[str, catalog.RouteSpec]]:
    """Create a 3-group expressive reading via live speak on a packed fixture route."""
    proj = tmp_path / "proj"
    library.init_root(proj)

    spec = _make_packed_fixture_spec(voices=voices)
    route_cat = {**catalog.load_catalog(), spec.route: spec}
    adapter = _BatchCountingFixtureAdapter(spec)

    monkeypatch.setattr(catalog, "load_catalog", lambda *a, **k: route_cat)
    monkeypatch.setattr(adapters, "resolve", lambda cfg, **kw: adapter)

    # 3 distinct chunks that each produce 2 segments in their own group.
    chunk_scripts = [
        (
            script.DocumentBrief(
                kind="fiction",
                register="intimate",
                narrator="narrator",
                cast=[
                    script.CastMember(name="narrator", is_narrator=True),
                    script.CastMember(name="Alice", voice_hint="female, bright"),
                    script.CastMember(name="Bob", voice_hint="male, deep"),
                ],
                lexicon={"Oakhaven": "OAK-hay-ven"},
            ),
            (
                prep.PreparedSegment(
                    speaker="narrator",
                    delivery="",
                    kind="heading",
                    text="Chapter One",
                    cues=(),
                ),
                prep.PreparedSegment(
                    speaker="Alice",
                    delivery="whispering",
                    kind="dialogue",
                    text="Are you awake? I heard something in Oakhaven.",
                    cues=(script.PointCue(at=15, cue="pause"),),
                ),
            ),
        ),
        (
            None,
            (
                prep.PreparedSegment(
                    speaker="narrator",
                    delivery="",
                    kind="prose",
                    text="The floorboards creaked softly in the hall.",
                    cues=(),
                ),
                prep.PreparedSegment(
                    speaker="Alice",
                    delivery="tense",
                    kind="dialogue",
                    text="Listen closely to the corridor.",
                    cues=(),
                ),
            ),
        ),
        (
            None,
            (
                prep.PreparedSegment(
                    speaker="narrator",
                    delivery="",
                    kind="prose",
                    text="Outside the rain kept falling.",
                    cues=(),
                ),
                prep.PreparedSegment(
                    speaker="Bob",
                    delivery="calm",
                    kind="dialogue",
                    text="It is only the wind against the shutter.",
                    cues=(),
                ),
            ),
        ),
    ]
    prep_calls: list[str] = []

    def _fake_prepare(text: str, *args: Any, **kwargs: Any) -> prep.Preparation:
        idx = len(prep_calls)
        prep_calls.append(text)
        brief_obj, segs = chunk_scripts[idx]
        return prep.Preparation(
            text="\n\n".join(s.text for s in segs),
            requested_backend="openrouter",
            applied_backend="openrouter",
            accepted=True,
            model="fake/model",
            segments=segs,
            brief=brief_obj,
        )

    monkeypatch.setattr(prep, "prepare", _fake_prepare)
    monkeypatch.setattr(prep, "available", lambda backend, *a, **k: True)
    monkeypatch.setattr(
        prep,
        "resolve_prep_targets",
        lambda cfg: (
            prep.PrepTarget(backend="openrouter", model="fake/model", effort="lowest", entry_id="openrouter:fake/model"),
            None,
            "",
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "_check_prep_policies",
        lambda *a, **k: {},
    )
    monkeypatch.setattr(prep, "prep_config_errors", lambda cfg: [])

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "directed"
    cfg["prep"]["enabled"] = True
    cfg["prep"]["first_chunk_chars"] = 45
    cfg["prep"]["chunk_chars"] = 50
    cfg["prep"]["max_in_flight"] = 1

    # Three paragraphs sized so ramp() produces exactly 3 chunks.
    source_text = (
        "First opening paragraph with forty chars.\n\n"
        "Second middle paragraph right about forty five.\n\n"
        "Third closing paragraph right about forty five."
    )
    res = pipeline.speak(
        source_text,
        cfg,
        play=False,
        root=proj,
        route_catalog=route_cat,
    )
    assert res.reading_id is not None
    assert res.script_id is not None
    assert len(prep_calls) == 3
    reading = library.Reading.open(proj, res.reading_id)
    return proj, reading, res.script_id, adapter, route_cat


# ---------------------------------------------------------------------------
# 1. Segment.group schema & fari-script/1 round-trip property tests
# ---------------------------------------------------------------------------


def test_segment_group_schema_write_and_legacy_read(tmp_path):
    seg = script.Segment(
        id="seg-0001",
        render_key="sha256:abc",
        text="Hello.",
        speaker="Narrator",
        group=3,
    )
    path = tmp_path / "script.json"
    script.write_script(path, [seg])
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema"] == "fari/script-2"
    assert raw["segments"][0]["group"] == 3
    assert script.read_script(path) == [seg]

    # Legacy script.json without a "group" field still reads cleanly.
    del raw["segments"][0]["group"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = script.read_script(path)
    assert loaded[0].group == 1

    # Re-writing always writes "group".
    script.write_script(path, loaded)
    rewritten = json.loads(path.read_text(encoding="utf-8"))
    assert rewritten["segments"][0]["group"] == 1


def test_script_text_round_trip_property_generated_scripts():
    rng = random.Random(20261220)
    speakers = [
        "Narrator",
        "Alice",
        "Dr. O'Brien",
        "Voice | Two",
        "Speaker [A]",
        "Slash \\ Name",
    ]
    deliveries = [
        "",
        "",
        "whispering",
        "calm, measured",
        "soft | slow",
        "kind=tricky",
        "path\\tone",
        "aside [quiet]",
    ]
    kinds = sorted(script.KNOWN_KINDS)
    cues_pool = sorted(script.KNOWN_CUES)
    fragments = [
        "It was late.",
        "Are you awake?",
        "Use {x} and {{y}} literally.",
        "Curly } and { lone braces.",
        "Fake {pause} tag as text.",
        "A second sentence follows here.",
        "Hold the lantern higher, please.",
        "Words with [inline] brackets stay prose.",
        "Numbers 1, 2, 3.",
    ]

    for case_idx in range(250):
        num_groups = rng.randint(1, 5)
        generated: list[script_text.ParsedSegment] = []
        for grp in range(1, num_groups + 1):
            segs_in_group = rng.randint(1, 4)
            for _ in range(segs_in_group):
                speaker = rng.choice(speakers)
                delivery = rng.choice(deliveries)
                kind = rng.choice(kinds)
                # Build single-line, multi-line, or multi-paragraph text.
                para_count = rng.randint(1, 3)
                paragraphs: list[str] = []
                for _p in range(para_count):
                    line_count = rng.randint(1, 2)
                    p_lines = [
                        " ".join(rng.choices(fragments, k=rng.randint(1, 3)))
                        for _l in range(line_count)
                    ]
                    paragraphs.append("\n".join(p_lines))
                text = "\n\n".join(paragraphs)

                # Generate cues at start (0), middle, and end (len(text)).
                cue_list: list[script.PointCue] = []
                if rng.random() < 0.35:
                    cue_list.append(script.PointCue(at=0, cue=rng.choice(cues_pool)))
                for _c in range(rng.randint(0, 3)):
                    cue_list.append(
                        script.PointCue(at=rng.randint(0, len(text)), cue=rng.choice(cues_pool))
                    )
                if rng.random() < 0.35:
                    cue_list.append(script.PointCue(at=len(text), cue=rng.choice(cues_pool)))

                generated.append(
                    script_text.ParsedSegment(
                        speaker=speaker,
                        delivery=delivery,
                        kind=kind,
                        text=text,
                        cues=script.normalize_cues(cue_list),
                        group=grp,
                    )
                )

        brief = script.DocumentBrief(
            cast=[script.CastMember(name="Narrator", is_narrator=True), script.CastMember(name="Alice", voice_hint="bright")]
        )
        rendered = script_text.to_text(
            generated,
            reading_id=f"reading_case{case_idx}",
            script_id=f"script_case{case_idx}",
            brief=brief,
        )
        parsed = script_text.from_text(rendered)
        assert parsed == generated, f"round-trip mismatch on case {case_idx}:\n{rendered}"


def test_script_text_cues_adjacent_to_literal_braces_round_trip():
    cases = [
        script_text.ParsedSegment(
            speaker="Narrator",
            text="a{b}",
            cues=(
                script.PointCue(at=0, cue="sigh"),
                script.PointCue(at=1, cue="pause"),
                script.PointCue(at=2, cue="laugh"),
                script.PointCue(at=3, cue="gasp"),
                script.PointCue(at=4, cue="breath"),
            ),
            group=1,
        ),
        script_text.ParsedSegment(
            speaker="Alice",
            delivery="soft | tense",
            kind="dialogue",
            text="{{pause}}\n\nSecond paragraph.",
            cues=(script.PointCue(at=0, cue="cough"), script.PointCue(at=9, cue="long_pause")),
            group=2,
        ),
    ]
    rendered = script_text.to_text(cases)
    assert script_text.from_text(rendered) == cases


@pytest.mark.parametrize(
    ("doc", "expected_line", "reason_substr"),
    [
        ("# only comments\n\n", 1, "no segments"),
        ("# comment\n\nOrphan prose line\n", 3, "segment header"),
        ("# comment\n---\n[Narrator]\nHi\n", 2, "before any segment"),
        ("[Narrator]\nHi\n\n---\n\n---\n[Narrator]\nBye\n", 6, "empty group"),
        ("[Narrator]\nHi\n\n---\n", 4, "trailing group separator"),
        ("[Narrator | whispering\nHi\n", 1, "unclosed segment header"),
        ("[]\nHi\n", 1, "speaker name"),
        ("[ | whispering]\nHi\n", 1, "speaker name"),
        ("[Narrator | ]\nHi\n", 1, "empty field"),
        ("[Narrator | | kind=heading]\nHi\n", 1, "empty delivery"),
        ("[Narrator | a | b | c]\nHi\n", 1, "too many"),
        ("[Narrator | quiet | mood=sad]\nHi\n", 1, "kind=<kind>"),
        ("[Narrator | kind=]\nHi\n", 1, "empty segment kind"),
        ("[Narrator | kind=limerick]\nHi\n", 1, "unknown segment kind"),
        ("[Narrator | bad\\ ]\nHi\n", 1, "dangling backslash"),
        ("[Narrator]\n\n[Alice]\nHello\n", 1, "no text"),
        ("[Narrator]\n{pause}\n", 1, "cannot be empty"),
        ("[Narrator]\nLine one.\n# a comment\nLine two {applause}.\n", 4, "unknown cue"),
        ("[Narrator]\nLine one.\nEmpty {} here.\n", 3, "empty cue"),
        ("[Narrator]\nLine one.\nBroken {pause here.\n", 3, "unclosed '{'"),
        ("[Narrator]\nLine one.\nStray } here.\n", 3, "stray '}'"),
    ],
)
def test_script_text_parse_errors_report_exact_line(doc: str, expected_line: int, reason_substr: str):
    with pytest.raises(script_text.ScriptParseError) as exc_info:
        script_text.from_text(doc)
    assert exc_info.value.line == expected_line
    assert reason_substr in exc_info.value.reason.lower()
    assert f"line {expected_line}:" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 2. Batching never spans a group / prep chunk boundary
# ---------------------------------------------------------------------------


def test_live_speak_batches_never_span_prep_chunk_boundary(monkeypatch, tmp_path):
    proj = tmp_path / "proj"
    library.init_root(proj)

    spec = _make_packed_fixture_spec()
    route_cat = {**catalog.load_catalog(), spec.route: spec}
    adapter = _BatchCountingFixtureAdapter(spec)

    monkeypatch.setattr(catalog, "load_catalog", lambda *a, **k: route_cat)
    monkeypatch.setattr(adapters, "resolve", lambda cfg, **kw: adapter)

    # Two prep chunks, each with two short segments using the SAME 2 speakers
    # (well within max_speakers=2 and max_chars=4000). Without the group
    # boundary guard, re-render (or queued multi-chunk segments) would pack all 4
    # segments into one batch.
    chunks_out = [
        (
            script.DocumentBrief(
                narrator="narrator",
                cast=[
                    script.CastMember(name="narrator", is_narrator=True),
                    script.CastMember(name="Alice"),
                ],
            ),
            (
                prep.PreparedSegment("narrator", "", "prose", "Chunk one line one."),
                prep.PreparedSegment("Alice", "warm", "dialogue", "Chunk one line two."),
            ),
        ),
        (
            None,
            (
                prep.PreparedSegment("narrator", "", "prose", "Chunk two line one."),
                prep.PreparedSegment("Alice", "warm", "dialogue", "Chunk two line two."),
            ),
        ),
    ]
    seen_chunks = 0

    def _fake_prepare(text: str, *args: Any, **kwargs: Any) -> prep.Preparation:
        nonlocal seen_chunks
        brief_obj, segs = chunks_out[seen_chunks]
        seen_chunks += 1
        return prep.Preparation(
            text="\n\n".join(s.text for s in segs),
            requested_backend="openrouter",
            applied_backend="openrouter",
            accepted=True,
            model="fake/model",
            segments=segs,
            brief=brief_obj,
        )

    monkeypatch.setattr(prep, "prepare", _fake_prepare)
    monkeypatch.setattr(prep, "available", lambda *a, **k: True)
    monkeypatch.setattr(
        prep,
        "resolve_prep_targets",
        lambda cfg: (
            prep.PrepTarget(backend="openrouter", model="fake/model", effort="lowest", entry_id="openrouter:fake/model"),
            None,
            "",
        ),
    )
    monkeypatch.setattr(pipeline, "_check_prep_policies", lambda *a, **k: {})
    monkeypatch.setattr(prep, "prep_config_errors", lambda cfg: [])

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = False
    cfg["speech"]["expression"] = "directed"
    cfg["prep"]["enabled"] = True
    cfg["prep"]["first_chunk_chars"] = 40
    cfg["prep"]["chunk_chars"] = 50

    source_text = (
        "Chunk one text right around forty chars.\n\n"
        "Chunk two text right around forty chars."
    )
    res = pipeline.speak(source_text, cfg, play=False, root=proj, route_catalog=route_cat)
    assert seen_chunks == 2
    assert len(adapter.requests) == 2
    # Each batch packs the 2 segments within its chunk, and never crosses chunks.
    assert [len(req.segments) for req in adapter.requests] == [2, 2]
    assert {seg.group for seg in adapter.requests[0].segments} == {1}
    assert {seg.group for seg in adapter.requests[1].segments} == {2}

    # Verify script.json persisted the group indices.
    reading = library.Reading.open(proj, res.reading_id)
    saved = script.read_script(reading.script_dir(res.script_id) / "script.json")
    assert [seg.group for seg in saved] == [1, 1, 2, 2]

    # Now re-render with audio cache cleared: all 4 segments are queued at once,
    # and batches still MUST NOT cross the group boundary.
    adapter.requests.clear()
    cfg["cache"]["enabled"] = False
    pipeline.render_script(reading, res.script_id, cfg, play=False, route_catalog=route_cat)
    assert len(adapter.requests) == 2
    assert [len(req.segments) for req in adapter.requests] == [2, 2]
    assert {seg.group for seg in adapter.requests[0].segments} == {1}
    assert {seg.group for seg in adapter.requests[1].segments} == {2}


# ---------------------------------------------------------------------------
# 3 & 4 & 5. fari script show, edit, render, audio cache reuse, --script
# ---------------------------------------------------------------------------


def test_script_edit_render_cache_reuse_and_show(monkeypatch, capsys, tmp_path):
    proj, reading, v1_id, adapter, route_cat = _seed_three_group_reading(monkeypatch, tmp_path)
    assert len(adapter.requests) == 3
    assert [{s.group for s in req.segments} for req in adapter.requests] == [{1}, {2}, {3}]

    # Record immutable v1 bytes before any edit.
    v1_script_path = reading.script_dir(v1_id) / "script.json"
    v1_brief_path = reading.script_dir(v1_id) / "brief.json"
    v1_script_bytes = v1_script_path.read_bytes()
    v1_brief_bytes = v1_brief_path.read_bytes()

    # Check fari script show --json shape.
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "show", "--json"])
    assert code == 0, err
    env = json.loads(out)
    assert env["schema"] == "fari.result/1"
    assert env["ok"] is True
    assert set(env["result"].keys()) == {"reading_id", "script_id", "text"}
    assert env["result"]["reading_id"] == reading.id
    assert env["result"]["script_id"] == v1_id
    assert "# fari-script/1" in env["result"]["text"]
    assert "[Alice | whispering | kind=dialogue]" in env["result"]["text"]
    assert "[narrator | kind=heading]" in env["result"]["text"]
    assert "---" in env["result"]["text"]

    # Check plain fari script show matches JSON text.
    code, plain_out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "show"])
    assert code == 0, err
    assert plain_out == env["result"]["text"]

    # Check readings --json reports script_count == 1.
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "readings", "--json"])
    assert code == 0, err
    readings_env = json.loads(out)
    assert readings_env["result"][0]["script_count"] == 1

    # Fake editor verifies permissions (dir 0700, file 0600) and edits one segment in group 2.
    perm_record = tmp_path / "perm.json"
    editor_py = _write_fake_editor(
        tmp_path,
        f"""
import json, os, stat, sys
from pathlib import Path

mode = sys.argv[1]
target = Path(sys.argv[2])
Path({str(perm_record)!r}).write_text(json.dumps({{
    "path": str(target),
    "dir_mode": stat.S_IMODE(target.parent.stat().st_mode),
    "file_mode": stat.S_IMODE(target.stat().st_mode),
}}), encoding="utf-8")

if mode == "edit_group2":
    content = target.read_text(encoding="utf-8")
    updated = content.replace(
        "The floorboards creaked softly in the hall.",
        "The wooden floorboards creaked loudly in the hall.",
    )
    assert updated != content
    target.write_text(updated, encoding="utf-8")
elif mode == "unchanged":
    pass
elif mode == "empty":
    target.write_text("", encoding="utf-8")
elif mode == "nonzero":
    sys.exit(1)
elif mode == "bad_syntax":
    content = target.read_text(encoding="utf-8")
    target.write_text(content + "\\n[Alice]\\nBad {{not_a_cue}} here.\\n".replace("{{{{", "{{").replace("}}}}", "}}"), encoding="utf-8")
""",
    )

    monkeypatch.delenv("VISUAL", raising=False)

    # 1) Unchanged save -> "no changes", exit 0, temp file removed.
    monkeypatch.setenv("EDITOR", _editor_cmd_str(editor_py, "unchanged"))
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "edit"])
    assert code == 0, err
    assert "no changes" in out
    perm_info = json.loads(perm_record.read_text(encoding="utf-8"))
    assert perm_info["dir_mode"] == 0o700
    assert perm_info["file_mode"] == 0o600
    assert not Path(perm_info["path"]).exists()

    # 2) Emptied file -> "no changes", exit 0, temp file removed.
    monkeypatch.setenv("EDITOR", _editor_cmd_str(editor_py, "empty"))
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "edit"])
    assert code == 0, err
    assert "no changes" in out
    assert not Path(json.loads(perm_record.read_text(encoding="utf-8"))["path"]).exists()

    # 3) Nonzero editor exit -> "no changes", exit 0.
    monkeypatch.setenv("EDITOR", _editor_cmd_str(editor_py, "nonzero"))
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "edit"])
    assert code == 0, err
    assert "no changes" in out

    # Verify still only 1 script version.
    reading = library.Reading.open(proj, reading.id)
    assert len(reading.manifest["scripts"]) == 1

    # 4) Edit group 2 -> creates new script v2 with parent == v1.
    monkeypatch.setenv("EDITOR", _editor_cmd_str(editor_py, "edit_group2"))
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "edit"])
    assert code == 0, err
    v2_id = out.strip()
    assert v2_id.startswith("script_")
    assert v2_id != v1_id
    assert not Path(json.loads(perm_record.read_text(encoding="utf-8"))["path"]).exists()

    # Verify reading.json scripts list, immutability of v1, and v2 contents.
    reading = library.Reading.open(proj, reading.id)
    assert len(reading.manifest["scripts"]) == 2
    assert reading.manifest["scripts"][1]["id"] == v2_id
    assert reading.manifest["scripts"][1]["parent"] == v1_id
    assert v1_script_path.read_bytes() == v1_script_bytes
    assert v1_brief_path.read_bytes() == v1_brief_bytes

    v2_segments = script.read_script(reading.script_dir(v2_id) / "script.json")
    assert all(seg.render_key == "" for seg in v2_segments)
    assert [seg.group for seg in v2_segments] == [1, 1, 2, 2, 3, 3]
    assert v2_segments[2].text == "The wooden floorboards creaked loudly in the hall."

    # readings --json now reports script_count == 2.
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "readings", "--json"])
    assert code == 0, err
    assert json.loads(out)["result"][0]["script_count"] == 2

    # fari script show without --script still shows newest take's script (v1);
    # --script selects v2 explicitly.
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "show", "--json"])
    assert code == 0
    assert json.loads(out)["result"]["script_id"] == v1_id

    code, out, err = _run_cli(
        monkeypatch, capsys, ["--root", str(proj), "script", "show", "--script", v2_id, "--json"]
    )
    assert code == 0
    assert json.loads(out)["result"]["script_id"] == v2_id
    assert "wooden floorboards" in json.loads(out)["result"]["text"]

    # 5) fari script render after the edit:
    # Ensure prep is NEVER called during render, and ONLY group 2 hits the adapter!
    def _fail_if_prep_called(*a: Any, **k: Any) -> Any:
        raise AssertionError("prep must not run during script render")

    monkeypatch.setattr(prep, "prepare", _fail_if_prep_called)
    adapter.requests.clear()

    v2_script_before_render = (reading.script_dir(v2_id) / "script.json").read_bytes()
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root",
            str(proj),
            "script",
            "render",
            "--route",
            "fixture:packed-test",
            "--no-play",
            "--json",
        ],
    )
    assert code == 0, err
    render_env = json.loads(out)
    assert render_env["schema"] == "fari.result/1"
    assert render_env["ok"] is True
    render_res = render_env["result"]
    assert set(render_res) - contract.SPEAK_RESULT_OPTIONAL_FIELDS == contract.SPEAK_RESULT_FIELDS
    assert render_res["reading_id"] == reading.id
    assert render_res["script_id"] == v2_id
    assert render_res["outcome"] == "complete"
    # Groups 1 (2 segs) and 3 (2 segs) hit the audio cache = 4 cached segments!
    assert render_res["cached_segments"] == 4
    # Exactly 1 adapter call, and ONLY for group 2!
    assert len(adapter.requests) == 1
    assert {seg.group for seg in adapter.requests[0].segments} == {2}
    assert any("wooden floorboards" in seg.text for seg in adapter.requests[0].segments)

    # New take manifest points at v2, and v2 script.json remains immutable.
    new_take = library.Take.open_path(Path(render_res["take_path"]), root=proj)
    assert new_take.script_id == v2_id
    assert (reading.script_dir(v2_id) / "script.json").read_bytes() == v2_script_before_render

    # Now fari script show defaults to newest take's script (v2), and --script v1 selects older v1!
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "show", "--json"])
    assert code == 0
    assert json.loads(out)["result"]["script_id"] == v2_id

    code, out, err = _run_cli(
        monkeypatch, capsys, ["--root", str(proj), "script", "show", "--script", v1_id, "--json"]
    )
    assert code == 0
    assert json.loads(out)["result"]["script_id"] == v1_id
    assert "wooden floorboards" not in json.loads(out)["result"]["text"]

    # Rendering older version v1 via --script v1 hits cache for ALL 3 groups (0 adapter calls)!
    adapter.requests.clear()
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root",
            str(proj),
            "script",
            "render",
            "--script",
            v1_id,
            "--route",
            "fixture:packed-test",
            "--no-play",
            "--json",
        ],
    )
    assert code == 0, err
    older_res = json.loads(out)["result"]
    assert older_res["script_id"] == v1_id
    assert older_res["cached_segments"] == 6
    assert len(adapter.requests) == 0


def test_script_edit_parse_error_reopens_with_tty_and_exits_2_without_tty(
    monkeypatch, capsys, tmp_path
):
    proj, reading, v1_id, adapter, route_cat = _seed_three_group_reading(monkeypatch, tmp_path)
    monkeypatch.delenv("VISUAL", raising=False)

    # Editor that introduces a parse error on run 1, verifies the prepended
    # `# error: line N: ...` comment on run 2, and fixes it.
    state_file = tmp_path / "editor_runs.json"
    editor_py = _write_fake_editor(
        tmp_path,
        f"""
import json, sys
from pathlib import Path

state_path = Path({str(state_file)!r})
state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {{"runs": 0, "seen_error": ""}}
state["runs"] += 1

target = Path(sys.argv[1])
content = target.read_text(encoding="utf-8")

if state["runs"] == 1:
    updated = content.replace("Chapter One", "Chapter One {{bogus_cue}}".replace("{{{{", "{{").replace("}}}}", "}}"))
    target.write_text(updated, encoding="utf-8")
else:
    first_line = content.splitlines()[0] if content.splitlines() else ""
    state["seen_error"] = first_line
    fixed = content.replace("{{bogus_cue}}".replace("{{{{", "{{").replace("}}}}", "}}"), "{{pause}}".replace("{{{{", "{{").replace("}}}}", "}}"))
    target.write_text(fixed, encoding="utf-8")

state_path.write_text(json.dumps(state), encoding="utf-8")
""",
    )
    monkeypatch.setenv("EDITOR", _editor_cmd_str(editor_py))

    # 1) Without a TTY, a parse error exits 2 immediately without reopening.
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "edit"])
    assert code == 2
    assert "line" in err.lower()
    assert "bogus_cue" in err
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state["runs"] == 1

    # 2) With a TTY, the file is reopened with `# error: line N: ...` and fixed on run 2.
    state_file.unlink()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "edit"])
    assert code == 0, err
    v2_id = out.strip()
    assert v2_id.startswith("script_")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state["runs"] == 2
    assert state["seen_error"].startswith("# error: line ")
    assert "bogus_cue" in state["seen_error"]

    reloaded = script.read_script(reading.script_dir(v2_id) / "script.json")
    assert reloaded[0].cues == (script.PointCue(at=12, cue="pause"),)


# ---------------------------------------------------------------------------
# 6. Re-cast: renamed speaker gets a voice from the caster and take freezes it
# ---------------------------------------------------------------------------


def test_script_edit_renamed_speaker_recasts_and_freezes_cast(monkeypatch, capsys, tmp_path):
    proj, reading, v1_id, adapter, route_cat = _seed_three_group_reading(
        monkeypatch,
        tmp_path,
        voices=("Kore", "Puck", "Charon", "Fenrir"),
    )
    monkeypatch.delenv("VISUAL", raising=False)

    # Rename Alice -> Zelda in the edit.
    editor_py = _write_fake_editor(
        tmp_path,
        """
import sys
from pathlib import Path

target = Path(sys.argv[1])
content = target.read_text(encoding="utf-8")
updated = content.replace("[Alice |", "[Zelda |")
assert updated != content
target.write_text(updated, encoding="utf-8")
""",
    )
    monkeypatch.setenv("EDITOR", _editor_cmd_str(editor_py))

    # Use --render on edit directly to also verify `fari script edit --render`.
    adapter.requests.clear()
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root",
            str(proj),
            "script",
            "edit",
            "--render",
            "--route",
            "fixture:packed-test",
            "--no-play",
            "--json",
        ],
    )
    assert code == 0, err
    env = json.loads(out)
    assert env["ok"] is True
    res = env["result"]
    v2_id = res["script_id"]
    assert v2_id != v1_id

    # Check brief.json in v2: Alice stays (with her hint), Zelda added with no voice hint.
    v2_brief = script.read_brief(reading.script_dir(v2_id) / "brief.json")
    assert v2_brief is not None
    brief_by_name = {m.name: m for m in v2_brief.cast}
    assert "Alice" in brief_by_name
    assert brief_by_name["Alice"].voice_hint == "female, bright"
    assert "Zelda" in brief_by_name
    assert brief_by_name["Zelda"].voice_hint == ""

    # Check frozen cast in the new take: Zelda has a roster voice distinct from narrator & Bob.
    take = library.Take.open_path(Path(res["take_path"]), root=proj)
    assert take.script_id == v2_id
    frozen = take.manifest["cast"]
    assert "Zelda" in frozen
    assert frozen["Zelda"]["family"] == "fixture"
    assert frozen["Zelda"]["voice"] in {"Kore", "Puck", "Charon", "Fenrir"}
    assert frozen["Zelda"]["voice"] != frozen["narrator"]["voice"]
    assert frozen["Zelda"]["voice"] != frozen["Bob"]["voice"]

    # Group 3 (narrator + Bob) was untouched and Bob kept his voice -> cache hit!
    assert res["cached_segments"] == 2
    assert len(adapter.requests) == 2
    assert [{s.group for s in req.segments} for req in adapter.requests] == [{1}, {2}]


def test_script_render_applies_dialect_cue_filtering_and_ref_lookup(monkeypatch, capsys, tmp_path):
    proj, reading, v1_id, adapter, route_cat = _seed_three_group_reading(monkeypatch, tmp_path)
    monkeypatch.delenv("VISUAL", raising=False)

    # Add a `{laugh}` cue and a `{pause}` cue in group 2.
    editor_py = _write_fake_editor(
        tmp_path,
        """
import sys
from pathlib import Path

target = Path(sys.argv[1])
content = target.read_text(encoding="utf-8")
updated = content.replace(
    "Listen closely to the corridor.",
    "Listen {pause} closely {laugh} to the corridor.",
)
assert updated != content
target.write_text(updated, encoding="utf-8")
""",
    )
    monkeypatch.setenv("EDITOR", _editor_cmd_str(editor_py))

    # Lookup by reading random prefix (the last 16 chars of the TypeID suffix).
    prefix = reading.id.rsplit("_", 1)[1][10:18]
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "edit", prefix])
    assert code == 0, err
    v2_id = out.strip()

    # Render on fixture:packed-test (plain dialect -> allowed_cues == frozenset()).
    # Both {pause} and {laugh} are filtered out, and whitespace-normalized text
    # matches the cached original so group 2 even hits the audio cache!
    adapter.requests.clear()
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root",
            str(proj),
            "script",
            "render",
            str(reading.path),
            "--route",
            "fixture:packed-test",
            "--no-play",
            "--json",
        ],
    )
    assert code == 0, err
    assert json.loads(out)["result"]["cached_segments"] == 6
    assert len(adapter.requests) == 0

    # With a route that uses the Kokoro dialect (allows only {pause}, drops {laugh})
    # and a fresh word change so it is not cached, verify dialect cue filtering directly.
    editor_word = _write_fake_editor(
        tmp_path,
        """
import sys
from pathlib import Path

target = Path(sys.argv[1])
content = target.read_text(encoding="utf-8")
updated = content.replace(
    "Listen {pause} closely {laugh} to the corridor.",
    "Hark {pause} closely {laugh} to the corridor.",
)
assert updated != content
target.write_text(updated, encoding="utf-8")
""",
    )
    monkeypatch.setenv("EDITOR", _editor_cmd_str(editor_word))
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "edit", reading.id])
    assert code == 0, err

    kokoro_like_spec = catalog.RouteSpec(
        route="local:kokoro",
        adapter="fixture",
        provider="local",
        model="kokoro-test",
        sample_rate=24000,
        max_chars=4000,
        chunk_chars=1200,
        first_chunk_chars=300,
        chars_per_second=15.0,
        price_unit="none",
        privacy=catalog.PrivacyClaims(
            training_claim="none",
            retention_claim="zero",
            observed_on=date(2026, 12, 18),
        ),
        default_voice="af_heart",
        voices=("af_heart", "bf_emma", "am_adam"),
    )
    kokoro_adapter = _BatchCountingFixtureAdapter(kokoro_like_spec)
    kokoro_cat = {**route_cat, "local:kokoro": kokoro_like_spec}
    monkeypatch.setattr(catalog, "load_catalog", lambda *a, **k: kokoro_cat)
    monkeypatch.setattr(adapters, "resolve", lambda cfg, **kw: kokoro_adapter)
    monkeypatch.setattr(
        "fari.casting.installed_kokoro_voices",
        lambda voices, **kw: list(voices),
    )

    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root",
            str(proj),
            "script",
            "render",
            reading.id,
            "--route",
            "local:kokoro",
            "--no-play",
            "--json",
        ],
    )
    assert code == 0, err
    hark_segs = [
        seg
        for req in kokoro_adapter.requests
        for seg in req.segments
        if "Hark" in seg.text
    ]
    assert len(hark_segs) == 1
    assert [c.cue for c in hark_segs[0].cues] == ["pause"]

    # Verify VISUAL env precedence over EDITOR.
    visual_py = _write_fake_editor(
        tmp_path,
        """
import sys
from pathlib import Path
# Exit 0 without changing to prove VISUAL was chosen instead of EDITOR.
""",
    )
    monkeypatch.setenv("VISUAL", _editor_cmd_str(visual_py))
    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "edit", reading.id])
    assert code == 0
    assert "no changes" in out


def test_script_edit_and_render_on_plain_speak_and_keep_levels(monkeypatch, capsys, tmp_path):
    proj = tmp_path / "proj"
    library.init_root(proj)

    spec = _make_packed_fixture_spec(route="fixture:plain-test")
    route_cat = {**catalog.load_catalog(), spec.route: spec}
    adapter = _BatchCountingFixtureAdapter(spec)
    monkeypatch.setattr(catalog, "load_catalog", lambda *a, **k: route_cat)
    monkeypatch.setattr(adapters, "resolve", lambda cfg, **kw: adapter)

    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"]["route"] = spec.route
    cfg["speech"]["play"] = False
    cfg["prep"]["enabled"] = False
    cfg["prep"]["first_chunk_chars"] = 35
    cfg["prep"]["chunk_chars"] = 40

    source_text = (
        "Alpha group one text right here.\n\n"
        "Bravo group two text right here.\n\n"
        "Charlie group three text right here."
    )
    res = pipeline.speak(source_text, cfg, play=False, root=proj, route_catalog=route_cat)
    assert res.reading_id is not None and res.script_id is not None
    assert len(adapter.requests) == 3

    monkeypatch.delenv("VISUAL", raising=False)
    editor_py = _write_fake_editor(
        tmp_path,
        """
import sys
from pathlib import Path

target = Path(sys.argv[1])
content = target.read_text(encoding="utf-8")
updated = content.replace("Bravo group two text right here.", "Bravo edited group two text.")
assert updated != content
target.write_text(updated, encoding="utf-8")
""",
    )
    monkeypatch.setenv("EDITOR", _editor_cmd_str(editor_py))

    code, out, err = _run_cli(monkeypatch, capsys, ["--root", str(proj), "script", "edit"])
    assert code == 0, err
    v2_id = out.strip()
    assert v2_id.startswith("script_")

    # Render with --keep text: hits audio cache for groups 1 and 3, writes no audio file.
    adapter.requests.clear()
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root",
            str(proj),
            "script",
            "render",
            "--route",
            spec.route,
            "--keep",
            "text",
            "--no-play",
            "--json",
        ],
    )
    assert code == 0, err
    text_res = json.loads(out)["result"]
    assert text_res["keep"] == "text"
    assert text_res["audio_path"] is None
    assert text_res["script_id"] == v2_id
    assert text_res["cached_segments"] == 2
    assert len(adapter.requests) == 1
    assert adapter.requests[0].segments[0].text == "Bravo edited group two text."

    # A reading whose newest take is keep=text can still be inspected with `script show`.
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        ["--root", str(proj), "script", "show", res.reading_id, "--json"],
    )
    assert code == 0, err
    assert json.loads(out)["result"]["script_id"] == v2_id

    # Render with --keep nothing creates no take in the library.
    reading_before = library.Reading.open(proj, res.reading_id)
    takes_before = list(reading_before.manifest["takes"])
    code, out, err = _run_cli(
        monkeypatch,
        capsys,
        [
            "--root",
            str(proj),
            "script",
            "render",
            "--route",
            spec.route,
            "--keep",
            "nothing",
            "--no-play",
            "--json",
        ],
    )
    assert code == 0, err
    none_res = json.loads(out)["result"]
    assert none_res["keep"] == "nothing"
    assert none_res["take_id"] is None
    assert none_res["take_path"] is None
    assert library.Reading.open(proj, res.reading_id).manifest["takes"] == takes_before

