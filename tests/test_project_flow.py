"""A project of several chapters: shared cast, pinned pronunciation, picks, selective rerender."""

from __future__ import annotations

import copy
import json
import math
import re
import struct
import sys
from contextlib import contextmanager
from dataclasses import replace
from datetime import date

import pytest

from fari import (
    adapters,
    api,
    batch,
    cache,
    catalog,
    cli,
    config,
    credentials,
    dialects,
    errors,
    export,
    ids,
    joins,
    library,
    policy,
    prep,
    project_flow,
    script,
    variations,
)
from fari.batch import BatchPollResult, BatchSegmentResult

ROUTE = "fixture:cast"
ONE = """The harbor lay still under Tavreth that morning.

Mara: Hold the lantern steady, please.

Torin: Nobody has crossed to Tavreth since winter.

Mara: Then we shall be the first."""
TWO = """Rain followed them up the long road.

Torin: I can see the walls of Tavreth now.

Mara: Keep walking until the gate."""


class Voices(adapters.FixtureAdapter):
    """Fixture tones whose pitch follows everything that should change a line's sound."""

    def __init__(self, spec, voice):
        super().__init__(route="fixture:tone", voice=voice)
        self.route, self.spec, self.requests = spec.route, spec, []

    def identity(self):
        return {**super().identity(), "route": self.route, "model": self.spec.model}

    @contextmanager
    def frames(self, request, cancel=None):
        self.requests.append(request)
        said = request.text
        for word, respelling in request.lexicon:
            said = re.sub(rf"\b{word}\b", respelling, said)
        pitch = 200 + sum(f"{said}{request.voice}{request.seed}".encode()) % 400
        count = max(2400, len(request.text) * 240)
        quiet = bytes(2 * 1200)
        yield iter(
            [
                quiet,
                b"".join(
                    struct.pack("<h", int(4000 * math.sin(2 * math.pi * pitch * i / 24000)))
                    for i in range(count)
                ),
                quiet,
            ]
        )


class Project:
    def __init__(self, root, monkeypatch):
        self.root, self.monkeypatch = root, monkeypatch
        spec = catalog.RouteSpec(
            route=ROUTE, adapter="fixture", provider="fixture", model="cast-1", sample_rate=24000,
            max_chars=4000, chunk_chars=1200, first_chunk_chars=300, chars_per_second=100.0,
            price_unit="none", default_voice="Kore", voices=("Kore", "Puck", "Charon", "Fenrir"),
            capabilities=("style", "multi_speaker_2"),
            privacy=catalog.PrivacyClaims(
                training_claim="none", retention_claim="zero", observed_on=date(2026, 12, 18)
            ),
        )
        real = catalog.load_catalog()
        monkeypatch.setattr(catalog, "load_catalog", lambda *a, **k: {**real, ROUTE: spec})
        self.requests = []
        real_resolve = adapters.resolve

        def resolve(cfg, **options):
            if cfg["speech"]["route"] != ROUTE:
                return real_resolve(cfg, **options)
            adapter = Voices(spec, catalog.resolve_route_voice(spec, cfg["speech"]))
            adapter.requests = self.requests
            return adapter

        monkeypatch.setattr(adapters, "resolve", resolve)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        self.prepared = []

        def corrector(text, model, timeout, **options):
            self.prepared.append(text)
            segments = []
            for part in text.split("CHUNK:\n", 1)[1].split("\n\n"):
                named = re.match(r"(Mara|Torin): (.*)", part.strip(), re.S)
                segments.append(
                    {
                        "speaker": named[1] if named else "narrator",
                        "delivery": "",
                        "kind": "dialogue" if named else "prose",
                        "text": (named[2] if named else part).strip(),
                        "cues": [],
                    }
                )
            cast = [{"name": "Mara", "voice_hint": "warm woman"}, {"name": "Torin", "voice_hint": "old man"}]
            return prep.PrepOutput(
                text=json.dumps({"brief": {"kind": "fiction", "cast": cast}, "segments": segments})
            )

        monkeypatch.setitem(prep.CORRECTORS, "openrouter", corrector)
        self.cfg = copy.deepcopy(config.DEFAULTS)
        self.cfg["speech"].update(route=ROUTE, play=False, voice_variety="subtle")
        self.cfg["prep"].update(enabled=True, backend="openrouter")
        library.init_root(root)
        (root / "one.md").write_text(ONE)
        (root / "two.md").write_text(TWO)

    def prepare(self, *files, **options):
        return project_flow.prepare(self.root, self.cfg, [self.root / f for f in files], **options)

    def render(self):
        plans, cfg = project_flow.plan_render(self.root, self.cfg)
        self.requests.clear()
        return project_flow.render(self.root, plans, cfg)

    def chapter(self, name):
        return project_flow.load_chapters(self.root, [name])[0]

    def alias(self, name, text):
        return next(seg.alias for seg in self.chapter(name).segments if text in seg.text)

    def run(self, capsys, *argv):
        self.monkeypatch.setattr(sys, "argv", ["fari", "--root", str(self.root), *map(str, argv)])
        with pytest.raises(SystemExit) as stopped:
            cli.main()
        out = capsys.readouterr()
        assert stopped.value.code in {0, None}, out
        return json.loads(out.out)["result"] if "--json" in argv else out.out


@pytest.fixture
def project(tmp_path, monkeypatch):
    return Project(tmp_path / "book", monkeypatch)


def take_audio(root, take_id):
    """Line audio and the silence before each line, by alias."""
    take = library.find_take_for_ref(root, take_id)
    pcm = export.assemble_lossless_pcm(take, 24000)
    lines, gaps, cursor = {}, {}, 0
    for entry in export.read_timeline(take):
        gaps[entry["alias"]] = entry["start_sample"] - cursor
        lines[entry["alias"]] = pcm[entry["start_sample"] * 2 : entry["end_sample"] * 2]
        cursor = entry["end_sample"]
    return lines, gaps


def test_corrected_pronunciation_changes_only_its_lines_and_joins(project, capsys, tmp_path):
    report = project.prepare("one.md", "two.md")
    assert [item["lines"] for item in report["chapters"]] == [4, 3]
    assert project.requests == []
    project.run(capsys, "project", "set", "format", "wav")
    project.run(capsys, "project", "set", "stems", "true")
    project.run(capsys, "project", "set", "subtitles", "srt")

    # Pick another take of a line the correction does not touch, and one of a line it does.
    for name, text in (("one.md", "Hold the lantern"), ("two.md", "walls of Tavreth")):
        chapter = project.chapter(name)
        cfg = project_flow.project_config(project.root, project.cfg)
        varied = variations.vary_line(
            chapter.reading, chapter.script_id, cfg, line_ref=project.alias(name, text), count=2
        )
        variations.pick_variation(
            chapter.reading, varied["script_id"], line_ref=varied["alias"], variant=2
        )
    first = project.render()
    # Both picks were already synthesized under the key the render asks for.
    assert len(project.requests) == 5
    picks = [item["picks"] for item in first]
    assert [list(p.values()) for p in picks] == [[2], [2]]
    before = [take_audio(project.root, item["take_id"]) for item in first]
    assert [item["up_to_date"] for item in project.render()] == [True, True]
    assert project.requests == []

    project.run(capsys, "lexicon", "set", "Tavreth", "TAV-reth", "--json")
    affected = [
        {project.alias("one.md", "lay still"), project.alias("one.md", "since winter")},
        {project.alias("two.md", "walls of")},
    ]
    plans, _ = project_flow.plan_render(project.root, project.cfg)
    for plan, expected in zip(plans, affected):
        assert plan.changed == expected
        assert {line["alias"] for line in plan.to_dict()["render"]} == expected
        order = [seg.alias for seg in plan.script.segments]
        assert plan.joins == [pair for pair in zip(order, order[1:]) if set(pair) & expected]

    second = project.render()
    assert len(project.requests) == 3
    assert [item["picks"] for item in second] == picks
    for item, (lines, gaps), expected in zip(second, before, affected):
        new_lines, new_gaps = take_audio(project.root, item["take_id"])
        assert {alias for alias in lines if lines[alias] != new_lines[alias]} == expected
        order = list(lines)
        kept = {b for a, b in zip(order, order[1:]) if not {a, b} & expected}
        assert all(gaps[alias] == new_gaps[alias] for alias in kept)

        out = tmp_path / f"{item['source']}.wav"
        payload = project.run(capsys, "export", item["reading_id"], "--out", out, "--json")
        assert payload["take_id"] == item["take_id"]
        assert payload["format"] == "wav" and payload["stems"]
        master = out.read_bytes()
        assert all(line in master for line in new_lines.values())
        cues = out.with_suffix(".srt").read_text()
        end = [float(s) for s in re.findall(r"--> 00:00:(\d+),", cues)][-1]
        assert abs(end - sum(map(len, new_lines.values())) / 48000) < 3
    plain = tmp_path / "plain.opus"
    project.run(
        capsys, "export", "one", "--out", plain, "--format", "opus", "--no-stems", "--subtitles", "none"
    )
    assert plain.is_file() and not plain.with_suffix(".srt").exists()


def test_preparing_again_keeps_picks_edits_and_prepared_parts(project):
    project.prepare("one.md", "two.md")
    assert "KNOWN CAST" in project.prepared[1] and "Mara" in project.prepared[1]
    chapter = project.chapter("one.md")
    lines = list(chapter.segments)
    aliases = [seg.alias for seg in lines]
    pick = script.LineVariation(variant=1, render_key="sha256:x", seed=7)
    lines[1] = replace(lines[1], variant=1, variations=(pick,))
    lines[2] = replace(lines[2], style="weary")
    lines[3] = replace(lines[3], variant=1, variations=(pick,))
    directory = chapter.reading.add_script(ids.new_id("script"), parent=chapter.script_id)
    script.write_script(directory / "script.json", lines)
    script.write_brief(directory / "brief.json", chapter.brief)

    project.prepared.clear()
    assert not any(item["changed"] for item in project.prepare()["chapters"])
    assert project.prepared == []
    (project.root / "one.md").write_text(
        "A gull cried.\n\n" + ONE.replace("be the first", "be the last")
    )
    report = project.prepare()["chapters"]
    assert [item["changed"] for item in report] == [True, False]
    assert report[0]["picks_kept"] == [aliases[1]] and report[0]["picks_dropped"] == [aliases[3]]
    after = project.chapter("one.md").segments
    assert [seg.alias for seg in after][1:4] == aliases[:3]
    assert (after[2].variant, after[3].style, after[4].variant) == (1, "weary", 0)
    assert len({seg.alias for seg in after}) == 5

    # Manual edits outlive a second preparation as well.
    (project.root / "one.md").write_text(ONE)
    project.prepare()
    assert [seg.style for seg in project.chapter("one.md").segments] == ["", "", "weary", ""]


def test_failed_preparation_saves_nothing(project, monkeypatch):
    def broken(*args, **options):
        raise OSError("offline")

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", broken)
    with pytest.raises(errors.FariError, match="could not be prepared"):
        project.prepare("one.md")
    assert library.load_chapters(project.root) == []


def test_cast_is_shared_shown_and_auditioned_before_pinning(project, capsys):
    project.prepare("one.md", "two.md")
    evidence = {item["speaker"]: item for item in project_flow.cast_evidence(project.root, project.cfg)}
    mara = evidence["Mara"]
    assert (mara["lines"], mara["chapters"]) == (3, {"one.md": 2, "two.md": 1})
    assert mara["voice_hint"] == "warm woman" and not mara["pinned"]
    assert len({item["voice"] for item in evidence.values()}) == 3

    project.render()
    voices = {(r.segments[0].speaker, r.voice) for r in project.requests}
    assert len(voices) == 3
    other = next(v for v in ("Puck", "Charon", "Fenrir") if v != mara["voice"])
    project.requests.clear()
    line = project.alias("one.md", "Hold the lantern")
    tried = project_flow.audition(project.root, project.cfg, "mara", voices=[other], line=line)
    assert [r.voice for r in project.requests] == [other]
    assert tried["line"] == line
    assert project.chapter("one.md").segments[1].variations == ()

    project.run(capsys, "cast", "set", "Mara", "--family", tried["family"], "--voice", other)
    project.render()
    # The auditioned line is reused, and nobody else's lines are synthesized again.
    assert [r.segments[0].speaker for r in project.requests] == ["Mara", "Mara"]
    assert {r.voice for r in project.requests} == {other}
    assert not any("Hold the lantern" in r.text for r in project.requests)


def test_picked_variation_is_reused_when_the_scene_has_an_accent(project, monkeypatch):
    monkeypatch.setattr(dialects, "dialect_for_route", lambda *a: dialects.load_dialect("gemini"))
    project.cfg["speech"]["accent"] = "british"
    project.prepare("one.md")
    chapter = project.chapter("one.md")
    cfg = project_flow.project_config(project.root, project.cfg)
    varied = variations.vary_line(
        chapter.reading, chapter.script_id, cfg, line_ref=chapter.segments[1].alias, count=1
    )
    assert "british" in project.requests[-1].segments[0].style
    variations.pick_variation(chapter.reading, varied["script_id"], line_ref=varied["alias"], variant=1)
    project.render()
    assert varied["alias"] not in {r.segments[0].alias for r in project.requests}


def test_evicted_audio_is_restored_from_the_lossless_take(project):
    project.prepare("one.md")
    project.render()
    cache.clear_cache()
    library.save_project_lexicon(project.root, {"winter": "WIN-ter"})
    project.render()
    assert len(project.requests) == 1


def test_estimated_cost_covers_only_missing_lines(project, monkeypatch):
    project.prepare("one.md", "two.md")
    project.render()
    library.save_project_lexicon(project.root, {"lantern": "LAN-tern"})
    plans, cfg = project_flow.plan_render(project.root, project.cfg)
    for plan in plans:
        plan.script.metered = True
        plan.script.spec = catalog.load_catalog()["gemini:gemini-3.8-flash-lite-tts"]
    line = next(s for s in plans[0].script.segments if "lantern" in s.text)
    assert plans[0].estimated_usd() == plans[0].script.spec.estimate_usd(len(line.text))
    assert plans[1].estimated_usd() == 0
    cfg["routing"]["max_cost_usd"] = 0.0
    project.requests.clear()
    with pytest.raises(policy.CostLimitError):
        project_flow.render(project.root, plans, cfg)
    assert project.requests == []


def test_join_check_reports_silence_edges_and_level(project, monkeypatch):
    project.prepare("one.md")
    take = library.find_take_for_ref(project.root, project.render()[0]["take_id"])
    assert [join["issues"] for join in joins.check_take(take)] == [[], [], []]

    entries = export.read_timeline(take)
    pcm = bytearray(export.assemble_lossless_pcm(take, 24000))
    second = entries[1]["start_sample"] * 2
    # The second line starts mid-sound and much louder than the first ends.
    pcm[second : second + 48000] = struct.pack("<hh", 20000, -20000) * 12000
    monkeypatch.setattr(joins, "_take_pcm", lambda *a: bytes(pcm))
    assert joins.check_take(take)[0]["issues"] == ["clipped_start", "level_jump"]


def test_batch_submits_script_lines_and_returns_audio_to_them(project, monkeypatch):
    project.prepare("one.md")
    monkeypatch.setenv("GEMINI_API_KEY", "paid")
    cfg = api.default_config()
    cfg["speech"].update(route="gemini:gemini-3.8-flash-lite-tts", play=False)
    cfg["routing"].update(zdr=False, batch_retention="allow", max_cost_usd=1.0)
    cfg["keys"] = {"gemini": {"tier": "paid", "key_fingerprint": credentials.fingerprint("paid")}}
    library.save_project_lexicon(project.root, {"Tavreth": "TAV-reth"})
    library.save_project_cast(project.root, {"Mara": {"voices": {"gemini": "Leda"}, "style": "warm"}})
    chapter = project.chapter("one.md")
    cfg = project_flow.project_config(project.root, cfg)
    sent = []

    class Provider:
        def submit(self, job, segments):
            sent.append((job, list(segments)))
            return "batches/1"

        def poll(self, job):
            return BatchPollResult(
                state="succeeded",
                results=tuple(
                    BatchSegmentResult(s.id, s.render_key, pcm=b"\x00\x04" * 60000, actual_usd=0.001)
                    for s in job.segments
                ),
            )

    options = {"today": date(2026, 12, 18), "adapter_factory": lambda *a: Provider()}
    job = batch.submit_job("", cfg, reading=chapter.reading, script_id=chapter.script_id, **options)
    requests = [batch.segment_request(job, seg) for seg in sent[0][1]]
    assert [r.segments[0].speaker for r in requests] == ["narrator", "Mara", "Torin", "Mara"]
    assert requests[1].voice == requests[3].voice == "Leda" != requests[2].voice
    assert "warm" in requests[1].segments[0].style
    assert dict(requests[0].lexicon) == {"Tavreth": "TAV-reth"}
    assert [seg.line_id for seg in job.segments] == [seg.line_id for seg in chapter.segments]

    done = batch.fetch_job(job.job_id, cfg, **options)
    assert done.status == "verified"
    plans, _ = project_flow.plan_render(project.root, cfg, today=date(2026, 12, 18))
    assert plans[0].script.missing == [] and plans[0].up_to_date
    with pytest.raises(ValueError, match="already has audio"):
        batch.submit_job("", cfg, reading=chapter.reading, script_id=chapter.script_id, **options)


def test_commands_cover_the_workflow(project, capsys, monkeypatch):
    for section, key, value in (("speech", "route", ROUTE), ("prep", "backend", "openrouter")):
        monkeypatch.setitem(config.DEFAULTS[section], key, value)
    project.run(capsys, "project", "prepare", project.root / "one.md", project.root / "two.md")
    assert "Mara: 3 lines" in project.run(capsys, "cast", "list", "--evidence")
    tried = project.run(capsys, "cast", "audition", "Mara", "--count", "2", "--json")
    assert len(tried["voices"]) == 2
    project.requests.clear()
    dry = project.run(capsys, "project", "render", "--dry-run", "--json")
    assert project.requests == []
    assert [len(item["render"]) for item in dry["chapters"]] == [3, 3]
    done = project.run(capsys, "project", "render", "--no-play", "--json")
    assert len(project.requests) == 6 and all(item["take_id"] for item in done["chapters"])
    assert "up to date" in project.run(capsys, "project", "render", "two")
    checked = project.run(capsys, "project", "check", "one", "--json")
    assert len(checked["chapters"][0]["joins"]) == 3
    varied = project.run(
        capsys, "script", "vary", "one", "--line", dry["chapters"][0]["render"][0]["alias"], "--json"
    )
    project.run(capsys, "script", "pick", "one", "--line", varied["alias"], "--variant", "1", "--json")
    project.requests.clear()
    assert project.run(capsys, "project", "render", "--json")["chapters"][0]["picks"] == {varied["alias"]: 1}
    assert project.requests == []
    assert project.run(capsys, "lexicon", "unset", "Tavreth", "--json")["words"] == {}
