"""Phase 4c tests: fari region merge, local-only defaults, TSV overlap dedup, luna OCR gating, and legacy compat."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

from fari import api, cli, policy, region, usage


def test_region_config_stays_strictly_local_even_when_user_sets_cloud_speech_route():
    cfg = api.default_config()
    cfg["speech"]["route"] = "openrouter:gemini-3.8-flash-lite-tts"
    cfg["routing"]["setup"] = "my-cloud-setup"

    region_speech = region.build_region_speech_config(cfg)
    assert region_speech["speech"]["route"] == "local:kokoro"
    assert region_speech["routing"]["setup"] == ""


def test_tesseract_tsv_overlap_deduplication_and_receipt():
    tsv_strip2 = "\n".join(
        [
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
            "5\t1\t1\t1\t1\t1\t10\t12\t40\t16\t95\tShared",
            "5\t1\t1\t1\t1\t2\t55\t12\t40\t16\t95\tline",
            '5\t1\t1\t1\t2\t1\t10\t80\t40\t16\t95\t"Brand',
            "5\t1\t1\t1\t2\t2\t55\t80\t40\t16\t95\tnew",
        ]
    )
    lines = region.parse_tesseract_lines(tsv_strip2)
    assert lines == [("Shared line", (10, 12, 95, 28)), ('"Brand new', (10, 80, 95, 96))]
    # A quotation mark is a character of its word, and the rest of the strip is not lost to it.
    assert region.without_overlap(["First line", "Shared line"], lines, 48) == lines[1:]
    # The same words further down are another line.
    assert region.without_overlap(["First line", "Shared line"], [lines[1], lines[0]], 200) == [lines[1], lines[0]]


def test_luna_ocr_is_gated_by_unified_privacy_policy_and_records_subscription_receipt(tmp_path, monkeypatch):
    s1 = tmp_path / "strip-0001.png"
    s1.write_bytes(b"PNG")
    record = {"strips": [{"index": 1, "path": str(s1), "y_start": 0, "y_end": 100, "cut_kind": "end"}]}

    # Refused by default (ZDR) and under --no-zdr without subscription opt-in.
    with pytest.raises(policy.PolicyError, match="subscription CLI"):
        region.recognize_capture(record, {"ocr": "luna"}, priv_policy=policy.PrivacyPolicy(zdr=True))
    with pytest.raises(policy.PolicyError, match="subscription CLI"):
        region.recognize_capture(record, {"ocr": "luna"}, priv_policy=policy.PrivacyPolicy(zdr=False))

    # Allowed when explicitly opted in, recording an OCR subscription receipt.
    def fake_run(cmd, check=True):
        out_idx = cmd.index("--output-last-message") + 1
        Path(cmd[out_idx]).write_text(json.dumps({"text": "Luna transcribed line.\n"}), encoding="utf-8")

    monkeypatch.setattr(region.subprocess, "run", fake_run)
    page = region.recognize_capture(
        record,
        {"ocr": "luna"},
        priv_policy=policy.PrivacyPolicy(zdr=True, allow_subscription_cli=True),
        run_id="r-luna",
    )
    assert (page.text, page.reader) == ("Luna transcribed line.\n", "luna")
    ocr_receipts = [r for r in usage.read_all() if r["stage"] == "ocr"]
    assert ocr_receipts[-1]["route"] == "ocr:luna"
    assert ocr_receipts[-1]["cost_basis"] == "subscription"
    assert ocr_receipts[-1]["declared_tier"] == "subscription"


def test_region_single_consumes_rotulus_contract_handles_gaps_and_reads_legacy_runs(tmp_path, monkeypatch):
    fake_bin = tmp_path / "fake-rotulus"
    fake_bin.write_text(
        f"""#!{sys.executable}
import json, sys
from pathlib import Path
args = sys.argv[1:]
def opt(k): return args[args.index(k) + 1]
out = Path(opt("-o"))
sdir = Path(opt("--strips-dir"))
rjson = Path(opt("--result-json"))
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes(b"PNG")
sdir.mkdir(parents=True, exist_ok=True)
s1 = sdir / "strip-0001.png"
s1.write_bytes(b"STRIP")
rjson.write_text(json.dumps({{
    "schema": "rotulus/capture-1",
    "path": str(out),
    "format": "png",
    "geometry": "0,0 100x100",
    "height": 100,
    "width": 100,
    "gaps": [],
    "strips": [{{"index": 1, "path": str(s1), "y_start": 0, "y_end": 100, "height": 100, "cut_kind": "end"}}],
}}), encoding="utf-8")
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(region, "tesseract_strip", lambda *a, **k: "Captured region prose.\n")

    cfg = api.default_config()
    cfg["region"]["route"] = "fixture:silence"
    cfg["speech"]["play"] = False

    run_dir = region.cmd_single(cfg, geometry="0,0 100x100", binary=str(fake_bin))
    assert run_dir is not None
    assert (run_dir / "attachments" / "ocr.txt").read_text(encoding="utf-8") == "Captured region prose.\n"
    assert (run_dir / "source.txt").read_text(encoding="utf-8") == "Captured region prose.\n"
    take_dirs = list((run_dir / "takes").iterdir())
    assert len(take_dirs) == 1
    assert (take_dirs[0] / "speech.txt").exists()

    # Legacy $XDG_DATA_HOME/tts-region/runs/ remains discoverable alongside new fari region runs.
    legacy_run = region.legacy_runs_root() / "20260101T000000Z-abc123-single"
    legacy_run.mkdir(parents=True)
    (legacy_run / "manifest.json").write_text('{"schema": "tts-region/run-2"}\n', encoding="utf-8")
    all_runs = region.list_region_runs()
    assert run_dir in all_runs
    assert legacy_run in all_runs

    # Explicit --refuse-gaps refuses captures with gaps[].
    cfg["region"]["refuse_gaps"] = True
    with pytest.raises(RuntimeError, match="tracking gap"):
        region.speak_captured_record(
            {"gaps": [{"after_y": 100, "reason": "tracking-lost", "rejected_frames": 3}], "strips": []},
            cfg,
            run_dir=None,
            mode="scroll",
        )

    # CLI parser accepts `fari region` subcommands cleanly.
    p = cli.build_parser(tmp_path / "config.toml", api.default_config())
    parsed = p.parse_args(["region", "single", "--geometry", "0,0 10x10", "--refuse-gaps"])
    assert parsed.region_action == "single"
    assert parsed.refuse_gaps is True
