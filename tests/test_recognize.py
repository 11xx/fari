"""Text through rotulus: what is asked, what is made of the answer, and when Tesseract reads instead."""

from __future__ import annotations

from copy import deepcopy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from fari import captures, cli, config, policy, recognize, region, usage

TOOL = """import json, os, sys
from pathlib import Path
here = Path(__file__).parent
args = sys.argv[1:]
with open(here / "calls", "a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\\n")
answers = json.loads((here / "answers.json").read_text(encoding="utf-8"))
key = "help" if args == ["--help"] else "pin" if args[0] == "config" else "list" if "--providers" in args else "read"
code, out, err = answers.get(key, [2, "", "rotulus: unknown"])
print(out)
print(err, file=sys.stderr)
sys.exit(code)
"""


def _offer(variant: str, state: str = "ready", network: str = "none", **more: Any) -> dict[str, Any]:
    return {
        "method": "text-recognition/1", "variant": variant, "network": network, "billing": "free",
        "languages": ["en", "pt"], "state": state, **more,
    }


LISTING = {
    "providers": [
        {"id": "ppocr", "name": "PP-OCR", "offers": [
            _offer("tiny", "not-enabled", download_bytes=14118161, license="MIT"), _offer("small"),
        ]},
        {"id": "tesseract", "name": "Tesseract", "offers": [_offer("system")]},
        {"id": "far", "name": "Far", "offers": [_offer("one", network="example.com, the whole picture")]},
    ],
    "selected": {"provider": "tesseract", "variant": "system"},
}


def _result(text: str = "Read\nthis", **more: Any) -> str:
    return json.dumps({
        "schema": "text-recognition/1", "image": {"sha256": "0" * 64, "width": 90, "height": 100},
        "provider": {"id": "ppocr", "version": "1", "variant": "small"}, "requested": ["en"], "text": text,
        "warnings": ["tilted"], **more,
    }, ensure_ascii=False)


def _refusal(reason: str, **more: Any) -> str:
    return json.dumps({"schema": "rotulus/error-1", "error": {"reason": reason, "message": f"about {reason}", **more}})


class Tools:
    """Stand-ins for rotulus and Tesseract, and what each was asked."""

    def __init__(self, base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.base = base / "tools"
        self.base.mkdir()
        self.binary = self.base / "rotulus"
        self.binary.write_text(f"#!{sys.executable}\n{TOOL}", encoding="utf-8")
        self.binary.chmod(0o755)
        self.direct: list[tuple[str, str]] = []
        self.answer(pin=[0, "", ""], list=[0, json.dumps(LISTING), ""], read=[0, _result(), ""])
        monkeypatch.setenv("FARI_REGION_CAPTURE_BIN", str(self.binary))
        monkeypatch.setattr(region, "tesseract_strip", self._tesseract)
        self.record = {"path": str(base / "page.jxl"), "strips": [
            {"path": str(base / f"strip-{n}.png"), "y_start": 90 * n, "y_end": 90 * n + 100, "cut_kind": "overlap"}
            for n in range(2)
        ]}

    def _tesseract(self, path: Path, language: str = "eng", psm: int = 6, *, tsv: bool = False) -> str:
        self.direct.append((path.name, language))
        return f"Read by Tesseract from {path.stem}.\n"

    def answer(self, **answers: list[Any]) -> None:
        path = self.base / "answers.json"
        held = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        path.write_text(json.dumps({**held, **answers}, ensure_ascii=False), encoding="utf-8")

    def reads(self) -> list[list[str]]:
        calls = [json.loads(line) for line in (self.base / "calls").read_text(encoding="utf-8").splitlines()]
        return [call for call in calls if call[0] == "text" and "--providers" not in call]

    def read(self, **settings: Any) -> recognize.Recognition:
        return region.recognize_capture(self.record, {**config.DEFAULTS["region"], **settings})


@pytest.fixture
def tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tools:
    return Tools(tmp_path, monkeypatch)


def test_a_whole_page_goes_to_rotulus_in_one_call(tools: Tools) -> None:
    page = tools.read()
    assert tools.reads() == [["text", tools.record["path"], "--json"]]
    assert (page.text, page.reader, page.languages, page.warnings) == (
        "Read\nthis\n", "ppocr/small", ("en",), ("tilted",),
    )
    assert not tools.direct
    receipt = usage.read_all()[-1]
    assert (receipt["route"], receipt["declared_tier"], receipt["outcome"]) == ("ocr:ppocr/small", "local", "complete")


@pytest.mark.parametrize(
    "settings, asked",
    [
        ({"reader": "ppocr/small", "languages": ["pt", "en"]}, ["--lang", "pt,en", "--provider", "ppocr/small"]),
        ({"language": "por+chi_sim+jpn_vert"}, ["--lang", "pt,zh-Hans,ja"]),
        ({"language": "por", "languages": ["fr"]}, ["--lang", "fr"]),
    ],
)
def test_settings_say_what_rotulus_is_asked_for(tools: Tools, settings: dict[str, Any], asked: list[str]) -> None:
    tools.read(**settings)
    assert tools.reads()[0][3:] == asked


@pytest.mark.parametrize(
    "code, out, said",
    [
        (3, _refusal("not-ready", provider="ppocr", variant="tiny", download_bytes=14118161),
         "rotulus text --enable ppocr/tiny`, which downloads 14 MB"),
        (3, _refusal("unsupported-language"), "covers xx"),
        (3, _refusal("no-reader"), "rotulus text --enable"),
        (3, _refusal("invented-later"), "about invented-later"),
        (4, _refusal("timeout"), "about timeout"),
        (2, "", "cannot read PNG input"),
        (0, "not json", "not recognized text"),
        (0, '{"schema": "text-recognition/9", "text": "x", "provider": {}}', "not recognized text"),
    ],
)  # fmt: skip
def test_a_failure_says_what_to_do_and_auto_reads_with_tesseract(tools: Tools, code: int, out: str, said: str) -> None:
    tools.answer(read=[code, out, "rotulus: cannot read PNG input"])
    with pytest.raises(recognize.ReaderError, match=said):
        tools.read(ocr="rotulus", languages=["xx"])
    assert not tools.direct
    page = tools.read(languages=["xx"])
    assert page.reader == "tesseract" and len(tools.direct) == 2
    assert page.text == "Read by Tesseract from strip-0.\nRead by Tesseract from strip-1.\n"
    assert sum(said in warning for warning in page.warnings) == 1


def test_a_picture_without_text_is_an_answer(tools: Tools) -> None:
    tools.answer(read=[0, _result(""), ""])
    assert tools.read().text == "" and not tools.direct


def test_a_reading_that_was_cancelled_is_not_started_again(tools: Tools) -> None:
    tools.answer(read=[130, "", ""])
    with pytest.raises(InterruptedError):
        tools.read()
    assert not tools.direct


def test_without_rotulus_auto_reads_and_rotulus_says_what_is_missing(tools: Tools, monkeypatch) -> None:
    monkeypatch.setattr(region, "text_binary", lambda: None)
    assert "rotulus is not installed" in tools.read().warnings[0]
    with pytest.raises(recognize.ReaderError, match="rotulus is not installed"):
        tools.read(ocr="rotulus")


def test_a_capture_of_strips_alone_is_read_by_tesseract(tools: Tools) -> None:
    del tools.record["path"]
    assert tools.read().reader == "tesseract"


@pytest.mark.parametrize("pin", [[0, "far/one", ""], [0, "unlisted/one", ""], [2, "", "no such key"]])
def test_auto_never_sends_a_picture_away(tools: Tools, pin: list[Any]) -> None:
    tools.answer(pin=pin)
    page = tools.read()
    assert page.reader == "tesseract" and tools.reads() == []
    # Insisting on rotulus asks the same permission that luna needs.
    with pytest.raises(policy.PolicyError):
        tools.read(ocr="rotulus")
    assert tools.reads() == []


def test_a_named_reader_that_sends_pictures_needs_permission(tools: Tools) -> None:
    with pytest.raises(policy.PolicyError, match="far/one"):
        tools.read(reader="far/one")
    assert tools.reads() == [] and not tools.direct
    region.recognize_capture(
        tools.record,
        {**config.DEFAULTS["region"], "reader": "far/one"},
        priv_policy=policy.PrivacyPolicy(allow_subscription_cli=True),
    )
    assert len(tools.reads()) == 1
    assert usage.read_all()[-1]["declared_tier"] == "subscription"


def test_lines_get_their_places_by_bytes() -> None:
    text = "\nÉté\u2028là\n\nabc def\nرصيف\n"
    raw = text.encode()

    def span(words: str, box: tuple[int, int, int, int], **more: Any) -> dict[str, Any]:
        start = raw.index(words.encode())
        left, top, right, foot = box
        corners = [[left, top], [right, top], [right, foot], [left, foot]]
        return {"kind": "line", "range": [start, start + len(words.encode())], "polygon": corners, **more}

    spans = [
        span("Été\u2028là", (5, 5, 50, 20)), span("abc", (5, 40, 20, 55)), span("def", (30, 41, 60, 57)),
        {"kind": "word", "range": [0, 3]}, {"kind": "line", "range": [0, 999], "polygon": [[0, 0], [1, 1], [2, 2]]},
        {"kind": "line"}, "nonsense",
    ]  # fmt: skip
    lines, boxes = recognize._boxes({"spans": spans}, text)
    assert lines == ("Été là", "", "abc def", "رصيف")
    assert boxes == ((5, 5, 50, 20), None, (5, 40, 60, 57), None)
    # Text that runs leftwards starts at its right edge.
    spans = [span("رصيف", (10, 60, 90, 80), direction="rtl")]
    assert recognize._boxes({"spans": spans}, text)[1][-1] == (-90, 60, -10, 80)
    spans = [span("رصيف", (10, 60, 30, 180), direction="ttb")]
    assert recognize._boxes({"spans": spans}, text)[1][-1] == (60, -30, 180, -10)
    assert not any(recognize._boxes({"spans": None}, text)[1])


@pytest.mark.parametrize(
    "value, tag", [("en", "en"), ("pt-BR", "pt"), ("zh_CN", "zh-Hans"), ("zh-TW", "zh-Hant"), ("SR-latn-RS", "sr-Latn")]
)
def test_a_language_is_named_without_its_region(value: str, tag: str) -> None:
    assert config.coerce("region", "languages", [value, tag], []) == [tag]


@pytest.mark.parametrize("key, value", [("ocr", "ocropus"), ("reader", "ppocr"), ("languages", "en,not a tag")])
def test_settings_that_mean_nothing_are_refused(key: str, value: str) -> None:
    with pytest.raises(ValueError, match=f"region.{key}"):
        config.coerce("region", key, value, config.DEFAULTS["region"][key])


def test_tesseract_gets_the_languages_it_has(tools: Tools, monkeypatch) -> None:
    listing = tools.base / "tesseract"
    listing.write_text("#!/bin/sh\necho 'List of languages'\necho eng\necho por\n", encoding="utf-8")
    listing.chmod(0o755)
    monkeypatch.setenv("PATH", str(tools.base), prepend=":")
    tools.answer(read=[3, _refusal("no-reader"), ""])
    page = tools.read(languages=["pt", "ja"])
    assert {language for _, language in tools.direct} == {"por"}
    assert any("no data for ja" in warning for warning in page.warnings)


def _status(tools: Tools, **settings: Any) -> dict[str, Any]:
    return region.reader_status({**config.DEFAULTS["region"], **settings})


def test_the_reader_in_use_is_named_with_a_better_one(tools: Tools) -> None:
    tools.answer(help=[0, "  rotulus settings   open the settings card", ""])
    report = _status(tools)
    assert (report["reader"], report["label"], report["state"]) == ("tesseract/system", "Tesseract", "ready")
    assert report["rotulus"] and report["settings"]
    assert report["suggested"] == {
        "reader": "ppocr/tiny", "label": "PP-OCR tiny", "download_bytes": 14118161, "license": "MIT",
    }
    assert "14 MB" in recognize.status_line(report)
    assert _status(tools, languages=["ja"])["suggested"] is None
    named = _status(tools, reader="ppocr/small")
    assert (named["label"], named["suggested"]) == ("PP-OCR small", None)


def test_the_status_agrees_with_what_auto_would_do(tools: Tools) -> None:
    for pin, reader in (("ppocr/small", "ppocr/small"), ("ppocr/tiny", "tesseract"), ("far/one", "tesseract")):
        tools.answer(pin=[0, pin, ""])
        assert _status(tools)["reader"] == reader, pin
    assert _status(tools, ocr="rotulus")["network"].startswith("example.com")


@pytest.mark.parametrize("listing", [[2, "", ""], [0, "nonsense", ""], [0, '{"providers": [7, {"offers": 3}]}', ""]])
def test_the_status_never_fails(tools: Tools, listing: list[Any], capsys, monkeypatch) -> None:
    tools.answer(list=listing)
    for backend in recognize.BACKENDS:
        assert recognize.status_line(_status(tools, ocr=backend))
    monkeypatch.setattr(region, "text_binary", lambda: None)
    assert _status(tools)["rotulus"] is False
    assert _status(tools, ocr="rotulus")["state"] == "unavailable"


def test_the_overlay_can_ask_for_the_reader(tools: Tools, monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["fari", "region", "reader", "--json", "--ocr", "auto"])
    with pytest.raises(SystemExit) as done:
        cli.main()
    assert not done.value.code
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["ok"] and envelope["result"]["label"] == "Tesseract"


def test_a_held_capture_says_how_it_was_read(tools: Tools, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    held = captures.create()
    region._write_recognition(held, tools.read())
    assert json.loads((held / recognize.RECORD).read_text(encoding="utf-8")) == {
        "schema": "fari.recognition/1", "reader": "ppocr/small", "languages": ["en"], "warnings": ["tilted"],
    }


def test_region_reading_keeps_the_saved_language_of_the_text() -> None:
    configured = deepcopy(config.DEFAULTS)
    configured["speech"]["language"] = "pt"
    assert region.build_region_speech_config(configured)["speech"]["language"] == "pt"


PLAIN = "A manha chegou devagar, com nevoa sobre as aguas, e ninguem falou da noite anterior ate o barco sair do porto."
RIGHT = "A manhã chegou devagar, com névoa sobre as águas, e ninguém falou da noite anterior até o barco sair do porto."


def _by_language(tools: Tools, *, reader: tuple[str, str] = ("tesseract", "system"), covered: bool = True) -> None:
    """Let the reader know Portuguese only when it is asked for it."""
    provider = {"id": reader[0], "version": "1", "variant": reader[1]}
    tools.answer(
        read=[0, _result(PLAIN, provider=provider, warnings=[]), ""],
        read_pt=[0, _result(RIGHT, provider=provider, requested=["pt", "en"], warnings=[]), ""]
        if covered else [3, _refusal("unsupported-language"), ""],
    )
    script = tools.binary.read_text(encoding="utf-8")
    tools.binary.write_text(
        script.replace('else "read"\n', 'else "read_pt" if "pt,en" in args else "read"\n'), encoding="utf-8"
    )


def test_a_page_in_another_language_is_read_again_in_it(tools: Tools) -> None:
    _by_language(tools)
    page = tools.read()
    assert (page.text.strip(), page.languages) == (RIGHT, ("pt", "en"))


def test_a_language_nobody_covers_keeps_the_first_reading(tools: Tools) -> None:
    _by_language(tools, covered=False)
    page = tools.read()
    assert (page.text.strip(), page.languages, page.warnings) == (PLAIN, ("en",), ())


@pytest.mark.parametrize("settings, reader", [({"languages": ["en"]}, ("tesseract", "system")), ({}, ("ppocr", "small"))])
def test_named_languages_and_readers_of_many_are_read_once(tools: Tools, settings, reader) -> None:
    _by_language(tools, reader=reader)
    page = tools.read(**settings)
    assert page.text.strip() == PLAIN
