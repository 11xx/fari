"""Text recognition through ``rotulus text``, and which reader is in use.

Everything that depends on how rotulus is asked and what it answers lives here:
the ``text-recognition/1`` result, the ``rotulus/error-1`` failure, the list of
readers, and the names of languages. A whole page goes over in one call, since
rotulus divides and joins long ones itself.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import errors, layout, text as textlib

BACKENDS: tuple[str, ...] = ("auto", "rotulus", "tesseract", "luna")
RECORD = "recognition.json"
RESULT_SCHEMA = "text-recognition/1"

# rotulus bounds each of its own steps. This only ends a program that hangs.
READ_SECONDS = 300.0
ASK_SECONDS = 5.0

# Exit statuses of `rotulus text`: someone has to set something up, or it was cancelled.
_EXIT_SETUP = 3
_EXIT_CANCELLED = 130

_TAG = re.compile(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*\Z")
_READER = re.compile(r"[A-Za-z0-9._-]{1,128}/[A-Za-z0-9._-]{1,128}\Z")

# Tesseract's code and the BCP 47 tag of the same language, where the two differ.
_PACKS = dict(
    pair.split(":")
    for pair in (
        "afr:af amh:am ara:ar asm:as aze:az aze_cyrl:az-Cyrl bel:be ben:bn bod:bo bos:bs bre:br bul:bg cat:ca "
        "ces:cs chi_sim:zh-Hans chi_tra:zh-Hant cos:co cym:cy dan:da deu:de div:dv dzo:dz ell:el eng:en epo:eo "
        "est:et eus:eu fao:fo fas:fa fin:fi fra:fr fry:fy gla:gd gle:ga glg:gl guj:gu hat:ht heb:he hin:hi hrv:hr "
        "hun:hu hye:hy iku:iu ind:id isl:is ita:it jav:jv jpn:ja kan:kn kat:ka kaz:kk khm:km kir:ky kor:ko lao:lo "
        "lat:la lav:lv lit:lt ltz:lb mal:ml mar:mr mkd:mk mlt:mt mon:mn mri:mi msa:ms mya:my nep:ne nld:nl nor:no "
        "oci:oc ori:or pan:pa pol:pl por:pt pus:ps que:qu ron:ro rus:ru san:sa sin:si slk:sk slv:sl snd:sd spa:es "
        "sqi:sq srp:sr srp_latn:sr-Latn sun:su swa:sw swe:sv tam:ta tat:tt tel:te tgk:tg tha:th tir:ti ton:to "
        "tur:tr uig:ug ukr:uk urd:ur uzb:uz uzb_cyrl:uz-Cyrl vie:vi yid:yi yor:yo"
    ).split()
)
_TAGS = {tag.casefold(): code for code, tag in _PACKS.items()} | {"zh": "chi_sim", "nb": "nor", "nn": "nor"}
_CHINESE = {"zh-cn": "zh-Hans", "zh-sg": "zh-Hans", "zh-tw": "zh-Hant", "zh-hk": "zh-Hant", "zh-mo": "zh-Hant"}


class ReaderError(errors.FariError):
    """Text could not be read, with rotulus's stable ``reason``."""

    def __init__(self, reason: str, message: str, *, code: str = errors.DEPENDENCY) -> None:
        super().__init__(code, message)
        self.reason = reason


@dataclass(frozen=True)
class Recognition:
    """Recognized text, line by line, and where each line was."""

    lines: tuple[str, ...]
    boxes: tuple[layout.Box | None, ...]
    reader: str
    languages: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @classmethod
    def of_text(cls, text: str, reader: str, languages: Sequence[str] = ()) -> Recognition:
        lines = tuple(text.splitlines())
        return cls(lines, (None,) * len(lines), reader, tuple(languages))

    @property
    def text(self) -> str:
        """The text as the reader gave it, one recognized line on each line."""
        return "\n".join(self.lines) + ("\n" if self.lines else "")

    @property
    def placed(self) -> bool:
        return any(box is not None for box in self.boxes)

    def paragraphs(self) -> str:
        """The text with its paragraphs put together."""
        return textlib.reflow(self.text, self.boxes)

    def warned(self, *warnings: str) -> Recognition:
        return replace(self, warnings=(*self.warnings, *warnings))

    def details(self) -> dict[str, Any]:
        """What surfaces show about how the text was read."""
        return {"reader": self.reader, "languages": list(self.languages), "warnings": list(self.warnings)}


def check_reader(value: str) -> str:
    reader = value.strip()
    if reader and not _READER.match(reader):
        raise ValueError(f"must be empty or a reader like ppocr/small, not {value!r}")
    return reader


def language_tag(value: str) -> str:
    """The BCP 47 tag that readers know a language by, without the region it is spoken in."""
    tag = value.strip().replace("_", "-")
    if not _TAG.match(tag):
        raise ValueError(f"must be language tags like en, pt or zh-Hant, not {value!r}")
    if tag.casefold() in _CHINESE:
        return _CHINESE[tag.casefold()]
    language, *rest = tag.split("-")
    script = [part.title() for part in rest if len(part) == 4 and part.isalpha()]
    return "-".join([language.lower(), *script[:1]])


def tags_of_packs(packs: str) -> list[str]:
    """The languages that a Tesseract setting like ``eng+por`` names."""
    tags: list[str] = []
    for pack in packs.split("+"):
        code = pack.strip().removesuffix("_vert")
        tag = _PACKS.get(code) or (code if re.fullmatch(r"[a-z]{3}", code) and code not in {"osd", "equ"} else "")
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def packs_of_tags(tags: Sequence[str]) -> list[str]:
    """Tesseract's codes for languages, leaving out those it has no name for."""
    packs: list[str] = []
    for tag in tags:
        folded = tag.casefold()
        pack = _TAGS.get(folded) or _TAGS.get(folded.partition("-")[0]) or (folded if len(folded) == 3 else "")
        if pack and pack not in packs:
            packs.append(pack)
    return packs


def _run(command: Sequence[str], seconds: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=seconds,
        check=False,
    )


def _object(line: str) -> dict[str, Any]:
    try:
        value = json.loads(line)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _strings(value: object) -> tuple[str, ...]:
    return tuple(entry for entry in value if isinstance(entry, str)) if isinstance(value, list) else ()


def _megabytes(size: object) -> str:
    return f"{max(1, round(size / 1e6))} MB" if isinstance(size, int) and size > 0 else ""


def _failure(done: subprocess.CompletedProcess[str], languages: Sequence[str]) -> ReaderError:
    """Say what a person can do about a reading that failed."""
    error = _object(done.stdout.strip()).get("error")
    error = error if isinstance(error, dict) else {}
    reason = str(error.get("reason") or "")
    said = [line for line in done.stderr.splitlines() if line.strip()]
    message = str(error.get("message") or "") or (said[-1].removeprefix("rotulus: ") if said else "")
    if reason == "not-ready" and error.get("provider") and error.get("variant"):
        reader = f"{error['provider']}/{error['variant']}"
        size = _megabytes(error.get("download_bytes"))
        return ReaderError(
            reason,
            f"The text reader {reader} is not set up. Run `rotulus text --enable {reader}`"
            + (f", which downloads {size}." if size else "."),
        )
    if reason == "unsupported-language":
        named = ", ".join(languages) or "the languages asked for"
        return ReaderError(
            reason,
            f"No text reader that is ready covers {named}. `rotulus text --providers` lists what each one covers, "
            "and region.languages is what fari asks for.",
        )
    if reason == "no-reader" or (not reason and done.returncode == _EXIT_SETUP):
        return ReaderError(
            reason or "no-reader",
            "rotulus has no text reader that is ready. `rotulus text --providers` lists them, and "
            "`rotulus text --enable` sets one up.",
        )
    detail = message or f"rotulus stopped with exit status {done.returncode}"
    return ReaderError(reason or "failed", f"rotulus could not read the text: {detail}")


def _boxes(result: Mapping[str, Any], text: str) -> tuple[tuple[str, ...], tuple[layout.Box | None, ...]]:
    """The lines of a result and the place of each, turned so that text runs rightwards and down."""
    spans: list[tuple[int, int, list[tuple[float, float]], str]] = []
    raw = result.get("spans")
    for span in raw if isinstance(raw, list) else ():
        try:
            if span["kind"] != "line":
                continue
            first, last = span["range"]
            corners = [(float(x), float(y)) for x, y in span["polygon"]]
            if first < last and len(corners) >= 3:
                spans.append((int(first), int(last), corners, str(span.get("direction") or "ltr")))
        except (KeyError, TypeError, ValueError):
            continue
    ways = [way for *_, way in spans]
    way = max(set(ways), key=ways.count) if ways else "ltr"

    def turned(corners: Sequence[tuple[float, float]]) -> layout.Box:
        if way == "rtl":
            corners = [(-x, y) for x, y in corners]
        elif way in {"ttb", "btt"}:  # columns that follow each other to the left
            corners = [(y if way == "ttb" else -y, -x) for x, y in corners]
        across, down = zip(*corners)
        return min(across), min(down), max(across), max(down)

    lines: list[str] = []
    boxes: list[layout.Box | None] = []
    start = 0
    for raw_line in text.split("\n"):
        end = start + len(raw_line.encode("utf-8"))
        held = [turned(corners) for first, last, corners, _ in spans if start <= first < last <= end]
        # Only a newline ends a line here, whatever else a reader leaves in it.
        lines.append(" ".join(raw_line.splitlines()).rstrip())
        boxes.append(
            (min(b[0] for b in held), min(b[1] for b in held), max(b[2] for b in held), max(b[3] for b in held))
            if held and raw_line.strip()
            else None
        )
        start = end + 1
    first = next((idx for idx, line in enumerate(lines) if line.strip()), len(lines))
    last = next((idx for idx in range(len(lines), first, -1) if lines[idx - 1].strip()), first)
    return tuple(lines[first:last]), tuple(boxes[first:last])


def read(binary: str, picture: Path, *, reader: str = "", languages: Sequence[str] = ()) -> Recognition:
    """Read one picture, as a whole, with ``reader`` or the one rotulus chooses."""
    command = [binary, "text", str(picture), "--json"]
    if languages:
        command += ["--lang", ",".join(languages)]
    if reader:
        command += ["--provider", reader]
    try:
        done = _run(command, READ_SECONDS)
    except subprocess.TimeoutExpired:
        raise ReaderError("timeout", "rotulus took too long to read the text") from None
    except OSError as err:
        raise ReaderError("failed", f"rotulus could not be started: {err}") from err
    if done.returncode == _EXIT_CANCELLED:
        raise InterruptedError("text recognition was cancelled")
    if done.returncode != 0:
        raise _failure(done, languages)
    result = _object(done.stdout)
    text, provider = result.get("text"), result.get("provider")
    if result.get("schema") != RESULT_SCHEMA or not isinstance(text, str) or not isinstance(provider, dict):
        raise ReaderError("failed", "rotulus answered with something that is not recognized text")
    lines, boxes = _boxes(result, text)
    return Recognition(
        lines,
        boxes,
        f"{provider.get('id')}/{provider.get('variant')}",
        _strings(result.get("requested")),
        _strings(result.get("warnings")),
    )


def readers(binary: str) -> dict[str, Any]:
    """What ``rotulus text --providers`` lists, or an empty object when it cannot say."""
    try:
        done = _run([binary, "text", "--providers", "--json"], ASK_SECONDS)
    except (OSError, subprocess.SubprocessError):
        return {}
    return _object(done.stdout) if done.returncode == 0 else {}


def _offers(listing: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every free reader in rotulus's order, with its ``id/variant`` and a name for people."""
    found: list[dict[str, Any]] = []
    providers = listing.get("providers")
    for provider in providers if isinstance(providers, list) else ():
        offers = provider.get("offers") if isinstance(provider, dict) else None
        usable = [
            offer
            for offer in (offers if isinstance(offers, list) else ())
            if isinstance(offer, dict) and offer.get("method") == RESULT_SCHEMA and offer.get("billing") == "free"
        ]
        name = str((provider.get("name") or provider.get("id")) if usable else "")
        for offer in usable:
            variant = str(offer.get("variant") or "")
            label = f"{name} {variant}" if len(usable) > 1 else name
            found.append({**offer, "reader": f"{provider.get('id')}/{variant}", "label": label})
    return found


def _pinned(binary: str) -> str | None:
    """The reader that rotulus's own settings name, or ``None`` when that is not known."""
    try:
        done = _run([binary, "config", "get", "text.provider"], ASK_SECONDS)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def destination(binary: str, reader: str) -> str:
    """Where pictures go for ``reader``, or for the one rotulus is set to: empty when they stay here.

    Left alone, rotulus only chooses readers on this machine. One named in a
    setting may send pictures away, and so may one that nothing is known about.
    """
    named = reader or _pinned(binary)
    if named == "":
        return ""
    if named:
        for offer in _offers(readers(binary)):
            if offer["reader"] == named:
                return "" if offer.get("network") == "none" else str(offer.get("network") or "an unknown place")
        if reader:
            raise ReaderError(
                "no-reader", f"rotulus has no text reader {reader!r}. `rotulus text --providers` lists the ones it has."
            )
    return "an unknown place"


def status(binary: str | None, backend: str, reader: str, languages: Sequence[str]) -> dict[str, Any]:
    """Which reader the next capture gets, for a settings row. It never fails and downloads nothing."""
    listing = readers(binary) if binary else {}
    offers = _offers(listing)
    known = {offer["reader"]: offer for offer in offers}
    direct = shutil.which("tesseract") is not None
    report: dict[str, Any] = {
        "ocr": backend,
        "rotulus": bool(binary),
        "settings": bool(binary) and _has_settings(str(binary)),
        "reader": "tesseract",
        "label": "Tesseract",
        "state": "ready" if direct else "unavailable",
        "languages": list(languages),
        "suggested": None,
    }
    if not direct:
        report["reason"] = "Tesseract is not installed"
    if backend == "luna":
        report.update(reader="luna", label="Luna", state="ready" if shutil.which("codex") else "unavailable")
        report.pop("reason", None)
        return report
    if backend == "tesseract":
        return report

    named = reader or ((_pinned(str(binary)) or "") if binary else "")
    selected = listing.get("selected")
    if named:
        used = known.get(named)
    elif isinstance(selected, dict):
        used = known.get(f"{selected.get('provider')}/{selected.get('variant')}")
    elif "selected" not in listing and offers and offers[0].get("state") == "ready":
        used = offers[0]  # a rotulus that names no choice takes its first reader or none
    else:
        used = None
    away = used is not None and used.get("network") != "none"
    if used is not None and (backend == "rotulus" or (used.get("state") == "ready" and (bool(reader) or not away))):
        report.update(reader=used["reader"], label=used["label"], state=str(used.get("state") or "unchecked"))
        report.pop("reason", None)
        if used.get("reason") and used.get("state") != "ready":
            report["reason"] = str(used["reason"])
        if away:
            report["network"] = str(used.get("network"))
    elif backend == "rotulus":
        report.update(reader=named, label=named, state="unavailable")
        report["reason"] = "no text reader is ready" if binary else "rotulus is not installed"

    if not named:
        wanted = {tag.casefold() for tag in languages}
        for offer in offers:
            if offer["reader"] == report["reader"]:
                break
            covered = {tag.casefold() for tag in _strings(offer.get("languages"))}
            if offer.get("network") == "none" and offer.get("state") == "not-enabled" and wanted <= covered:
                report["suggested"] = {
                    "reader": offer["reader"],
                    "label": offer["label"],
                    "download_bytes": offer.get("download_bytes"),
                    "license": offer.get("license"),
                }
                break
    return report


def _has_settings(binary: str) -> bool:
    try:
        return "rotulus settings" in _run([binary, "--help"], ASK_SECONDS).stdout
    except (OSError, subprocess.SubprocessError):
        return False


def status_line(report: Mapping[str, Any]) -> str:
    """One line about the reader in use."""
    line = f"{report['label'] or 'none'}, {report['state']}"
    if report.get("reason"):
        line += f" ({report['reason']})"
    if report.get("network"):
        line += f", sends pictures to {report['network']}"
    better = report.get("suggested")
    if better:
        size = _megabytes(better.get("download_bytes"))
        line += f". `rotulus text --enable {better['reader']}` adds {better['label']}" + (f" ({size})" if size else "")
    return line


__all__ = [
    "BACKENDS",
    "RECORD",
    "ReaderError",
    "Recognition",
    "check_reader",
    "destination",
    "language_tag",
    "packs_of_tags",
    "read",
    "readers",
    "status",
    "status_line",
    "tags_of_packs",
]
