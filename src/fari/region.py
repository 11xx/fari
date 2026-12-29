"""Screen-region capture and OCR pipeline (`fari region`) over rotulus/capture-1."""

from __future__ import annotations

import csv
import fcntl
import io
import json
import os
import re
import secrets
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from . import captures, catalog, config as configlib, deletion, errors, ids, language, layout, library, pictures, pipeline, playback, policy, recognize, status as status_mod, steer as steer_mod, telemetry, usage

CONTRACT_SCHEMA = "rotulus/capture-1"
# The button that `make install-gui` registers with rotulus.
ROTULUS_ACTION = "fari-read-aloud"

# How long an overlay may take to say whether it was in the picture.
PICTURE_ACK_SECONDS = 0.5
# A stopped reading may take a moment to settle before it can be removed.
REPLACE_PATIENCE_SECONDS = 3.0
# Share of the earlier reading's lines that must be on the scrolled page for it to be the same page.
REPLACE_SHARED_LINES = 0.8


class CaptureCancelled(RuntimeError):
    """Raised when a screen capture is cancelled before finishing."""


def capture_binary() -> str:
    """Resolve capture executable: env override -> rotulus -> scrollshot."""
    override = os.environ.get("FARI_REGION_CAPTURE_BIN", "").strip()
    if override:
        return override
    for candidate in ("rotulus", "scrollshot"):
        found = shutil.which(candidate)
        if found:
            return found
    return "rotulus"


def is_rotulus(binary: str) -> bool:
    """Tell rotulus, which selects a region by itself, from another capture tool."""
    return Path(binary).name == "rotulus"


def runtime_root() -> Path:
    configured = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    root = Path(configured) / "fari" / "region" if configured else Path(f"/tmp/fari-region-{os.getuid()}")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def legacy_runs_root() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "tts-region" / "runs"


def list_region_runs(root: Path | str | None = None) -> list[Path]:
    """List region readings in the resolved library root and legacy tts-region runs."""
    found: list[Path] = []
    try:
        lib_root = library.resolve_root(root).path
    except library.LibraryError:
        lib_root = None
    if lib_root is not None:
        found.extend(r.path for r in library.list_region_readings(lib_root))
    legacy_found: list[Path] = []
    legacy = legacy_runs_root()
    if legacy.is_dir():
        for entry in legacy.iterdir():
            if entry.is_dir() and (entry / "manifest.json").exists():
                legacy_found.append(entry)
    legacy_found.sort(key=lambda p: p.name, reverse=True)
    found.extend(legacy_found)
    return found


def notify(summary: str, body: str = "", urgency: str = "normal", tag: str | None = "fari-region-run") -> None:
    if not shutil.which("notify-send"):
        return
    cmd = ["notify-send", "-u", urgency, "-a", "fari"]
    if tag:
        cmd += [
            "-h", f"string:x-canonical-private-synchronous:{tag}",
            "-h", f"string:x-dunst-stack-tag:{tag}",
        ]
    cmd += [summary, body]
    subprocess.run(cmd, check=False)


def resolve_geometry(geometry: str | None) -> str:
    if geometry:
        return geometry.strip()
    proc = subprocess.run(
        ["slurp", "-f", "%x,%y %wx%h"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise CaptureCancelled(proc.stderr.strip() or "region selection cancelled")
    return proc.stdout.strip()


def clean_text(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + ("\n" if lines else "")


def _norm_line(line: str) -> str:
    return " ".join(line.split()).casefold()


Placed = tuple[str, layout.Box | None]


def parse_tesseract_lines(raw: str) -> list[Placed]:
    """The lines of one strip with their places, and an empty one between paragraphs.

    Text without Tesseract's table of words has lines but no places.
    """
    if not raw.startswith("level\t"):
        return [(line, None) for line in clean_text(raw).splitlines()]
    # A quotation mark in a word is only a character of it.
    words: dict[tuple[str, ...], list[tuple[str, layout.Box]]] = {}
    for row in csv.DictReader(io.StringIO(raw), delimiter="\t", quoting=csv.QUOTE_NONE):
        word = (row.get("text") or "").strip()
        if not word:
            continue
        key = tuple(row.get(part) or "0" for part in ("page_num", "block_num", "par_num", "line_num"))
        try:
            left, top, width, height = (float(row[part]) for part in ("left", "top", "width", "height"))
        except (KeyError, TypeError, ValueError):
            left = top = width = height = 0.0
        words.setdefault(key, []).append((word, (left, top, left + width, top + height)))
    lines: list[Placed] = []
    paragraph: tuple[str, ...] | None = None
    for key, held in words.items():
        if paragraph is not None and key[:3] != paragraph:
            lines.append(("", None))
        paragraph = key[:3]
        boxes = [box for _, box in held]
        lines.append((
            " ".join(word for word, _ in held),
            (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)),
        ))
    return lines


def without_overlap(previous: Sequence[str], following: Sequence[Placed], overlap_px: float) -> list[Placed]:
    """The lines of a strip that the strip before, which it overlaps, did not already have."""
    lines = list(following)
    before = [_norm_line(line) for line in previous if line.strip()]
    tail = set(before[-10:])
    while lines:
        text, box = lines[0]
        repeated = box is not None and (box[1] + box[3]) / 2 <= overlap_px and _norm_line(text) in tail
        if text.strip() and not repeated:
            break
        lines.pop(0)
    named = [(idx, _norm_line(text)) for idx, (text, _) in enumerate(lines) if text.strip()]
    for size in range(min(8, len(before), len(named)), 0, -1):
        if before[-size:] == [text for _, text in named[:size]]:
            del lines[: named[size - 1][0] + 1]
            break
    while lines and not lines[0][0].strip():
        lines.pop(0)
    return lines


def tesseract_strip(path: Path, language: str = "eng", psm: int = 6, *, tsv: bool = False) -> str:
    cmd = ["tesseract", str(path), "stdout", "-l", language, "--psm", str(psm)]
    if tsv:
        cmd.append("tsv")
    # Strips are read side by side, and Tesseract's own threads only spin against each other then.
    env = {"OMP_THREAD_LIMIT": "1", **os.environ}
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, env=env)
    except FileNotFoundError:
        raise recognize.ReaderError("not-installed", "Tesseract is not installed.") from None
    except subprocess.CalledProcessError as err:
        said = (err.stderr or b"").decode("utf-8", errors="replace").strip()
        if "Failed loading language" in said or "Error opening data file" in said:
            raise recognize.ReaderError(
                "unsupported-language",
                f"Tesseract has no data for {language}. Install its language package, or change region.language.",
            ) from err
        last = said.splitlines()[-1] if said else f"exit status {err.returncode}"
        raise recognize.ReaderError("failed", f"Tesseract could not read the text: {last}") from err
    decoded = result.stdout.decode("utf-8", errors="replace")
    return decoded if tsv else clean_text(decoded)


def tesseract_page(
    strips: Sequence[dict[str, Any]], language: str = "eng", psm: int = 6, *, max_workers: int = 4
) -> recognize.Recognition:
    """Read the strips of a page side by side and put them together by the places of their lines."""
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(strips)))) as pool:
        raw = list(pool.map(lambda item: tesseract_strip(Path(item["path"]), language, psm, tsv=True), strips))
    page: list[Placed] = []
    start = end = 0
    overlaps = False
    for item, text in zip(strips, raw):
        # A strip that does not say where it is follows the one before.
        start = int(item.get("y_start", end))
        lines = parse_tesseract_lines(text)
        if overlaps and page:
            lines = without_overlap([line for line, _ in page], lines, max(0, end - start))
        page += [
            (line, None if box is None else (box[0], box[1] + start, box[2], box[3] + start)) for line, box in lines
        ]
        end = int(item.get("y_end", start))
        overlaps = str(item.get("cut_kind", "")) == "overlap"
    return recognize.Recognition(
        tuple(line for line, _ in page),
        tuple(box for _, box in page),
        "tesseract",
        tuple(recognize.tags_of_packs(language)),
    )


def check_ocr_policy(
    backend: str,
    priv_policy: policy.PrivacyPolicy,
    *,
    today: date | None = None,
    reader: str = "",
    away: str = "",
) -> tuple[str, str, dict[str, Any]]:
    """Enforce unified privacy policy on OCR egress and return ``(label, tier, claims)``.

    ``away`` is where a rotulus ``reader`` sends pictures, and is empty for one on this machine.
    """
    now = date.today() if today is None else today
    if backend == "tesseract" or (backend == "rotulus" and not away):
        claims = {"training": "none", "retention": "zero"}
        return "local", "local", claims
    if backend in {"luna", "rotulus"}:
        claims_obj = catalog.PrivacyClaims("unknown", "unknown", now)
        label = policy.check_privacy(
            stage="ocr",
            route_name=f"ocr:{reader or backend}",
            claims=claims_obj,
            policy=priv_policy,
            is_local=False,
            is_subscription_cli=True,
            today=now,
        )
        return label, "subscription", {"training": "unknown", "retention": "unknown"}
    raise ValueError(f"unknown OCR backend: {backend!r}")


def _luna_page(strips: Sequence[dict[str, Any]]) -> recognize.Recognition:
    schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    }
    prompt = (
        "Transcribe all visible text in these vertically ordered image strips "
        "exactly as written. Preserve paragraph and line order, punctuation, and "
        "capitalization. Deduplicate any text repeated across strip boundaries. "
        "Return only the schema result."
    )
    with tempfile.TemporaryDirectory(prefix="fari-region-luna-") as tmpdir:
        root = Path(tmpdir)
        image_args: list[str] = []
        for item in strips:
            image_args.extend(["--image", str(item["path"])])
        schema_path = root / "schema.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        out_path = root / "output.json"
        cmd = [
            "codex", "exec", "-m", "gpt-5.6-luna",
            "-c", 'model_reasoning_effort="low"',
            "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
            "--sandbox", "read-only",
            "--output-schema", str(schema_path),
            "--output-last-message", str(out_path),
            prompt, *image_args,
        ]
        subprocess.run(cmd, check=True)
        parsed = json.loads(out_path.read_text(encoding="utf-8"))
    return recognize.Recognition.of_text(clean_text(str(parsed["text"])), "luna")


def _read_and_record(
    read: Callable[[], recognize.Recognition],
    backend: str,
    *,
    strips: int,
    reader: str = "",
    away: str = "",
    model: str = "",
    priv_policy: policy.PrivacyPolicy | None = None,
    run_id: str | None = None,
    ephemeral: bool = False,
    today: date | None = None,
    keep_logs: bool = True,
) -> recognize.Recognition:
    """Run one reader if the privacy policy lets it have the picture, and write a usage receipt."""
    try:
        pol_label, tier, claims_dict = check_ocr_policy(
            backend, priv_policy or policy.PrivacyPolicy(), today=today, reader=reader, away=away
        )
    except policy.PolicyError as err:
        if keep_logs:
            try:
                telemetry.record(
                    telemetry.TelemetryEvent(
                        surface="region",
                        route=f"ocr:{reader or backend}",
                        prep_backend="none",
                        outcome="refused",
                        exit_code=2,
                        run_id=run_id,
                        error_class=type(err).__name__,
                        error_message=str(err),
                    )
                )
            except OSError:
                pass
        raise
    page: recognize.Recognition | None = None
    try:
        page = read()
        return page
    finally:
        used = page.reader if page is not None else (reader or backend)
        if keep_logs:
            try:
                usage.record(
                    usage.Receipt(
                        stage="ocr",
                        route=f"ocr:{used}",
                        model=model or used,
                        key_fingerprint=None,
                        declared_tier=tier,
                        privacy_claims=claims_dict,
                        policy_satisfied=pol_label,
                        cost_basis="local" if tier == "local" else "subscription",
                        estimated_units={"strips": strips},
                        actual_units={"strips": strips, "chars": len(page.text) if page is not None else 0},
                        estimated_usd=0.0,
                        actual_usd=0.0,
                        run_id=run_id,
                        ephemeral=ephemeral,
                        outcome="complete" if page is not None else "failed",
                    )
                )
            except OSError:
                pass


def text_binary() -> str | None:
    """The rotulus that reads text, which is the one that takes the pictures if there is a choice."""
    binary = capture_binary()
    return shutil.which(binary if is_rotulus(binary) else "rotulus")


def read_aloud_in_rotulus() -> str:
    """Whether rotulus offers its pictures to fari, in words, or nothing when it cannot offer any."""
    binary = text_binary()
    if binary is None:
        return ""
    try:
        shown = subprocess.run(
            [binary, "actions", "--json"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10.0
        )
        listed = json.loads(shown.stdout)
        actions = {str(item["id"]): item for item in listed["actions"]}
        refused = {Path(path).name: str(reason) for path, reason in listed["refused"].items()}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        return ""
    action = actions.get(ROTULUS_ACTION)
    if action is None:
        reason = refused.get(f"{ROTULUS_ACTION}.json")
        return f"refused, {reason}" if reason else "not registered, `make install-gui` does it"
    if not action.get("enabled"):
        return "off, switch it on in its settings"
    return "on" if action.get("shown", True) else "on, but others come before it"


def wanted_languages(region_cfg: dict[str, Any]) -> list[str]:
    """The languages to ask rotulus for, or nothing to leave them to it."""
    listed = list(region_cfg.get("languages") or [])
    packs = str(region_cfg.get("language") or "")
    if listed or packs == configlib.DEFAULTS["region"]["language"]:
        return listed
    return recognize.tags_of_packs(packs)


def _tesseract_packs(region_cfg: dict[str, Any]) -> tuple[str, list[str]]:
    """The language setting for Tesseract itself, and what it does not cover."""
    default = str(configlib.DEFAULTS["region"]["language"])
    packs = str(region_cfg.get("language") or default)
    listed = list(region_cfg.get("languages") or [])
    if packs != default or not listed:
        return packs, []
    try:
        shown = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, check=False).stdout
    except OSError:
        return packs, []
    installed = set(shown.split())
    found = {tag: [pack for pack in recognize.packs_of_tags([tag]) if pack in installed] for tag in listed}
    covered = list(dict.fromkeys(pack for held in found.values() for pack in held))
    return "+".join(covered) or packs, [tag for tag, held in found.items() if not held]


def reader_status(region_cfg: dict[str, Any]) -> dict[str, Any]:
    """The text reader that the next capture gets."""
    return recognize.status(
        text_binary(), str(region_cfg.get("ocr", "auto")), str(region_cfg.get("reader") or ""), wanted_languages(region_cfg)
    )


def _whole_picture(record: dict[str, Any]) -> Path | None:
    strips = list(record.get("strips") or [])
    if len(strips) == 1:  # the page itself, and always a PNG
        return Path(strips[0]["path"])
    return Path(record["path"]) if record.get("path") else None


def _read_with_rotulus(
    record: dict[str, Any], region_cfg: dict[str, Any], *, insisted: bool, **recording: Any
) -> recognize.Recognition:
    binary, picture = text_binary(), _whole_picture(record)
    if binary is None:
        raise recognize.ReaderError(
            "not-installed", "rotulus is not installed. Install it, or set region.ocr to tesseract."
        )
    if picture is None:
        raise recognize.ReaderError("bad-input", "rotulus reads whole pages, and this capture only has strips.")
    reader = str(region_cfg.get("reader") or "")
    away = recognize.destination(binary, reader)
    if away and not insisted and not reader:
        raise recognize.ReaderError("network", f"rotulus is set to a reader that sends pictures to {away}.")
    languages = wanted_languages(region_cfg)
    return _read_and_record(
        lambda: recognize.read(binary, picture, reader=reader, languages=languages),
        "rotulus",
        reader=reader,
        away=away,
        strips=len(record.get("strips") or ()) or 1,
        **recording,
    )


def recognize_capture(record: dict[str, Any], region_cfg: dict[str, Any], **recording: Any) -> recognize.Recognition:
    """Read a captured page, and in its own language when that turns out to be another one.

    Tesseract only knows the letters of the languages it is asked for, and drops
    the accents of any other. Unless the settings name languages, a page that is
    surely in one it was not asked for is read again.
    """
    page = _read_capture(record, region_cfg, **recording)
    if page.reader.partition("/")[0] != "tesseract" or wanted_languages(region_cfg):
        return page
    found = language.detect(page.text)
    # Readers know Norwegian by the tag of both its forms.
    tag = {"nb": "no"}.get(found, found)
    if tag in {"", "en"} or tag in {language.primary(asked) for asked in page.languages}:
        return page
    try:
        again = _read_capture(record, {**region_cfg, "languages": [tag, *(page.languages or ("en",))]}, **recording)
    except (recognize.ReaderError, policy.PolicyError):
        return page
    # A further warning says that this language could not be read after all.
    return again if again.text.strip() and len(again.warnings) <= len(page.warnings) else page


def _read_capture(record: dict[str, Any], region_cfg: dict[str, Any], **recording: Any) -> recognize.Recognition:
    """Read a captured page with the reader the region settings name.

    ``auto`` reads with Tesseract itself whenever rotulus cannot, and says so. It
    never sends a picture away unless ``region.reader`` names a reader that does.
    """
    backend = str(region_cfg.get("ocr", "auto"))
    strips = list(record.get("strips") or [])
    if not strips and record.get("path"):
        strips = [{"index": 1, "path": str(record["path"]), "cut_kind": "end"}]
    if not strips:
        return recognize.Recognition((), (), backend)
    if backend == "luna":
        return _read_and_record(
            lambda: _luna_page(strips), "luna", model="gpt-5.6-luna", strips=len(strips), **recording
        )
    if backend not in recognize.BACKENDS:
        raise ValueError(f"unknown OCR backend: {backend!r}")

    problem = ""
    if backend != "tesseract":
        try:
            return _read_with_rotulus(record, region_cfg, insisted=backend == "rotulus", **recording)
        except recognize.ReaderError as err:
            if backend == "rotulus":
                raise
            problem = str(err)
    packs, uncovered = _tesseract_packs(region_cfg)
    try:
        page = _read_and_record(
            lambda: tesseract_page(strips, packs, int(region_cfg.get("psm", 6))),
            "tesseract",
            strips=len(strips),
            **recording,
        )
    except recognize.ReaderError as err:
        if problem:
            raise recognize.ReaderError(err.reason, f"{problem} {err}") from err
        raise
    if uncovered:
        page = page.warned(f"Tesseract has no data for {', '.join(uncovered)}.")
    return page.warned(f"Read with Tesseract. {problem}") if problem else page


def build_region_speech_config(configured: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Build an isolated speech configuration for ``fari region``.

    Built-in region defaults stay strictly local: a user's top-level cloud
    ``[speech].route`` is never inherited unless explicitly configured under
    ``[region]`` (``region.route`` or ``region.setup``).
    """
    region_cfg = configured.get("region", configlib.DEFAULTS["region"])
    speech_cfg = deepcopy(configlib.DEFAULTS)
    # Preserve daemon/keys/setups/cast/library/logs from user config, keeping route local by default.
    speech_cfg["daemon"] = deepcopy(configured.get("daemon", configlib.DEFAULTS["daemon"]))
    speech_cfg["library"] = deepcopy(configured.get("library", configlib.DEFAULTS["library"]))
    speech_cfg["logs"] = deepcopy(configured.get("logs", configlib.DEFAULTS["logs"]))
    speech_cfg["prep"] = deepcopy(configured.get("prep", configlib.DEFAULTS["prep"]))
    speech_cfg["routing"] = deepcopy(configured.get("routing", configlib.DEFAULTS["routing"]))
    for nested in ("setups", "cast", "keys", "prep_entries"):
        if nested in configured:
            speech_cfg[nested] = deepcopy(configured[nested])

    speech_cfg["speech"]["route"] = str(region_cfg.get("route", "local:kokoro")) or "local:kokoro"
    speech_cfg["speech"]["fallback_route"] = str(configured["speech"].get("fallback_route", "") or "")
    speech_cfg["speech"]["local_fallback"] = bool(configured["speech"].get("local_fallback", True))
    speech_cfg["speech"]["window"] = bool(region_cfg.get("window", True))
    speech_cfg["speech"]["speed"] = float(configured["speech"]["speed"])
    speech_cfg["speech"]["play"] = bool(configured["speech"]["play"])
    speech_cfg["speech"]["wait"] = bool(configured["speech"]["wait"])
    speech_cfg["speech"]["gen_voice"] = str(configured["speech"]["gen_voice"])
    for key in ("accent", "accents", "voice_variety", "voice_gender", "voices_avoided", "gen_lang", "language"):
        speech_cfg["speech"][key] = deepcopy(configured["speech"].get(key, configlib.DEFAULTS["speech"][key]))
    speech_cfg["speech"]["voices"] = dict(configured["speech"].get("voices") or {})
    speech_cfg["routing"]["setup"] = str(region_cfg.get("setup", "")).strip()
    region_prep = str(region_cfg.get("prep", "")).strip()
    if region_prep:
        speech_cfg["prep"]["entry"] = ""
        if region_prep == "none":
            speech_cfg["prep"]["enabled"] = False
            speech_cfg["prep"]["backend"] = "none"
        else:
            prev_backend = str(speech_cfg["prep"].get("backend", "")).strip()
            if prev_backend and prev_backend != region_prep:
                speech_cfg["prep"]["model"] = ""
            speech_cfg["prep"]["enabled"] = True
            speech_cfg["prep"]["backend"] = region_prep
    region_model = str(region_cfg.get("prep_model", "")).strip()
    if region_model:
        speech_cfg["prep"]["entry"] = ""
        speech_cfg["prep"]["model"] = region_model
    return speech_cfg


def run_capture_shot(
    geometry: str | None,
    output_path: Path,
    image_format: str,
    strips_dir: Path,
    result_json: Path,
    *,
    binary: str | None = None,
    layers: str | None = None,
) -> dict[str, Any]:
    """Take one picture. Without ``geometry`` rotulus selects the region and the record names it.

    ``layers="exclude"`` asks for one without panels and overlays, and the record
    says whether it is.
    """
    exe = binary or capture_binary()
    cmd = [
        exe, "shot",
        *(("--geometry", geometry) if geometry else ()),
        *(("--layers", layers) if layers else ()),
        "-o", str(output_path),
        "--format", image_format,
        "--strips-dir", str(strips_dir),
        "--result-json", str(result_json),
        "--copy", "none",
        "--no-notify",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode == 130 and not geometry:
        raise CaptureCancelled(proc.stderr.strip() or "region selection cancelled")
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"{exe} shot failed (exit {proc.returncode})")
    data = json.loads(result_json.read_text(encoding="utf-8"))
    if data.get("schema") != CONTRACT_SCHEMA:
        raise RuntimeError(f"unexpected capture schema: {data.get('schema')!r}")
    return data


def _session_path() -> Path:
    return runtime_root() / "scroll.json"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _close_fd_quietly(fd: int | None) -> None:
    if fd is None or fd < 0:
        return
    try:
        os.close(fd)
    except OSError:
        pass


def _wait_capture_ack(ack_fd: int | None, timeout: float = 0.35) -> str:
    """Wait briefly for one line from the supervising overlay, and return it or an empty string."""
    if ack_fd is None or ack_fd < 0:
        return ""
    deadline = time.monotonic() + max(0.0, timeout)
    buf = bytearray()
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return ""
            try:
                readable, _, _ = select.select([ack_fd], [], [], remaining)
            except (OSError, ValueError):
                return ""
            if not readable:
                return ""
            try:
                chunk = os.read(ack_fd, 64)
            except OSError:
                return ""
            if not chunk:
                return ""
            buf.extend(chunk)
            if b"\n" in buf:
                return buf.partition(b"\n")[0].decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def read_scroll_session() -> dict[str, Any] | None:
    path = _session_path()
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not _pid_alive(int(data.get("pid", 0))):
            path.unlink(missing_ok=True)
            return None
        return data
    except (OSError, ValueError, json.JSONDecodeError):
        path.unlink(missing_ok=True)
        return None


def read_global_rotulus_session() -> dict[str, Any] | None:
    """Inspect rotulus's own runtime session files under XDG_RUNTIME_DIR."""
    configured = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if not configured:
        return None
    rotulus_dir = Path(configured) / "rotulus"
    session_json = rotulus_dir / "session.json"
    if session_json.exists():
        try:
            data = json.loads(session_json.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                pid = int(data.get("pid", 0))
                if _pid_alive(pid):
                    result = dict(data)
                    result["pid"] = pid
                    result.setdefault("source", "rotulus")
                    result.setdefault("phase", "capturing")
                    return result
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    session_pid = rotulus_dir / "session.pid"
    if session_pid.exists():
        try:
            pid = int(session_pid.read_text(encoding="utf-8").strip())
            if _pid_alive(pid):
                return {"pid": pid, "phase": "capturing", "source": "rotulus"}
        except (OSError, ValueError):
            pass
    return None


def active_scroll_session() -> dict[str, Any] | None:
    """Return fari's active scroll session, falling back to a global rotulus session."""
    own = read_scroll_session()
    if own is not None:
        return own
    return read_global_rotulus_session()


def _write_scroll_session(data: dict[str, Any]) -> None:
    path = _session_path()
    tmp = path.with_name(f".scroll.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise errors.FariError(errors.INVALID_REQUEST, f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def validate_capture_record(
    raw_record: Any,
    *,
    base_dir: Path | None = None,
    check_files: bool = True,
) -> dict[str, Any]:
    """Validate a ``rotulus/capture-1`` record and optionally resolve/check image paths."""
    if not isinstance(raw_record, dict):
        if hasattr(raw_record, "items"):
            raw_record = dict(raw_record)
        else:
            raise errors.FariError(errors.INVALID_REQUEST, "capture record must be a JSON object")

    if "schema" not in raw_record:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "missing required field 'schema' in capture record",
        )
    raw_schema = raw_record["schema"]
    if not isinstance(raw_schema, str):
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "capture field 'schema' must be a string",
        )
    if raw_schema != CONTRACT_SCHEMA:
        raise errors.FariError(
            errors.UNSUPPORTED_SCHEMA,
            f"unsupported capture schema {raw_schema!r}; expected {CONTRACT_SCHEMA!r}",
        )

    record: dict[str, Any] = deepcopy(raw_record)
    resolve_base = Path.cwd() if base_dir is None else base_dir

    # Validate archive path (optional or null).
    raw_path = record.get("path")
    resolved_archive: str | None = None
    if raw_path is not None:
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise errors.FariError(
                errors.INVALID_REQUEST,
                "capture field 'path' must be a non-empty string or null",
            )
        p = Path(raw_path).expanduser()
        if check_files:
            resolved_p = p.resolve() if p.is_absolute() else (resolve_base / p).resolve()
            if not resolved_p.is_file():
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"capture archive image not found: {resolved_p}",
                )
            resolved_archive = str(resolved_p)
        else:
            resolved_archive = raw_path
    record["path"] = resolved_archive

    # Validate gaps[].
    raw_gaps = record.get("gaps", [])
    if not isinstance(raw_gaps, list):
        raise errors.FariError(errors.INVALID_REQUEST, "capture field 'gaps' must be a list")
    clean_gaps: list[dict[str, Any]] = []
    for idx, gap in enumerate(raw_gaps):
        if not isinstance(gap, dict):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"capture gaps[{idx}] must be a JSON object",
            )
        clean_gaps.append(gap)
    record["gaps"] = clean_gaps

    # Validate strips[].
    raw_strips = record.get("strips", [])
    if not isinstance(raw_strips, list):
        raise errors.FariError(errors.INVALID_REQUEST, "capture field 'strips' must be a list")
    clean_strips: list[dict[str, Any]] = []
    for idx, strip in enumerate(raw_strips):
        if not isinstance(strip, dict):
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"capture strips[{idx}] must be a JSON object",
            )
        raw_strip_path = strip.get("path")
        if not isinstance(raw_strip_path, str) or not raw_strip_path.strip():
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"capture strips[{idx}].path must be a non-empty string",
            )
        if check_files:
            sp = Path(raw_strip_path).expanduser()
            resolved_sp = sp.resolve() if sp.is_absolute() else (resolve_base / sp).resolve()
            if not resolved_sp.is_file():
                raise errors.FariError(
                    errors.INVALID_REQUEST,
                    f"capture strip image not found: {resolved_sp}",
                )
            strip["path"] = str(resolved_sp)
        clean_strips.append(strip)
    record["strips"] = clean_strips

    if not clean_strips and resolved_archive is None:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            "capture record must include at least one strip or a non-null 'path'",
        )
    return record


def load_capture_record(source: str | Path) -> dict[str, Any]:
    """Read and validate a ``rotulus/capture-1`` record from ``source`` or stdin (``-``)."""
    src_str = str(source)
    if src_str == "-":
        raw = sys.stdin.read()
        base_dir = Path.cwd()
    else:
        src_path = Path(src_str).expanduser()
        if not src_path.is_file():
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"capture JSON file not found: {src_path}",
            )
        try:
            raw = src_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as err:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"capture file is not valid UTF-8: {err}",
            ) from err
        except OSError as err:
            raise errors.FariError(
                errors.INVALID_REQUEST,
                f"cannot read capture file {src_path}: {err}",
            ) from err
        base_dir = src_path.resolve().parent

    try:
        parsed = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    except errors.FariError:
        raise
    except (ValueError, TypeError) as err:
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"invalid JSON in capture record: {err}",
        ) from err
    return validate_capture_record(parsed, base_dir=base_dir, check_files=True)


def _copy_capture_to_attachments(record: dict[str, Any], attachments_dir: Path) -> dict[str, Any]:
    """Copy archive/strip images into ``attachments_dir`` and write normalized ``capture.json``."""
    attachments_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    stored = deepcopy(record)

    archive_path_raw = stored.get("path")
    if archive_path_raw:
        src_archive = Path(archive_path_raw)
        ext = src_archive.suffix
        if not ext:
            fmt = str(stored.get("format") or "").strip().lstrip(".")
            ext = f".{fmt}" if fmt else ".png"
        dst_archive = attachments_dir / f"capture{ext}"
        if src_archive.resolve() != dst_archive.resolve():
            shutil.copy2(src_archive, dst_archive)
        stored["path"] = str(dst_archive)

    strips = list(stored.get("strips") or [])
    if strips:
        strips_dir = attachments_dir / "strips"
        strips_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        used_names: set[str] = set()
        for idx, strip in enumerate(strips, start=1):
            src_strip = Path(strip["path"])
            candidate = src_strip.name or f"strip-{idx:04d}{src_strip.suffix or '.png'}"
            if candidate in used_names:
                stem = src_strip.stem or f"strip-{idx:04d}"
                suffix = src_strip.suffix or ".png"
                candidate = f"{stem}-{idx:04d}{suffix}"
            used_names.add(candidate)
            dst_strip = strips_dir / candidate
            if src_strip.resolve() != dst_strip.resolve():
                shutil.copy2(src_strip, dst_strip)
            strip["path"] = str(dst_strip)
        stored["strips"] = strips

    cap_json = attachments_dir / "capture.json"
    tmp_json = attachments_dir / f".capture.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    tmp_json.write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_json, cap_json)
    return stored


def _recognize_record(
    record: dict[str, Any],
    configured: dict[str, dict[str, Any]],
    *,
    run_id: str | None,
    ephemeral: bool,
    today: date | None = None,
) -> recognize.Recognition:
    """Recognize the text of a captured record under the region settings."""
    region_cfg = configured.get("region", configlib.DEFAULTS["region"])
    gaps = list(record.get("gaps", []))
    if gaps:
        if bool(region_cfg.get("refuse_gaps", False)):
            raise RuntimeError(f"refusing capture with {len(gaps)} unrecovered tracking gap(s)")
        notify(
            "Scroll capture had unrecovered tracking loss",
            f"{len(gaps)} gap(s) detected; reading captured portion",
            urgency="critical",
        )

    routing = configured.get("routing", {})
    priv_policy = policy.PrivacyPolicy(
        zdr=bool(routing.get("zdr", False)),
        allow_training=str(routing.get("training", "forbid")).strip().lower() == "allow",
        allow_batch_retention=str(routing.get("batch_retention", "forbid")).strip().lower() == "allow",
        allow_subscription_cli=bool(routing.get("allow_subscription_cli", False)),
        public_preview=bool(routing.get("public_preview", False)),
    )
    return recognize_capture(
        record,
        region_cfg,
        priv_policy=priv_policy,
        run_id=run_id,
        ephemeral=ephemeral,
        today=today,
        keep_logs=bool(configured.get("logs", {}).get("keep", True)),
    )


def _write_recognition(directory: Path, page: recognize.Recognition) -> None:
    """Keep the text as recognized, and how it was read, beside its picture."""
    (directory / captures.RECOGNIZED).write_text(page.text, encoding="utf-8")
    (directory / recognize.RECORD).write_text(
        json.dumps({"schema": "fari.recognition/1", **page.details()}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _require_text(text: str, status: status_mod.StatusEmitter | None) -> None:
    if text.strip():
        return
    if status is not None:
        status.emit("failed", error_class="EmptyOCR", reason="No text found in captured region")
    raise RuntimeError("No text found in captured region" if status is not None else "OCR found no text")


def _hand_over_text(
    record: dict[str, Any],
    configured: dict[str, dict[str, Any]],
    capture_dir: Path,
    *,
    geometry: str | None,
    mode: str,
    status: status_mod.StatusEmitter | None,
) -> None:
    """Recognize a capture held in ``capture_dir`` and report its text instead of reading it."""
    try:
        page = _recognize_record(record, configured, run_id=None, ephemeral=True)
        _require_text(page.text, status)
        text = page.paragraphs()
        _write_recognition(capture_dir, page)
        text_path = capture_dir / captures.TEXT
        text_path.write_text(text, encoding="utf-8")
    except BaseException as err:
        if status is not None and not status.terminal_emitted:
            status.emit("failed", error_class=type(err).__name__, reason=str(err))
        raise
    if status is None:
        for warning in page.warnings:
            print(f"fari: {warning}", file=sys.stderr)
        print(text, end="")
        return
    status.emit(
        "recognized",
        mode=mode,
        capture=capture_dir.name,
        text_path=str(text_path),
        picture_path=record.get("path"),
        geometry=geometry,
        width=record.get("width"),
        height=record.get("height"),
        chars=len(text),
        **page.details(),
        layers=record.get("layers"),
    )


def attach_captures(reading: library.Reading, held: Sequence[Path]) -> list[str]:
    """Keep captures with the reading of their text, and return what could not be kept.

    The first takes the place an ordinary region reading gives its own capture,
    every further one a directory beside it.
    """
    notices: list[str] = []
    for number, capture_dir in enumerate(held, start=1):
        target = reading.attachments_dir if number == 1 else reading.attachments_dir / f"capture-{number}"
        try:
            _copy_capture_to_attachments(load_capture_record(capture_dir / captures.RECORD), target)
            shutil.copy2(capture_dir / captures.RECOGNIZED, target / "ocr.txt")
            if (capture_dir / recognize.RECORD).is_file():
                shutil.copy2(capture_dir / recognize.RECORD, target / recognize.RECORD)
        except (OSError, errors.FariError) as err:
            notices.append(f"The picture of capture {capture_dir.name} could not be kept with this reading: {err}")
    return notices


def speak_captured_record(
    record: dict[str, Any],
    configured: dict[str, dict[str, Any]],
    *,
    run_dir: Path | None,
    mode: str,
    binary_label: str = "rotulus",
    reading: library.Reading | None = None,
    existing_take: library.Take | None = None,
    root: Path | str | None = None,
    keep: str | None = None,
    speech_cfg: dict[str, dict[str, Any]] | None = None,
    play: bool | None = None,
    caller: str | None = None,
    operation_key: str | None = None,
    tags: dict[str, str] | None = None,
    request_digest: str | None = None,
    steer: steer_mod.SteerPlan | None = None,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    status: status_mod.StatusEmitter | None = None,
    surface: str | None = None,
    pcm_fd: int | None = None,
    on_text: Callable[[str], None] | None = None,
) -> pipeline.Result:
    called_pipeline = False
    try:
        if steer is None:
            # A one-reading instruction crosses to a detached scroll worker with its settings.
            steer = steer_mod.as_plan(configured.get("region", configlib.DEFAULTS["region"]).get("steer"))
        page = _recognize_record(
            record,
            configured,
            run_id=reading.id if reading is not None else (run_dir.name if run_dir is not None else None),
            ephemeral=(reading is None and run_dir is None) or keep == "nothing",
            today=today,
        )
        if reading is not None:
            reading.attachments_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            _write_recognition(reading.attachments_dir, page)
        elif run_dir is not None:
            _write_recognition(run_dir, page)
        _require_text(page.text, status)

        if on_text is not None:
            on_text(page.text)
        # Places tell paragraphs apart that would be spoken as one without them.
        text = page.paragraphs() if page.placed else page.text

        effective_speech_cfg = (
            build_region_speech_config(configured) if speech_cfg is None else deepcopy(speech_cfg)
        )
        if pcm_fd is not None:
            effective_speech_cfg.setdefault("speech", {})["window"] = False
        if reading is not None:
            title = library.title(text)
            reading.manifest["title"] = title
            reading.write_manifest()
            if existing_take is not None:
                existing_take.manifest["title"] = title
                existing_take.write_manifest()
            called_pipeline = True
            return pipeline.speak(
                text,
                effective_speech_cfg,
                notices=page.warnings,
                source=f"region-{mode}",
                interactive=request_digest is None,
                play=play,
                today=today,
                route_catalog=route_catalog,
                status=status,
                surface=surface or "region",
                pcm_fd=pcm_fd,
                root=reading.root,
                reading=reading,
                existing_take=existing_take,
                kind="region",
                keep=keep,
                retain_source=True,
                caller=caller,
                operation_key=operation_key,
                tags=tags,
                request_digest=request_digest,
                steer=steer,
            )
        called_pipeline = True
        return pipeline.speak(
            text,
            effective_speech_cfg,
            notices=page.warnings,
            source=f"region-{mode}",
            interactive=request_digest is None,
            play=play,
            today=today,
            route_catalog=route_catalog,
            status=status,
            surface=surface or "region",
            pcm_fd=pcm_fd,
            destination=run_dir,
            root=root,
            kind="region",
            keep=keep,
            retain_source=False,
            caller=caller,
            operation_key=operation_key,
            tags=tags,
            request_digest=request_digest,
            steer=steer,
        )
    except BaseException as err:
        if not called_pipeline:
            if status is not None and not status.terminal_emitted:
                status.emit("failed", error_class=type(err).__name__, reason=str(err))
            _close_fd_quietly(pcm_fd)
        raise


def ingest_capture(
    record: dict[str, Any],
    configured: dict[str, dict[str, Any]],
    *,
    root: Path | str | None = None,
    keep: str | None = None,
    speech_cfg: dict[str, dict[str, Any]] | None = None,
    play: bool | None = None,
    reading: library.Reading | None = None,
    existing_take: library.Take | None = None,
    caller: str | None = None,
    operation_key: str | None = None,
    tags: dict[str, str] | None = None,
    request_digest: str | None = None,
    steer: steer_mod.SteerPlan | None = None,
    today: date | None = None,
    route_catalog: dict[str, catalog.RouteSpec] | None = None,
    status: status_mod.StatusEmitter | None = None,
    surface: str | None = None,
    pcm_fd: int | None = None,
) -> tuple[dict[str, Any], library.Reading | None, pipeline.Result]:
    """Ingest a validated ``rotulus/capture-1`` record, OCR it, and speak/retain it."""
    region_cfg = configured.get("region", configlib.DEFAULTS["region"])
    gaps = list(record.get("gaps", []))
    if gaps and bool(region_cfg.get("refuse_gaps", False)):
        raise errors.FariError(
            errors.INVALID_REQUEST,
            f"refusing capture with {len(gaps)} unrecovered tracking gap(s)",
        )

    lib_root = reading.root if reading is not None else library.resolve_root(root).path
    resolved_keep = library.effective_keep(
        lib_root,
        str(configured.get("library", {}).get("keep", "everything")),
        explicit_keep=keep,
    )

    if resolved_keep == "nothing":
        result = speak_captured_record(
            record,
            configured,
            run_dir=None,
            mode="ingest",
            root=lib_root,
            keep="nothing",
            speech_cfg=speech_cfg,
            play=play,
            caller=caller,
            operation_key=operation_key,
            tags=tags,
            request_digest=request_digest,
            steer=steer,
            today=today,
            route_catalog=route_catalog,
            status=status,
            surface=surface,
            pcm_fd=pcm_fd,
        )
        return record, None, result

    active_reading = reading
    if active_reading is None:
        active_reading = library.create_reading(
            lib_root,
            kind="region",
            source="region-ingest",
            title_text="Region capture",
            caller=caller,
            tags=tags,
        )
    stored_record = _copy_capture_to_attachments(record, active_reading.attachments_dir)
    result = speak_captured_record(
        stored_record,
        configured,
        run_dir=None,
        mode="ingest",
        reading=active_reading,
        existing_take=existing_take,
        keep=resolved_keep,
        speech_cfg=speech_cfg,
        play=play,
        caller=caller,
        operation_key=operation_key,
        tags=tags,
        request_digest=request_digest,
        steer=steer,
        today=today,
        route_catalog=route_catalog,
        status=status,
        surface=surface,
        pcm_fd=pcm_fd,
    )
    return stored_record, active_reading, result


def cmd_ingest(
    configured: dict[str, dict[str, Any]],
    source: str | Path,
    *,
    root: Path | str | None = None,
    keep: str | None = None,
) -> dict[str, Any]:
    """Load, validate, ingest, OCR, and speak a ``rotulus/capture-1`` JSON file or stdin (``-``)."""
    record = load_capture_record(source)
    stored_record, active_reading, result = ingest_capture(
        record,
        configured,
        root=root,
        keep=keep,
    )
    ocr_text = ""
    if active_reading is not None:
        ocr_path = active_reading.attachments_dir / "ocr.txt"
        if ocr_path.is_file():
            ocr_text = ocr_path.read_text(encoding="utf-8")
    else:
        ocr_text = result.speech
    payload = dict(result.speak_result())
    payload["geometry"] = stored_record.get("geometry")
    payload["gap_count"] = len(stored_record.get("gaps") or ())
    payload["strip_count"] = len(stored_record.get("strips") or ())
    payload["text_chars"] = len(ocr_text)
    payload["capture_path"] = (
        str(active_reading.attachments_dir / "capture.json")
        if active_reading is not None
        else None
    )
    return payload


def _build_rotulus_scroll_cmd(
    exe: str,
    geometry: str,
    attachments: Path,
    image_format: str,
    result_json: Path,
    ready_file: Path,
    region_cfg: dict[str, Any],
) -> list[str]:
    cmd = [
        exe, "scroll", "--foreground",
        "--geometry", geometry,
        "-o", str(attachments / f"scroll.{image_format}"),
        "--format", image_format,
        "--strips-dir", str(attachments / "strips"),
        "--result-json", str(result_json),
        "--ready-file", str(ready_file),
        "--copy", "none",
        "--no-notify",
        "--overlay" if region_cfg.get("overlay", True) else "--no-overlay",
    ]
    fps = float(region_cfg.get("fps") or 0.0)
    if fps > 0.0:
        cmd += ["--fps", str(fps)]
    if not is_rotulus(exe):
        cmd.append("--mask-cursor" if region_cfg.get("mask_cursor", True) else "--no-mask-cursor")
    return cmd


def _start_scroll(command: list[str]) -> subprocess.Popen[str]:
    return subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )


def _first_view(child: subprocess.Popen[str], ready_file: Path) -> str | None:
    """Wait for the first view of a scroll and return what it says about overlays, or None if there is no view.

    The answer is empty for a rotulus that says nothing about them. Lines that
    are not known are left alone.
    """
    while True:
        ended = child.poll() is not None
        try:
            lines = ready_file.read_text(encoding="utf-8", errors="replace").splitlines()
        except FileNotFoundError:
            if ended:
                return None
            time.sleep(0.02)
            continue
        return next((line.removeprefix("layers=") for line in lines if line.startswith("layers=")), "")


def _discard_scroll(
    child: subprocess.Popen[str], attachments: Path, image_format: str, result_json: Path, ready_file: Path
) -> None:
    """End a scroll and remove what it wrote. It has let go of its session when this returns."""
    if child.poll() is None:
        child.terminate()
    try:
        child.communicate(timeout=2.0)
    except subprocess.TimeoutExpired:
        child.kill()
        child.communicate()
    shutil.rmtree(attachments / "strips", ignore_errors=True)
    for leftover in (attachments / f"scroll.{image_format}", result_json, ready_file):
        leftover.unlink(missing_ok=True)


def _parse_geometry(geometry: object) -> tuple[int, ...] | None:
    found = re.fullmatch(r"\s*(-?\d+)\s*,\s*(-?\d+)\s+(\d+)\s*x\s*(\d+)\s*", str(geometry or ""))
    return tuple(int(part) for part in found.groups()) if found else None


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def holds_text_of(earlier: str, page: str) -> bool:
    """Report whether nearly every line of ``earlier`` occurs in ``page``, comparing words alone."""
    lines = [words for line in earlier.splitlines() if (words := _words(line))]
    whole = f" {_words(page)} "
    found = sum(f" {line} " in whole for line in lines)
    return bool(lines) and found >= REPLACE_SHARED_LINES * len(lines)


def _earlier_text(reading: library.Reading, record: dict[str, Any], region_cfg: dict[str, Any]) -> str:
    """The recognized text of ``reading``, read again from its picture if it was stopped before that."""
    try:
        return (reading.attachments_dir / "ocr.txt").read_text(encoding="utf-8")
    except FileNotFoundError:
        # Only the words are compared, which is no reason to send the picture anywhere.
        ocr = "tesseract" if region_cfg.get("ocr") == "luna" else region_cfg.get("ocr", "auto")
        return recognize_capture(record, {**region_cfg, "ocr": ocr}, keep_logs=False).text


def replace_reading(root: Path, reading_id: str, *, geometry: str, text: str, region_cfg: dict[str, Any]) -> bool:
    """Set aside the short reading of the region that ``text`` was scrolled from.

    Only a kept single-region reading of the same geometry whose words the page
    holds is replaced; any other stays beside the new one. It can be restored
    like a reading the user deleted. Returns whether it was set aside.
    """
    try:
        ids.parse_id(reading_id, "reading")
        reading = library.Reading.open(root, reading_id)
        if (reading.manifest.get("kind"), reading.manifest.get("source")) != ("region", "region-single"):
            return False
        record = json.loads((reading.attachments_dir / "capture.json").read_text(encoding="utf-8"))
        place = _parse_geometry(record.get("geometry"))
        if place is None or place != _parse_geometry(geometry):
            return False
        if not holds_text_of(_earlier_text(reading, record, region_cfg), text):
            return False
        deadline = time.monotonic() + REPLACE_PATIENCE_SECONDS
        while True:
            try:
                deletion.delete_reading(root, reading_id, set_aside=True)
                return True
            except ValueError:  # its stopped process has not settled yet
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.1)
    except Exception as err:  # the page is read whatever becomes of the earlier reading
        print(f"fari: kept {reading_id}: {err}", file=sys.stderr)
        return False


class _Replacement:
    """Replaces the earlier reading beside the new one, so that speech never waits for it."""

    def __init__(
        self, reading_id: str | None, by: library.Reading | None, geometry: str, region_cfg: dict[str, Any]
    ) -> None:
        self._wanted = reading_id if by is not None else None  # a page that is not kept replaces nothing
        self._root = by.root if by is not None else None
        self._geometry = geometry
        self._region_cfg = region_cfg
        self._thread: threading.Thread | None = None

    def begin(self, text: str) -> None:
        if not self._wanted:
            return
        self._thread = threading.Thread(
            target=replace_reading,
            args=(self._root, self._wanted),
            kwargs={"geometry": self._geometry, "text": text, "region_cfg": self._region_cfg},
            daemon=True,
        )
        self._thread.start()

    def settle(self) -> None:
        if self._thread is not None:
            self._thread.join(REPLACE_PATIENCE_SECONDS + 0.5)


def _clear_own_scroll_session() -> None:
    sess = read_scroll_session()
    if sess and int(sess.get("pid", 0)) == os.getpid():
        _session_path().unlink(missing_ok=True)


def _finish_scroll_session(active: dict[str, Any]) -> None:
    """End the capture of a live scroll session, which then reads what it got."""
    try:
        os.kill(int(active["pid"]), signal.SIGUSR1)
    except ProcessLookupError:
        if active.get("source") != "rotulus":
            _session_path().unlink(missing_ok=True)
        return
    notify("Finishing text capture", "Assembling the page and recognizing its text")


def _shoot_into(
    directory: Path, geometry: str | None, image_format: str, binary: str, *, layers: str | None = None
) -> dict[str, Any]:
    directory.mkdir(mode=0o700)
    return run_capture_shot(
        geometry,
        directory / f"capture.{image_format}",
        image_format,
        directory / "strips",
        directory / "capture.json",
        binary=binary,
        layers=layers,
    )


def _keep_and_speak(
    record: dict[str, Any],
    configured: dict[str, dict[str, Any]],
    *,
    lib_root: Path,
    keep: str,
    geometry: str | None,
    status: status_mod.StatusEmitter | None,
    surface: str | None,
    pcm_fd: int | None,
    taken_from: Path | None = None,
) -> Path | None:
    """Read a picture at once, and keep it with its reading unless nothing is kept.

    The directory ``taken_from`` is removed as soon as the library has the
    picture. The PCM descriptor is closed whatever happens.
    """
    reading: library.Reading | None = None
    try:
        if keep != "nothing":
            reading = library.create_reading(
                lib_root, kind="region", source="region-single", title_text="Region capture"
            )
            record = _copy_capture_to_attachments(record, reading.attachments_dir)
            if taken_from is not None:
                shutil.rmtree(taken_from, ignore_errors=True)
        if status is not None:
            status.emit(
                "ocr", mode="single", geometry=geometry, reading_id=reading.id if reading is not None else None
            )
    except BaseException:
        _close_fd_quietly(pcm_fd)
        raise
    speak_captured_record(
        record,
        configured,
        run_dir=None,
        mode="single",
        reading=reading,
        root=lib_root,
        keep=keep,
        status=status,
        surface=surface,
        pcm_fd=pcm_fd,
    )
    return reading.path if reading is not None else None


def _read_held(
    capture_id: str,
    configured: dict[str, dict[str, Any]],
    *,
    root: Path | str | None = None,
    keep: str | None = None,
    status: status_mod.StatusEmitter | None = None,
    pcm_fd: int | None = None,
    surface: str | None = None,
    to_text: bool = False,
) -> Path | None:
    """Read a picture that is held already, or hand over its text. It has no place on the screen."""
    held = captures.held(capture_id)
    if held is None:
        _close_fd_quietly(pcm_fd)
        if status is not None:
            status.emit("failed", error_class="CaptureError", reason="That picture is not held any more")
        raise errors.FariError(errors.INVALID_REQUEST, "that picture is not held any more")
    if to_text:
        _close_fd_quietly(pcm_fd)
        try:
            if status is not None:
                status.emit("ocr", mode="single")
            _hand_over_text(pictures.load(held), configured, held, geometry=None, mode="single", status=status)
        except BaseException:
            shutil.rmtree(held, ignore_errors=True)
            raise
        return None
    lib_root = library.resolve_root(root).path
    path = _keep_and_speak(
        pictures.load(held),
        configured,
        lib_root=lib_root,
        keep=library.effective_keep(
            lib_root, str(configured.get("library", {}).get("keep", "everything")), explicit_keep=keep
        ),
        geometry=None,
        status=status,
        surface=surface,
        pcm_fd=pcm_fd,
    )
    # A reading that failed can be tried again, so only one that was made lets go of the picture.
    shutil.rmtree(held, ignore_errors=True)
    return path


def _capture_and_read(
    configured: dict[str, dict[str, Any]],
    *,
    geometry: str | None = None,
    binary: str | None = None,
    root: Path | str | None = None,
    keep: str | None = None,
    status: status_mod.StatusEmitter | None = None,
    pcm_fd: int | None = None,
    capture_ack_fd: int | None = None,
    surface: str | None = None,
    to_text: bool = False,
) -> Path | None:
    """Take a picture of one region, report its place and read it, or hand over its text.

    An overlay that was in the picture answers ``retake`` once it has stepped
    aside, or ``covered`` to have it taken again without overlays, and is asked to
    step aside only when that cannot be done. The library holds nothing of the
    capture until there is a picture, and never anything of a capture whose text
    is handed over.
    """
    ack_fd = capture_ack_fd
    pcm_handed_off = False
    work_dir: Path | None = None
    try:
        if status is not None:
            status.emit("selecting", mode="single", surface=surface or "overlay")

        exe = binary or capture_binary()
        img_fmt = str(configured.get("region", {}).get("image_format", configlib.DEFAULTS["region"]["image_format"]))
        lib_root = library.resolve_root(root).path
        resolved_keep = library.effective_keep(
            lib_root,
            str(configured.get("library", {}).get("keep", "everything")),
            explicit_keep=keep,
        )
        work_dir = library.create_work_dir(ids.new_id("take"))
        try:
            selected = geometry
            if not selected and not is_rotulus(exe):
                selected = resolve_geometry(None)
            record = _shoot_into(work_dir / "first", selected, img_fmt, exe)
            place = selected or str(record.get("geometry") or "")
            placed = _parse_geometry(place) is not None
            if status is not None:
                status.emit("capture_region", geometry=place, mode="single", scroll=placed)
            answer = _wait_capture_ack(ack_fd, PICTURE_ACK_SECONDS)
            if answer == "covered" and placed:
                try:
                    bare = _shoot_into(work_dir / "bare", place, img_fmt, exe, layers="exclude")
                except (OSError, ValueError, RuntimeError):  # a rotulus without the option
                    bare = {}
                if bare.get("layers") == "excluded":
                    record = bare
                elif status is not None:
                    status.emit("capture_region", geometry=place, mode="single", scroll=placed, clear=True)
                    answer = _wait_capture_ack(ack_fd, PICTURE_ACK_SECONDS)
            if answer == "retake" and placed:
                try:
                    record = _shoot_into(work_dir / "second", place, img_fmt, exe)
                except (OSError, ValueError, RuntimeError) as err:
                    print(f"fari: kept the first picture: {err}", file=sys.stderr)
            if status is not None:
                status.emit("capturing", geometry=place, mode="single")
        except (CaptureCancelled, KeyboardInterrupt) as err:
            if status is not None:
                status.emit("cancelled", mode="single", reason=str(err) or "region capture cancelled")
            raise
        except BaseException as err:
            if status is not None:
                status.emit("failed", error_class="CaptureError", reason=str(err))
            raise
        _close_fd_quietly(ack_fd)
        ack_fd = None

        if to_text:
            capture_dir = captures.create()
            try:
                record = _copy_capture_to_attachments(record, capture_dir)
                shutil.rmtree(work_dir, ignore_errors=True)
                if status is not None:
                    status.emit("ocr", mode="single", geometry=place)
                _hand_over_text(record, configured, capture_dir, geometry=place, mode="single", status=status)
            except BaseException:
                shutil.rmtree(capture_dir, ignore_errors=True)
                raise
            return None

        pcm_handed_off = True
        return _keep_and_speak(
            record,
            configured,
            lib_root=lib_root,
            keep=resolved_keep,
            geometry=place,
            status=status,
            surface=surface,
            pcm_fd=pcm_fd,
            taken_from=work_dir,
        )
    finally:
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)
        _close_fd_quietly(ack_fd)
        if not pcm_handed_off:
            _close_fd_quietly(pcm_fd)


def cmd_read(
    configured: dict[str, dict[str, Any]],
    *,
    geometry: str | None = None,
    binary: str | None = None,
    root: Path | str | None = None,
    keep: str | None = None,
    status: status_mod.StatusEmitter | None = None,
    pcm_fd: int | None = None,
    capture_ack_fd: int | None = None,
    surface: str | None = None,
    to_text: bool = False,
    capture: str | None = None,
) -> int:
    """Select a region and read it at once, or finish a live scroll capture.

    ``to_text`` hands over the recognized text instead of reading it. ``capture``
    names a held picture that is read in place of a new one.

    An explicit ``geometry`` always takes a picture of its own.
    """
    if capture is not None:
        _close_fd_quietly(capture_ack_fd)
        path = _read_held(
            capture,
            configured,
            root=root,
            keep=keep,
            status=status,
            pcm_fd=pcm_fd,
            surface=surface,
            to_text=to_text,
        )
        if path is not None:
            print(path)
        return 0
    geometry = (geometry or "").strip() or None
    active = active_scroll_session() if geometry is None else None
    if active is not None:
        _close_fd_quietly(capture_ack_fd)
        _close_fd_quietly(pcm_fd)
        _finish_scroll_session(active)
        if status is not None:
            status.emit("cancelled", mode="single", reason="Finishing the active scroll capture")
        else:
            print(active.get("run_path", ""))
        return 0
    try:
        path = _capture_and_read(
            configured,
            geometry=geometry,
            binary=binary,
            root=root,
            keep=keep,
            status=status,
            pcm_fd=pcm_fd,
            capture_ack_fd=capture_ack_fd,
            surface=surface,
            to_text=to_text,
        )
    except CaptureCancelled:
        if status is not None:
            return 130
        raise
    if path is not None:
        print(path)
    return 0


def cmd_open(configured: dict[str, dict[str, Any]], path: str) -> dict[str, Any]:
    """Hand a picture file to the overlay, which reads it like a capture."""
    held, record = pictures.take_in(path)
    try:
        overlay = playback.open_picture_in_ui(configured, held.name)
    except BaseException:
        shutil.rmtree(held, ignore_errors=True)
        raise
    return {
        "capture": held.name,
        "overlay": overlay,
        "format": record["format"],
        "width": record["width"],
        "height": record["height"],
    }


def cmd_single(
    configured: dict[str, dict[str, Any]],
    *,
    geometry: str | None = None,
    binary: str | None = None,
    root: Path | str | None = None,
    keep: str | None = None,
    status: status_mod.StatusEmitter | None = None,
    pcm_fd: int | None = None,
    capture_ack_fd: int | None = None,
    surface: str | None = None,
) -> Path | None:
    supervised = status is not None or pcm_fd is not None
    if not supervised and not geometry and is_rotulus(binary or capture_binary()):
        # With nobody waiting to hear the place before the picture, rotulus selects by itself.
        return _capture_and_read(
            configured, binary=binary, root=root, keep=keep, capture_ack_fd=capture_ack_fd, surface=surface
        )
    ack_fd = capture_ack_fd
    pcm_handed_off = False
    try:
        if supervised and status is not None:
            status.emit("selecting", mode="single", surface=surface or "overlay")
        try:
            selected = resolve_geometry(geometry)
        except CaptureCancelled as err:
            if supervised and status is not None:
                status.emit("cancelled", mode="single", reason=str(err))
            raise
        if supervised:
            if status is not None:
                status.emit("capture_region", geometry=selected, mode="single")
            _wait_capture_ack(ack_fd)
        _close_fd_quietly(ack_fd)
        ack_fd = None

        region_cfg = configured.get("region", configlib.DEFAULTS["region"])
        img_fmt = str(region_cfg.get("image_format", configlib.DEFAULTS["region"]["image_format"]))
        lib_root = library.resolve_root(root).path
        resolved_keep = library.effective_keep(
            lib_root,
            str(configured.get("library", {}).get("keep", "everything")),
            explicit_keep=keep,
        )
        if resolved_keep == "nothing":
            work_dir = library.create_work_dir(ids.new_id("take"))
            try:
                try:
                    record = run_capture_shot(
                        selected,
                        work_dir / f"capture.{img_fmt}",
                        img_fmt,
                        work_dir / "strips",
                        work_dir / "capture.json",
                        binary=binary,
                    )
                except BaseException as err:
                    if status is not None and not status.terminal_emitted:
                        status.emit("failed", error_class="CaptureError", reason=str(err))
                    raise
                if supervised and status is not None:
                    status.emit("ocr", mode="single", geometry=selected)
                pcm_handed_off = True
                speak_captured_record(
                    record,
                    configured,
                    run_dir=None,
                    mode="single",
                    root=lib_root,
                    keep="nothing",
                    status=status,
                    surface=surface,
                    pcm_fd=pcm_fd,
                )
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
            return None

        reading = library.create_reading(
            lib_root,
            kind="region",
            source="region-single",
            title_text="Region capture",
        )
        attachments = reading.attachments_dir
        attachments.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            record = run_capture_shot(
                selected,
                attachments / f"capture.{img_fmt}",
                img_fmt,
                attachments / "strips",
                attachments / "capture.json",
                binary=binary,
            )
        except BaseException as err:
            if status is not None and not status.terminal_emitted:
                status.emit("failed", error_class="CaptureError", reason=str(err))
            raise
        if supervised and status is not None:
            status.emit("ocr", mode="single", geometry=selected)
        pcm_handed_off = True
        speak_captured_record(
            record,
            configured,
            run_dir=None,
            mode="single",
            reading=reading,
            keep=resolved_keep,
            status=status,
            surface=surface,
            pcm_fd=pcm_fd,
        )
        return reading.path
    finally:
        _close_fd_quietly(ack_fd)
        if not pcm_handed_off:
            _close_fd_quietly(pcm_fd)


def _run_supervised_scroll(
    configured: dict[str, dict[str, Any]],
    *,
    geometry: str | None = None,
    binary: str | None = None,
    root: Path | str | None = None,
    keep: str | None = None,
    replaces: str | None = None,
    status: status_mod.StatusEmitter | None = None,
    pcm_fd: int | None = None,
    capture_ack_fd: int | None = None,
    surface: str | None = None,
    to_text: bool = False,
) -> int:
    ack_fd = capture_ack_fd
    pcm_handed_off = False
    worker_dir: Path | None = None
    is_ephemeral = False
    ready_file: Path | None = None
    prev_usr1 = signal.getsignal(signal.SIGUSR1)
    prev_term = signal.getsignal(signal.SIGTERM)
    handlers_installed = False
    try:
        active = active_scroll_session()
        if active is not None:
            if status is not None:
                status.emit(
                    "failed",
                    error_class="AlreadyActive",
                    reason="A scroll capture is already active",
                )
            return 1

        if status is not None:
            status.emit("selecting", mode="scroll", surface=surface or "overlay")
        try:
            selected = resolve_geometry(geometry)
        except CaptureCancelled as err:
            if status is not None:
                status.emit("cancelled", mode="scroll", reason=str(err))
            return 130

        if status is not None:
            status.emit("capture_region", geometry=selected, mode="scroll")
        covered = _wait_capture_ack(ack_fd) == "covered"

        region_cfg = configured.get("region", configlib.DEFAULTS["region"])
        img_fmt = str(region_cfg.get("image_format", configlib.DEFAULTS["region"]["image_format"]))
        exe = binary or capture_binary()
        lib_root = library.resolve_root(root).path
        resolved_keep = library.effective_keep(
            lib_root,
            str(configured.get("library", {}).get("keep", "everything")),
            explicit_keep=keep,
        )
        reading: library.Reading | None = None
        if to_text:
            worker_dir = attachments = captures.create()
            reading_id = worker_dir.name
            is_ephemeral = True
        elif resolved_keep == "nothing":
            work_id = ids.new_id("take")
            worker_dir = library.create_work_dir(work_id)
            reading_id = work_id
            attachments = worker_dir
            is_ephemeral = True
        else:
            reading = library.create_reading(
                lib_root,
                kind="region",
                source="region-scroll",
                title_text="Region scroll capture",
            )
            reading_id = reading.id
            worker_dir = reading.path
            attachments = reading.attachments_dir
            attachments.mkdir(mode=0o700, parents=True, exist_ok=True)
            is_ephemeral = False

        ready_file = runtime_root() / f"ready-{os.getpid()}-{secrets.token_hex(4)}"
        result_json = attachments / "capture.json"
        cmd = _build_rotulus_scroll_cmd(
            exe,
            selected,
            attachments,
            img_fmt,
            result_json,
            ready_file,
            region_cfg,
        )
        _write_scroll_session(
            {
                "id": reading_id,
                "pid": os.getpid(),
                "run_path": "" if is_ephemeral else str(worker_dir),
                "geometry": selected,
                "phase": "capturing",
            }
        )

        child: subprocess.Popen[str] | None = None
        sigterm_received = False
        finish_asked = False

        def _on_usr1(_signum: int, _frame: Any) -> None:
            nonlocal finish_asked
            finish_asked = True
            if child is not None and child.poll() is None:
                child.send_signal(signal.SIGUSR1)

        def _on_term(_signum: int, _frame: Any) -> None:
            nonlocal sigterm_received
            sigterm_received = True
            if child is not None and child.poll() is None:
                child.terminate()

        signal.signal(signal.SIGUSR1, _on_usr1)
        signal.signal(signal.SIGTERM, _on_term)
        handlers_installed = True

        child = _start_scroll([*cmd, "--layers", "exclude"] if covered else cmd)
        if sigterm_received:
            child.terminate()
        layers = _first_view(child, ready_file)
        given_up = sigterm_received or (layers is None and child.returncode == 130)
        if covered and layers != "excluded" and not given_up:
            # The view that was just taken may show the card, so nothing of it is kept.
            if status is not None:
                status.emit("capture_region", geometry=selected, mode="scroll", clear=True)
            _discard_scroll(child, attachments, img_fmt, result_json, ready_file)
            _wait_capture_ack(ack_fd)
            child = _start_scroll(cmd)
            if sigterm_received:
                child.terminate()
            layers = _first_view(child, ready_file)
            if finish_asked and child.poll() is None:
                child.send_signal(signal.SIGUSR1)
        _close_fd_quietly(ack_fd)
        ack_fd = None
        if layers is not None and status is not None:
            status.emit("capturing", geometry=selected, mode="scroll")
        _, stderr = child.communicate()
        # Nobody may be told to finish this capture once the signal for it is let go.
        _clear_own_scroll_session()
        signal.signal(signal.SIGUSR1, prev_usr1)
        signal.signal(signal.SIGTERM, prev_term)
        handlers_installed = False

        ready_file.unlink(missing_ok=True)

        if sigterm_received or child.returncode in (130, 143, -signal.SIGTERM, -signal.SIGINT):
            if status is not None:
                status.emit("cancelled", mode="scroll", reason="Scroll capture cancelled")
            return 130
        if child.returncode != 0:
            if status is not None:
                status.emit(
                    "failed",
                    error_class="CaptureError",
                    reason=stderr.strip() or f"{exe} scroll failed (exit {child.returncode})",
                )
            else:
                print(f"fari: {stderr.strip() or 'scroll capture failed'}", file=sys.stderr)
            return 1

        record = json.loads(result_json.read_text(encoding="utf-8"))
        if status is not None:
            status.emit("ocr", mode="scroll", geometry=selected)
        if to_text:
            record = _copy_capture_to_attachments(record, attachments)
            (attachments / f"scroll.{img_fmt}").unlink(missing_ok=True)
            _hand_over_text(record, configured, attachments, geometry=selected, mode="scroll", status=status)
            is_ephemeral = False  # the text is out, so its picture stays for whoever speaks it
            return 0
        pcm_handed_off = True
        replacement = _Replacement(replaces, reading, selected, region_cfg)
        try:
            speak_captured_record(
                record,
                configured,
                run_dir=None,
                mode="scroll",
                reading=reading,
                root=lib_root,
                keep=resolved_keep,
                status=status,
                surface=surface or "overlay",
                pcm_fd=pcm_fd,
                on_text=replacement.begin,
            )
        except BaseException as err:
            if status is not None and not status.terminal_emitted:
                status.emit("failed", error_class=type(err).__name__, reason=str(err))
            return 1
        finally:
            replacement.settle()
        return 0
    except BaseException as err:
        if status is None:
            print(f"fari: {err or 'scroll capture cancelled'}", file=sys.stderr)
        elif not status.terminal_emitted:
            status.emit("failed", error_class=type(err).__name__, reason=str(err))
        return 1
    finally:
        if handlers_installed:
            signal.signal(signal.SIGUSR1, prev_usr1)
            signal.signal(signal.SIGTERM, prev_term)
        _close_fd_quietly(ack_fd)
        if not pcm_handed_off:
            _close_fd_quietly(pcm_fd)
        if ready_file is not None:
            ready_file.unlink(missing_ok=True)
        _clear_own_scroll_session()
        if is_ephemeral and worker_dir is not None:
            shutil.rmtree(worker_dir, ignore_errors=True)


def cmd_scroll_toggle(
    configured: dict[str, dict[str, Any]],
    *,
    geometry: str | None = None,
    binary: str | None = None,
    root: Path | str | None = None,
    keep: str | None = None,
    replaces: str | None = None,
    status: status_mod.StatusEmitter | None = None,
    pcm_fd: int | None = None,
    capture_ack_fd: int | None = None,
    surface: str | None = None,
    to_text: bool = False,
) -> int:
    supervised = status is not None or pcm_fd is not None
    # Text is handed over by the process that was asked for it, so that capture stays in the foreground.
    if supervised or (to_text and active_scroll_session() is None):
        if not supervised:
            print("fari: scroll the outlined text, then run `fari region` to finish", file=sys.stderr)
        return _run_supervised_scroll(
            configured,
            geometry=geometry,
            binary=binary,
            root=root,
            keep=keep,
            replaces=replaces,
            status=status,
            pcm_fd=pcm_fd,
            capture_ack_fd=capture_ack_fd,
            surface=surface,
            to_text=to_text,
        )
    _close_fd_quietly(capture_ack_fd)

    active = active_scroll_session()
    if active is not None:
        _finish_scroll_session(active)
        print(active.get("run_path", ""))
        return 0

    selected = resolve_geometry(geometry)
    region_cfg = configured.get("region", configlib.DEFAULTS["region"])
    img_fmt = str(region_cfg.get("image_format", configlib.DEFAULTS["region"]["image_format"]))
    lib_root = library.resolve_root(root).path
    resolved_keep = library.effective_keep(
        lib_root,
        str(configured.get("library", {}).get("keep", "everything")),
        explicit_keep=keep,
    )
    if resolved_keep == "nothing":
        work_id = ids.new_id("take")
        worker_dir = library.create_work_dir(work_id)
        reading_id = work_id
        attachments = worker_dir
        is_ephemeral = True
    else:
        reading = library.create_reading(
            lib_root,
            kind="region",
            source="region-scroll",
            title_text="Region scroll capture",
        )
        reading_id = reading.id
        worker_dir = reading.path
        attachments = reading.attachments_dir
        attachments.mkdir(mode=0o700, parents=True, exist_ok=True)
        is_ephemeral = False

    (attachments / "worker-config.json").write_text(
        json.dumps(
            {
                "geometry": selected,
                "image_format": img_fmt,
                "binary": binary or capture_binary(),
                "configured": configured,
                "root": str(lib_root),
                "keep": resolved_keep,
                "ephemeral": is_ephemeral,
                "replaces": replaces,
            }
        ),
        encoding="utf-8",
    )
    log_path = attachments / "worker.log"
    with log_path.open("ab", buffering=0) as log_stream:
        proc = subprocess.Popen(
            [sys.executable, "-m", "fari.region", "_worker", str(worker_dir)],
            stdin=subprocess.DEVNULL,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    _write_scroll_session(
        {
            "id": reading_id,
            "pid": proc.pid,
            "run_path": "" if is_ephemeral else str(worker_dir),
            "geometry": selected,
            "phase": "capturing",
        }
    )
    notify("Scroll capture starting", "Wait for the outline before scrolling")
    if not is_ephemeral:
        print(worker_dir)
    return 0


def _run_scroll_worker(worker_dir: Path) -> int:
    is_reading = (worker_dir / "reading.json").is_file()
    attachments = (worker_dir / "attachments") if is_reading else worker_dir
    meta = json.loads((attachments / "worker-config.json").read_text(encoding="utf-8"))
    configured = meta["configured"]
    region_cfg = configured.get("region", configlib.DEFAULTS["region"])
    exe = meta["binary"]
    keep = meta.get("keep")
    is_ephemeral = bool(meta.get("ephemeral", False))
    ready_file = runtime_root() / f"ready-{worker_dir.name}"
    result_json = attachments / "capture.json"
    cmd = _build_rotulus_scroll_cmd(
        exe,
        meta["geometry"],
        attachments,
        meta["image_format"],
        result_json,
        ready_file,
        region_cfg,
    )
    child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    signal.signal(signal.SIGUSR1, lambda *_: child.send_signal(signal.SIGUSR1) if child.poll() is None else None)
    signal.signal(signal.SIGTERM, lambda *_: child.terminate() if child.poll() is None else None)
    ready_sent = False
    try:
        while child.poll() is None:
            if not ready_sent and ready_file.exists():
                ready_sent = True
                notify("Scroll capture ready", "Scroll the outlined text, then press the same chord to finish")
            time.sleep(0.02)
        _, stderr = child.communicate()
        if child.returncode == 130:
            return 130
        if child.returncode != 0:
            notify("Scroll capture failed", stderr.strip() or f"exit {child.returncode}", urgency="critical")
            return 1
        record = json.loads(result_json.read_text(encoding="utf-8"))
        reading = library.Reading.open_path(worker_dir) if is_reading else None
        replacement = _Replacement(meta.get("replaces"), reading, meta["geometry"], region_cfg)
        try:
            speak_captured_record(
                record,
                configured,
                run_dir=None,
                mode="scroll",
                reading=reading,
                root=meta.get("root"),
                keep=keep,
                on_text=replacement.begin,
            )
        finally:
            replacement.settle()
        return 0
    finally:
        ready_file.unlink(missing_ok=True)
        _clear_own_scroll_session()
        if is_ephemeral:
            shutil.rmtree(worker_dir, ignore_errors=True)


def cmd_cancel() -> int:
    active = active_scroll_session()
    if active is None:
        print("no active scroll capture")
        return 1
    try:
        os.kill(int(active["pid"]), signal.SIGTERM)
    except ProcessLookupError:
        pass
    if active.get("source") != "rotulus":
        _session_path().unlink(missing_ok=True)
    notify("Scroll capture cancelled")
    return 0


def cmd_status() -> int:
    active = active_scroll_session()
    if active is None:
        print("no active scroll capture")
        return 1
    print(json.dumps(active, indent=2))
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "_worker":
        raise SystemExit(_run_scroll_worker(Path(sys.argv[2])))
