#!/usr/bin/env python3
"""One-off migration script from legacy ``runs/`` directories to the fari library layout.

Dry-run by default. Pass ``--apply`` to copy runs into the target library root,
rebuild ``library.sqlite3``, and point ``latest`` at the newest take. Source
directories are never modified or deleted.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Allow running directly from a checkout without an editable install.
_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from fari import casting, ids, library, script  # noqa: E402

_STAMP_RE = re.compile(r"^(\d{8}T\d{6}Z)")
_STANDARD_FILES = frozenset(
    {
        "manifest.json",
        "source.txt",
        "speech.txt",
        "script.json",
        "brief.json",
        "timeline.jsonl",
        "audio.opus",
        "audio.wav",
        "job.json",
        "segments",
    }
)


def _parse_created_at(manifest: dict[str, Any], dir_name: str) -> datetime | None:
    raw = manifest.get("created_at")
    if isinstance(raw, str) and raw.strip():
        text = raw.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
            return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
        except ValueError:
            pass
    match = _STAMP_RE.match(dir_name)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        except ValueError:
            pass
    return None


def _detect_kind(entry: Path, manifest: dict[str, Any]) -> str:
    source_label = str(manifest.get("source", "") or "")
    if (
        "-region" in entry.name
        or source_label.startswith("region")
        or (entry / "capture.json").is_file()
        or (entry / "ocr.txt").is_file()
        or (entry / "strips").is_dir()
    ):
        return "region"
    settings = manifest.get("settings")
    if (entry / "job.json").is_file() or (isinstance(settings, dict) and settings.get("mode") == "batch"):
        return "batch"
    return "speak"


def _find_audio_file(entry: Path, manifest: dict[str, Any]) -> Path | None:
    artifacts_map = manifest.get("artifacts")
    if isinstance(artifacts_map, dict):
        name = artifacts_map.get("audio")
        if isinstance(name, str) and name and (entry / name).is_file():
            return entry / name
    for candidate in ("audio.opus", "audio.wav"):
        if (entry / candidate).is_file():
            return entry / candidate
    return None


def _extract_cast_and_lexicon(
    entry: Path,
    manifest: dict[str, Any],
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    cast_out: dict[str, dict[str, str]] = {}
    lex_out: dict[str, str] = {}
    brief_file = entry / "brief.json"
    if brief_file.is_file():
        brief = script.read_brief(brief_file)
        if brief is not None:
            lex_out = dict(brief.lexicon)
            for member in brief.cast:
                if member.name and member.voices:
                    fam, voice = next(iter(sorted(member.voices.items())))
                    cast_out[member.name] = {"family": fam, "voice": voice}
    if not cast_out:
        synth_meta = manifest.get("synthesizer")
        if isinstance(synth_meta, dict):
            voice = str(synth_meta.get("voice") or "").strip()
            route = str(synth_meta.get("route") or synth_meta.get("engine") or "").strip()
            if voice:
                cast_out["narrator"] = {
                    "family": casting.route_family(route) if route else "kokoro",
                    "voice": voice,
                }
    return cast_out, lex_out


def _copy_entry(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def migrate(
    *,
    source_dir: Path | None = None,
    target_root: Path | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Plan or apply migration of legacy runs into a fari library root."""
    src_root = (library.data_root() / "runs") if source_dir is None else Path(source_dir).expanduser()
    dst_root = library.default_root() if target_root is None else Path(target_root).expanduser()

    migrated: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    newest_key: tuple[str, str, str] | None = None

    project_id = "project_dry_run"
    if apply:
        if os.path.lexists(dst_root / library.MARKER):
            project = library.read_project_manifest(dst_root)
        else:
            project, _ = library.init_root(dst_root)
        project_id = str(project["project_id"])

    entries = sorted(p for p in src_root.iterdir() if p.is_dir() and not p.name.startswith(".")) if src_root.is_dir() else []

    for entry in entries:
        manifest_path = entry / "manifest.json"
        if not manifest_path.is_file() and "-region" in entry.name and (entry / "ocr.txt").is_file():
            # Region captures wrote into a caller-owned directory without a
            # manifest; the directory name carries the timestamp and the OCR
            # text is the source.
            manifest_path = None
        elif not manifest_path.is_file():
            skipped.append({"old_id": entry.name, "path": str(entry), "reason": "missing manifest.json"})
            continue
        try:
            if manifest_path is None:
                manifest = {"source": "region", "phase": "complete"}
            else:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            skipped.append({"old_id": entry.name, "path": str(entry), "reason": f"invalid manifest.json: {err}"})
            continue
        if not isinstance(manifest, dict):
            skipped.append({"old_id": entry.name, "path": str(entry), "reason": "manifest.json is not a JSON object"})
            continue

        created_dt = _parse_created_at(manifest, entry.name)
        if created_dt is None:
            skipped.append({"old_id": entry.name, "path": str(entry), "reason": "unparseable created_at timestamp"})
            continue

        kind = _detect_kind(entry, manifest)
        reading_id = ids.new_id("reading", at=created_dt)
        take_id = ids.new_id("take", at=created_dt)
        has_script = (entry / "script.json").is_file() or (entry / "brief.json").is_file()
        script_id = ids.new_id("script", at=created_dt) if has_script else None

        audio_file = _find_audio_file(entry, manifest)
        keep_level = "everything" if audio_file is not None else "text"
        created_str = library.utc_iso(created_dt)

        source_file = entry / "source.txt"
        ocr_file = entry / "ocr.txt"
        source_text = ""
        if source_file.is_file():
            source_text = source_file.read_text(encoding="utf-8", errors="replace")
        elif kind == "region" and ocr_file.is_file():
            source_text = ocr_file.read_text(encoding="utf-8", errors="replace")

        title_text = str(manifest.get("title") or "").strip() or library.title(source_text)
        source_label = str(manifest.get("source") or ("region" if kind == "region" else "text"))
        cast_map, lex_words = _extract_cast_and_lexicon(entry, manifest)

        record_summary = {
            "old_id": entry.name,
            "kind": kind,
            "reading_id": reading_id,
            "script_id": script_id,
            "take_id": take_id,
            "audio": audio_file.name if audio_file is not None else None,
            "keep": keep_level,
            "created_at": created_str,
        }
        migrated.append(record_summary)

        cand_key = (created_str, take_id, reading_id)
        if newest_key is None or cand_key > newest_key:
            newest_key = cand_key

        if not apply:
            continue

        reading_dir = dst_root / "readings" / reading_id
        reading_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        take_dir = reading_dir / "takes" / take_id
        take_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        artifacts_out: dict[str, str] = {}
        if source_file.is_file():
            _copy_entry(source_file, reading_dir / "source.txt")
            artifacts_out["source"] = "../../source.txt"
        elif kind == "region" and ocr_file.is_file():
            (reading_dir / "source.txt").write_text(source_text, encoding="utf-8")
            artifacts_out["source"] = "../../source.txt"

        scripts_list: list[dict[str, Any]] = []
        if script_id is not None:
            script_dir = reading_dir / "scripts" / script_id
            script_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            if (entry / "script.json").is_file():
                _copy_entry(entry / "script.json", script_dir / "script.json")
                artifacts_out["script"] = f"../../scripts/{script_id}/script.json"
            if (entry / "brief.json").is_file():
                _copy_entry(entry / "brief.json", script_dir / "brief.json")
                artifacts_out["brief"] = f"../../scripts/{script_id}/brief.json"
            scripts_list.append({"id": script_id, "created_at": created_str, "parent": None})

        if (entry / "speech.txt").is_file():
            _copy_entry(entry / "speech.txt", take_dir / "speech.txt")
            artifacts_out["speech"] = "speech.txt"
        if (entry / "timeline.jsonl").is_file():
            _copy_entry(entry / "timeline.jsonl", take_dir / "timeline.jsonl")
            artifacts_out["timeline"] = "timeline.jsonl"
        if audio_file is not None:
            _copy_entry(audio_file, take_dir / audio_file.name)
            artifacts_out["audio"] = audio_file.name
        if (entry / "job.json").is_file():
            _copy_entry(entry / "job.json", take_dir / "job.json")
            artifacts_out["job"] = "job.json"
        if (entry / "segments").is_dir():
            _copy_entry(entry / "segments", take_dir / "segments")

        if kind == "region":
            att_dir = reading_dir / "attachments"
            att_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            for child in sorted(entry.iterdir()):
                if child.name in _STANDARD_FILES:
                    continue
                if audio_file is not None and child.name == audio_file.name:
                    continue
                _copy_entry(child, att_dir / child.name)

        reading_manifest: dict[str, Any] = {
            "schema": library.READING_SCHEMA,
            "id": reading_id,
            "project_id": project_id,
            "title": title_text,
            "created_at": created_str,
            "kind": kind,
            "source": source_label,
            "source_digest": library.text_digest(source_text),
            "scripts": scripts_list,
            "takes": [take_id],
        }
        library.write_json_atomic(reading_dir / "reading.json", reading_manifest)

        take_manifest: dict[str, Any] = {
            "schema": library.TAKE_SCHEMA,
            "id": take_id,
            "reading_id": reading_id,
            "script_id": script_id,
            "keep": keep_level,
            "source": source_label,
            "title": title_text,
            "created_at": created_str,
            "pid": manifest.get("pid"),
            "phase": str(manifest.get("phase", "complete")),
            "completed_at": manifest.get("completed_at"),
            "timings": manifest.get("timings", {}),
            "audio_seconds": manifest.get("audio_seconds"),
            "synthesis": manifest.get("synthesis"),
            "preparation": manifest.get("preparation", []),
            "settings": manifest.get("settings", {}),
            "audio": manifest.get("audio"),
            "synthesizer": manifest.get("synthesizer", {}),
            "notices": list(manifest.get("notices", []) or []),
            "speech_fallbacks": list(manifest.get("speech_fallbacks", []) or []),
            "usage": dict(manifest.get("usage", {}) or {}),
            "cast": cast_map,
            "lexicon": {
                "words": dict(sorted(lex_words.items())),
                "digest": library.lexicon_digest(lex_words),
            },
            "artifacts": artifacts_out,
        }
        if manifest.get("segments"):
            take_manifest["segments"] = manifest["segments"]
        if manifest.get("error"):
            take_manifest["error"] = manifest["error"]
        library.write_json_atomic(take_dir / "take.json", take_manifest)

    latest_take_id: str | None = None
    if apply:
        library.reindex(dst_root)
        if newest_key is not None:
            _, latest_take_id, latest_reading_id = newest_key
            library.link_latest(dst_root, latest_reading_id, latest_take_id)
    elif newest_key is not None:
        latest_take_id = newest_key[1]

    return {
        "dry_run": not apply,
        "source": str(src_root),
        "root": str(dst_root),
        "migrated": migrated,
        "skipped": skipped,
        "latest_take_id": latest_take_id,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Copy legacy fari runs/ directories into the library layout (dry-run by default)."
    )
    parser.add_argument("--apply", action="store_true", help="write migrated readings, takes, index, and latest link")
    parser.add_argument("--source", type=Path, default=None, help="source runs directory (default: $XDG_DATA_HOME/fari/runs)")
    parser.add_argument("--root", type=Path, default=None, help="target library root (default: $XDG_DATA_HOME/fari/library)")
    parser.add_argument("--report", type=Path, default=None, help="optional path to write the JSON migration report")
    parser.add_argument("--json", action="store_true", help="print report as JSON")
    args = parser.parse_args(argv)

    report = migrate(source_dir=args.source, target_root=args.root, apply=args.apply)
    if args.report is not None:
        library.write_json_atomic(args.report, report)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    mode = "DRY RUN" if report["dry_run"] else "APPLIED"
    print(f"[{mode}] source={report['source']} -> root={report['root']}")
    for item in report["migrated"]:
        print(
            f"  {item['old_id']} -> reading={item['reading_id']} "
            f"script={item['script_id'] or '-'} take={item['take_id']} "
            f"kind={item['kind']} audio={item['audio'] or '-'}"
        )
    for item in report["skipped"]:
        print(f"  SKIP {item['old_id']}: {item['reason']}")
    print(
        f"summary: {len(report['migrated'])} migrated, {len(report['skipped'])} skipped, "
        f"latest={report['latest_take_id'] or '-'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
