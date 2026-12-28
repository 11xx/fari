#!/usr/bin/env python3
"""Rebuild the bundled Gemini voice table from the provider's voice list.

Reads ``GET /v1beta/voices`` with ``GEMINI_API_KEY``, or a saved JSON list:

    python scripts/refresh_gemini_voices.py [--from voices.json]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fari.voice_library import COLUMNS  # noqa: E402

TARGET = ROOT / "src/fari/assets/gemini-voices.tsv"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/voices"


def fetch(key: str) -> list[dict[str, str]]:
    voices: list[dict[str, str]] = []
    token = ""
    while True:
        query = {"type": "prebuilt", "page_size": "1000", **({"page_token": token} if token else {})}
        request = Request(f"{ENDPOINT}?{urlencode(query)}", headers={"x-goog-api-key": key})
        with urlopen(request, timeout=30) as response:
            page = json.load(response)
        voices.extend(page.get("voices", []))
        token = page.get("next_page_token") or page.get("nextPageToken") or ""
        if not token:
            return voices


def table(voices: list[dict[str, str]]) -> str:
    """Render a stable table, English first."""
    ordered = sorted(
        voices, key=lambda v: (not v["language_code"].startswith("en"), v["language_code"], v["id"])
    )
    rows = [COLUMNS, *(tuple(" ".join(str(v.get(c) or "").split()) for c in COLUMNS) for v in ordered)]
    return "".join("\t".join(row) + "\n" for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="source", type=Path, help="saved JSON list of voices")
    args = parser.parse_args()
    if args.source is not None:
        voices = json.loads(args.source.read_text(encoding="utf-8"))
    else:
        key = os.environ.get("GEMINI_API_KEY", "")
        if not key:
            parser.error("set GEMINI_API_KEY or pass --from")
        voices = fetch(key)
    if not voices:
        raise SystemExit("the voice list is empty; the bundled table is unchanged")
    TARGET.write_text(table(voices), encoding="utf-8")
    print(f"{len(voices)} voices written to {TARGET}")


if __name__ == "__main__":
    main()
