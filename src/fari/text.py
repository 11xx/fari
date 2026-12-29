"""Deterministic text shaping shared by preparation and synthesis."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from urllib.parse import urlsplit

from . import breaks, layout
from .breaks import SENTENCE, SENTENCE_BOUNDARY

SPEAKER_LABEL_LINE = re.compile(
    r"^\s*([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9 .'-]{0,35}):(?:\s+|$)"
)
CLIP_SPEC = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smc])\s*$", re.IGNORECASE)

_FENCE_OPEN = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})([^\n]*)$")
_ATX_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
_SETEXT_UNDERLINE = re.compile(r"^[ \t]{0,3}(?:={3,}|-{3,})[ \t]*$")
_HR_LINE = re.compile(r"^[ \t]{0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$")
_REF_LINK_DEF = re.compile(r"^[ \t]{0,3}\[[^\]]+\]:[ \t]+\S.*$")
_BLOCKQUOTE_LINE = re.compile(r"^[ \t]{0,3}>(?:[ \t]?)(.*)$")
_UL_ITEM = re.compile(r"^[ \t]*[-*+][ \t]+(?:\[[ xX]\][ \t]+)?(.*)$")
_OL_ITEM = re.compile(r"^[ \t]*\d{1,3}[.)][ \t]+(.*)$")
_TABLE_SEP = re.compile(
    r"^[ \t]*\|?[ \t]*:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)+\|?[ \t]*$"
    r"|^[ \t]*\|[ \t]*:?-{3,}:?[ \t]*\|[ \t]*$"
)

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_INLINE_CODE = re.compile(r"(`+)(.+?)\1")
_AUTOLINK = re.compile(r"<(https?://[^>\s]+)>")
_BARE_URL = re.compile(rf"(?:(?<![(\w])|(?<={breaks.WIDE}))https?://(?:(?!{breaks.WIDE})[^\s<>])+")
_REF_LINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")

_BOLD_ITALIC_STAR = re.compile(r"\*\*\*(?=\S)(.+?)(?<=\S)\*\*\*")
_BOLD_STAR = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_ITALIC_STAR = re.compile(r"(?<!\*)\*(?=\S)(?!\*)([^*]+?)(?<=\S)\*(?!\*)")
_BOLD_ITALIC_UNDER = re.compile(r"(?<!\w)___(?=\S)(.+?)(?<=\S)___(?!\w)")
_BOLD_UNDER = re.compile(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)")
_ITALIC_UNDER = re.compile(r"(?<!\w)_(?=\S)(?!_)([^_]+?)(?<=\S)_(?!\w)")
_STRIKE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~")

_LANG_LABELS: dict[str, str] = {
    "sh": "Shell",
    "bash": "Bash",
    "zsh": "Zsh",
    "py": "Python",
    "python": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "md": "Markdown",
    "markdown": "Markdown",
    "json": "JSON",
    "toml": "TOML",
    "yaml": "YAML",
    "yml": "YAML",
    "html": "HTML",
    "css": "CSS",
    "sql": "SQL",
    "c": "C",
    "cpp": "C++",
    "rust": "Rust",
    "rs": "Rust",
    "go": "Go",
    "rb": "Ruby",
    "ruby": "Ruby",
    "text": "Text",
    "txt": "Text",
    "diff": "Diff",
}


def _url_host(url: str) -> str:
    """Reduce an HTTP(S) URL to its hostname, preserving trailing sentence punctuation."""
    trailing = ""
    core = url
    while core and core[-1] in ".,;:!?\"'":
        trailing = core[-1] + trailing
        core = core[:-1]
    # Trim unmatched closing brackets/parens that belong to surrounding prose.
    while core and core[-1] in ")]}":
        opener = {")": "(", "]": "[", "}": "{"}[core[-1]]
        if core.count(core[-1]) > core.count(opener):
            trailing = core[-1] + trailing
            core = core[:-1]
        else:
            break
    host = urlsplit(core).hostname
    if not host:
        return url
    return f"{host}{trailing}"


def _replace_markdown_links(text: str) -> str:
    """Replace ``![alt](url)`` and ``[label](url)`` with their visible text."""
    out: list[str] = []
    pos = 0
    length = len(text)
    while pos < length:
        idx = text.find("[", pos)
        if idx < 0:
            out.append(text[pos:])
            break
        is_image = idx > 0 and text[idx - 1] == "!"
        start = idx - 1 if is_image else idx
        # Find matching ']', allowing nested brackets inside alt/label text.
        depth = 0
        end_bracket = -1
        for i in range(idx, length):
            ch = text[i]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end_bracket = i
                    break
        if end_bracket < 0 or end_bracket + 1 >= length or text[end_bracket + 1] != "(":
            out.append(text[pos : idx + 1])
            pos = idx + 1
            continue
        # Find matching ')', allowing balanced parens inside URLs.
        pdepth = 0
        end_paren = -1
        for i in range(end_bracket + 1, length):
            ch = text[i]
            if ch == "(":
                pdepth += 1
            elif ch == ")":
                pdepth -= 1
                if pdepth == 0:
                    end_paren = i
                    break
        if end_paren < 0:
            out.append(text[pos : idx + 1])
            pos = idx + 1
            continue
        out.append(text[pos:start])
        label = text[idx + 1 : end_bracket]
        if label:
            out.append(_replace_markdown_links(label))
        pos = end_paren + 1
    return "".join(out)


def _clean_inline(line: str) -> str:
    """Strip inline Markdown syntax while leaving plain prose untouched."""
    if not line:
        return line
    # Preserve leading indentation on plain prose lines.
    lead_len = len(line) - len(line.lstrip(" \t"))
    lead = line[:lead_len]
    body = line[lead_len:]

    code_slots: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        inner = match.group(2).strip()
        token = f"\x00CODE{len(code_slots)}\x00"
        code_slots.append(inner)
        return token

    body = _INLINE_CODE.sub(_stash_code, body)
    body = _HTML_COMMENT.sub("", body)
    body = _HTML_BR.sub(" ", body)
    body = _replace_markdown_links(body)
    body = _REF_LINK.sub(r"\1", body)
    body = _AUTOLINK.sub(lambda m: _url_host(m.group(1)), body)
    body = _BARE_URL.sub(lambda m: _url_host(m.group(0)), body)

    # Emphasis and strikethrough.
    body = _BOLD_ITALIC_STAR.sub(r"\1", body)
    body = _BOLD_STAR.sub(r"\1", body)
    body = _ITALIC_STAR.sub(r"\1", body)
    body = _BOLD_ITALIC_UNDER.sub(r"\1", body)
    body = _BOLD_UNDER.sub(r"\1", body)
    body = _ITALIC_UNDER.sub(r"\1", body)
    body = _STRIKE.sub(r"\1", body)

    for idx, inner in enumerate(code_slots):
        body = body.replace(f"\x00CODE{idx}\x00", inner)

    return lead + body.rstrip()


def _fence_announcement(info: str) -> str:
    lang = info.strip().split()[0] if info.strip() else ""
    if lang and re.fullmatch(r"[A-Za-z][A-Za-z0-9+#.-]{0,15}", lang):
        label = _LANG_LABELS.get(lang.lower(), lang)
        return f"{label} code block omitted."
    return "Code block omitted."


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [_clean_inline(cell.strip()).strip() for cell in re.split(r"(?<!\\)\|", stripped)]


def _format_table(header_line: str, data_lines: list[str]) -> list[str]:
    headers = _split_table_row(header_line)
    spoken_rows: list[str] = []
    for raw in data_lines:
        cells = _split_table_row(raw)
        pairs: list[str] = []
        for idx, cell in enumerate(cells):
            if not cell:
                continue
            hdr = headers[idx] if idx < len(headers) else ""
            pairs.append(f"{hdr}: {cell}" if hdr else cell)
        if not pairs:
            continue
        sentence = ", ".join(pairs)
        if sentence[-1] not in breaks.ENDS:
            sentence += "."
        spoken_rows.append(sentence)
    return spoken_rows


def _is_list_item(line: str) -> re.Match[str] | None:
    return _UL_ITEM.match(line) or _OL_ITEM.match(line)


def _is_block_start(line: str) -> bool:
    return bool(
        not line.strip()
        or _FENCE_OPEN.match(line)
        or _ATX_HEADING.match(line)
        or _HR_LINE.match(line)
        or _BLOCKQUOTE_LINE.match(line)
        or _is_list_item(line)
    )


def _clean_blocks(lines: list[str]) -> list[str]:
    """Transform block-level Markdown into speech-ready lines."""
    out: list[str] = []

    def emit_break() -> None:
        if out and out[-1] != "":
            out.append("")

    def emit_paragraph(text: str) -> None:
        if not text.strip():
            return
        emit_break()
        out.append(text)
        out.append("")

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]

        # Blank line.
        if not line.strip():
            emit_break()
            i += 1
            continue

        # Fenced code block (``` or ~~~).
        fence = _FENCE_OPEN.match(line)
        if fence:
            marker = fence.group(1)
            char = marker[0]
            min_len = len(marker)
            info = fence.group(2)
            close_pat = re.compile(rf"^[ \t]{{0,3}}{re.escape(char)}{{{min_len},}}[ \t]*$")
            i += 1
            while i < n and not close_pat.match(lines[i]):
                i += 1
            if i < n:
                i += 1
            emit_paragraph(_fence_announcement(info))
            continue

        # Reference link definitions: [id]: https://...
        if _REF_LINK_DEF.match(line):
            i += 1
            continue

        # Horizontal rule.
        if _HR_LINE.match(line):
            emit_break()
            i += 1
            continue

        # ATX heading (# .. ######).
        heading = _ATX_HEADING.match(line)
        if heading:
            cleaned_heading = _clean_inline(heading.group(1).strip()).strip()
            if cleaned_heading:
                emit_paragraph(cleaned_heading)
            i += 1
            continue

        # Block quote (> ...): strip quote markers and recursively clean inner Markdown.
        if _BLOCKQUOTE_LINE.match(line):
            quoted: list[str] = []
            while i < n:
                qm = _BLOCKQUOTE_LINE.match(lines[i])
                if not qm:
                    break
                quoted.append(qm.group(1))
                i += 1
            inner = _clean_blocks(quoted)
            if inner:
                emit_break()
                out.extend(inner)
                emit_break()
            continue

        # GFM pipe table (header row + separator row + optional body rows).
        if "|" in line and i + 1 < n and _TABLE_SEP.match(lines[i + 1]):
            header_line = line
            i += 2
            data_lines: list[str] = []
            while i < n and lines[i].strip() and "|" in lines[i] and not _FENCE_OPEN.match(lines[i]):
                data_lines.append(lines[i])
                i += 1
            for row in _format_table(header_line, data_lines):
                emit_paragraph(row)
            continue

        # List item (unordered or ordered) with optional wrapped continuation lines.
        item = _is_list_item(line)
        if item:
            item_lines = [_clean_inline(item.group(1).strip()).strip()]
            i += 1
            while i < n and not _is_block_start(lines[i]):
                item_lines.append(_clean_inline(lines[i].strip()).strip())
                i += 1
            non_empty = [part for part in item_lines if part]
            if non_empty:
                emit_break()
                out.extend(non_empty)
                out.append("")
            continue

        # Setext heading (prose line followed by === or ---).
        if i + 1 < n and _SETEXT_UNDERLINE.match(lines[i + 1]):
            cleaned_heading = _clean_inline(line.strip()).strip()
            if cleaned_heading:
                emit_paragraph(cleaned_heading)
            i += 2
            continue

        # Plain prose line.
        out.append(_clean_inline(line))
        i += 1

    while out and not out[0]:
        out.pop(0)
    while out and not out[-1]:
        out.pop()
    return out


def clean(text: str) -> str:
    """Normalize line endings and deterministically clean Markdown and URLs for speech.

    Plain prose passes through with only line-ending normalization and edge trimming.
    """
    raw_lines = [line.rstrip() for line in text.replace("\r\n", "\n").splitlines()]
    cleaned = _clean_blocks(raw_lines)
    return "\n".join(cleaned) + ("\n" if cleaned else "")


def unwrap(text: str) -> str:
    """Clean text for speech and join visual line wraps while keeping paragraph boundaries."""
    cleaned = clean(text)
    paragraphs = []
    for paragraph in cleaned.strip().split("\n\n"):
        lines = [" ".join(line.split()) for line in paragraph.splitlines()]
        # Keep repeated transcript turns available to the attribution and word checks.
        labels = [bool(SPEAKER_LABEL_LINE.match(line)) for line in lines]
        if sum(labels) >= 2:
            turns: list[str] = []
            for line, labeled in zip(lines, labels):
                if labeled or not turns:
                    turns.append(line)
                elif line:
                    turns[-1] += breaks.glue(turns[-1], line) + line
            paragraphs.extend(turns)
            continue
        joined = ""
        for line in filter(None, lines):
            joined += (breaks.glue(joined, line) if joined else "") + line
        if joined:
            paragraphs.append(joined)
    return "\n\n".join(paragraphs) + ("\n" if paragraphs else "")


# What a wrapped line of prose may fall short of the widest line around it.
_WRAP_FILL = 0.85
# Lines narrower than this wrap too irregularly to tell a wrap from a short entry.
_WRAP_MIN_CHARS = 24
# How many lines on either side show how wide the text runs.
_WRAP_REACH = 4
_MARKED_ITEM = re.compile(r"^\s*(?:[•◦▪‣●○■□–—«]|\[[ xX]\]|\(?[a-z]\)|\(\d{1,3}\))\s+\S")
_COLUMN_GAP = re.compile(r"\S(?:\t| {3,})\s*\S")
_CODE_LINE = re.compile(
    r"[{};]\s*$|^\s*(?:[})\]]+[,;]?\s*$|//|/\*|#!|#include|[$>%]\s+\S|>>>|@\w+\b[^,.]*$|</?\w[^>]*>)"
    r"|^\s*(?:def|class|fn|func|function|if|for|while|with|elif|else|try|except)\b.*:\s*$"
    r"|^\s*(?:import\s+[\w.]+|from\s+[\w.]+\s+import\b.*|return\s+[\w.()\[\]'\"]+)\s*$"
    r"|==|!=|=>|->|&&|\|\||::|:=|[+\-*/|]=|\w\s*=\s*[\w\"'\[({]|\w\([^)\s]*\)\s*[.:;{]?\s*$|\s--\w"
    r"|^\s*[\w./-]+:\d+(?::|\b)|^\s*\[?\d{1,2}:\d{2}(?::\d{2})?\b|^\s*[\"']?[\w.-]+[\"']?:\s*[\"'\[{]"
)
_HYPHEN_WRAP = re.compile(r"([^\W\d_]+)[-\u2010\u00ad]$")
# Marks that end a sentence, in every script that has its own.
_SENTENCE_ENDS = ".!?:…。！？：．؟۔।॥"
# A break after these falls at the compound's own hyphen.
_HYPHEN_KEEPERS = frozenset({"self", "well"})


def _literal_lines(lines: list[str]) -> list[bool]:
    """Mark lines whose breaks carry meaning: fenced text, code, logs and columns."""
    fenced = [False] * len(lines)
    marker = ""
    for idx, line in enumerate(lines):
        fence = _FENCE_OPEN.match(line)
        fenced[idx] = bool(marker or fence)
        if fence and not marker:
            marker = fence.group(1)
        elif fence and fence.group(1).startswith(marker) and not fence.group(2).strip():
            marker = ""
    if marker:  # recognized text may lose the closing fence, or read one into a rule
        fenced = [bool(_FENCE_OPEN.match(line)) for line in lines]
    hits = [bool(_CODE_LINE.search(line) or _COLUMN_GAP.search(line) or line.count("|") >= 2) for line in lines]
    # One such line inside prose is a quoted snippet. Two within reach of each other hold what is between them.
    literal = list(fenced)
    found = [idx for idx, hit in enumerate(hits) if hit]
    for one, other in zip(found, found[1:]):
        if other - one <= 3 and all(line.strip() for line in lines[one:other]):
            literal[one : other + 1] = [True] * (other + 1 - one)
    return literal


def _joined(before: str, after: str, whole: str) -> str:
    """Join two parts of one paragraph, mending a word that was divided between them."""
    before, after = before.rstrip(), after.strip()
    divided = _HYPHEN_WRAP.search(before)
    if divided and after[:1].isalpha():
        head = divided.group(1)
        found = re.match(r"[^\W\d_]+", after)
        tail = found.group() if found else ""
        written_together = re.search(rf"\b{re.escape(head + tail)}\b", whole, re.IGNORECASE)
        written_apart = re.search(rf"\b{re.escape(head)}-{re.escape(tail)}\b", whole, re.IGNORECASE)
        compound = before[: divided.start()].endswith("-") or head.lower() in _HYPHEN_KEEPERS
        if after[0].isupper() or (not written_together and (written_apart or compound)):
            return before + after
        return before[:-1] + after
    if re.search(r"\d-$", before) or (divided and after[:1].isdigit()) or re.search(r"\S—$", before):
        return before + after
    if before and after and (layout.is_unspaced(before[-1]) or layout.is_unspaced(after[0])):
        return before + after
    return f"{before} {after}"


def _reads_on(before: str, after: str) -> bool:
    """Whether a script without capitals leaves a sentence open between two lines."""
    ended = before.rstrip().rstrip("\"'”’»」』）)]】》")
    last, first = ended[-1:], after.lstrip()[:1]
    if not last or last in _SENTENCE_ENDS or not first:
        return False
    caseless = [char.isalpha() and char.lower() == char.upper() for char in (last, first)]
    return caseless[1] or ((caseless[0] or last in "、，،") and (first.isalnum() or first in "「『（(《【"))


def reflow(text: str, boxes: Sequence[layout.Box | None] | None = None) -> str:
    """Put recognized or hard-wrapped text back into paragraphs that can be edited.

    A line is joined to the next only when it ran as wide as the lines around it
    and the words go on. Blank lines, headings, list items, speaker turns, code,
    tables and short entries keep their breaks, and so does whatever could be
    either. Words are never changed, except that one divided at the end of a line
    is mended.

    ``boxes`` has the place of each line of ``text``, and ``None`` for one whose
    place is not known. Places decide where the lines around a break have them.
    """
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").splitlines()]
    placed = boxes is not None and len(boxes) == len(lines) and any(box is not None for box in boxes)
    # Room that the reader itself saw between two lines.
    parted = [False] * len(lines)
    places: layout.Layout | None = None

    def is_item(line: str) -> bool:
        return bool(_is_list_item(line) or _MARKED_ITEM.match(line))

    def goes_on(idx: int) -> bool:
        """Whether the words themselves run over the end of line ``idx``."""
        before, after = lines[idx].rstrip(), lines[idx + 1].lstrip()
        if not before or not after:
            return False
        return (after[0].islower() and before[-1] not in ".!?:…") or (placed and _reads_on(before, after))

    if placed:
        assert boxes is not None
        kept = [idx for idx, line in enumerate(lines) if line.strip()]
        parted = [idx + 1 < len(lines) and not lines[idx + 1].strip() for idx in kept]
        lines = [lines[idx] for idx in kept]
        places = layout.Layout(
            lines,
            [boxes[idx] for idx in kept],
            [idx + 1 < len(lines) and goes_on(idx) for idx in range(len(lines))],
            [is_item(line) for line in lines],
        )
        # Code is told by several lines near each other, and a gap ends what is near.
        spread: list[str] = []
        at: list[int] = []
        for idx, line in enumerate(lines):
            at.append(len(spread))
            spread.append(line)
            if idx + 1 < len(lines) and (parted[idx] or places.gap(idx)):
                spread.append("")
        marked = _literal_lines(spread)
        literal = [marked[idx] for idx in at]
    else:
        literal = _literal_lines(lines)
    count = len(lines)
    labels = [bool(SPEAKER_LABEL_LINE.match(line)) for line in lines]
    turns = sum(labels) >= 2

    def relation(idx: int) -> str | None:
        return places.relation(idx) if places is not None else None

    def may_join(idx: int) -> bool:
        """Whether nothing in the shape of line ``idx`` or the next forbids joining them."""
        after = idx + 1
        return not (
            literal[idx]
            or literal[after]
            or not lines[idx].strip()
            or _is_block_start(lines[after])
            or _ATX_HEADING.match(lines[idx])
            or _HR_LINE.match(lines[idx])
            or _SETEXT_UNDERLINE.match(lines[after])
            or is_item(lines[after])
            or (turns and labels[after])
            or relation(idx) == layout.APART
            or ((parted[idx] or relation(idx) == layout.DOUBT) and not goes_on(idx))
        )

    def is_full(idx: int) -> bool:
        """Whether the next line's first word would not have fitted on line ``idx``."""
        seen = places.full(idx) if places is not None else None
        if seen is not None:
            return seen
        around = []
        for step in (-1, 1):
            for near in range(idx if step < 0 else idx + 1, idx + step * (_WRAP_REACH + 1), step):
                if not 0 <= near < count or not lines[near].strip() or literal[near]:
                    break
                around.append(len(lines[near].strip()))
        widest = max(around)
        first_word = lines[idx + 1].split()[0]
        return widest >= _WRAP_MIN_CHARS and len(lines[idx].strip()) + 1 + len(first_word) >= _WRAP_FILL * widest

    joinable = [idx + 1 < count and may_join(idx) for idx in range(count)]
    full = [joinable[idx] and is_full(idx) for idx in range(count)]
    divided = [
        joinable[idx] and bool(_HYPHEN_WRAP.search(lines[idx])) and lines[idx + 1].lstrip()[0].islower()
        for idx in range(count)
    ]
    sure = [
        divided[idx]
        or (full[idx] and goes_on(idx))
        or (joinable[idx] and places is not None and goes_on(idx) and places.full_like_last(idx))
        for idx in range(count)
    ]

    def is_backed(idx: int) -> bool:
        """Whether something beside the words puts the full line ``idx`` and the next into one paragraph."""
        # A capital or a number may open a sentence or an entry, so prose has to be on one side of it.
        if (idx > 0 and sure[idx - 1]) or (idx + 1 < count and sure[idx + 1]):
            return True
        return places is not None and relation(idx) == layout.NEAR and places.spaced(idx)

    joins = [sure[idx] or (full[idx] and is_backed(idx)) for idx in range(count)]

    def is_prose(start: int, end: int) -> bool:
        """Whether lines ``start`` to ``end`` are more than a list of names, which has no punctuation."""
        whole = " ".join(lines[start : end + 1])
        if any(divided[start:end]):
            return True
        if places is None:
            return bool(re.search(r"[.,;:!?…]", whole))
        if any(_reads_on(lines[idx], lines[idx + 1]) for idx in range(start, end)):
            return any(mark in whole for mark in _SENTENCE_ENDS)
        return all(sure[start:end]) or bool(re.search(r"[.,;:!?…]", whole))

    out: list[str] = []
    idx = 0
    after_paragraph = False
    while idx < count:
        start = idx
        while joins[idx]:
            idx += 1
        block = lines[start : idx + 1]
        paragraph = len(block) > 1 and is_prose(start, idx)
        if paragraph:
            unit = block[0]
            for line in block[1:]:
                unit = _joined(unit, line, text)
            lead = unit[: len(unit) - len(unit.lstrip())]
            block = [lead + " ".join(unit.split())]
        tight = bool(out) and is_item(lines[start]) and is_item(out[-1])
        between = bool(out) and bool(out[-1].strip()) and bool(lines[start].strip())
        if between and not tight:
            room = places is not None and (parted[start - 1] or places.gap(start - 1))
            if room or ((paragraph or after_paragraph) and not goes_on(start - 1)):
                out.append("")
        out.extend(block)
        after_paragraph = paragraph
        idx += 1
    shaped = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip("\n")
    return shaped + "\n" if shaped else ""


class Heading(str):
    """A chunking unit that the source marked as a heading."""


_RUNS_ON_OR_ENDS = frozenset(".!?…,;\"'”’»)" + breaks.ENDS + breaks.CLAUSE_ENDS + breaks.WIDE_CLOSERS).difference("：")


def _is_heading_unit(unit: str) -> bool:
    """Whether a unit introduces what follows: a marked heading, or a short unpunctuated line."""
    return isinstance(unit, Heading) or (
        0 < len(unit) <= 80 and "\n" not in unit and unit.rstrip()[-1:] not in _RUNS_ON_OR_ENDS
    )


def _heading_texts(source: str) -> frozenset[str]:
    """Return the spoken form of every Markdown heading in ``source``."""
    lines = source.replace("\r\n", "\n").splitlines()
    found = [m.group(1) for m in map(_ATX_HEADING.match, lines) if m]
    found += [line for line, below in zip(lines, lines[1:]) if _SETEXT_UNDERLINE.match(below)]
    return frozenset(" ".join(_clean_inline(raw.strip()).split()) for raw in found if raw.strip())


def sentences(paragraph: str) -> list[str]:
    return [paragraph[start:end] for start, end in breaks.sentence_spans(paragraph)]


def _split_paragraph(paragraph: str, limit: int) -> Iterator[str]:
    if not paragraph:
        return
    if len(paragraph) <= limit:
        yield paragraph
        return
    first = last = 0
    for start, end in breaks.sentence_spans(paragraph, limit):
        if last > first and end - first > limit:
            yield paragraph[first:last]
            first = start
        elif last == first:
            first = start
        last = end
    if last > first:
        yield paragraph[first:last]


_MAY_END = frozenset(breaks.ENDS + breaks.CLOSERS + "…")


def iter_chunks(source: str | Iterable[str], limit: int) -> Iterator[str]:
    """Yield ordered units of at most ``limit`` characters from text or a stream.

    When ``source`` is a string, behaves identically to ``chunks``. When
    ``source`` is an iterable of text pieces, yields units as paragraphs close
    (or as each piece arrives) so downstream synthesis can begin before the
    upstream stream finishes.
    """
    if limit <= 0:
        raise ValueError("chunk limit must be positive")
    if isinstance(source, str):
        headings = _heading_texts(source)
        for paragraph in unwrap(source).strip().split("\n\n"):
            if paragraph in headings:
                yield Heading(paragraph)
            else:
                yield from _split_paragraph(paragraph, limit)
        return
    current_chunk = ""
    tail = ""
    scan_pos = 0
    para_scan = 0

    def push_sentences(raw: str, cleaned: str) -> Iterator[str]:
        """Add the sentences of ``cleaned``, which ``raw`` holds as it came."""
        nonlocal current_chunk
        space = raw[: len(raw) - len(raw.lstrip())]
        joint = breaks.glue(current_chunk, cleaned) if "\n" in space else " " if space else ""
        behind = 0
        for start, end in breaks.sentence_spans(cleaned, limit):
            sentence = cleaned[start:end]
            if behind:
                joint = cleaned[behind:start]
            behind = end
            if current_chunk and len(current_chunk) + len(joint) + len(sentence) > limit:
                yield current_chunk
                current_chunk = sentence
            else:
                current_chunk = f"{current_chunk}{joint}{sentence}" if current_chunk else sentence
            if len(current_chunk) >= limit:
                yield current_chunk
                current_chunk = ""

    def flush_paragraph(raw: str) -> Iterator[str]:
        nonlocal current_chunk
        cleaned = unwrap(raw).strip()
        if cleaned:
            headings = _heading_texts(raw)
            for sub in cleaned.split("\n\n"):
                sub = sub.strip()
                if not sub:
                    continue
                if sub in headings:
                    if current_chunk:
                        yield current_chunk
                        current_chunk = ""
                    yield Heading(sub)
                    continue
                yield from push_sentences(raw, sub)
                if current_chunk:
                    yield current_chunk
                    current_chunk = ""
        elif current_chunk:
            yield current_chunk
            current_chunk = ""

    def _has_open_fence(text: str) -> bool:
        if "```" not in text and "~~~" not in text:
            return False
        fence_char: str | None = None
        fence_len = 0
        for line in text.splitlines():
            if fence_char is None:
                m = _FENCE_OPEN.match(line)
                if m:
                    fence_char = m.group(1)[0]
                    fence_len = len(m.group(1))
            else:
                if re.match(rf"^[ \t]{{0,3}}{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line):
                    fence_char = None
                    fence_len = 0
        return fence_char is not None

    fence_seen = False
    for piece in source:
        if not piece:
            continue
        normalized = piece.replace("\r\n", "\n")
        prev_len = len(tail)
        if tail.endswith("\r") and normalized.startswith("\n"):
            tail = tail[:-1] + "\n" + normalized[1:]
            scan_pos = min(scan_pos, max(0, prev_len - 1))
            para_scan = min(para_scan, max(0, prev_len - 2))
        else:
            tail += normalized
            para_scan = max(0, prev_len - 1)
        if not fence_seen and ("`" in normalized or "~" in normalized):
            fence_seen = "```" in tail[max(0, prev_len - 2) :] or "~~~" in tail[max(0, prev_len - 2) :]

        while True:
            split_at = tail.find("\n\n", para_scan)
            if split_at < 0:
                para_scan = max(0, len(tail) - 1)
                break
            before = tail[:split_at]
            if fence_seen and _has_open_fence(before):
                para_scan = split_at + 2
                continue
            tail = tail[split_at + 2 :]
            yield from flush_paragraph(before)
            scan_pos = 0
            para_scan = 0
            if fence_seen:
                fence_seen = "```" in tail or "~~~" in tail

        if len(current_chunk) + len(tail) >= limit and not (fence_seen and _has_open_fence(tail)):
            consumed = 0
            search_from = scan_pos
            for match in SENTENCE_BOUNDARY.finditer(tail, search_from):
                end = match.end()
                raw_sentence = tail[consumed:end]
                cleaned = unwrap(raw_sentence).strip()
                if cleaned:
                    yield from push_sentences(raw_sentence, cleaned)
                consumed = end
            if consumed:
                tail = tail[consumed:]
                scan_pos = 0
                para_scan = max(0, len(tail) - 1)
            # Keep trailing punctuation/quotes in the next scan window in case
            # whitespace arrives on the next piece.
            scan_pos = len(tail)
            while scan_pos > 0 and tail[scan_pos - 1] in _MAY_END:
                scan_pos -= 1

    if tail.strip() or current_chunk:
        yield from flush_paragraph(tail.replace("\r", ""))


def source_spans(source_text: str, parts: list[str]) -> list[tuple[int, int] | None]:
    """Locate each chunk's approximate character span inside ``source_text``."""
    spans: list[tuple[int, int] | None] = []
    cursor = 0
    for part in parts:
        probe = part.strip()[:48]
        if not probe:
            spans.append(None)
            continue
        start = source_text.find(probe, cursor)
        if start < 0:
            first_word = probe.split()[0] if probe.split() else ""
            start = source_text.find(first_word, cursor) if first_word else -1
        if start < 0:
            spans.append(None)
            continue
        end = min(len(source_text), start + len(part))
        spans.append((start, end))
        cursor = end
    return spans


def chunks(text: str, limit: int) -> list[str]:
    """Split text into ordered units of at most ``limit`` characters.

    Paragraphs are the preferred boundary because both preparation and speech
    keep their meaning intact. A paragraph longer than the limit is divided at
    sentence ends, and a sentence longer still at its commas, or between words
    where it has none. Only a single longer word exceeds the limit. Chunk size
    is a latency control: the first chunk determines when audio can start, so it
    bounds how long a listener waits.
    """
    return list(iter_chunks(text, limit))


# More short lines than this in a row are a list, not stacked headings.
_MAX_HEADING_RUN = 3


def _opening_sentences(unit: str, room: int) -> str:
    """Return the leading sentences of ``unit`` that fit ``room``, and at least one."""
    end = 0
    for match in SENTENCE.finditer(unit):
        if end and match.end() > room:
            break
        end = match.end()
    return unit[:end]


def iter_ramp(units: Iterable[str], first: int, limit: int) -> Iterator[str]:
    """Regroup ordered units lazily so the first chunk is small and later ones are full.

    Audio starts once the first chunk is prepared and synthesized, so a short
    opening chunk buys a fast start. Once playback is running the pipeline is
    ahead of the listener, and larger chunks give the preparation model more
    context per request and cost fewer round trips.

    A heading is never left at the end of a chunk while text follows it: it opens the
    next chunk instead, with at least the first sentence of that text when the two fit
    ``limit``.
    """
    budget = first
    current: list[str] = []

    def size(parts: list[str]) -> int:
        return len("\n\n".join(parts))

    def trailing_headings() -> list[str]:
        count = 0
        while count < min(_MAX_HEADING_RUN, len(current)) and _is_heading_unit(current[-1 - count]):
            count += 1
        return current[len(current) - count :]

    for unit in units:
        rest: str = unit
        if current and size([*current, unit]) > budget:
            headings = trailing_headings()
            body = current[: len(current) - len(headings)]
            if body:
                yield "\n\n".join(body)
                budget = limit
            current = headings
            if headings and size([*headings, unit]) > budget and not _is_heading_unit(unit):
                opening = _opening_sentences(unit, budget - size(headings) - 2)
                if size([*headings, opening]) <= limit:
                    current = [*headings, opening]
                    rest = unit[len(opening) :].lstrip() if unit.startswith(opening) else ""
                yield "\n\n".join(current)
                current = []
                budget = limit
        if rest:
            current.append(rest)
        if size(current) >= budget and len(trailing_headings()) < len(current):
            headings = trailing_headings()
            yield "\n\n".join(current[: len(current) - len(headings)])
            current = headings
            budget = limit
    if current:
        yield "\n\n".join(current)


def ramp(units: list[str], first: int, limit: int) -> list[str]:
    """Eager form of ``iter_ramp``."""
    return list(iter_ramp(units, first, limit))


def parse_clip(spec: str) -> tuple[str, float] | None:
    """Parse ``--clip`` values like ``60s``, ``1.5m``, or ``800c``."""
    stripped = spec.strip()
    if not stripped:
        return None
    match = CLIP_SPEC.match(stripped)
    if not match:
        raise ValueError(
            f"invalid clip spec {spec!r}; use a positive duration or char count such as 60s, 1.5m, or 800c"
        )
    amount = float(match.group(1))
    unit = match.group(2).lower()
    if amount <= 0:
        raise ValueError(f"clip spec must be positive, not {spec!r}")
    if unit == "s":
        return ("seconds", amount)
    if unit == "m":
        return ("seconds", amount * 60.0)
    if amount != int(amount) or int(amount) < 1:
        raise ValueError(f"character clip must be a positive integer, not {spec!r}")
    return ("chars", float(int(amount)))


def clip_chars(units: Iterable[str], max_chars: int) -> Iterator[str]:
    """Yield text from ``units`` up to ``max_chars``, cutting at a word boundary."""
    remaining = max(0, int(max_chars))
    for unit in units:
        if remaining <= 0:
            break
        if len(unit) <= remaining:
            yield unit
            remaining -= len(unit)
            continue
        trimmed = unit[: breaks.word_cut(unit, remaining) or remaining].rstrip()
        if trimmed:
            yield trimmed
        break
