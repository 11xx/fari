"""Align prepared segments with their source, and give narration back to the narrator.

The source decides who may read each word. Text inside quotation marks and text
after a transcript label is speech. Everything else is narration, including the
attribution beside a quote. Narration that is missing from the prepared segments,
or that a character reads, is returned to the narrator without disturbing the
directions of the segments around it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from . import breaks, script
from .text import SPEAKER_LABEL_LINE

if TYPE_CHECKING:
    from .prep import PreparedSegment

# A standalone pipe is a misread "I", so both spellings align.
# Where words have no spaces between them, each character aligns by itself.
_WORD = re.compile(
    rf"{breaks.WIDE_LETTER}|(?:(?!{breaks.WIDE_LETTER})[^\W_])+(?:['’][^\W_]+)*|(?<![\w|])\|(?![\w|])"
)
_QUOTED = re.compile(
    r'"[^"]*(?:"|$)|“[^”]*(?:”|$)|«[^»]*(?:»|$)|「[^」]*(?:」|$)|『[^』]*(?:』|$)|(?<!\w)‘.*?(?:(?<=[.,!?\u2026\u2014-])’(?!\w)|$)', re.DOTALL
)
_PARAGRAPH = re.compile(r"\S.*?(?=\n\s*\n|\Z)", re.DOTALL)
_OPENERS = " \t\r\n\"“”«»‘([「『（"
_QUOTE_EDGE = " \t\r\n\"“”«»「」『』"
_PRONOUNS = frozenset({"he", "she", "they"})
_SPEECH_VERBS = frozenset(
    "said says asked asks replied replies answered answers whispered whispers murmured murmurs "
    "muttered mutters shouted shouts cried cries called calls added adds continued continues "
    "snapped sighed laughed growled hissed breathed yelled screamed exclaimed insisted agreed "
    "admitted told tells began explained declared demanded repeated remarked observed "
    "warned urged begged pleaded groaned stammered".split()
)
# A larger loss means the backend rewrote the chunk rather than slipped.
_MAX_RESTORED_SHARE = 0.25
_MIN_RESTORED_WORDS = 12


@dataclass(frozen=True)
class _Word:
    text: str
    start: int
    end: int
    paragraph: int = 0
    narration: bool = True
    beside_quote: bool = False
    label: bool = False
    removable: bool = False


@dataclass(frozen=True)
class _Piece:
    """One stretch of output, with the source paragraphs its edges come from."""

    segment: PreparedSegment
    origin: int
    paragraphs: tuple[int, int]
    restored: bool = False
    # Whether the source runs on into this piece without ending a sentence.
    runs_on: bool = False


def _words(text: str) -> list[tuple[str, int, int]]:
    return [
        ("i" if m.group() == "|" else m.group().lower().replace("’", "'"), m.start(), m.end())
        for m in _WORD.finditer(text)
    ]


def _normalized(name: str) -> str:
    return " ".join(name.lower().split())


def is_removable_label(label: str, names: Iterable[str]) -> bool:
    """Whether a leading ``label:`` identifies exactly one known speaker."""
    known = {_normalized(name) for name in names if name.strip()}
    wanted = _normalized(label)
    if not wanted or wanted == "narrator":
        return False
    if " " in wanted:
        return wanted in known
    if len({name for name in known if " " in name and name.split()[0] == wanted}) > 1:
        return False
    return wanted in known or bool(script.speaker_alias(wanted, known))


def labels(source: str) -> list[tuple[str, int, int]]:
    """Return each line-leading ``Name:`` as ``(name, start, end)`` with the colon included."""
    found: list[tuple[str, int, int]] = []
    offset = 0
    for line in source.splitlines(keepends=True):
        match = SPEAKER_LABEL_LINE.match(line)
        if match:
            found.append((match.group(1), offset + match.start(1), offset + match.end(1) + 1))
        offset += len(line)
    return found


def _source_words(source: str, names: Sequence[str]) -> list[_Word]:
    marked = [(start, end, is_removable_label(name, names), name) for name, start, end in labels(source)]
    first_names = {_normalized(name).split()[0] for name in names if name.strip()}
    result: list[_Word] = []
    for index, paragraph in enumerate(_PARAGRAPH.finditer(source)):
        base = paragraph.start()
        quotes = [(base + q.start(), base + q.end()) for q in _QUOTED.finditer(paragraph.group())]
        here = [m for m in marked if paragraph.start() <= m[0] < paragraph.end()]
        for text, start, end in _words(paragraph.group()):
            start, end = start + base, end + base
            turn = next((m for m in reversed(here) if m[0] <= start), None)
            in_label = turn is not None and start < turn[1]
            # A label naming a person owns its line even when it must be kept.
            is_turn = turn is not None and (
                turn[2] or _normalized(turn[3]).split()[0] in first_names
            )
            spoken = is_turn or any(a <= start < b for a, b in quotes)
            result.append(
                _Word(
                    text,
                    start,
                    end,
                    paragraph=index,
                    narration=in_label or not spoken,
                    beside_quote=bool(quotes) and not is_turn,
                    label=in_label,
                    removable=in_label and turn is not None and turn[2],
                )
            )
    return result


def _is_attribution(words: Sequence[str], names: frozenset[str]) -> bool:
    present = set(words)
    return bool(present & _SPEECH_VERBS) and bool(present & (names | _PRONOUNS))


def _name_words(names: Iterable[str]) -> frozenset[str]:
    return frozenset(
        word for name in names if _normalized(name) != "narrator" for word, _, _ in _words(name)
    )


def _runs(words: Sequence[_Word], start: int, end: int) -> Iterable[tuple[int, int]]:
    """Divide source words into stretches that share a paragraph and a kind of reader."""
    cursor = start
    for index in range(start + 1, end + 1):
        if index == end or (words[index].paragraph, words[index].narration, words[index].label) != (
            words[cursor].paragraph,
            words[cursor].narration,
            words[cursor].label,
        ):
            yield cursor, index
            cursor = index


def _missing_narration(
    source: Sequence[_Word],
    spoken: Sequence[str],
    opcodes: Sequence[tuple[str, int, int, int, int]],
    names: frozenset[str],
) -> dict[int, list[tuple[int, int]]]:
    """Map output word positions to the source narration that belongs there."""
    lost: list[tuple[int, int, int]] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "delete":
            lost.append((i1, i2, j1))
        elif tag == "replace" and i2 - i1 > j2 - j1:
            # A changed word beside a lost attribution must not hide the loss.
            lost.extend(
                (a, b, j1)
                for a, b in _runs(source, i1, i2)
                if source[a].narration
                and source[a].beside_quote
                and _is_attribution([w.text for w in source[a:b]], names)
            )
    gone = {i for i1, i2, _ in lost for i in range(i1, i2) if source[i].removable}
    # Words that only moved are still spoken, so they are not missing.
    absent = Counter(w.text for i, w in enumerate(source) if i not in gone) - Counter(spoken)
    missing: dict[int, list[tuple[int, int]]] = {}
    for i1, i2, at in lost:
        for a, b in _runs(source, i1, i2):
            first = source[a]
            if not first.narration or first.removable:
                continue
            if b - a == 1 and not (first.label or first.beside_quote):
                continue  # A dropped stray or doubled word is a transcription repair.
            wanted = Counter(w.text for w in source[a:b])
            if wanted - absent:
                continue
            absent -= wanted
            missing.setdefault(at, []).append((a, b))
    return missing


def _slice(segment: PreparedSegment, start: int, end: int, **changes: object) -> PreparedSegment | None:
    """Cut a segment, dropping quotation marks left at the cut and rebasing cues."""
    text = segment.text[start:end]
    left = start + len(text) - len(text.lstrip(_QUOTE_EDGE))
    text = text.strip(_QUOTE_EDGE)
    if not _WORD.search(text):
        return None
    cues = tuple(
        script.PointCue(at=max(0, min(len(text), cue.at - left)), cue=cue.cue)
        for cue in segment.cues
        if start <= cue.at < end or (cue.at >= end == len(segment.text))
    )
    return replace(segment, text=text, cues=cues, **changes)  # type: ignore[arg-type]


def _cut_after(text: str, end: int, start: int) -> int:
    """Choose the cut between two words so punctuation stays with the earlier one."""
    space = re.search(r"\s", text[end:start])
    return end + space.start() if space else start


def _join(pieces: list[_Piece], narrators: frozenset[str]) -> list[PreparedSegment]:
    """Fold restored narration into the narrator's neighbouring prose."""

    def prose(piece: _Piece) -> bool:
        return piece.segment.kind == "prose" and _normalized(piece.segment.speaker) in narrators

    joined: list[_Piece] = []
    for piece in pieces:
        last = joined[-1] if joined else None
        if (
            last is not None
            and prose(last)
            and prose(piece)
            and (last.restored or piece.restored or last.origin == piece.origin)
        ):
            before = last.segment.text
            same = last.paragraphs[1] == piece.paragraphs[0]
            gap = breaks.glue(before, piece.segment.text) if same else "\n\n"
            if piece.runs_on and same and before.endswith("."):
                before = before[:-1]
            shift = len(before) + len(gap)
            keep = piece if last.restored else last
            joined[-1] = _Piece(
                replace(
                    keep.segment,
                    text=f"{before}{gap}{piece.segment.text}",
                    cues=last.segment.cues
                    + tuple(replace(cue, at=cue.at + shift) for cue in piece.segment.cues),
                ),
                keep.origin,
                (last.paragraphs[0], piece.paragraphs[1]),
                last.restored and piece.restored,
                last.runs_on,
            )
        else:
            joined.append(piece)
    return [piece.segment for piece in joined]


def restore_narration(
    source: str,
    segments: Sequence[PreparedSegment],
    *,
    names: Sequence[str],
    narrator: str = "narrator",
) -> list[PreparedSegment]:
    """Return ``segments`` with the source's narration present and read by ``narrator``.

    Segments that already agree with the source are returned unchanged. A loss too
    large to be a slip is left alone for content accounting to reject.
    """
    from .prep import PreparedSegment

    base = _source_words(source, names)
    located = [(n, *word) for n, seg in enumerate(segments) for word in _words(seg.text)]
    if not base or not located:
        return list(segments)
    spoken = [word[1] for word in located]
    opcodes = SequenceMatcher(None, [w.text for w in base], spoken, autojunk=False).get_opcodes()
    origin = {
        j1 + k: i1 + k for tag, i1, i2, j1, _ in opcodes if tag == "equal" for k in range(i2 - i1)
    }
    name_words = _name_words(names)
    narrators = frozenset({_normalized(narrator) or "narrator", "narrator"})
    missing = _missing_narration(base, spoken, opcodes, name_words)
    restored = sum(b - a for runs in missing.values() for a, b in runs)
    if restored > max(_MIN_RESTORED_WORDS, int(len(base) * _MAX_RESTORED_SHARE)):
        missing = {}

    def restore(at: int) -> list[_Piece]:
        pieces = []
        for a, b in missing.get(at, ()):
            end = base[b].start if b < len(base) and base[b].paragraph == base[a].paragraph else None
            if end is None:
                rest = _PARAGRAPH.match(source, base[a].start)
                end = rest.end() if rest else base[b - 1].end
            text = " ".join(source[base[a].start : end].rstrip(_OPENERS).split())
            where = base[a].paragraph
            runs_on = source[: base[a].start].rstrip()[-1:].isalnum()
            pieces.append(
                _Piece(
                    PreparedSegment(narrator, "", "prose", text), -1, (where, where), True, runs_on
                )
            )
        return pieces

    pieces: list[_Piece] = []
    changed = bool(missing)
    first = 0
    for n, segment in enumerate(segments):
        count = sum(1 for word in located[first:] if word[0] == n)
        span = range(first, first + count)
        first += count
        if not count:
            pieces.append(_Piece(segment, n, (-1, -1)))
            continue

        # Which of a character's words are narration beside a quote in the source.
        misread = dict.fromkeys(span, False)
        if _normalized(segment.speaker) not in narrators:
            previous = False
            for j in span:
                if j in origin:
                    word = base[origin[j]]
                    previous = word.narration and word.beside_quote
                misread[j] = previous
            stretches: list[list[str]] = []
            for j in span:
                if misread[j]:
                    if j == span[0] or not misread[j - 1]:
                        stretches.append([])
                    stretches[-1].append(spoken[j])
            own = _name_words([segment.speaker])
            if not (
                any(own & set(words) for words in stretches)
                or all(_is_attribution(words, name_words) for words in stretches)
            ):
                misread = dict.fromkeys(span, False)

        cuts = [span[0]] + [j for j in span[1:] if j in missing or misread[j] != misread[j - 1]]
        changed = changed or any(misread.values())
        for position, j in enumerate(cuts):
            pieces.extend(restore(j))
            last_word = (cuts[position + 1] if position + 1 < len(cuts) else span.stop) - 1
            places = [base[origin[k]].paragraph for k in range(j, last_word + 1) if k in origin]
            where = (places[0], places[-1]) if places else (-1, -1)
            if len(cuts) == 1 and not misread[j]:
                pieces.append(_Piece(segment, n, where))
                continue
            begin = 0 if j == span[0] else _cut_after(segment.text, located[j - 1][3], located[j][2])
            end = (
                len(segment.text)
                if last_word + 1 == span.stop
                else _cut_after(segment.text, located[last_word][3], located[last_word + 1][2])
            )
            changes = (
                {"speaker": narrator, "delivery": "", "kind": "prose"} if misread[j] else {}
            )
            piece = _slice(segment, begin, end, **changes)
            if piece is not None:
                pieces.append(_Piece(piece, n, where, misread[j]))
    pieces.extend(restore(len(located)))
    return _join(pieces, narrators) if changed else list(segments)
