"""Where a text may be cut, and what joins it again, in scripts with and without spaces.

Japanese and Chinese put no space after a sentence or between words, so a cut
there loses nothing and a joint adds nothing. Everywhere else a cut falls on
white space. The synthesis environment imports this module too, so it needs
only the standard library.
"""

from __future__ import annotations

from collections.abc import Iterator
import re

# Letters of the scripts written without spaces between words: kana, Han and their marks.
_LETTERS = (
    "\u3005-\u3007\u3021-\u3029\u3041-\u309f\u30a1-\u30fa\u30fc-\u30ff\u31f0-\u31ff"
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f\U00020000-\U0003ffff"
)
_KANA = "\u3041-\u309f\u30a1-\u30fa\u30fc-\u30ff\u31f0-\u31ff\uff66-\uff9f"
# Their punctuation and full-width forms, which take no space either.
_MARKS = "\u3000-\u3004\u3008-\u3020\u3030\u303b-\u303f\u30a0\u30fb\uff00-\uff65"
WIDE_LETTER = f"[{_LETTERS}]"
WIDE = f"[{_LETTERS}{_MARKS}]"

ASCII_CLOSERS = "\"')]"
CJK_CLOSERS = "」』）】〉》〕］｝｣"
WIDE_CLOSERS = CJK_CLOSERS + "”’"
_WIDE_ENDS = "。！？｡"
# The full stops of Hindi, Arabic, Persian and Urdu. Text around them has spaces.
_OTHER_ENDS = "।॥؟۔"
ENDS = ".!?" + _WIDE_ENDS + _OTHER_ENDS
CLOSERS = ASCII_CLOSERS + WIDE_CLOSERS
CLAUSE_ENDS = ",;、，；：،؛"

_ANY_CLOSER = rf"[{re.escape(CLOSERS)}]"
_CLOSED = rf"{_ANY_CLOSER}*+"
# A quote that runs on into its attribution ("「行く。」と言った") has not ended the sentence.
_RUNS_ON = f"(?<=[{WIDE_CLOSERS}])[とっ、，]"
_ASCII_END = r"[.!?]+[\"')\]]*"
_WIDE_END = rf"(?:[.!?]*[{_WIDE_ENDS}{_OTHER_ENDS}][{re.escape(ENDS)}…]*+|[!?]++(?={WIDE_LETTER}|[{CJK_CLOSERS}])){_CLOSED}(?!{_RUNS_ON})"

# Sentence-shaped runs: everything up to terminal punctuation with its trailing
# quotes or brackets, or the remaining tail when a paragraph ends unpunctuated.
SENTENCE = re.compile(rf".+?(?:{_ASCII_END}(?=\s|$)|{_WIDE_END}|$)", re.DOTALL)
# The same ends in text that may go on, so what follows an end has to be there.
SENTENCE_BOUNDARY = re.compile(rf"{_ASCII_END}(?=[ \t\r\n])|{_WIDE_END}(?=[\s\S])")

_CLAUSE = re.compile(rf"[、，；：]{_CLOSED}|[,;،؛]{_CLOSED}(?=\s|{WIDE_LETTER})")
# Marks that never open a line, and those that never close one.
_NOT_FIRST = frozenset("、。，．・：；？！゛゜ヽヾゝゞ々ー…ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ%％" + WIDE_CLOSERS)
_NOT_LAST = frozenset("「『（［｛〈《【〔｢‘“")
_IS_WIDE = re.compile(WIDE)
_IS_LETTER = re.compile(WIDE_LETTER)
_HIRAGANA = re.compile("[\u3041-\u309f]")
# How far back a cut looks for the end of a Japanese phrase.
_PHRASE_REACH = 20

# A run read as one unit: in Japanese a word with its endings, in Chinese one character.
_JAPANESE_UNIT = re.compile(
    rf"[\u3005\u3400-\u9fff\uf900-\ufaff]{{1,4}}[\u3041-\u309f]{{0,6}}|[\u30a1-\u30ff\uff66-\uff9f]+|[\u3041-\u309f]{{1,6}}|{WIDE_LETTER}"
)
_HAS_KANA = re.compile(f"[{_KANA}]")
# How many letters each stands for beyond itself, when said aloud.
_EXTRA_LETTERS = (
    (re.compile(f"[{_KANA}]"), 1.0),
    (re.compile("[\uac00-\ud7a3]"), 1.5),
    (re.compile(f"(?![{_KANA}])[{_LETTERS}]"), 2.3),
)


def is_wide(char: str) -> bool:
    """Whether ``char`` belongs to a script written without spaces, punctuation included."""
    return bool(char) and _IS_WIDE.match(char) is not None


def has_wide(text: str) -> bool:
    return _IS_LETTER.search(text) is not None


def glue(before: str, after: str) -> str:
    """Return what joins two wrapped lines: nothing between wide characters, else a space."""
    return "" if is_wide(before[-1:]) and is_wide(after[:1]) else " "


def _may_cut(text: str, at: int) -> bool:
    before, after = text[at - 1], text[at]
    if after.isspace():
        return True
    return (is_wide(before) or is_wide(after)) and after not in _NOT_FIRST and before not in _NOT_LAST


def word_cut(text: str, limit: int) -> int:
    """Return the last place at or before ``limit`` that is not inside a word, or 0."""
    if len(text) <= limit:
        return len(text)
    return next((at for at in range(limit, 0, -1) if _may_cut(text, at)), 0)


def _phrase_cut(text: str, limit: int) -> int:
    """Return ``word_cut``, moved back to the end of a Japanese phrase where one is near."""
    cut = word_cut(text, limit)
    if 0 < cut < len(text) and is_wide(text[cut]) and _HIRAGANA.search(text, max(0, cut - _PHRASE_REACH), cut):
        for at in range(cut, max(0, cut - _PHRASE_REACH), -1):
            if _HIRAGANA.match(text[at - 1]) and not _HIRAGANA.match(text[at]) and _may_cut(text, at):
                return at
    return cut


def clause_cut(text: str, limit: int) -> int:
    """Return the best place to cut a sentence longer than ``limit``.

    The last comma or semicolon wins unless it leaves a scrap, then the last
    word. A single word longer than ``limit`` stays whole.
    """
    if len(text) <= limit:
        return len(text)
    floor = limit // 3
    marks = [m.end() for m in _CLAUSE.finditer(text, 0, min(len(text), limit + 1)) if m.end() <= limit]
    if marks and marks[-1] >= floor:
        return marks[-1]
    cut = max(_phrase_cut(text, limit), marks[-1] if marks else 0)
    return cut or next((at for at in range(limit + 1, len(text)) if _may_cut(text, at)), len(text))


def sentence_spans(paragraph: str, limit: int = 0) -> Iterator[tuple[int, int]]:
    """Yield where each sentence is, and with ``limit`` each part of one that is longer."""
    for match in SENTENCE.finditer(paragraph):
        start, end = match.span()
        while True:
            while start < end and paragraph[start].isspace():
                start += 1
            while end > start and paragraph[end - 1].isspace():
                end -= 1
            if start == end:
                break
            stop = start + clause_cut(paragraph[start:end], limit) if limit > 0 else end
            kept = stop
            while kept > start and paragraph[kept - 1].isspace():
                kept -= 1
            yield start, kept
            start = stop


def units(token: str) -> list[tuple[int, int]]:
    """Split a run without spaces into the units a listener follows, punctuation kept with them.

    A word of a script with spaces stays whole, so its only span covers it.
    """
    if not has_wide(token):
        return [(0, len(token))]
    pattern = _JAPANESE_UNIT if _HAS_KANA.search(token) else _IS_LETTER
    starts: list[int] = []
    at = 0
    in_word = False
    while at < len(token):
        match = pattern.match(token, at)
        if match:
            starts.append(at)
            at = match.end()
            in_word = False
            continue
        if token[at].isalnum() and not in_word:
            starts.append(at)
            in_word = True
        elif token[at] in _NOT_LAST:
            starts.append(at)
            in_word = False
        at += 1
    # An opening mark belongs to the unit it opens.
    firm = [s for i, s in enumerate(starts) if i == 0 or token[starts[i - 1] : s].strip("".join(_NOT_LAST))]
    firm[0] = 0
    return list(zip(firm, [*firm[1:], len(token)]))


def spoken_length(text: str) -> int:
    """Return how long ``text`` takes to say, in letters of a language like English.

    One Han character or Hangul syllable is a syllable or two, and a kana one
    beat, where an English syllable takes three or four letters.
    """
    extra = sum(weight * len(letters.findall(text)) for letters, weight in _EXTRA_LETTERS)
    return len(text) + round(extra)
