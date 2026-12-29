"""What the places of recognized lines say about the paragraphs they came from.

A reader reports a box for each line. The distance to the next line, where a
line starts and ends and how tall its letters are tell a wrapped paragraph from
a heading, a list or a second column more surely than the words do. Everything
here is about two neighbouring lines in the order they were read, which is never
questioned.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from statistics import median

# (start, top, end, bottom) in pixels, turned so that lines run from start to end and follow downwards.
Box = tuple[float, float, float, float]

# Two lines belong to different paragraphs, whatever they say.
APART = "apart"
# They belong together only when the words go on from one to the other.
DOUBT = "doubt"
# They follow each other the way lines of one paragraph do.
NEAR = "near"

# Lines narrower than this wrap too irregularly to tell a wrap from a short entry.
MIN_UNITS = 24
# How many lines on either side show how far the text runs.
REACH = 4

# In ems, the height of a font from its highest to its lowest point:
SAME_SIZE = 1.25  # ratio between the letters of one paragraph, as measured
GAP = 0.22  # what a paragraph gap adds to the distance of two lines
LOOSEST = 2.6  # the widest distance of two lines in one paragraph
INDENT = 0.8  # the smallest step that starts a paragraph

_TALL = re.compile(r"[^\W_acemnorsuvwxzgpqyı]")
_DEEP = re.compile(r"[gjpqy,;()\[\]{}|/]")


def units(text: str) -> int:
    """Width of ``text`` in narrow characters."""
    wide = sum(unicodedata.east_asian_width(char) in "WF" for char in text)
    return max(1, wide + sum(not unicodedata.combining(char) for char in text))


def is_unspaced(char: str) -> bool:
    """Whether ``char`` belongs to a script that puts no space between its words."""
    code = ord(char)
    return (
        0x0E00 <= code <= 0x0EFF  # Thai, Lao
        or 0x1000 <= code <= 0x109F  # Myanmar
        or 0x1780 <= code <= 0x17FF  # Khmer
        or 0x2E80 <= code <= 0x312F  # radicals, punctuation, kana, bopomofo
        or 0x31C0 <= code <= 0xA4CF  # kana extensions, ideographs, Yi
        or 0xF900 <= code <= 0xFAFF
        or 0xFF01 <= code <= 0xFF9F
        or 0x20000 <= code <= 0x3FFFF
    )


def first_word(line: str) -> str:
    """The shortest start of ``line`` that a wrap could have moved to the line before."""
    line = line.lstrip()
    if line and is_unspaced(line[0]):
        return line[0]
    return line.split()[0] if line else ""


class Layout:
    """Relations of each line in ``lines`` to the next one.

    ``runs_on[i]`` tells that the words of line ``i`` go on in the next line, and
    ``items[i]`` that line ``i`` starts a list item. A line without a box has no
    relations, which is ``None``.
    """

    def __init__(
        self, lines: Sequence[str], boxes: Sequence[Box | None], runs_on: Sequence[bool], items: Sequence[bool]
    ) -> None:
        self._lines = lines
        self._boxes = boxes
        self._runs_on = runs_on
        self._items = items
        self._ems, self._feet = self._measure()
        self._body = median([em for em in self._ems if em] or [1.0])
        pairs = range(len(lines) - 1)
        self._full = [self._is_full(idx) for idx in pairs]
        self._steps = {idx: self._feet[idx + 1] - self._feet[idx] for idx in pairs if self._stacked(idx)}
        self._inner = [self._usual_step(idx) for idx in pairs]
        self._gaps = [self._is_gap(idx) for idx in pairs]
        self._relations = [self._relate(idx) for idx in pairs]

    def _measure(self) -> tuple[list[float], list[float]]:
        """The font height and the foot of every line.

        Some readers fit a box to the ink, so that a line without a "g" is lower
        than its neighbours, and others draw the whole line. The reading that
        makes neighbours more alike is the right one.
        """
        fitted: list[tuple[float, float]] = []
        whole: list[tuple[float, float]] = []
        for line, box in zip(self._lines, self._boxes):
            if box is None:
                fitted.append((0.0, 0.0))
                whole.append((0.0, 0.0))
                continue
            height = max(1.0, box[3] - box[1])
            deep = bool(_DEEP.search(line)) or any(is_unspaced(char) for char in line)
            em = height / ((0.76 if _TALL.search(line) else 0.55) + (0.22 if deep else 0.0))
            fitted.append((em, box[3] - (0.22 * em if deep else 0.0)))
            whole.append((height / 0.98, box[3]))

        def unevenness(measured: list[tuple[float, float]]) -> float:
            ratios = [
                max(one, two) / min(one, two)
                for idx, (one, _) in enumerate(measured)
                for two, _ in measured[idx + 1 : idx + 1 + REACH]
                if one and two
            ]
            return sum(min(ratio, SAME_SIZE) for ratio in ratios)

        chosen = fitted if unevenness(fitted) < unevenness(whole) else whole
        return [em for em, _ in chosen], [foot for _, foot in chosen]

    def _is_large(self, idx: int) -> bool:
        """Whether line ``idx`` stands out from the text as a title does."""
        return self._ems[idx] > SAME_SIZE * self._body

    def _same_size(self, one: int, two: int) -> bool:
        low, high = sorted((self._ems[one], self._ems[two]))
        return high <= SAME_SIZE * low + 1.5  # a box may be a pixel off on either side

    def _stacked(self, idx: int) -> bool:
        """Whether the next line stands below line ``idx`` in the same column."""
        one, two = self._boxes[idx], self._boxes[idx + 1]
        if one is None or two is None:
            return False
        em = max(self._ems[idx], self._ems[idx + 1])
        return self._feet[idx + 1] - self._feet[idx] >= 0.6 * em and min(one[2], two[2]) > max(one[0], two[0])

    def _fits(self, idx: int, edge: float) -> bool:
        """Whether the next line's first word would have fitted on line ``idx`` before ``edge``."""
        box, line = self._boxes[idx], self._lines[idx].strip()
        assert box is not None
        char = (box[2] - box[0]) / units(line)
        word = first_word(self._lines[idx + 1])
        spare = 3 if is_unspaced(word[0]) else 1 + 0.15 * units(word)  # letters differ in width
        return box[2] + char * (units(word) + (not is_unspaced(word[0])) + spare) < edge

    def _is_full(self, idx: int) -> bool | None:
        box = self._boxes[idx]
        if box is None or self._boxes[idx + 1] is None:
            return None
        edge, widest = box[2], 0
        for near in range(max(0, idx - REACH), min(len(self._lines), idx + REACH + 2)):
            other = self._boxes[near]
            if other is None or not self._starts_beside(near, box[0], idx) or not self._same_size(idx, near):
                continue
            edge = max(edge, other[2])
            widest = max(widest, units(self._lines[near].strip()))
        return (widest >= MIN_UNITS or self._is_large(idx)) and not self._fits(idx, edge)

    def _alike(self, idx: int) -> list[int]:
        """Lines of the size and in the column of line ``idx`` that have another like them below."""
        box = self._boxes[idx]
        if box is None:
            return []
        return [
            near
            for near in self._steps
            if self._same_size(near, near + 1) and self._same_size(near, idx) and self._starts_beside(near, box[0], idx)
        ]

    def _starts_beside(self, near: int, start: float, idx: int) -> bool:
        other = self._boxes[near]
        return other is not None and abs(other[0] - start) <= 3 * self._ems[idx]

    def _usual_step(self, idx: int) -> float | None:
        """The distance of two wrapped lines of the size used at line ``idx``."""
        alike = self._alike(idx)
        wraps = [near for near in alike if self._runs_on[near] and self._full[near]]
        if wraps:
            nearest = sorted(wraps, key=lambda near: abs(near - idx))[:7]
            return median(self._steps[near] for near in nearest)
        within = [self._steps[near] for near in alike if abs(near - idx) <= 4 * REACH]
        return min(within) if within else None

    def _is_gap(self, idx: int) -> bool:
        if self._boxes[idx] is None or self._boxes[idx + 1] is None:
            return False
        step = self._feet[idx + 1] - self._feet[idx]
        em = max(self._ems[idx], self._ems[idx + 1])
        if step < -0.6 * em:
            return True
        if not self._same_size(idx, idx + 1) and step > 0.6 * em and (self._is_large(idx) or self._is_large(idx + 1)):
            return True
        usual = self._inner[idx]
        if usual is None or not self._same_size(idx, idx + 1) or usual > LOOSEST * em:
            return step > 2.0 * em
        return step > min(usual + GAP * em + 1, LOOSEST * em)

    def _relate(self, idx: int) -> str | None:
        one, two = self._boxes[idx], self._boxes[idx + 1]
        if one is None or two is None:
            return None
        em = max(self._ems[idx], self._ems[idx + 1])
        if self._feet[idx + 1] - self._feet[idx] < -0.6 * em:
            return DOUBT  # the next column, where a paragraph may go on
        if idx not in self._steps or self._gaps[idx] or not self._same_size(idx, idx + 1):
            return APART
        step = two[0] - one[0]
        if step > INDENT * em:
            return NEAR if self._items[idx] else DOUBT
        if step < -INDENT * em:
            before = self._boxes[idx - 1] if idx else None
            # The first line of a paragraph starts further in, and nothing else that goes on below it does.
            settled = before is not None and self._same_size(idx - 1, idx) and abs(before[0] - one[0]) <= INDENT * em
            return DOUBT if settled else NEAR
        return NEAR

    def relation(self, idx: int) -> str | None:
        """How line ``idx`` and the next stand to each other."""
        return self._relations[idx]

    def gap(self, idx: int) -> bool:
        """Whether more room than a line break needs is between line ``idx`` and the next."""
        return self._gaps[idx]

    def full(self, idx: int) -> bool | None:
        """Whether the next line's first word had no room left on line ``idx``."""
        return self._full[idx]

    def full_like_last(self, idx: int) -> bool:
        """Whether line ``idx`` reaches as far as the one before, wherever the text runs wider below."""
        before, box = (self._boxes[idx - 1] if idx else None), self._boxes[idx]
        if before is None or box is None or self._relations[idx - 1] != NEAR or not self._full[idx - 1]:
            return False
        return units(self._lines[idx - 1].strip()) >= MIN_UNITS and not self._fits(idx, before[2])

    def spaced(self, idx: int) -> bool:
        """Whether text of this size has gaps between its paragraphs, so that lines without one go together."""
        alike = self._alike(idx)
        return any(self._gaps[near] for near in alike) and any(self._runs_on[near] and self._full[near] for near in alike)


__all__ = ["APART", "Box", "DOUBT", "Layout", "NEAR", "first_word", "is_unspaced", "units"]
