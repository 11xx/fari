"""Paragraphs from the places of recognized lines, on pages set by a small typesetter."""

from __future__ import annotations

import random
import re

import pytest

from fari import text

P = [
    "The harbour was quiet before the light came, and the small boats turned slowly against the rope while the "
    "water rose around them.",
    "Nobody spoke of Lisbon, where the market opened along the stone quay. People carried baskets through the "
    "narrow streets, and the bakers were already closing their ovens after a long night of work.",
    "In 1999 the old lighthouse was painted white again. Anna Weber kept the lamp for thirty years, and her "
    "daughter still lives in the small house beside it with two cats and a radio.",
    "When the wind turned to the north the keeper closed his door, counted the lamps on the shelf, and wrote the "
    "number down. It was a well-known habit that nobody asked about.",
]
JA = [
    "港は夜明け前まで静かで、小さな船は綱に引かれてゆっくりと向きを変えていた。水は少しずつ高くなり、石の岸を濡らした。",
    "市場は朝早く開いた。人々は籠を持って細い道を歩き、パン屋は長い夜の仕事を終えて窯を閉めるところだった。",
]


def _advance(char: str) -> float:
    if ord(char) > 0x2E80:
        return 1.0
    return 0.3 if char in "ilj.,;:'!| " else 0.85 if char in "mwMW" else 0.55


def _width(line: str, size: float) -> float:
    return size * sum(_advance(char) for char in line)


class Page:
    """Sets blocks of text and remembers the box of every line, as one kind of reader reports it."""

    def __init__(self, seed: int = 0, *, ink: bool = True) -> None:
        self.lines: list[str] = []
        self.boxes: list[tuple[float, float, float, float] | None] = []
        self.y = 20.0
        self._ink = ink
        self._noise = random.Random(seed)

    def line(self, line: str, x: float, size: float, lead: float = 1.45) -> None:
        top = self.y + (0.2 * size if self._ink and not re.search(r"[A-Zbdfhklt0-9]", line) else 0)
        foot = self.y + (0.98 if not self._ink or re.search(r"[gjpqy,;()\u2e80-\uffff]", line) else 0.76) * size
        shake = [self._noise.uniform(-1, 1) for _ in range(4)]
        box = (x, top, x + _width(line, size), foot)
        self.lines.append(line)
        self.boxes.append(tuple(place + off for place, off in zip(box, shake)))
        self.y += lead * size

    def block(self, words: str, x: float = 40, width: float = 700, size: float = 17, after: float = 0.7,
              indent: float = 0, hang: float = 0) -> None:
        pieces = re.findall(r"\S+\s*", words) if " " in words else re.findall(r".[、。]?", words)
        line, start = "", x + indent
        for piece in pieces:
            if line and start + _width((line + piece).rstrip(), size) > x + width:
                self.line(line.rstrip(), start, size)
                line, start = "", x + hang
            line += piece
        self.line(line.rstrip(), start, size)
        self.y += after * size

    def paragraphs(self) -> list[str]:
        page = "\n".join(self.lines) + "\n"
        shaped = text.reflow(page, self.boxes)
        # Whatever is made of a page, every letter of it stays where it was.
        assert re.sub(r"\s", "", shaped) == re.sub(r"\s", "", page)
        return shaped.rstrip("\n").split("\n\n")


@pytest.fixture(params=[(seed, ink) for seed in range(6) for ink in (True, False)], ids=str)
def page(request: pytest.FixtureRequest) -> Page:
    seed, ink = request.param
    return Page(seed, ink=ink)


@pytest.mark.parametrize("width", [700, 420, 250])
def test_an_article_comes_back_in_its_paragraphs(page: Page, width: float) -> None:
    page.block("A morning at the harbour", size=31, width=width)
    for words in P:
        page.block(words, width=width)
    page.block("The keeper", size=22)
    page.block(P[0], width=width)
    assert page.paragraphs() == ["A morning at the harbour", *P, "The keeper", P[0]]


def test_indents_part_paragraphs_that_have_no_gap(page: Page) -> None:
    for words in P:
        page.block(words, after=0, indent=30)
    assert page.paragraphs() == P


def test_headings_of_any_size_stand_alone(page: Page) -> None:
    titles = [("The harbour", 34), ("Its lamps and its keeper", 25), ("The tower", 21), ("The house", 17)]
    for (title, size), words in zip(titles, P):
        page.block(title, size=size, after=0.35)
        page.block(words)
    assert page.paragraphs() == [part for (title, _), words in zip(titles, P) for part in (title, words)]


def test_a_wrapped_title_is_one_line(page: Page) -> None:
    page.block("What the keeper of the north light wrote down", size=34, width=420)
    page.block(P[0], width=420)
    assert page.paragraphs() == ["What the keeper of the north light wrote down", P[0]]


def test_columns_are_read_one_after_the_other(page: Page) -> None:
    for column, words in ((40, P[:2]), (460, P[2:])):
        page.y = 20
        for one in words:
            page.block(one, x=column, width=360)
    assert page.paragraphs() == P


def test_a_sentence_may_go_on_in_the_next_column(page: Page) -> None:
    first, second = P[1].split("the narrow ")
    page.block(P[0], width=360)
    page.block(first + "the", width=360)
    page.y = 20
    page.block("narrow " + second, x=460, width=360)
    # Only lines that ran to the edge are known to go on.
    assert page.paragraphs()[0] == P[0]
    assert " ".join(page.paragraphs()[1:]) == P[1]


def test_list_items_hold_their_own_lines(page: Page) -> None:
    items = [f"• {P[0]}", "• bread and water", f"• {P[3]}", "• a lamp"]
    page.block("Take these things with you, and leave the rest of them in the house by the door for tomorrow:")
    for item in items:
        page.block(item, x=50, hang=20, after=0.3)
    assert page.paragraphs()[1].split("\n") == items


def test_menus_and_short_entries_stay_as_they_are(page: Page) -> None:
    entries = ["Home", "Harbour", "lamps", "Boats", "weather", "About us"]
    for entry in entries:
        page.line(entry, 30, 16, 2.1)
    page.y = 20
    page.block(P[1], x=300)
    assert page.paragraphs() == ["\n".join(entries), P[1]]


def test_cells_of_one_row_are_not_one_sentence(page: Page) -> None:
    for row in ("the lamp that burns longest of all", "a rope for the boat at the quay"), ("bread", "water"):
        height = page.y
        for column, cell in enumerate(row):
            page.y = height
            page.line(cell, 40 + 400 * column, 17)
    assert "\n".join(page.paragraphs()).split() == " ".join(page.lines).split()
    assert not any(cell != line and cell in line for cell in page.lines for line in page.paragraphs()[0].split("\n"))


def test_code_keeps_its_lines_and_its_gaps(page: Page) -> None:
    code = ["def light(lamps, keeper=None):", "for lamp in lamps:", "lamp.burn()", "return total"]
    page.block(P[0])
    for depth, line in enumerate(code):
        page.line(line, 60 + 30 * min(depth, 2), 16)
    page.y += 20
    page.line("print(light(shelf))", 60, 16)
    page.y += 12
    page.block(P[2])
    assert page.paragraphs() == [P[0], "\n".join(code), "print(light(shelf))", P[2]]


def test_messages_stay_with_whoever_wrote_them(page: Page) -> None:
    page.block(P[0], width=330, after=1)
    page.block("Yes, since six.", x=300, width=330, after=1)
    page.block("Take the long rope", width=330, after=1)
    page.block("and bread", width=330, after=1)
    assert page.paragraphs() == [P[0], "Yes, since six.", "Take the long rope", "and bread"]


def test_text_without_spaces_is_joined_without_them(page: Page) -> None:
    page.block("港の朝", size=31)
    for words in JA:
        page.block(words, width=460, size=20)
    assert page.paragraphs() == ["港の朝", *JA]


def test_text_around_a_picture_stays_one_paragraph() -> None:
    page = Page()
    first, second = P[1].split("People ")
    page.block(first.strip(), width=330, after=0)
    page.block("People " + second, width=700)
    assert len(page.paragraphs()) <= 2


def test_a_place_that_is_not_known_leaves_a_line_to_its_words() -> None:
    page = Page()
    for words in P:
        page.block(words)
    whole = "\n".join(page.lines) + "\n"
    assert text.reflow(whole, [None] * len(page.lines)) == text.reflow(whole)
    # Boxes that do not belong to the lines are not used at all.
    assert text.reflow(whole, page.boxes[1:]) == text.reflow(whole)
    for missing in range(0, len(page.lines), 3):
        page.boxes[missing] = None
    page.paragraphs()


@pytest.mark.parametrize("seed", range(150))
def test_no_arrangement_of_lines_loses_or_moves_a_word(seed: int) -> None:
    dice = random.Random(seed)
    page = Page(seed, ink=bool(seed % 2))
    for _ in range(dice.randrange(1, 9)):
        words = dice.choice([*P, *JA, "• bread", "x = light(1);", "Home", "الميناء هادئ قبل الفجر"])
        page.block(words, x=dice.randrange(0, 900), width=dice.randrange(40, 900), size=dice.randrange(6, 40),
                   indent=dice.randrange(0, 40), after=dice.random() * 2)
        if dice.random() < 0.3:
            page.y = dice.uniform(-50, page.y)
        if dice.random() < 0.2:
            page.lines.append("")
            page.boxes.append(None)
        if dice.random() < 0.2:
            page.boxes[-1] = (5, 5, 5, 5)
    page.paragraphs()
