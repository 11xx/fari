import pytest

from fari import text


def test_clean_trims_edges_and_normalizes_endings():
    assert text.clean("\r\n  hi  \r\n\r\n") == "  hi\n"


def test_unwrap_joins_visual_wraps_and_keeps_paragraphs():
    wrapped = "one line\nwrapped here\n\nsecond para\nalso wrapped\n"
    assert text.unwrap(wrapped) == "one line wrapped here\n\nsecond para also wrapped\n"


def test_sentences_keep_terminal_punctuation_and_trailing_quotes():
    assert text.sentences('A. He said "go!" End? Tail') == [
        "A.",
        'He said "go!"',
        "End?",
        "Tail",
    ]


def test_chunks_split_oversized_paragraphs_at_sentence_ends():
    paragraph = " ".join(f"Sentence number {n}." for n in range(40))
    parts = text.chunks(paragraph, 120)
    assert len(parts) > 1
    assert all(len(part) <= 120 for part in parts)
    assert all(part.endswith(".") for part in parts)


def test_chunks_cut_a_sentence_longer_than_the_limit_between_words():
    long_sentence = "word " * 60
    parts = text.chunks(long_sentence, 40)
    assert max(map(len, parts)) <= 40
    assert " ".join(parts) == long_sentence.strip()


def test_ramp_opens_small_then_fills_to_the_limit():
    units = [f"unit {n} " + "x" * 200 for n in range(10)]
    grouped = text.ramp(units, 250, 900)
    assert len(grouped[0]) <= 250
    assert max(len(part) for part in grouped[1:]) <= 900
    assert len(grouped) < len(units)


def test_ramp_loses_no_words():
    units = text.chunks("alpha beta.\n\ngamma delta.\n\nepsilon zeta.", 100)
    grouped = text.ramp(units, 20, 100)
    assert "".join("".join(part.split()) for part in grouped) == "alphabeta.gammadelta.epsilonzeta."


def test_ramp_of_nothing_is_nothing():
    assert text.ramp([], 10, 100) == []


def test_clean_fixture_llm_markdown_answer():
    llm_answer = """# Fixing Route Voices

Here is the **short version** with *emphasis*, ~~old behavior~~, and `fari doctor`:

- Check [the catalog](https://docs.example.com/fari/catalog#voices) for supported names.
- Verify bare URLs like https://openrouter.ai/api/v1/audio/speech/models.
- Nested [link with (parens)](https://en.wikipedia.org/wiki/Speech_(synthesis)) works too.

> **Note:** Voices are checked during preflight before any network request.

| Route | Default voice |
| --- | --- |
| `openai:gpt-4o-mini-tts` | **coral** |
| `openrouter:eleven-v4-turbo` | sarah |

```python
def speak(text: str) -> None:
    print(text)
```

1. Run `make test`
2. Ship the fix
"""
    cleaned = text.clean(llm_answer)
    assert "#" not in cleaned
    assert "**" not in cleaned
    assert "~~" not in cleaned
    assert "`" not in cleaned
    assert "https://" not in cleaned
    assert "Fixing Route Voices" in cleaned
    assert "Here is the short version with emphasis, old behavior, and fari doctor:" in cleaned
    assert "Check the catalog for supported names." in cleaned
    assert "Verify bare URLs like openrouter.ai." in cleaned
    assert "Nested link with (parens) works too." in cleaned
    assert "Note: Voices are checked during preflight before any network request." in cleaned
    assert "Route: openai:gpt-4o-mini-tts, Default voice: coral." in cleaned
    assert "Route: openrouter:eleven-v4-turbo, Default voice: sarah." in cleaned
    assert "Python code block omitted." in cleaned
    assert "def speak" not in cleaned
    assert "Run make test" in cleaned
    assert "Ship the fix" in cleaned


def test_clean_fixture_readme_with_code():
    readme = """fari
====

![Build badge](https://ci.example.org/badge.svg)

Speak text with low latency. See [docs][ref-docs] or <https://ai.google.dev/gemini-api/docs/speech-generation>.

---

```sh
# Install and run
fari speak "Hello."

fari doctor
```

~~~
plain untagged snippet
~~~

[ref-docs]: https://docs.example.org/fari
"""
    cleaned = text.clean(readme)
    assert "====" not in cleaned
    assert "---" not in cleaned
    assert "```" not in cleaned
    assert "~~~" not in cleaned
    assert "https://" not in cleaned
    assert "[ref-docs]" not in cleaned
    assert "fari" in cleaned
    assert "Build badge" in cleaned
    assert "See docs or ai.google.dev." in cleaned
    assert "Shell code block omitted." in cleaned
    assert "Code block omitted." in cleaned
    assert "plain untagged snippet" not in cleaned
    # Streaming iter_chunks must also keep fenced code with blank lines intact.
    streamed = list(text.iter_chunks([readme[i : i + 17] for i in range(0, len(readme), 17)], 500))
    joined = "\n\n".join(streamed)
    assert "Shell code block omitted." in joined
    assert "fari doctor" not in joined


def test_clean_fixture_plain_prose_is_unchanged():
    prose = (
        "The harbour was still at first light, and the ferry horn carried across the bay.\n"
        "\n"
        'Dr. O\'Connor said, "That\'s well-known — 2 * 3 = 6, and variable_name stays intact!"\n'
        "| went to the harbour at 08:30 (see section 4.2, bf_emma).\n"
    )
    assert text.clean(prose) == prose


@pytest.mark.parametrize("heading", ["## The storm", "The storm\n---", "The storm", "## Why now?"])
@pytest.mark.parametrize("stream", [False, True])
def test_heading_opens_the_chunk_of_its_text(heading, stream):
    body = "Rain fell all night. " * 6
    source = f"{body}\n\n{heading}\n\n{body}"
    title = text.unwrap(heading).strip()
    units = text.iter_chunks([source] if stream else source, 300)
    for first in (20, 60, 140, 160, 300):
        chunks = list(text.iter_ramp(list(units) if first == 20 else text.chunks(source, 300), first, 300))
        assert " ".join(" ".join(chunks).split()) == " ".join(text.unwrap(source).split())
        assert not any(chunk.endswith(title) for chunk in chunks)
        assert all(len(chunk) <= 300 for chunk in chunks)


def test_opening_heading_takes_only_the_sentences_that_fit():
    paragraph = "One two three four. " * 40
    chunks = text.ramp(text.chunks(f"# Title\n\n{paragraph}", 2400), 100, 2400)
    assert chunks[0].startswith("Title\n\nOne two") and len(chunks[0]) <= 100
    assert len(chunks) == 2


WRAPPED = """The harbour was quiet before the light came, and the small
boats turned slowly against the rope. Nobody spoke of
Lisbon, where the market opened along the stone quay. Peo-
ple carried baskets through the narrow streets, as in
1999. It was cold.
"""
WHOLE = (
    "The harbour was quiet before the light came, and the small boats turned slowly against the rope. "
    "Nobody spoke of Lisbon, where the market opened along the stone quay. People carried baskets "
    "through the narrow streets, as in 1999. It was cold."
)


def test_reflow_puts_wrapped_lines_and_divided_words_together() -> None:
    assert text.reflow(WRAPPED) == WHOLE + "\n"


def test_reflow_keeps_headings_and_paragraphs_apart_without_blank_lines() -> None:
    page = "Harbour news\n" + WRAPPED + "Later the wind rose, and the keeper closed his door as\nhe did every evening.\n"
    assert text.reflow(page).split("\n\n") == [
        "Harbour news", WHOLE, "Later the wind rose, and the keeper closed his door as he did every evening.\n",
    ]


def test_reflow_joins_inside_list_items_and_never_between_them() -> None:
    page = "Take with you:\n• a rope that is long enough to reach the\nboat, and a lamp\n• bread\n2) water\n"
    assert text.reflow(page).splitlines() == [
        "Take with you:", "", "• a rope that is long enough to reach the boat, and a lamp", "• bread", "2) water",
    ]


@pytest.mark.parametrize(
    "before, after, joined",
    [
        ("the keeper was a well-", "known man", "a well-known man"),
        ("it was a state-of-the-", "art lamp", "a state-of-the-art lamp"),
        ("a sea-green boat and a sea-", "green lamp", "a sea-green lamp"),
        ("the storm of the Anglo-", "Saxon coast", "the Anglo-Saxon coast"),
        ("they went to the light-", "house at dawn", "the lighthouse at dawn"),
    ],
)
def test_reflow_keeps_the_hyphen_of_a_compound(before: str, after: str, joined: str) -> None:
    second = f"{after}, and all of those who heard of it went on"
    page = f"{before.rjust(len(second), '.')}\n{second}\ntheir way home.\n"
    assert joined.split(" ", 1)[1] in text.reflow(page) and "\n" not in text.reflow(page).strip()


@pytest.mark.parametrize(
    "page",
    [
        "def main(argv):\n    total = 0\n    for item in argv:\n        total += item\n    return total\n",
        "const lamp = lamps[0];\nif (lamp) {\n  light(lamp, harbour, evening);\n}\n",
        "$ git status\nOn branch master, nothing to commit\n$ ls --all\n",
        "12:01:22 starting the server on the port\n12:01:23 listening for connections, all is well\n",
        "```\nany words that are fenced off here, and\nmore of them\n```\n",
        "Name Age City Country\nAnna Smith 23 Oslo Norway\nBert Jones 41 Rome Italy\nCarl Young 19 Lima Peru\n",
        "The left column runs      while the right one\nalong with its own,       says something else\n",
        "| lamp | the north quay, | 4.50 |\n| rope | the south quay, | 3.20 |\n",
        "Home\nProducts\nAbout us\nContact\n",
        "The sea is calm tonight,\nThe tide is full, the moon lies fair\nUpon the straits; on the French coast\n",
        "The harbour opens at dawn.\nGulls argue over nets.\nA keeper counts lamps.\n",
    ],
    ids=["python", "braces", "shell", "log", "fence", "table", "columns", "pipes", "menu", "verse", "sentences"],
)
def test_reflow_leaves_lines_alone_whose_breaks_may_matter(page: str) -> None:
    assert text.reflow(page) == page


def test_reflow_adds_no_paragraph_where_the_words_may_go_on() -> None:
    page = "The keeper of the north light went down to the\nharbour, where he saw\nboats.\n"
    assert text.reflow(page) == page.replace("the\nharbour", "the harbour")


def test_reflow_joins_prose_that_mentions_code() -> None:
    page = "To start it, call the function main() and then wait for\nthe server. The value x = 1 is the default, but it can be\nchanged later.\n"
    assert text.reflow(page).count("\n") == 1


@pytest.mark.parametrize("page", ["", " \n\n", WRAPPED, "a\n\n\n\nb\n"])
def test_reflow_is_settled_after_one_pass(page: str) -> None:
    once = text.reflow(page)
    assert text.reflow(once) == once and "\n\n\n" not in once
