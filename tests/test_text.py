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


def test_chunks_keep_a_sentence_longer_than_the_limit_whole():
    long_sentence = "word " * 60
    parts = text.chunks(long_sentence, 40)
    assert parts == [long_sentence.strip()]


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
