"""Tests for cutting, joining and counting text in scripts with and without spaces."""

from __future__ import annotations

import re

import pytest

from fari import (
    breaks,
    engine,
    library,
    packing,
    script,
    script_text,
    text,
)

JAPANESE = (
    "朝の市場は、まだ静かだった。店の人が箱を並べ、魚の値段を黒い板に書いていく。"
    "「今日は寒いですね。」と母が言った。私はうなずいて、熱いお茶を一口飲んだ。"
)
CHINESE = "清晨的市场还很安静。卖菜的人把箱子摆好，在黑板上写下价格。“今天真冷！”妈妈说。我点点头，喝了一口热茶。"
KOREAN = "아침 시장은 아직 조용했다. 상인들은 상자를 늘어놓고 가격을 적었다. 어머니가 오늘은 춥다고 말했다."
HINDI = "सुबह का बाज़ार अभी शांत था। दुकानदार बक्से सजा रहे थे। क्या आज ठंड है?"
URDU = "صبح کا بازار ابھی خاموش تھا۔ کیا آج سردی ہے؟ میں نے چائے پی۔"
ENGLISH = "The market was quiet. Men stacked boxes and wrote the prices. “It is cold!” she said. I drank tea."

SCRIPTS = pytest.mark.parametrize(
    ("sample", "joint"),
    [(JAPANESE, ""), (CHINESE, ""), (KOREAN, " "), (HINDI, " "), (URDU, " "), (ENGLISH, " ")],
    ids=["japanese", "chinese", "korean", "hindi", "urdu", "english"],
)


@SCRIPTS
def test_a_long_paragraph_is_divided_at_its_sentences_and_joins_back(sample, joint):
    paragraph = joint.join([sample] * 8)
    parts = text.chunks(paragraph, 120)
    assert len(parts) > 3
    assert max(map(len, parts)) <= 120
    assert joint.join(parts) == paragraph
    ends = breaks.ENDS + breaks.CLOSERS
    assert all(part[-1] in ends for part in parts)


@SCRIPTS
@pytest.mark.parametrize("size", [1, 7, 50])
def test_a_stream_is_divided_like_the_whole_text(sample, joint, size):
    paragraph = joint.join([sample] * 8)
    pieces = (paragraph[at : at + size] for at in range(0, len(paragraph), size))
    assert list(text.iter_chunks(pieces, 120)) == text.chunks(paragraph, 120)


@SCRIPTS
def test_a_sentence_longer_than_the_limit_is_cut_in_both_paths(sample, joint):
    sentence = re.sub(f"[{re.escape(breaks.ENDS)}]", "", joint.join([sample] * 8))
    parts = text.chunks(sentence, 50)
    assert max(map(len, parts)) <= 50
    assert joint.join(parts) == sentence
    assert list(text.iter_chunks(iter(sentence), 50)) == parts


def test_a_long_sentence_is_cut_at_its_last_comma_before_a_word():
    assert text.chunks("one two three, four five six seven eight nine", 25) == [
        "one two three,",
        "four five six seven eight",
        "nine",
    ]
    assert text.chunks("店の人が箱を並べ、魚の値段を黒い板に書いていく", 14)[0] == "店の人が箱を並べ、"


def test_only_a_single_long_word_exceeds_the_limit():
    word = "x" * 90
    assert text.chunks(f"short words {word} and more", 20) == ["short words", word, "and more"]
    assert "".join(text.chunks("漢" * 90, 20)) == "漢" * 90
    assert max(map(len, text.chunks("漢" * 90, 20))) == 20


def test_a_number_with_a_comma_is_not_cut_there():
    assert text.chunks("we paid out 1,000,000 dollars", 15) == ["we paid out", "1,000,000", "dollars"]


def test_a_quote_that_runs_on_does_not_end_its_sentence():
    assert text.sentences("「行こう。」と母が言った。「そうだね。」私は立った。") == [
        "「行こう。」と母が言った。",
        "「そうだね。」",
        "私は立った。",
    ]


def test_wrapped_lines_join_without_a_space_only_between_wide_characters():
    assert text.unwrap("朝の市場は、\nまだ静かだった。\n\nHello\nworld") == "朝の市場は、まだ静かだった。\n\nHello world\n"
    assert text.unwrap("아침 시장은\n조용했다.") == "아침 시장은 조용했다.\n"
    source = "\n".join(re.findall(".{1,17}", JAPANESE * 8))
    assert "".join(text.iter_chunks(iter(source), 120)) == JAPANESE * 8


def test_a_link_ends_where_japanese_text_goes_on():
    assert text.unwrap("詳しくはhttps://example.com/a/bをご覧ください。").strip() == "詳しくはexample.comをご覧ください。"


def test_a_short_sentence_is_not_a_heading():
    for sentence in ("静かだった。", "本当ですか？", "वह शांत था।"):
        assert not text._is_heading_unit(sentence)
    assert text._is_heading_unit("第一章")


def test_a_question_is_known_in_every_script():
    for question in ("本当ですか？", "「本当？」", "کیا آج سردی ہے؟", "Really?"):
        assert packing.asks(question)
    assert not packing.asks("本当です。")


def test_segments_split_at_sentences_and_keep_their_cues():
    at = JAPANESE.index("私は")
    cues = (script.PointCue(at=at, cue="sigh"),)
    parts = script.split_text_with_cues(JAPANESE, cues, 40)
    assert "".join(part for part, _ in parts) == JAPANESE
    assert all(len(part) <= 40 and part.endswith("。") for part, _ in parts)
    (part, (cue,)), = [entry for entry in parts if entry[1]]
    assert part[cue.at :].startswith("私は")


def test_titles_and_clips_end_between_words():
    assert library.title(JAPANESE, 30).endswith("…")
    assert len(library.title(JAPANESE, 30)) <= 30
    assert library.title("one two three four", 10) == "one two…"
    assert "".join(text.clip_chars([JAPANESE], 30)) == JAPANESE[:30]


def test_local_speech_never_gets_more_than_it_can_say_at_once():
    for sample in (HINDI * 12, HINDI.replace("।", "") * 12, "una palabra más, " * 60, "长" * 900):
        groups = engine.sentence_groups(sample)
        assert max(map(len, groups)) <= 400
        assert "".join("".join(groups).split()) == "".join(sample.split())


def test_a_japanese_script_survives_the_editor():
    segments = script_text.to_segments(script_text.from_text(f"[narrator]\n{JAPANESE}\n\n[母 | 静かに]\n今日は寒い。\n"))
    again = script_text.from_text(script_text.to_text(segments))
    assert [(s.speaker, s.delivery, s.text) for s in again] == [
        ("narrator", "", JAPANESE),
        ("母", "静かに", "今日は寒い。"),
    ]
