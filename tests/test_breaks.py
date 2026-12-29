"""Tests for cutting, joining and counting text in scripts with and without spaces."""

from __future__ import annotations

import re

import pytest

from fari import (
    api,
    breaks,
    dialects,
    engine,
    estimate,
    fidelity,
    library,
    packing,
    policy,
    script,
    script_text,
    steer,
    subtitles,
    text,
    timing,
    validate,
)
from fari.prep import PreparedSegment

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


@pytest.mark.parametrize("sample", [JAPANESE, CHINESE, KOREAN, HINDI, ENGLISH])
def test_words_for_timing_cover_the_text_once(sample):
    words = timing.tokenize_display_words(sample)
    assert len(words) >= 13
    assert "".join(word.display for word in words) == "".join(sample.split())
    assert all(sample[slice(*word.source_span)] == word.display for word in words)


def test_provider_character_times_reach_each_japanese_word():
    line = "店の人が箱を並べた。"
    words, _ = timing._extract_track_words_and_tags(
        list(line), [float(n) for n in range(len(line))], [n + 1.0 for n in range(len(line))]
    )
    assert "".join(word for word, _, _ in words) == line
    assert len(words) > 2
    assert all(start == line.index(word) and end == start + len(word) for word, start, end in words)


def _subtitles(line: str, **options):
    cues = [
        timing.TimingCue(
            kind="word",
            display=word.display,
            spoken=word.display,
            start_sample=index * 6000,
            end_sample=index * 6000 + 6000,
            sample_rate=24000,
            segment_id="seg-0001",
            speaker="narrator",
            source_span=word.source_span,
            source="provider",
            estimated=False,
            confidence=1.0,
            language="ja",
        )
        for index, word in enumerate(timing.tokenize_display_words(line))
    ]
    assert timing.join_words(cues) == line
    return subtitles.build_subtitles(cues, **options)


@pytest.mark.parametrize("sample", [JAPANESE, CHINESE, KOREAN])
def test_subtitles_show_the_text_without_invented_spaces(sample):
    doc = _subtitles(sample, style="phrase", max_chars=24, max_lines=2)
    lines = [line for cue in doc["cues"] for line in cue["lines"]]
    assert "".join(lines).replace(" ", "") == sample.replace(" ", "")
    assert all(line in sample for line in lines)
    assert max(sum(1 + breaks.is_wide(char) for char in line) for line in lines) <= 24


def test_karaoke_joins_words_as_the_text_does():
    for sample in (JAPANESE, KOREAN):
        doc = _subtitles(sample, style="karaoke", max_chars=24, max_lines=2)
        vtt = re.sub(r"<[^>]*>", "", subtitles.format_vtt(doc)).split("\n")
        ass = [
            re.sub(r"\{[^}]*\}", "", part)
            for row in subtitles.format_ass(doc).splitlines()
            if row.startswith("Dialogue:")
            for part in row.split(",", 9)[9].split("\\N")
        ]
        spoken = [line for line in vtt if line and line != "WEBVTT" and "-->" not in line and not line.isdigit()]
        for shown in (spoken, ass):
            assert "".join(shown).replace(" ", "") == sample.replace(" ", "")
            assert all(line.strip() in sample for line in shown)


def test_content_accounting_counts_characters_where_words_have_no_spaces():
    assert validate.check_content_accounting(JAPANESE, JAPANESE)[0]
    one_changed = JAPANESE.replace("黒", "白")
    assert validate.check_content_accounting(JAPANESE, one_changed)[0]
    assert not validate.check_content_accounting(JAPANESE, JAPANESE.replace("魚の値段を黒い板に", ""))[0]


def test_lost_japanese_narration_is_put_back():
    segments = [
        PreparedSegment("narrator", "", "prose", JAPANESE[: JAPANESE.index("「")]),
        PreparedSegment("母", "", "quote", "今日は寒いですね。"),
        PreparedSegment("narrator", "", "prose", JAPANESE[JAPANESE.index("私は") :]),
    ]
    restored = fidelity.restore_narration(JAPANESE, segments, names=["母"])
    assert [segment.text for segment in restored][-1] == JAPANESE[JAPANESE.index("と母") :]


def test_a_summary_of_japanese_is_measured_in_characters():
    source = JAPANESE * 10
    assert "characters" in steer.change_input(source, "summarize")
    assert steer._reads_as_asked("summarize", source, JAPANESE * 2)
    assert not steer._reads_as_asked("summarize", source, source)
    assert "words" in steer.change_input(ENGLISH * 10, "summarize")


def test_dense_scripts_are_expected_to_take_longer():
    assert breaks.spoken_length(ENGLISH) == len(ENGLISH)
    assert breaks.spoken_length(HINDI) == len(HINDI)
    for sample in (JAPANESE, CHINESE, KOREAN):
        assert breaks.spoken_length(sample) > 1.8 * len(sample)
    # Rare Han characters weigh as much as common ones.
    assert breaks.spoken_length("𠮷" * 10) == breaks.spoken_length("吉" * 10)


def test_slow_chinese_speech_is_not_taken_for_a_runaway_reading():
    line = "清晨的市场还很安静" * 27
    policy.check_audio_plausibility(line, 90.0, 15.0)
    with pytest.raises(policy.PlausibilityError):
        policy.check_audio_plausibility(line, 2.0, 15.0)


def test_the_estimate_expects_more_audio_from_dense_scripts():
    config = api.default_config()
    config["speech"]["route"] = "fixture:silence"

    def seconds(line):
        return estimate.estimate_text(line, config)["estimated_audio_seconds"]

    assert seconds("静" * 400) > 2 * seconds("a" * 400)


def test_a_lexicon_word_is_found_inside_japanese_text():
    lexicon = {"市場": "いちば", "cat": "kat"}
    guide = dialects.lexicon_guide_for_text(JAPANESE + " concatenate", lexicon)
    assert "いちば" in guide
    assert "kat" not in guide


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
