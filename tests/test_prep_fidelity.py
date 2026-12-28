"""Prepared chunks keep the source and leave narration to the narrator."""

import pytest

from fari import dialects, prep, script, validate

GEMINI = dialects.load_dialect("gemini")


def seg(speaker, words, delivery="", kind="", cues=()):
    kind = kind or ("prose" if speaker == "narrator" else "dialogue")
    return prep.PreparedSegment(speaker, delivery, kind, words, tuple(cues))


def check(source, segments, **options):
    out, notice = validate.validate_segments(
        source, segments, expression="directed", dialect=GEMINI, **options
    )
    return [(s.speaker, s.text) for s in out], notice, out


# Attribution


def test_dropped_attribution_returns_to_the_narrator_and_directions_survive():
    source = '"Hold the line," Tomas said. "They are close."\n\n"I know," murmured Elena.'
    spoken, notice, out = check(
        source,
        [seg("Tomas", "Hold the line. They are close.", "tense, low"), seg("Elena", "I know.", "tired, slow")],
    )
    assert notice is None
    assert spoken == [
        ("Tomas", "Hold the line."),
        ("narrator", "Tomas said."),
        ("Tomas", "They are close."),
        ("Elena", "I know."),
        ("narrator", "murmured Elena."),
    ]
    assert [s.delivery for s in out] == ["tense, low", "", "tense, low", "tired, slow", ""]


def test_dropped_attribution_is_noticed_inside_a_long_chunk():
    filler = " ".join(f"The tide turned again on day{n} of the watch." for n in range(60))
    source = f'{filler}\n\n"Go," Tomas said.\n\n{filler}'
    _, notice, out = check(
        source, [seg("narrator", filler), seg("Tomas", "Go."), seg("narrator", filler, "calm, even")]
    )
    assert notice is None
    assert "Tomas said." in " ".join(s.text for s in out if s.speaker == "narrator")
    assert out[-1].delivery == "calm, even"


@pytest.mark.parametrize(
    ("source", "words"),
    [
        ('"Go," said Elena. "Now."', '"Go," said Elena. "Now."'),
        ('"Go," she said. "Now."', '"Go," she said. "Now."'),
        ("“Go,” said Elena. “Now.”", "Go, said Elena. Now."),
        ("‘Go,’ said Elena. ‘Now.’", "Go, said Elena. Now."),
    ],
)
def test_a_character_does_not_read_the_attribution(source, words):
    spoken, notice, _ = check(source, [seg("Elena", words, "urgent, clipped")])
    assert notice is None
    assert [speaker for speaker, _ in spoken] == ["Elena", "narrator", "Elena"]
    assert spoken[0][1].startswith("Go") and "said" in spoken[1][1]


def test_first_person_narrator_keeps_their_own_attribution():
    source = '"Go," I said. "Now."'
    segments = [seg("Elena", source, "urgent, clipped")]
    assert check(source, segments)[0] == [("Elena", source)]
    context = script.DocumentBrief(narrator="Elena")
    restored, notice, _ = check(source, [seg("Elena", "Go. Now.")], context=context)
    assert notice is None
    assert restored == [("Elena", "Go."), ("Elena", "I said."), ("Elena", "Now.")]


def test_quoted_words_inside_a_transcript_turn_stay_with_the_speaker():
    source = 'Maya: He said "hello" to me.\n\nDavid: She told me "no" twice.'
    segments = [seg("Maya", 'He said "hello" to me.'), seg("David", 'She told me "no" twice.')]
    spoken, notice, _ = check(source, segments)
    assert notice is None
    assert spoken == [(s.speaker, s.text) for s in segments]


def test_cues_follow_their_words_through_a_repair():
    source = '"Wait here," said Elena. "Did you hear that?"'
    words = "Wait here. Did you hear that?"
    cue = script.PointCue(at=words.index("hear that"), cue="gasp")
    _, _, out = check(source, [seg("Elena", words, "uneasy, slow", cues=[cue])])
    last = out[-1]
    assert last.text[last.cues[0].at :].startswith("hear that")
    assert not out[0].cues


def test_missing_dialogue_and_rewrites_still_read_the_source_plainly():
    source = '"We leave at dawn with everyone aboard," Tomas said.'
    for segments in (
        [seg("narrator", "Tomas said.")],
        [seg("Tomas", "They depart tomorrow, all of them together."), seg("narrator", "Tomas said.")],
    ):
        spoken, notice, _ = check(source, segments)
        assert notice == validate.VALIDATION_FALLBACK_NOTICE
        assert spoken == [("narrator", source)]


def test_reordered_attribution_is_not_repeated():
    source = '"Go," said Elena. "Now."'
    spoken, _, _ = check(source, [seg("narrator", "said Elena"), seg("Elena", "Go. Now.")])
    assert sum("said" in words for _, words in spoken) == 1


# Labels and names


def test_only_transcript_labels_may_disappear():
    kept, notice, _ = check("Warning: Be careful.", [seg("narrator", "Be careful.")])
    assert notice is None and kept == [("narrator", "Warning: Be careful.")]
    names = script.DocumentBrief(cast=[script.CastMember(name=n) for n in ("Maya", "David Morales")])
    turns, notice, _ = check(
        "David: Yes.\n\nMaya: Sure?", [seg("David Morales", "Yes."), seg("Maya", "Sure?")], context=names
    )
    assert notice is None and turns == [("David Morales", "Yes."), ("Maya", "Sure?")]


@pytest.mark.parametrize("speaker", ["David", "David Chen"])
def test_a_label_two_people_share_is_kept(speaker):
    cast = script.DocumentBrief(
        cast=[script.CastMember(name=n) for n in ("David Morales", "David Chen")]
    )
    spoken, notice, _ = check("David: Yes.", [seg(speaker, "Yes.")], brief=cast)
    assert notice is None
    assert spoken == [("narrator", "David:"), (speaker, "Yes.")]


def test_alternating_short_and_full_names_are_one_speaker():
    brief = script.DocumentBrief(cast=[script.CastMember("David"), script.CastMember("David Morales")])
    segments = [seg("David Morales", "Yes."), seg("David", "Sure.")]
    assert {s.speaker for s in validate.unify_short_names(segments, brief)} == {"David Morales"}
    assert [m.name for m in brief.cast] == ["David Morales"]
    # An established voice is not renamed, and a shared first name is nobody's.
    context = script.DocumentBrief(cast=[script.CastMember("David")])
    assert validate.unify_short_names(segments, context=context)[1].speaker == "David"
    shared = [*segments, seg("David Chen", "No.")]
    assert validate.unify_short_names(shared)[1].speaker == "David"


# Delivery


def test_quiet_scene_does_not_whisper_the_narration():
    source = 'The hall was dark. "Stay close," whispered Mara.'
    _, _, out = check(
        source,
        [
            seg("narrator", "The hall was dark.", "hushed, tense"),
            seg("Mara", "Stay close,", "whispered, tense"),
            seg("narrator", "whispered Mara.", "quietly"),
        ],
    )
    assert [s.delivery for s in out] == ["tense", "whispered, tense", ""]
