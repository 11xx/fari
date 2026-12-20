"""Tests for deterministic expressive validation, delivery linting, and cue whitelisting."""

from __future__ import annotations

import json

from fari import dialects, prep, script, validate


def test_content_accounting_allows_speaker_labels_quotes_and_tiny_repairs():
    baseline = 'Mara: "Hold the lantern higher."\nTorin: "| can barely see the pier."'
    segs = [
        prep.PreparedSegment("Mara", "steady, firm", "dialogue", "Hold the lantern higher."),
        prep.PreparedSegment("Torin", "uneasy", "dialogue", "I can barely see the pier."),
    ]
    out, notice = validate.validate_segments(
        baseline, segs, expression="directed", dialect=dialects.load_dialect("kokoro")
    )
    assert notice is None
    assert len(out) == 2
    assert out[0].speaker == "Mara"
    assert out[1].speaker == "Torin"


def test_content_accounting_falls_back_on_invented_or_dropped_words():
    baseline = "The harbour was still at first light and the fog clung low over the water."

    invented = [
        prep.PreparedSegment(
            "narrator",
            "calm",
            "prose",
            "The harbour was still at first light and the fog clung low over the water while seagulls cried overhead.",
        )
    ]
    out_inv, notice_inv = validate.validate_segments(
        baseline, invented, expression="directed", dialect=dialects.load_dialect("kokoro")
    )
    assert notice_inv == "Prep changed the wording, reading this part plainly"
    assert len(out_inv) == 1
    assert out_inv[0].speaker == "narrator"
    assert out_inv[0].delivery == ""
    assert out_inv[0].cues == ()
    assert out_inv[0].text == baseline

    dropped = [
        prep.PreparedSegment(
            "narrator",
            "calm",
            "prose",
            "The harbour was still and the fog clung low.",
        )
    ]
    out_drop, notice_drop = validate.validate_segments(
        baseline, dropped, expression="directed", dialect=dialects.load_dialect("kokoro")
    )
    assert notice_drop == "Prep changed the wording, reading this part plainly"
    assert len(out_drop) == 1
    assert out_drop[0].text == baseline


def test_delivery_linting_rules():
    assert validate.lint_delivery("uneasy, tense, speaking slowly") == "uneasy, tense, speaking slowly"
    assert validate.lint_delivery("whispered, shaken") == "whispered, shaken"
    assert validate.lint_delivery("one two three four five six") == "one two three four five six"
    # More than 6 words -> blanked.
    assert validate.lint_delivery("one two three four five six seven") == ""
    # Brackets, quotes, newlines -> blanked.
    assert validate.lint_delivery("[whispered]") == ""
    assert validate.lint_delivery("<softly>") == ""
    assert validate.lint_delivery('"quietly"') == ""
    assert validate.lint_delivery("quiet\ntense") == ""
    # Ordinary narration -> blanked.
    assert validate.lint_delivery("ordinary narration") == ""
    assert validate.lint_delivery("Neutral") == ""
    assert validate.lint_delivery("plain narration.") == ""
    # Speakers mode -> always blanked.
    assert validate.lint_delivery("tense, hushed", expression="speakers") == ""
    # Persona, voice-stability, and accent meta-instructions -> blanked.
    assert validate.lint_delivery("British accent, calm", dialect="gemini") == ""
    assert validate.lint_delivery("French accent", dialect="gemini") == ""
    assert validate.lint_delivery("deep male voice", dialect="gemini") == ""
    assert validate.lint_delivery("maintain consistent voice", dialect="gemini") == ""
    assert validate.lint_delivery("keep same voice", dialect="openai") == ""
    assert validate.lint_delivery("elderly man, raspy", dialect="gemini") == ""
    assert validate.lint_delivery("female narrator, warm", dialect="gemini") == ""
    assert validate.lint_delivery("speak like a pirate", dialect="gemini") == ""
    assert validate.lint_delivery("baritone, dramatic", dialect="gemini") == ""
    # ElevenLabs sound-effect words -> blanked.
    assert validate.lint_delivery("thunder and gunshot", dialect="elevenlabs") == ""
    # Valid singing/mood/pace directions pass across dialects.
    assert validate.lint_delivery("singing softly", dialect="gemini") == "singing softly"
    assert validate.lint_delivery("gradually calming", dialect="gemini") == "gradually calming"
    assert validate.lint_delivery("whispers, uneasy", dialect="elevenlabs") == "whispers, uneasy"


def test_escaping_and_lexicon_guide():
    # Literal brackets, angle generics, and pipes are neutralized before tag insertion.
    escaped = dialects.escape_inline_tags(
        'See Smith [1] and "teh [sic]". Use Vec<String>, <sigh>, |mm-hmm|, a | b, and x < y > z.'
    )
    for ch in "<>[]|":
        assert ch not in escaped
    assert "(1)" in escaped
    assert "(sic)" in escaped
    assert "Vec(String)" in escaped
    assert "(sigh)" in escaped
    assert "(mm-hmm)" in escaped
    assert "less than" in escaped
    assert "greater than" in escaped

    # Verified tags are inserted after escaping source text, preserving literal Segment.text.
    seg = script.Segment(
        id="seg-0001",
        render_key="k",
        text='The note [sic] uses Vec<T>. Wait. Did you hear |mm-hmm|?',
        speaker="Mara",
        style="whispers, uneasy",
        cues=(script.PointCue(at=33, cue="pause"), script.PointCue(at=56, cue="gasp")),
    )
    gm_rendered = dialects.render_segment_text(seg, dialects.load_dialect("gemini"), include_delivery=False)
    assert "(sic)" in gm_rendered
    assert "Vec(T)" in gm_rendered
    assert "(mm-hmm)" in gm_rendered
    assert "<short pause>" in gm_rendered
    assert "<gasp>" in gm_rendered
    assert "[sic]" not in gm_rendered
    assert "|mm-hmm|" not in gm_rendered

    el_rendered = dialects.render_segment_text(seg, dialects.load_dialect("elevenlabs"))
    assert el_rendered.startswith("[whispers, uneasy] ")
    assert "(sic)" in el_rendered
    assert "Vec(T)" in el_rendered
    assert "(mm-hmm)" in el_rendered
    assert "[pauses]" in el_rendered
    assert "[gasps]" in el_rendered

    oa_rendered = dialects.render_segment_text(seg, dialects.load_dialect("openai"))
    assert oa_rendered == seg.text

    # Lexicon guide includes only words present in the text (whole-word, case-insensitive).
    lex = {"Pneuma": "NOO-muh", "Xyris": "ZYE-riss", "Psyche": "SYE-kee"}
    assert (
        dialects.lexicon_guide_for_text("Pneuma's voice shook as Xyris stepped forward.", lex)
        == "Pronounce Pneuma as NOO-muh; Pronounce Xyris as ZYE-riss"
    )
    assert dialects.lexicon_guide_for_text("The pneumatic door hissed.", lex) == ""


def test_cue_whitelist_drops_disallowed_cues_per_dialect(monkeypatch):
    def fake_openrouter(text, model, timeout, **kwargs):
        return prep.PrepOutput(
            text=json.dumps(
                {
                    "brief": {"kind": "drama", "register": "tense", "cast": [], "lexicon": {}},
                    "segments": [
                        {
                            "speaker": "Mara",
                            "delivery": "quiet, shaken",
                            "kind": "dialogue",
                            "text": "Wait. Did you hear that?",
                            "cues": [
                                {"at": 5, "cue": "pause"},
                                {"at": 10, "cue": "sigh"},
                                {"at": 15, "cue": "gasp"},
                                {"at": 20, "cue": "applause"},
                            ],
                        }
                    ],
                }
            )
        )

    monkeypatch.setitem(prep.CORRECTORS, "openrouter", fake_openrouter)

    res_kokoro = prep.prepare(
        "Wait. Did you hear that?",
        "openrouter",
        "deepseek/deepseek-v4.1-flash-1214",
        expression="directed",
        dialect="kokoro",
    )
    assert res_kokoro.validation_notice is None
    assert res_kokoro.segments[0].cues == (script.PointCue(at=5, cue="pause"),)

    res_plain = prep.prepare(
        "Wait. Did you hear that?",
        "openrouter",
        "deepseek/deepseek-v4.1-flash-1214",
        expression="directed",
        dialect="plain",
    )
    assert res_plain.validation_notice is None
    assert res_plain.segments[0].cues == ()
