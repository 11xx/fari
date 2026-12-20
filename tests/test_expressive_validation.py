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
