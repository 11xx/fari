"""Tests for deterministic, collision-free per-run speaker casting."""

from __future__ import annotations

from fari import casting, catalog, script


def test_casting_deterministic_collision_free_and_honors_narrator():
    spec = catalog.load_catalog()["gemini:gemini-3.8-flash-lite-tts"]
    speakers = ["narrator", "Mara", "Torin", "Cael", "Iona", "Bram"]

    def run_once():
        brief = script.DocumentBrief()
        caster = casting.RunCaster(
            family="gemini",
            narrator_voice="Kore",
            roster=spec.voices,
            spec=spec,
        )
        assigned = {}
        for name in speakers:
            assigned[name] = caster.assign(name, is_narrator=(name == "narrator"), brief=brief)
        return assigned, brief

    first, brief1 = run_once()
    second, _ = run_once()
    assert first == second
    assert first["narrator"] == "Kore"
    # Every speaker receives a distinct voice, none colliding with narrator.
    assert len(set(first.values())) == len(speakers)
    # Brief records assignments under cast[].voices["gemini"].
    by_name = {m.name: m for m in brief1.cast}
    for name in speakers:
        assert by_name[name].voices["gemini"] == first[name]


def test_casting_honors_pins_and_voice_hints():
    spec = catalog.load_catalog()["gemini:gemini-3.8-flash-lite-tts"]
    pins = {
        "Dr. Elena Vance": {"voices": {"gemini": "Sulafat"}},
    }
    caster = casting.RunCaster(
        family="gemini",
        narrator_voice="Kore",
        roster=spec.voices,
        pins=pins,
        spec=spec,
    )
    assert caster.assign("Dr. Elena Vance", voice_hint="male, gravelly") == "Sulafat"
    # Repeated speaker keeps the same voice even if later called with different casing.
    assert caster.assign("dr. elena vance") == "Sulafat"

    # Voice hint picks matching gender and trait from unused voices.
    gravelly_voice = caster.assign("Torin", voice_hint="male, gravelly")
    assert gravelly_voice == "Algenib"

    gentle_female = caster.assign("Iona", voice_hint="female, gentle")
    info = casting.describe_voice("gemini", gentle_female)
    assert info.gender == "female"
    assert gentle_female not in {"Kore", "Sulafat", "Algenib"}


def test_kokoro_casting_matches_narrator_language_and_excludes_uninstalled(tmp_path):
    kokoro_root = tmp_path / "kokoro"
    voices_dir = kokoro_root / "voices"
    voices_dir.mkdir(parents=True)
    # The Mandarin voice has a file but no pronunciation in the synthesizer.
    installed_set = ["af_heart", "am_adam", "bf_emma", "ff_siwis"]
    for vid in [*installed_set, "zf_xiaoni"]:
        (voices_dir / f"{vid}.bin").write_bytes(b"\x00" * 16)

    spec = catalog.load_catalog()["local:kokoro"]
    roster = casting.available_roster(spec, kokoro_model_root=kokoro_root)
    assert roster == installed_set

    # American narrator: prefers American installed voice (am_adam) over British/Mandarin.
    caster = casting.RunCaster(
        family="kokoro",
        narrator_voice="af_heart",
        narrator_lang="a",
        roster=roster,
        pins={
            # Uninstalled pin is ignored so synthd never fails on missing .bin.
            "Ghost": {"voices": {"kokoro": "bm_george"}},
        },
        spec=spec,
    )
    assert caster.assign("narrator", is_narrator=True) == "af_heart"
    v_male = caster.assign("Torin", voice_hint="male, steady")
    assert v_male == "am_adam"
    # Next speaker falls back to British English before Mandarin.
    v_second = caster.assign("Mara", voice_hint="female, warm")
    assert v_second == "bf_emma"
    # Uninstalled pin falls back to remaining installed voice, never bm_george.
    v_ghost = caster.assign("Ghost")
    assert v_ghost in installed_set
    assert v_ghost != "bm_george"
