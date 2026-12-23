import argparse
import copy
import io
import sys

import pytest

from fari import cli, config, prep, protocol


def parse(*argv):
    parser = cli.build_parser(config.default_path())
    return parser.parse_args(argv)


def test_speak_takes_words_from_the_command_line():
    args = parse("speak", "hello", "there")
    assert args.words == ["hello", "there"]
    assert args.handler is cli.speak


def test_unset_options_leave_the_configuration_alone():
    configured = copy.deepcopy(config.DEFAULTS)
    cli.apply_overrides(configured, parse("speak", "hi"))
    assert configured == config.DEFAULTS


def test_options_override_the_configuration():
    configured = copy.deepcopy(config.DEFAULTS)
    cli.apply_overrides(
        configured,
        parse("speak", "--prep", "gemini", "--gen-voice", "am_adam", "--speed", "1.4", "hi"),
    )
    assert configured["prep"]["backend"] == "gemini"
    assert configured["speech"]["gen_voice"] == "am_adam"
    assert configured["speech"]["speed"] == 1.4


def test_the_switches_that_only_ever_turn_things_off():
    configured = copy.deepcopy(config.DEFAULTS)
    cli.apply_overrides(
        configured,
        parse("speak", "--no-play", "--keep", "nothing", "--no-daemon", "--detach", "hi"),
    )
    assert configured["speech"]["play"] is False
    assert configured["speech"]["wait"] is False
    assert configured["library"]["keep"] == "nothing"
    assert configured["daemon"]["enabled"] is False


def test_keep_levels_and_removed_flags():
    for level in ("everything", "text", "nothing"):
        configured = copy.deepcopy(config.DEFAULTS)
        cli.apply_overrides(configured, parse("speak", "--keep", level, "hi"))
        assert configured["library"]["keep"] == level
    for removed in ("--ephemeral", "-e", "--no-retain"):
        with pytest.raises(SystemExit):
            parse("speak", removed, "hi")
    with pytest.raises(SystemExit):
        parse("runs")


def test_no_unwrap_is_distinguishable_from_unset():
    configured = copy.deepcopy(config.DEFAULTS)
    cli.apply_overrides(configured, parse("speak", "--no-unwrap", "hi"))
    assert configured["prep"]["unwrap"] is False


def test_every_subcommand_tolerates_the_shared_override_pass():
    for argv in ((), ("gui",), ("doctor",), ("status",), ("start",), ("stop",), ("settings",)):
        configured = copy.deepcopy(config.DEFAULTS)
        cli.apply_overrides(configured, parse(*argv))
        assert configured == config.DEFAULTS


def test_gui_subcommand_dispatches_identically_to_bare_fari(tmp_path, monkeypatch):
    listing = cli.build_parser(config.default_path()).format_help()
    assert "gui" in listing
    assert "fari gui" in listing

    bare_args = parse()
    gui_args = parse("gui")
    assert gui_args.command == "gui"
    assert gui_args.handler is cli.show_cmd
    assert gui_args.handler is bare_args.handler

    calls: list[tuple[str, dict]] = []
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-test")
    monkeypatch.setenv("FARI_CONFIG", str(tmp_path / "absent.toml"))
    monkeypatch.setattr(cli.signal, "signal", lambda *a: None)
    monkeypatch.setattr(
        cli.playback_mod,
        "refresh_ui_snapshot",
        lambda *a, **k: pytest.fail("gui must not pre-refresh snapshot outside launch_ui"),
    )
    monkeypatch.setattr(
        cli.playback_mod,
        "launch_ui",
        lambda mode, cfg, **k: calls.append((mode, copy.deepcopy(cfg))) or {"ok": True},
    )

    for argv in (["fari"], ["fari", "gui"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as ended:
            cli.main()
        assert ended.value.code == 0

    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert calls[0][0] == "open"


def test_an_unknown_configuration_section_is_reported(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[nonsense]\nkey = 1\n")
    with pytest.raises(ValueError, match="unknown configuration section: nonsense"):
        config.load(path)


def test_an_unknown_key_is_reported(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[prep]\nbackend = 'groq'\nnonsense = 1\n")
    with pytest.raises(ValueError, match="unknown prep configuration: nonsense"):
        config.load(path)


def test_a_configuration_file_overlays_the_defaults(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[prep]\nbackend = 'groq'\n")
    configured, selected = config.load(path)
    assert selected == path
    assert configured["prep"]["backend"] == "groq"
    assert configured["prep"]["model"] == config.DEFAULTS["prep"]["model"]


def test_prep_models_are_optional_provider_overrides():
    assert config.DEFAULTS["prep"]["enabled"] is False
    assert config.DEFAULTS["prep"]["backend"] == "openrouter"
    assert config.DEFAULTS["prep"]["model"] == ""
    assert "fallback_backend" not in config.DEFAULTS["prep"]
    assert "fallback_model" not in config.DEFAULTS["prep"]
    assert "max_edit_ratio" not in config.DEFAULTS["prep"]


def test_removed_prep_keys_are_rejected_in_config(tmp_path):
    for key, val in (
        ("fallback_backend", "'gemini'"),
        ("fallback_model", "'gemini-3.5-flash-lite'"),
        ("max_edit_ratio", "0.02"),
    ):
        path = tmp_path / f"{key}.toml"
        path.write_text(f"[prep]\n{key} = {val}\n")
        with pytest.raises(ValueError, match=f"unknown prep configuration: {key}"):
            config.load(path)


def test_prep_enabled_and_backend_split_and_cli_forms(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        "[prep]\nenabled = false\nbackend = 'antigravity'\nmodel = 'gemini-helium'\n"
    )
    base, _ = config.load(path, {})
    assert base["prep"]["enabled"] is False
    assert base["prep"]["backend"] == "antigravity"
    assert base["prep"]["model"] == "gemini-helium"

    # Bare --prep enables the configured backend without swallowing positional words.
    c1 = copy.deepcopy(base)
    a1 = parse("speak", "--prep", "The", "harbour", "was", "still.")
    cli.apply_overrides(c1, a1)
    assert a1.words == ["The", "harbour", "was", "still."]
    assert c1["prep"]["enabled"] is True
    assert c1["prep"]["backend"] == "antigravity"
    assert c1["prep"]["model"] == "gemini-helium"

    # --no-prep disables prep even when enabled=true in config.
    c2 = copy.deepcopy(base)
    c2["prep"]["enabled"] = True
    cli.apply_overrides(c2, parse("speak", "--no-prep", "hi"))
    assert c2["prep"]["enabled"] is False
    assert c2["prep"]["backend"] == "antigravity"

    # --prep-backend selects a new backend, enables prep, and clears another backend's model.
    c3 = copy.deepcopy(base)
    cli.apply_overrides(c3, parse("speak", "--prep-backend", "groq", "hi"))
    assert c3["prep"]["enabled"] is True
    assert c3["prep"]["backend"] == "groq"
    assert c3["prep"]["model"] == ""

    # --prep-backend with explicit --no-prep keeps prep disabled.
    c4 = copy.deepcopy(base)
    cli.apply_overrides(c4, parse("speak", "--prep-backend", "groq", "--no-prep", "hi"))
    assert c4["prep"]["enabled"] is False
    assert c4["prep"]["backend"] == "groq"

    # Legacy --prep BACKEND and --prep none (used by scripts and fari-ui) keep working.
    c5 = copy.deepcopy(base)
    cli.apply_overrides(
        c5,
        parse(
            "speak", "--source", "compose", "--window", "--detach",
            "--prep", "none", "--route", "local:kokoro",
        ),
    )
    assert c5["prep"]["enabled"] is False

    c6 = copy.deepcopy(base)
    cli.apply_overrides(c6, parse("speak", "--prep", "gemini", "hello"))
    assert c6["prep"]["enabled"] is True
    assert c6["prep"]["backend"] == "gemini"
    assert c6["prep"]["model"] == ""


def test_speech_voices_table_loads_from_toml(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        '[speech]\ngen_voice = "bf_emma"\n'
        '[speech.voices]\n"openai:gpt-4o-mini-tts" = "sage"\n'
    )
    configured, _ = config.load(path, {})
    assert configured["speech"]["gen_voice"] == "bf_emma"
    assert configured["speech"]["voices"] == {"openai:gpt-4o-mini-tts": "sage"}


def test_pi_can_be_selected_without_a_model_override(tmp_path):
    configured, _ = config.load(tmp_path / "absent.toml", {"FARI_PREP_BACKEND": "pi"})
    assert configured["prep"]["model"] == ""
    cli.apply_overrides(configured, parse("speak", "--prep", "pi", "hello"))
    assert configured["prep"]["backend"] == "pi"
    assert configured["prep"]["model"] == ""


def test_doctor_reports_pi_without_running_the_provider(tmp_path, monkeypatch, capsys):
    configured = copy.deepcopy(config.DEFAULTS)
    configured["prep"].update(enabled=True, backend="pi")
    configured["speech"]["play"] = False
    monkeypatch.setattr(cli.synth, "interpreter", lambda unused: tmp_path / "python")
    monkeypatch.setattr(cli.synth, "socket_path", lambda: tmp_path / "socket")
    monkeypatch.setattr(cli.runtime, "inspect", lambda python, speech: {})
    monkeypatch.setattr(prep.shutil, "which", lambda command: "/example/pi" if command == "pi" else None)
    monkeypatch.setattr(prep.subprocess, "Popen", lambda *a, **k: pytest.fail("doctor invoked a provider"))
    args = argparse.Namespace(config_path=tmp_path / "config.toml")
    assert cli.doctor(args, configured) == 0
    out = capsys.readouterr().out
    assert "ok       prep backend: pi" in out
    assert "prep fallback" not in out


def test_antigravity_can_be_selected_without_a_model_override(tmp_path):
    configured, _ = config.load(tmp_path / "absent.toml", {"FARI_PREP_BACKEND": "antigravity"})
    assert configured["prep"]["model"] == ""
    cli.apply_overrides(configured, parse("speak", "--prep", "antigravity", "hello"))
    assert configured["prep"]["enabled"] is True
    assert configured["prep"]["backend"] == "antigravity"
    assert configured["prep"]["model"] == ""


def test_agy_aliases_antigravity_on_the_command_line_and_in_doctor(tmp_path, monkeypatch, capsys):
    configured, _ = config.load(tmp_path / "absent.toml", {"FARI_PREP_BACKEND": "agy"})
    assert configured["prep"]["backend"] == "agy"
    cli.apply_overrides(configured, parse("speak", "--prep", "agy", "hello"))
    assert configured["prep"]["enabled"] is True
    assert configured["prep"]["backend"] == "antigravity"

    configured["prep"].update(enabled=True, backend="agy")
    configured["speech"]["play"] = False
    monkeypatch.setattr(cli.synth, "interpreter", lambda unused: tmp_path / "python")
    monkeypatch.setattr(cli.synth, "socket_path", lambda: tmp_path / "socket")
    monkeypatch.setattr(cli.runtime, "inspect", lambda python, speech: {})
    monkeypatch.setattr(prep.shutil, "which", lambda command: "/example/agy" if command == "agy" else None)
    monkeypatch.setattr(prep.subprocess, "Popen", lambda *a, **k: pytest.fail("doctor invoked a provider"))
    args = argparse.Namespace(config_path=tmp_path / "config.toml")
    assert cli.doctor(args, configured) == 0
    assert "ok       prep backend: antigravity" in capsys.readouterr().out


def test_doctor_reports_antigravity_without_running_the_provider(tmp_path, monkeypatch, capsys):
    configured = copy.deepcopy(config.DEFAULTS)
    configured["prep"].update(enabled=True, backend="antigravity")
    configured["speech"]["play"] = False
    monkeypatch.setattr(cli.synth, "interpreter", lambda unused: tmp_path / "python")
    monkeypatch.setattr(cli.synth, "socket_path", lambda: tmp_path / "socket")
    monkeypatch.setattr(cli.runtime, "inspect", lambda python, speech: {})
    monkeypatch.setattr(prep.shutil, "which", lambda command: "/example/agy" if command == "agy" else None)
    monkeypatch.setattr(prep.subprocess, "Popen", lambda *a, **k: pytest.fail("doctor invoked a provider"))
    args = argparse.Namespace(config_path=tmp_path / "config.toml")
    assert cli.doctor(args, configured) == 0
    assert "ok       prep backend: antigravity" in capsys.readouterr().out


def test_the_window_switch_is_distinguishable_from_unset():
    configured = copy.deepcopy(config.DEFAULTS)
    cli.apply_overrides(configured, parse("speak", "--window", "hi"))
    assert configured["speech"]["window"] is True
    configured = copy.deepcopy(config.DEFAULTS)
    cli.apply_overrides(configured, parse("speak", "--no-window", "hi"))
    assert configured["speech"]["window"] is False


def test_the_cover_option_names_the_image_the_window_shows():
    configured = copy.deepcopy(config.DEFAULTS)
    cli.apply_overrides(configured, parse("speak", "--cover", "/art/sleeve.png", "hi"))
    assert configured["speech"]["cover"] == "/art/sleeve.png"


def test_the_environment_overrides_the_configuration_file(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[speech]\nspeed = 1.5\ngen_voice = 'am_adam'\n")
    configured, _ = config.load(path, {"FARI_SPEECH_SPEED": "2"})
    assert configured["speech"]["speed"] == 2.0
    assert configured["speech"]["gen_voice"] == "am_adam"


def test_command_line_options_override_the_environment(tmp_path):
    configured, _ = config.load(tmp_path / "absent.toml", {"FARI_SPEECH_SPEED": "2"})
    cli.apply_overrides(configured, parse("speak", "--speed", "1.25", "hi"))
    assert configured["speech"]["speed"] == 1.25


def test_the_environment_selects_the_configuration_file(tmp_path):
    path = tmp_path / "elsewhere.toml"
    path.write_text("[speech]\nspeed = 3.0\n")
    configured, selected = config.load(None, {"FARI_CONFIG": str(path)})
    assert selected == path
    assert configured["speech"]["speed"] == 3.0


def test_environment_values_take_the_type_of_the_setting():
    configured, _ = config.load(
        None,
        {
            "FARI_CONFIG": "/absent.toml",
            "FARI_SPEECH_WINDOW": "yes",
            "FARI_DAEMON_ENABLED": "0",
            "FARI_PREP_CHUNK_CHARS": "900",
            "FARI_LIBRARY_OPUS_BITRATE": "64",
        },
    )
    assert configured["speech"]["window"] is True
    assert configured["daemon"]["enabled"] is False
    assert configured["prep"]["chunk_chars"] == 900
    assert configured["library"]["opus_bitrate"] == 64


def test_a_setting_that_cannot_take_the_value_is_reported():
    with pytest.raises(ValueError, match="speech.window must be true or false"):
        config.load(None, {"FARI_CONFIG": "/absent.toml", "FARI_SPEECH_WINDOW": "sometimes"})
    with pytest.raises(ValueError, match="speech.speed must be a number"):
        config.load(None, {"FARI_CONFIG": "/absent.toml", "FARI_SPEECH_SPEED": "fast"})


def test_a_mistyped_configuration_file_value_is_reported(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[speech]\nspeed = 'quick'\n")
    with pytest.raises(ValueError, match="speech.speed must be a number"):
        config.load(path, {})


def speak_options(configured):
    parser = argparse.ArgumentParser(prog="fari speak", formatter_class=cli.Help)
    cli.add_speech_options(parser, configured)
    return parser


def test_every_option_documents_itself():
    """The listing is the reference for the command, so nothing may be silent."""
    parser = speak_options(copy.deepcopy(config.DEFAULTS))
    silent = [
        action.option_strings[0]
        for action in parser._actions
        if action.option_strings and not action.help
    ]
    assert silent == []


def test_the_listing_shows_what_each_setting_resolves_to():
    configured = copy.deepcopy(config.DEFAULTS)
    configured["speech"]["speed"] = 2.0
    configured["speech"]["window"] = True
    configured["speech"]["cover"] = "/art/sleeve.png"
    configured["prep"]["backend"] = "groq"
    listing = speak_options(configured).format_help()
    assert "[2.0]" in listing
    assert "[/art/sleeve.png]" in listing
    assert "[groq]" in listing
    # A switch names the state it turns off rather than reading as a value.
    assert "[playing now: true]" in listing


def test_an_unset_text_setting_is_named_rather_than_shown_blank():
    configured = copy.deepcopy(config.DEFAULTS)
    listing = speak_options(configured).format_help()
    assert "[unset]" in listing


def test_the_listing_says_where_settings_come_from(tmp_path):
    epilog = cli._epilog(tmp_path / "config.toml")
    assert str(tmp_path / "config.toml") in epilog
    assert "FARI_<SECTION>_<KEY>" in epilog


def test_the_parser_falls_back_to_the_defaults_when_given_no_configuration():
    listing = cli.build_parser(config.default_path()).format_help()
    assert "Prepare arbitrary text" in listing


def test_the_two_rates_are_separate_knobs():
    """Kokoro's rate changes pronunciation; the player's only changes pace."""
    configured = copy.deepcopy(config.DEFAULTS)
    cli.apply_overrides(
        configured, parse("speak", "--player-speed", "2.0", "--gen-speed", "1.1", "hi")
    )
    assert configured["speech"]["speed"] == 2.0
    assert configured["speech"]["gen_speed"] == 1.1


def test_the_older_spellings_still_reach_their_settings():
    configured = copy.deepcopy(config.DEFAULTS)
    cli.apply_overrides(
        configured,
        parse("speak", "--speed", "1.5", "--voice", "am_adam", "--lang", "b", "hi"),
    )
    assert configured["speech"]["speed"] == 1.5
    assert configured["speech"]["gen_voice"] == "am_adam"
    assert configured["speech"]["gen_lang"] == "b"


class RecordingPlayer:
    def __init__(self, **options):
        self.received = b""
        self.stopped = False
        self.waited = False

    def write(self, chunk):
        self.received += chunk

    def close(self):
        pass

    def wait(self):
        self.waited = True


def test_replay_plays_the_retained_audio_without_synthesis(tmp_path, monkeypatch):
    import wave

    from fari import library

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    reading = library.create_reading(
        library.default_root(), kind="speak", source="text", title_text="Kept.", source_text="Kept."
    )
    take = library.create_take(
        reading,
        script_id=None,
        keep="everything",
        settings={},
        synthesizer={"route": "local:kokoro"},
        audio_meta={"format": "wav"},
        source="text",
        title_text="Kept.",
    )
    with wave.open(str(take.artifact("audio", "audio.wav")), "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(24_000)
        recording.writeframes(b"\x01\x02" * 1000)
    players = []
    monkeypatch.setattr(cli.audio, "Player", lambda **o: players.append(RecordingPlayer()) or players[-1])
    monkeypatch.setattr(cli.synth, "build", lambda *a: pytest.fail("replay must not synthesize"))
    configured = copy.deepcopy(config.DEFAULTS)
    configured["speech"]["window"] = False
    args = parse("replay")
    cli.apply_overrides(configured, args)
    assert args.handler(args, configured) == 0
    assert players[0].received == b"\x01\x02" * 1000
    assert players[0].waited


def test_a_termination_signal_reads_as_an_interruption():
    with pytest.raises(KeyboardInterrupt):
        cli.interrupt(15, None)


def test_a_synthesis_failure_is_one_line_naming_it(tmp_path, monkeypatch, capsys):
    """What the synthesizer reported, not a traceback through the client."""
    reply = protocol.LENGTH.pack(0) + b'{"ok": false, "error": "ImportError: import numpy failed"}\n'

    def speak(*args, **kwargs):
        list(protocol.read_frames(io.BytesIO(reply)))

    monkeypatch.setattr(cli.pipeline, "speak", speak)
    monkeypatch.setattr(cli.signal, "signal", lambda *args: None)
    monkeypatch.setenv("FARI_CONFIG", str(tmp_path / "absent.toml"))
    monkeypatch.setattr(sys, "argv", ["fari", "speak", "hi"])
    with pytest.raises(SystemExit) as ended:
        cli.main()
    assert ended.value.code == 4
    assert capsys.readouterr().err == "fari: synthesis failed: ImportError: import numpy failed\n"


def test_readings_lists_one_line_per_reading(tmp_path, monkeypatch, capsys):
    from fari import library

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    reading = library.create_reading(
        library.default_root(),
        kind="speak",
        source="text",
        title_text="The harbour was still.",
        source_text="The harbour was still.",
    )
    take = library.create_take(
        reading,
        script_id=None,
        keep="everything",
        settings={},
        synthesizer={"route": "local:kokoro"},
        audio_meta={"format": "opus", "bitrate": 24},
        source="text",
        title_text="The harbour was still.",
    )
    take.phase("complete", audio_seconds=75.2)
    args = parse("readings")
    assert args.handler(args, copy.deepcopy(config.DEFAULTS)) == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith(reading.id)
    assert "complete" in line and "1:15" in line and line.endswith("The harbour was still.")
