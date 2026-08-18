import copy

import pytest

from tts import cli, config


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
        parse("speak", "--prep", "gemini", "--voice", "am_adam", "--speed", "1.4", "hi"),
    )
    assert configured["prep"]["backend"] == "gemini"
    assert configured["speech"]["voice"] == "am_adam"
    assert configured["speech"]["speed"] == 1.4


def test_the_switches_that_only_ever_turn_things_off():
    configured = copy.deepcopy(config.DEFAULTS)
    cli.apply_overrides(
        configured,
        parse("speak", "--no-play", "--no-retain", "--no-daemon", "--detach", "hi"),
    )
    assert configured["speech"]["play"] is False
    assert configured["speech"]["wait"] is False
    assert configured["artifacts"]["retain"] is False
    assert configured["daemon"]["enabled"] is False


def test_no_unwrap_is_distinguishable_from_unset():
    configured = copy.deepcopy(config.DEFAULTS)
    cli.apply_overrides(configured, parse("speak", "--no-unwrap", "hi"))
    assert configured["prep"]["unwrap"] is False


def test_every_subcommand_tolerates_the_shared_override_pass():
    for argv in (("doctor",), ("daemon", "status")):
        configured = copy.deepcopy(config.DEFAULTS)
        cli.apply_overrides(configured, parse(*argv))
        assert configured == config.DEFAULTS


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


def test_the_default_prep_model_is_the_fast_cheap_one():
    """The default exists to be much faster than a coding model at this job."""
    assert config.DEFAULTS["prep"]["model"] == "openai/gpt-oss-20b"
    assert config.DEFAULTS["prep"]["fallback_backend"] == "gemini"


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
    path.write_text("[speech]\nspeed = 1.5\nvoice = 'am_adam'\n")
    configured, _ = config.load(path, {"TTS_SPEECH_SPEED": "2"})
    assert configured["speech"]["speed"] == 2.0
    assert configured["speech"]["voice"] == "am_adam"


def test_command_line_options_override_the_environment(tmp_path):
    configured, _ = config.load(tmp_path / "absent.toml", {"TTS_SPEECH_SPEED": "2"})
    cli.apply_overrides(configured, parse("speak", "--speed", "1.25", "hi"))
    assert configured["speech"]["speed"] == 1.25


def test_the_environment_selects_the_configuration_file(tmp_path):
    path = tmp_path / "elsewhere.toml"
    path.write_text("[speech]\nspeed = 3.0\n")
    configured, selected = config.load(None, {"TTS_CONFIG": str(path)})
    assert selected == path
    assert configured["speech"]["speed"] == 3.0


def test_environment_values_take_the_type_of_the_setting():
    configured, _ = config.load(
        None,
        {
            "TTS_CONFIG": "/absent.toml",
            "TTS_SPEECH_WINDOW": "yes",
            "TTS_DAEMON_ENABLED": "0",
            "TTS_PREP_CHUNK_CHARS": "900",
            "TTS_ARTIFACTS_OPUS_BITRATE": "64",
        },
    )
    assert configured["speech"]["window"] is True
    assert configured["daemon"]["enabled"] is False
    assert configured["prep"]["chunk_chars"] == 900
    assert configured["artifacts"]["opus_bitrate"] == 64


def test_a_setting_that_cannot_take_the_value_is_reported():
    with pytest.raises(ValueError, match="speech.window must be true or false"):
        config.load(None, {"TTS_CONFIG": "/absent.toml", "TTS_SPEECH_WINDOW": "sometimes"})
    with pytest.raises(ValueError, match="speech.speed must be a number"):
        config.load(None, {"TTS_CONFIG": "/absent.toml", "TTS_SPEECH_SPEED": "fast"})


def test_a_mistyped_configuration_file_value_is_reported(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[speech]\nspeed = 'quick'\n")
    with pytest.raises(ValueError, match="speech.speed must be a number"):
        config.load(path, {})
