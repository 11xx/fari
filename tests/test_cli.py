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
