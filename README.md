# tts

`tts` speaks arbitrary text. It prepares the text, synthesizes it with Kokoro,
plays it, and retains the whole run — and it is built so the first words are
audible in under a second rather than after the document has finished
processing.

```sh
# Speak an argument, a file, or a pipe.
tts speak "The harbour was still."
tts speak -e "Nothing worth keeping."
tts speak -i chapter.txt
pandoc -t plain paper.md | tts speak

# Repair transcription damage first, with a model.
tts speak --prep groq -i scan.txt

# Report where the time went.
tts speak --json -i chapter.txt

# Hear the last run again, instantly.
tts replay

# Check the configuration and the resident synthesizer.
tts doctor
tts daemon status
```

## Why it is fast

Three things dominate the wait between asking for speech and hearing it, and
each is removed rather than reduced.

**The synthesis process starts in about a second, and then stays.** Kokoro
runs on onnxruntime from an ONNX export of the model, without torch or
transformers, whose imports alone would cost four seconds. A resident daemon
loads the model and the pronunciation dictionaries side by side, answers every
utterance after that in the time synthesis actually takes, and exits after
`daemon.idle_timeout` of silence (two minutes), handing its memory back. The
next utterance pays the one-second start again. A daemon that fails to load
reports why to the utterance that asked and exits, so the next one starts a
fresh process rather than meeting the same failure. Where no daemon can run,
synthesis falls back to a one-shot process and pays it inline; the stages above
it consume audio identically either way.

**Preparation and speech overlap.** Text is split into ordered chunks. Each is
prepared as its turn comes, and audio for a chunk is synthesized and played
while later chunks are still with the model. The listener waits for the first
chunk, never for the document. `prep.first_chunk_chars` deliberately makes that
opening chunk small; `prep.chunk_chars` makes the rest large, because once
playback is running the pipeline is far ahead of the ear.

**Playback begins before synthesis ends.** Audio streams frame by frame to the
player as it is produced. Synthesis runs several times faster than real time, so
speech never starves once it has started.

Measured on one machine, for a 1,300-word document producing about seven minutes
of audio:

| | time to first audio |
| --- | --- |
| deterministic preparation, warm daemon | 0.50 s |
| model preparation, warm daemon | 0.99 s |
| daemon not running | 2.0 s |
| one short sentence, warm daemon | 0.40 s |

## Preparation

Preparation is optional and off by default: the deterministic pass removes
visual line wraps, keeps blank-line paragraph breaks, and changes nothing else.

`--prep` turns on a model that may repair unambiguous transcription damage — the
standalone `|` that should be `I`, an `0` that should be an `O` — while
preserving names, numbers, punctuation, and archaic or nonstandard spellings.
Every result is measured against the deterministic text and discarded when it
drifts further than `prep.max_edit_ratio`, so a model that starts paraphrasing
degrades to exact text rather than to fiction. That guard is proportional, which
means a short chunk tolerates proportionally less repair than a long one.

Backends are `groq`, `gemini`, `luna`, `pi`, and `antigravity`. The default
API pair is `groq` running `openai/gpt-oss-20b` with `gemini` running
`gemini-3.5-flash-lite` behind it. Groq is the fastest and cheapest measured
option but its on-demand tier caps tokens per minute, so a long document can
exhaust it partway; when a chunk fails, that chunk alone goes to the fallback
and the run continues. Failures are recorded per chunk in the manifest.

`tts speak --prep pi -i scan.txt` asks Pi for the same conservative text-preparation
capability. Pi chooses the model from its own configuration unless `prep.model`
or `--prep-model` overrides it. The CLI receives each chunk on stdin and returns
plain text on stdout. It uses a small replacement system prompt, thinking off,
and no tools, context files, skills, extensions, MCP, prompt templates, or saved
session.

`tts speak --prep antigravity -i scan.txt` invokes the official `agy` CLI
directly in headless `stream-json` mode, defaulting to `gemini-4-neon-low`
unless `prep.model` or `--prep-model` overrides it. Each chunk runs in an empty
temporary working directory with slash commands disabled, strict session-only
tool permissions, outer Antigravity session variables scrubbed, and best-effort
cleanup of its ephemeral conversation afterwards.

The per-chunk timeout terminates any harness CLI and its child processes.
The edit-ratio guard, fallback, chunk ordering, and manifest reporting apply to
every provider. `tts doctor` checks each harness CLI's presence without calling
a model.

Empty `prep.model` and `prep.fallback_model` use each provider's defaults:
`openai/gpt-oss-20b` for `groq`, `gemini-3.5-flash-lite` for `gemini`,
`gpt-6-luna` for `luna`, `gemini-4-neon-low` for `antigravity`, and Pi's own
configured default for `pi`. To keep a harness failure local, set
`prep.fallback_backend = "none"`.

Keys come from `~/.authinfo`, as GNU auth-source resolves them:

```text
machine api.groq.com login apikey password ...
machine generativelanguage.googleapis.com login apikey password ...
```

## Runs

Unless the run is ephemeral, every run keeps a directory under
`${XDG_DATA_HOME:-~/.local/share}/tts/runs/` holding the exact `source.txt`, the
`speech.txt` that was actually spoken, the audio, and a `manifest.json`. The
audio is Opus at `artifacts.opus_bitrate` (24 kbps), encoded from the stream as
it is spoken: about 10 MB an hour, where WAV would take 165 MB. `speech.txt`
grows chunk by chunk, so a run cut off midway still says what it was speaking.
`latest` points at the most recent run.

The manifest names the run by its opening words and records what produced the
audio (engine, pinned model revision, voice, language and rate), the audio
format, per-chunk preparation outcomes, timings, and how the run ended:
`complete`; `stopped` when the listener closed the player, which also stops
synthesis; `interrupted` by Ctrl-C, a closed terminal or a kill; or `failed`,
with the error. A run whose process vanished without saying any of these lists
as `abandoned`.

```sh
tts runs                     # id, state, length and opening words, oldest first
tts replay                   # play the latest run again; no synthesis involved
tts replay 69fbca --speed 2  # any run, by either end of its id
tts runs compact             # re-encode runs kept as WAV into Opus
```

`--ephemeral` (`-e`) keeps none of it — no directory, no source, no speech, no
audio, no manifest — for the throwaway line that is not worth a record.
`artifacts.retain = false` makes that the standing behaviour.

## Playback

Two rates exist, and they are not interchangeable. `speech.speed` is the
listening pace: the player time-stretches with pitch correction, so words are
pronounced exactly as they were generated and the retained audio keeps its
natural length. `speech.gen_speed` is Kokoro's own rate, which changes how words
are pronounced and bakes that into the recording — it is there for a voice that
needs correcting, not for listening faster. Options follow the same split:
`--player-speed` and `--gen-speed`, with `--speed` a spelling of the first.

Speech plays in an mpv window: cover art held for the whole utterance, mpv's
on-screen controller for pause and volume, and a permanent elapsed-time readout.
A raw PCM stream carries no video of its own, so the image is attached as an
external track — without it the window would be a black rectangle.
`speech.cover` names that image; unset, it is the artwork shipped with the
package. A caller that speaks in the background passes `--no-window`.

```sh
tts speak --player-speed 2 -i chapter.txt
tts speak --no-window "Speak without taking the screen."
tts speak --cover ~/pictures/sleeve.png -i chapter.txt
```

`speech.player` replaces the whole command when mpv is not wanted, and then owns
every option itself: the player is handed unframed 24 kHz mono `s16le` on its
standard input.

## Commands

`tts --help` is the reference. Every command and every option is listed there
beside the value the layers below the command line currently resolve it to, so
the listing describes the command as it is about to behave rather than as it was
first written. This document explains why the options are there; the listing
says what they are.

## Configuration

Settings resolve in one order, each layer overriding the one before it:

1. the built-in defaults
2. the configuration file — `${XDG_CONFIG_HOME:-~/.config}/tts/config.toml`, or
   whatever `$TTS_CONFIG` or `--config` names
3. the environment, one variable per setting, named `TTS_<SECTION>_<KEY>`:
   `TTS_SPEECH_SPEED=1.4`, `TTS_SPEECH_WINDOW=1`, `TTS_DAEMON_ENABLED=0`
4. command-line options

The file holds how you usually listen, the environment bends a shell session,
and a flag bends one run. Every setting is reachable from every layer, and a
value that cannot take the type its setting expects is reported by name rather
than quietly ignored.

```toml
[prep]
backend = "groq"
model = "openai/gpt-oss-20b"
fallback_backend = "gemini"
fallback_model = "gemini-3.5-flash-lite"
first_chunk_chars = 600
chunk_chars = 2400

[speech]
gen_voice = "af_heart"
gen_speed = 1.0
speed = 2.0
window = true
cover = ""

[daemon]
idle_timeout = 120.0

[artifacts]
audio_format = "opus"
opus_bitrate = 24
```

## Dependencies

`tts` itself has no Python dependencies. It needs, from the system:

- the synthesis environment, which `make synth` builds: a pinned Python 3.12
  environment with onnxruntime and misaki under
  `${XDG_DATA_HOME:-~/.local/share}/tts/synth`, and the Kokoro model fetched into
  `${XDG_CACHE_HOME:-~/.cache}/tts`. `TTS_SYNTH_PYTHON` or `daemon.python` names
  another interpreter instead.
- `mpv` for playback
- `ffmpeg` with `libopus` for Opus audio; without it the audio is kept as WAV
- `codex`, only for the `luna` preparation backend
- `pi`, only for the `pi` preparation backend
- `agy`, only for the `antigravity` preparation backend

```sh
make install     # install the tts command from this checkout
make reinstall   # replace its environment without upgrading dependencies
make update      # replace its environment and upgrade dependencies
make synth       # build the synthesis environment and fetch the model
make uninstall   # stop the daemon and remove it again
make test        # run the test suite
```

`make install` tracks this checkout as the command's source, so edits here take
effect without reinstalling, including after a source pull. `make reinstall`
replaces an existing editable installation without requesting dependency upgrades.
`make update` refreshes the editable tool environment with `uv tool install
--editable --force --upgrade .`, retaining this checkout as its source. Run
`tts doctor` and `tts daemon status` afterward to inspect the installed command.
Each of the three install routes builds the synthesis environment first.
Removing the command removes that environment too, and leaves configuration,
retained runs and the cached model alone — those are `~/.config/tts/`,
`${XDG_DATA_HOME:-~/.local/share}/tts/` and `${XDG_CACHE_HOME:-~/.cache}/tts/`
to delete by hand.
