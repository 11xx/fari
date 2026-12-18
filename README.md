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

# Report where the time went, or audition only the first 30 seconds.
tts speak --json -i chapter.txt
tts speak --clip 30s -i chapter.txt

# Hear the last run again, instantly.
tts replay

# Check the configuration, usage receipts, and the resident synthesizer.
tts doctor
tts usage
tts daemon status
```

## Why it is fast

**The synthesizer stays warm between readings.** Kokoro runs on ONNX Runtime.
The client starts the daemon while preparing the first chunk. The daemon
loads the model and pronunciation dictionaries concurrently and releases
them after ten minutes of inactivity by default. Set `daemon.idle_timeout`
in seconds or use zero for a separate process per chunk. If the daemon
cannot start, the client reports the fallback and tries one-shot synthesis.
See [synthesis latency](docs/synthesis-latency.md) for measurements,
manual preloading and the offline benchmark.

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

Backends are `groq`, `gemini`, `luna`, `pi`, and `antigravity` (also aliased
as `agy`). The default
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

`tts speak --prep antigravity -i scan.txt` (or `--prep agy`) invokes the
official `agy` CLI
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
`speech.txt` that was actually spoken, `script.json`, `timeline.jsonl`, the
audio, and a `manifest.json`. The audio is Opus at `artifacts.opus_bitrate`
(24 kbps), encoded from the stream as it is spoken: about 10 MB an hour, where
WAV would take 165 MB. `speech.txt` grows chunk by chunk and `timeline.jsonl`
appends one entry per completed segment, so a run cut off midway still records
what was spoken. `latest` points at the most recent run.

Every run — including ephemeral and embedded runs — appends one content-free
usage receipt to `${XDG_DATA_HOME:-~/.local/share}/tts/usage.jsonl` (summarized
with `tts usage`). External embedders import from `tts.api`.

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
idle_timeout = 600.0

[artifacts]
audio_format = "opus"
opus_bitrate = 24

[routing]
zdr = true
training = "forbid"
max_cost_usd = 0.25

[setups.cloud-fast]
route = "openrouter:gemini-3.8-flash-lite-tts"
voice = "Kore"
style = "clear, steady narration"

[keys.gemini]
tier = "paid"
key_fingerprint = "sha256:..."
```

### Cloud synthesis, privacy policy, and cost ceilings

The built-in default route is `local:kokoro` and never sends text off the
machine. Optional cloud routes live in the bundled `catalog.toml` (with
optional user overrides in `${XDG_CONFIG_HOME:-~/.config}/tts/catalog.toml`
and saved favorites in `${XDG_CONFIG_HOME:-~/.config}/tts/favorites.toml`).

- `tts models` lists available routes ranked by standard rate (promotional
  rates apply only to estimates and ceilings through their listed cutoff date;
  expired promotions warn once without swapping route or voice).
- `tts voices --route ROUTE` prints known voices, provider voice-library links,
  and model pages (`--live` queries OpenRouter metadata).
- Cloud synthesis and off-machine preparation default to `routing.zdr = true`,
  requiring verified no-training and zero-retention claims. Stale pricing or
  privacy claims are refused. `--no-zdr` relaxes retention only; training
  routes require `--allow-training`. Subscription CLI preparation backends
  require `--allow-subscription-prep` under ZDR.
- Paid-tier key declarations in `[keys.<provider>]` bind to the active key's
  SHA-256 fingerprint (`tts doctor` reports mismatches and catalog staleness).
- Metered routes enforce a retry-inclusive pre-flight and between-chunk
  `--max-cost` ceiling, record every run in the standalone usage ledger
  (`tts usage`), stop immediately on HTTP 402 without retrying, and check
  synthesized audio duration plausibility.

## Dependencies

`tts` itself has no Python dependencies. It needs, from the system:

- the synthesis environment, which `make synth` builds: a pinned Python 3.12
  environment with ONNX Runtime, misaki and Kokoro assets under
  `${XDG_DATA_HOME:-~/.local/share}/tts/synth`. Setup uses Python 3.12 or
  newer, uv with pylock output and relocatable environments, and a Linux
  filesystem supporting atomic directory exchange. `TTS_SYNTH_PYTHON` or
  `daemon.python` selects another interpreter.
- `mpv` for playback
- `ffmpeg` with `libopus` for Opus audio; without it the audio is kept as WAV
- `codex`, only for the `luna` preparation backend
- `pi`, only for the `pi` preparation backend
- `agy`, only for the `antigravity` preparation backend

```sh
make install     # install the tts command from this checkout
make reinstall   # replace its environment without upgrading dependencies
make update      # replace its environment and upgrade dependencies
make synth       # stage, verify and activate the pinned synthesis environment
make synth-repair    # reinstall synthesis using only local artifacts
make synth-rollback  # load-check and restore the previous synthesis environment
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
Uninstall removes both synthesis environments and retains configuration, runs,
the setup archive and any legacy model cache.

### Private synthesis and recovery

Synthesis is local. Daemon and one-shot processes, including those started by
`tts-region` through `tts`, force `ORT_DISABLE_TELEMETRY=1` before ONNX Runtime
initializes. Runtime probes and setup enforce the same policy. Speech checks the
model, tokenizer and each requested voice against pinned SHA-256 digests before
loading them. A missing or corrupt asset fails locally. Text preparation is a
separate choice. Use `--prep none` for local preparation and `--no-retain` to
skip retaining the run.

Run `make synth` with network access to provision or update synthesis. The
installer selects compatible wheels from the locked requirements, verifies the
release archives, and installs from local files with hash checking enabled.
The source-only docopt build uses the pinned setuptools and packaging wheels.
Kokoro's model and all voice hashes come from the pinned revision's LFS metadata.
The tokenizer digest covers the regular Git blob's file contents. Setup verifies
cached copies and reuses matching files from
`${XDG_CACHE_HOME:-~/.cache}/tts/kokoro-82m-v1.0`. Legacy and external runtimes
use that cache. An existing interpreter override keeps precedence after setup.

The default archive is `${XDG_DATA_HOME:-~/.local/share}/tts/synth-archive`.
Set `SYNTH_ARCHIVE=/path/to/archive` on both make commands to keep it elsewhere.
Keep this directory, a compatible local Python interpreter, uv and the matching
checkout for offline recovery on the same platform. `make synth-repair` rebuilds
the synthesis environment without a package index, network access or the uv
package cache. Missing or damaged package archives require an online
`make synth`. Installing the editable command separately offline also requires
its build dependencies in the uv cache.

Setup checks dependencies and loads the model, default voice and English
pronunciation in a staging directory before switching the active environment.
A failed build leaves the active runtime intact. A successful switch stops the
resident daemon so the next request starts fresh. `make synth-rollback` validates
the previous runtime against the checkout before switching back. The rollback
covers the synthesis environment, including managed assets. It leaves the
editable command, source tree and configuration in place.

`tts doctor` and `tts daemon status` probe the selected interpreter and report
Python and ONNX Runtime versions, available providers, device policy, telemetry
policy and verification of the configured assets. Package provenance describes
install-time verification. Legacy and external environments without an install
receipt have unverified package provenance. Daemon status reports socket
availability separately and exits nonzero when no daemon is listening.
