# fari

`fari` speaks arbitrary text. It prepares the text, synthesizes it with Kokoro,
plays it, and retains the whole run — and it is built so the first words are
audible in under a second rather than after the document has finished
processing.

```sh
# Open the floating overlay in compose mode (or open its Settings card).
fari
fari settings

# Start resident services hidden (for login autostart), inspect them, or stop them.
fari start
fari status
fari status --json
fari stop

# Speak an argument, a file, or a pipe.
fari speak "The harbour was still."
fari speak --keep nothing "Nothing worth keeping."
fari speak -i chapter.txt
pandoc -t plain paper.md | fari speak

# Initialize a project root and inspect its readings.
fari init
fari readings
fari library info

# Prepare text with a model before speaking.
fari speak --prep -i scan.txt
fari speak --prep-backend groq -i scan.txt

# Report where the time went, or audition only the first 30 seconds.
fari speak --json -i chapter.txt
fari speak --clip 30s -i chapter.txt

# Hear the last run again, instantly.
fari replay

# Check the configuration and usage receipts.
fari doctor
fari usage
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

Deterministic speech cleanup always runs, whether model preparation is enabled
or not: it strips Markdown headings, emphasis, inline code ticks, links (keeping
the visible label), list markers, block quotes, pipe tables, and fenced code
blocks (announced briefly), reduces bare URLs to their host, and unwraps visual
line wraps while leaving plain prose unchanged.

Model preparation is a single optional pass, off by default (`prep.enabled =
false`). Toggle it with `--prep` / `--no-prep`, choose the provider with
`--prep-backend NAME` (or the shorthand `--prep NAME`, with `--prep none` to
disable), and override its model with `--prep-model NAME`. The default backend
is `openrouter` with DeepSeek V4.1 Flash, routed to the lowest-latency
zero-retention endpoint. Curated entries run at the lowest effort each backend
supports; custom entries under `[prep_entries."<id>"]` may choose `lowest`,
`low`, `medium`, or `high` effort where the backend supports it. Set
`[prep] entry` to choose a curated or custom entry id (`<backend>:<model>`, or
`<backend>:<model>#<effort>` when matching a curated backend and model at a
different effort), and `[prep] fallback_entry` to name one fallback entry tried
once before degrading to deterministic cleanup. Inspect merged entries and
their state with `fari prep entries [--json]`. For OpenRouter entries, list
ZDR-eligible provider endpoints sorted by estimated call time with
`fari prep providers [MODEL] [--json]`, pin an entry to a provider tag with
`fari prep pin <entry-id> <tag>`, and clear a pin with
`fari prep unpin <entry-id>` (stored in `settings.toml` with automatic
promotion-end detection). When preparation degrades to
deterministic cleanup, the chunk continues with the cleaned text and prints a
one-line notice to stderr.

All backends share one contract declaring cost basis, privacy claims, and
credential source:

- **Harness CLIs** (subscription cost basis, requiring
  `--allow-subscription-prep` or `routing.allow_subscription_cli = true` under
  ZDR): `antigravity` (alias `agy`, default `gemini-helium-low`), `codex`
  (alias `luna`, default `gpt-6-luna`), `claude` (default `claude-haiku-5-5`),
  and `pi`. Antigravity runs
  headlessly in `stream-json` mode with strict tool permissions and keeps its
  conversation record; the run manifest records the session reference.
- **HTTP APIs** (metered, or `free-tier` at `$0` when the key is declared
  `tier = "free"`): `gemini` (default `gemini-3.5-flash-lite`), `groq` (default
  `qwen/qwen3.8-27b`), `openrouter` (default
  `deepseek/deepseek-v4.1-flash-1214`, ZDR enforced), and `openai` (default `gpt-6-luna`).

The per-chunk timeout terminates any harness CLI and its child processes.
`fari doctor` checks the configured backend's command or credential without
calling a model.

HTTP API keys resolve environment-first (`GEMINI_API_KEY` / `GOOGLE_API_KEY`,
`GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `ELEVENLABS_API_KEY`),
then `secret = "pass:<entry>"` under `[keys."<host>"]` (reading the first line
of `pass show <entry>` without a shell), then `~/.authinfo`, as GNU auth-source
resolves them:

```text
machine api.groq.com login apikey password ...
machine generativelanguage.googleapis.com login apikey password ...
machine openrouter.ai login apikey password ...
machine api.openai.com login apikey password ...
machine api.elevenlabs.io login apikey password ...
```

## Library and readings

Spoken readings live in the active library root: `--root DIR`, then `FARI_ROOT`,
then upward discovery from the current directory to the nearest `fari.json`
marker (stopping at `archive.json` or `ytev.toml` boundaries), and finally the
default library at `${XDG_DATA_HOME:-~/.local/share}/fari/library`. Run
`fari init [DIR]` to create a project root with `fari.json`; a project root may
also hold `cast.toml` (speaker voice pins overriding user settings per speaker)
and `lexicon.toml` (`[words]` respellings overriding prep-generated brief
entries).

Each reading stores its source text (`source.txt`), region capture files
(`attachments/`), performance scripts (`scripts/<script_id>/script.json` and
optional `brief.json`), and takes (`takes/<take_id>/take.json`, `speech.txt`,
`timeline.jsonl`, and `audio.opus` encoded at `library.opus_bitrate`, 24 kbps
by default, falling back to WAV with a notice if `ffmpeg` is absent). `latest`
is a relative symlink to the newest take, and `library.sqlite3` is an
expendable WAL index rebuilt automatically from manifests if missing, corrupt,
or out of date.

Retention is controlled by `[library] keep` (`everything`, `text`, or
`nothing`), an optional `"keep"` field in `fari.json` (which overrides settings
but not `--keep`), and `fari speak --keep LEVEL`:

- `everything`: keep manifests, source, script, timeline, speech text, and
  `audio.opus`.
- `text`: keep manifests, source, script, timeline, and speech text without
  writing an audio file (PCM still streams to the player).
- `nothing`: keep nothing in the library; transient working files live under
  `$XDG_RUNTIME_DIR/fari/work/<take_id>/` (mode `0700`) and are removed when
  the process ends.

Content-free usage receipts (`${XDG_DATA_HOME:-~/.local/share}/fari/usage.jsonl`,
summarized with `fari usage`) and run telemetry
(`${XDG_STATE_HOME:-~/.local/state}/fari/telemetry.jsonl`, inspected with
`fari logs`) are controlled independently by `[logs] keep` (default `true`).
External embedders import from `fari.api`; see [doc/contracts.md](doc/contracts.md) for the stable v1 machine interface contract.

Each take manifest (`take.json`) freezes the resolved `cast` and merged
`lexicon` (with its `sha256:` digest) along with synthesizer metadata, timings,
preparation outcomes, notices, usage totals, and terminal phase: `complete`,
`stopped` (player closed), `interrupted` (Ctrl-C, SIGHUP, or SIGTERM), or
`failed`. A take whose process vanished in a live phase lists as `abandoned`.

```sh
fari init                     # initialize a project root in the current directory
fari readings                 # newest first: id, state, take count, length, title
fari replay                   # play the latest take again without synthesis
fari replay <ref> --speed 2   # replay by reading/take TypeID, random prefix, or path
fari export [ref]             # export a take to FLAC, WAV, or Opus (with optional --stems)
fari library info             # root, project id, reading/take counts, bytes on disk
fari library reindex          # rebuild library.sqlite3 from manifests
fari cache info               # audio and prep cache paths, entries, bytes, and caps
fari cache clear              # clear cached audio and prep entries (--audio or --prep)
```

### Content reuse and caches

Repeated readings reuse prepared text and synthesized audio across runs through
two content-addressed caches under `${XDG_CACHE_HOME:-~/.cache}/fari`:

- **Acoustic render keys (`fari/render-key-2`):** each segment's render key
  hashes the route, model, revision, sample rate, language, voice, acoustic
  adapter parameters (speed, output format, style, voice settings), delivery
  style, normalized point cues, spoken text, and the digest of merged lexicon
  entries whose word matches the segment text as a whole word
  (case-insensitive). Non-acoustic policy and routing settings such as ZDR,
  credentials, and OpenRouter provider pins are excluded.
- **Audio cache (`$XDG_CACHE_HOME/fari/audio/<hex2>/<hex>.wav`):** stores
  16-bit mono WAV at the output sample rate, keyed by output rate and ordered
  batch render keys. Hits skip adapter calls and cost reservations, record zero
  characters and zero USD in usage receipts, write timeline extents as usual,
  mark segments `"cached": true` in `take.json`, and refresh file mtimes.
  Entries are written atomically only after a batch completes fully and passes
  audio plausibility checks (never for clipped, stopped, cancelled, partial,
  failed, mid-stream fallback repeat, or `fixture:silence` batches). Reads
  apply whenever `keep` is not `nothing`; writes require `keep = "everything"`.
- **Preparation cache (`$XDG_CACHE_HOME/fari/prep/<hex2>/<hex>.json`):**
  stores prepared chunk text, segments, optional brief, and entry metadata,
  keyed by chunk text, unwrap flag, backend, model, effort, entry id,
  expression level, dialect name and version, first-chunk flag, prompt template
  version, and digests of any opening excerpt or brief context. Hits make zero
  backend calls at zero cost and record the prep stage as `cached` in
  telemetry. Deterministic fallback, degraded, cancelled, and failed outputs
  are never cached. Reads and writes apply whenever `keep` is `everything` or
  `text`.
- **Route-independent prep chunking:** when preparation is enabled, source text
  is chunked strictly by `prep.first_chunk_chars` and `prep.chunk_chars`
  regardless of the active speech route. Segments longer than the active
  route's `max_chars` are split for synthesis at sentence boundaries (then word
  boundaries) with speaker, delivery, and point cues rebased to each piece.
  Mid-reading route fallback reuses already-prepared segments without
  re-chunking or re-preparing.

Both caches are controlled by `[cache]` (`enabled = true`, `audio_max_mb =
2048`, `prep_max_mb = 256`). When a cache exceeds its cap after writes,
least-recently-used entries (by mtime) are evicted down to 90% of the cap.
Inspect sizes with `fari cache info [--json]` or `fari doctor`, and clear with
`fari cache clear [--audio | --prep] [--json]`.

### Script editing and re-rendering

Each reading keeps immutable script versions under
`scripts/<script_id>/{script.json, brief.json}`, and `fari readings --json`
reports `script_count` per reading. Segments carry their preparation chunk index
in `group`, and synthesis batches never cross a group boundary, so editing one
group reuses cached audio for every unchanged group on re-render.

```sh
fari script show [REF] [--script ID] [--json]   # print fari-script/1 plain text
fari script edit [REF] [--render] [--no-play]   # edit in $VISUAL/$EDITOR, save new version
fari script render [REF] [--script ID] [--no-play] [--json]
```

Scripts round-trip through the plain-text `fari-script/1` format (`[Speaker]`,
`[Speaker | delivery]`, `[Speaker | kind=heading]`, `---` group dividers, inline
`{pause}` cues, and `{{`/`}}` for literal braces). `fari script render` skips
preparation, casts any newly introduced speakers, filters cues for the active
route's dialect, and creates a new take pointing at the rendered script version.
See [doc/script-text.md](doc/script-text.md) for the complete grammar and
command reference.

### Exporting audio and stems

`fari export` writes a retained take to FLAC (default), WAV, or Opus, with
optional sample-aligned per-speaker stems:

```sh
fari export [REF] [--format flac|wav|opus] [--out PATH] [--stems] [--bitrate KBPS] [--force] [--json]
```

- **Reference resolution (`REF`):** accepts `latest` (default), a reading or
  take TypeID, a unique prefix of its random part, or a path. Naming a reading
  selects its newest take, including `keep = "text"` takes whose batches are
  still present in the audio cache.
- **Lossless assembly:** each take manifest records its synthesis batches in
  emit order. When every batch is complete and present in the audio cache at the
  take's sample rate, export assembles PCM directly from the cache
  (`source: "lossless-cache"`), filling any inter-batch gap with silence.
  Otherwise it falls back to the take's retained `audio.opus`
  (`source: "take-audio"`), emitting a notice for WAV and FLAC exports that the
  result is not lossless. When exporting Opus from `take-audio` without
  `--bitrate`, `audio.opus` is copied byte for byte.
- **Output paths:** omitting `--out` writes
  `./<reading-title-slug>-<take-id-tail>.<ext>` (title slug capped at 48
  characters) in the current directory. Passing a directory to `--out` places
  the default filename inside it. Existing targets are refused unless `--force`
  is given, and all writes replace via a temporary file in the target directory.
- **Per-speaker stems (`--stems`):** writes one file per speaker in the chosen
  format alongside `<out stem>.stems/stems.json` (`fari.stems/1`), each matching
  the full export's exact sample count with silence outside that speaker's
  timeline extents. Segments without a speaker map to `narrator`, and colliding
  speaker slugs are deduplicated with `-2`, `-3`, and so on. Packed
  multi-speaker batches mark affected speakers as `estimated: true` and emit a
  notice. See [doc/contracts.md](doc/contracts.md) for the JSON schemas.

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
fari speak --player-speed 2 -i chapter.txt
fari speak --no-window "Speak without taking the screen."
fari speak --cover ~/pictures/sleeve.png -i chapter.txt
```

`speech.player` replaces the whole command when mpv is not wanted, and then owns
every option itself: the player is handed unframed 24 kHz mono `s16le` on its
standard input.

## Commands

`fari` is a single entry point for both the desktop overlay and the CLI:

- `fari` opens the floating overlay in compose mode, waking the resident over
  IPC when running or launching it otherwise. With no Wayland display
  (`WAYLAND_DISPLAY` unset), it exits with status 2 and points to `fari speak`
  and `fari --help`.
- `fari start` starts the resident overlay hidden if it is not running and
  warms the local synthesizer when `daemon.enabled` is true. It is idempotent
  and suitable for login autostart.
- `fari stop` stops both the resident overlay and the synthesizer. If the
  overlay is playing or running a job, it refuses unless `--force` is passed.
- `fari status` reports both the resident overlay and the synthesizer, in
  human-readable form by default or as JSON with `--json`.
- `fari settings` opens the overlay's Settings card; `fari settings show`,
  `fari settings set`, `fari settings unset`, and `fari settings snapshot`
  inspect and update `settings.toml` and the overlay catalog from the terminal.

`fari-ui` is an internal helper binary installed by `make install-gui` into
`${PREFIX:-~/.local}/libexec/fari/fari-ui` (resolved via `FARI_UI_BIN`, then
the installed libexec path, then `PATH` as a fallback for development builds).
`fari doctor` reports the resolved overlay path.

`fari --help` is the reference. Every command and every option is listed there
beside the value the layers below the command line currently resolve it to, so
the listing describes the command as it is about to behave rather than as it was
first written. This document explains why the options are there; the listing
says what they are.

## Configuration

Settings resolve in one order, each layer overriding the one before it:

1. the built-in defaults
2. the configuration file: `${XDG_CONFIG_HOME:-~/.config}/fari/config.toml`, or
   whatever `$FARI_CONFIG` or `--config` names
3. the settings file: `${XDG_STATE_HOME:-~/.local/state}/fari/settings.toml`,
   or whatever `$FARI_SETTINGS` names
4. the environment, one variable per setting, named `FARI_<SECTION>_<KEY>`:
   `FARI_SPEECH_SPEED=1.4`, `FARI_SPEECH_WINDOW=1`, `FARI_DAEMON_ENABLED=0`
5. command-line options

`config.toml` holds your standing preferences and is never modified by the
overlay. GUI-edited overrides live in `settings.toml`, using the same sections
and keys. Run `fari settings` to open the overlay Settings card,
`fari settings show [--json]` to inspect raw overrides,
`fari settings set <section.key> <value>` to write one, `fari settings unset
<section.key>` to reset a key back to `config.toml` (or the built-in default),
`fari settings snapshot` to print the overlay catalog JSON,
and `fari config explain [--json]` to see every effective value alongside its
origin layer (`default`, `config`, `settings`, `env`, or `cli`) and the
underlying config value.

The environment bends a shell session, and a flag bends one run. Every setting
is reachable from every layer, and a value that cannot take the type its
setting expects is reported by name rather than quietly ignored.
[`docs/config.example.toml`](docs/config.example.toml) documents every setting
with its default; a short file looks like this:

```toml
[prep]
enabled = true
entry = "openrouter:deepseek/deepseek-v4.1-flash-1214"
fallback_entry = "groq:qwen/qwen3.8-27b"
first_chunk_chars = 300
chunk_chars = 2400

[prep_entries."claude:claude-opus-5-5"]
backend = "claude"
model = "claude-opus-5-5"
effort = "low"
label = "Claude Opus 5.5"
short = "Opus 5.5"
enabled = true
hidden = false

[speech]
gen_voice = "af_heart"
gen_speed = 1.0
speed = 2.0
window = true
cover = ""

[speech.voices]
"openai:gpt-4o-mini-tts" = "sage"

[daemon]
idle_timeout = 600.0

[library]
keep = "everything"
opus_bitrate = 24

[logs]
keep = true

[cache]
enabled = true
audio_max_mb = 2048
prep_max_mb = 256

[routing]
zdr = true
training = "forbid"
allow_subscription_cli = true
max_cost_usd = 0.25

[setups.cloud-fast]
route = "openrouter:gemini-3.8-flash-lite-tts"
voice = "Kore"
style = "clear, steady narration"

[keys."generativelanguage.googleapis.com"]
tier = "free"

[keys."api.elevenlabs.io"]
tier = "free"
secret = "pass:api/elevenlabs"
capabilities = ["tts", "sfx"]
```

### Cloud synthesis, privacy policy, and cost ceilings

The built-in default route is `local:kokoro` and never sends text off the
machine. Optional cloud routes live in the bundled `catalog.toml` (with
optional user overrides in `${XDG_CONFIG_HOME:-~/.config}/fari/catalog.toml`
and saved favorites in `${XDG_CONFIG_HOME:-~/.config}/fari/favorites.toml`).

- `fari models` lists available routes ranked by standard rate (promotional
  rates apply only to estimates and ceilings through their listed cutoff date;
  expired promotions warn once without swapping route or voice).
- `fari voices --route ROUTE` prints known voices, provider voice-library links,
  and model pages (`--live` queries OpenRouter metadata).
- Cloud synthesis and off-machine preparation default to `routing.zdr = true`,
  requiring verified no-training and zero-retention claims. Stale pricing or
  privacy claims are refused. `--no-zdr` relaxes retention only; training
  routes require `--allow-training`. Subscription CLI preparation backends
  require `--allow-subscription-prep` under ZDR.
- Voices follow the route: `speech.gen_voice` applies only to routes whose
  catalog `voices` list contains it; otherwise the route's `default_voice` is
  used. `[speech.voices]` maps individual route IDs to voices, setups may bind
  a voice, and an unsupported explicit voice fails preflight with the route's
  valid voice names.
- Key declarations in `[keys.<provider>]` or `[keys.<host>]` bind paid tiers to
  the active key's SHA-256 fingerprint (`fari doctor` reports mismatches,
  declared capabilities, observed missing permissions, remaining provider
  allowance where available, and catalog staleness). Keys may also set
  `secret = "pass:<entry>"` to resolve from `pass` (recorded in receipts as
  `pass:<entry>`) and `capabilities` (for example `["tts", "sfx"]`). Observed
  `missing_permissions` HTTP 401 responses are recorded per key fingerprint in
  `${XDG_STATE_HOME:-~/.local/state}/fari/key-capabilities.json` and disable
  the matching feature with one notice. Keys declared `tier = "free"` record
  `$0` usage receipts with `cost_basis = "free-tier"`.
- Direct ElevenLabs routes (`elevenlabs:eleven-v4` and
  `elevenlabs:eleven-v4-turbo`) stream 24 kHz PCM with 21 cataloged premade
  voices (default `Sarah`), support inline audio tags (`audio_tags`) and up to
  10 speakers via `/v1/text-to-dialogue/stream`, and pass neighbouring chunk
  text as `previous_text` and `next_text` (`future_text` on dialogue). Direct
  free-tier keys carry retained/training claims and require explicit opt-in
  (`[keys."api.elevenlabs.io"] tier = "free"` plus `--no-zdr --allow-training`,
  or `--public-preview` on built-in preview sentences); quota exhaustion falls
  through the speech fallback chain.
- Sound effects: `fari sfx "<prompt>" [--seconds N] [--out FILE]` generates
  one sound effect through ElevenLabs `/v1/sound-generation` when the key
  declares the `sfx` capability. `[speech] sound_effects` (default `false`)
  controls whether sound effects are enabled in configuration.
- Metered routes enforce a retry-inclusive pre-flight and between-chunk
  `--max-cost` ceiling, record every run in the standalone usage ledger
  (`fari usage`), stop immediately on HTTP 402 without retrying, and check
  synthesized audio duration plausibility.
- Cloud speech fallback follows a three-step chain: the primary route, an
  optional cloud fallback (`[speech] fallback_route` / `--fallback-route`),
  and local Kokoro last (`[speech] local_fallback = true`, disable with
  `--no-local-fallback`). Only availability failures trigger fallback
  (network errors, timeouts, HTTP 5xx, rate limits after retries, quota
  exhaustion, missing or rejected keys, or 404); privacy and preflight cost
  refusals never fall through. A cloud fallback must pass the same privacy
  and cost preflight itself, or it is skipped. Once a reading switches routes,
  remaining chunks stay on the working route, sample rates are resampled to
  the run's PCM rate, and the next reading starts on the primary again. If a
  mid-reading cost ceiling is reached with `local_fallback = true`, the rest
  of the reading continues on local Kokoro with a notice. Each switch emits a
  notice, a `speech_fallback` telemetry event, and per-segment route records
  in the run manifest.

## Dependencies

`fari` itself has no Python dependencies. It needs, from the system:

- the synthesis environment, which `make synth` builds: a pinned Python 3.12
  environment with ONNX Runtime, misaki and Kokoro assets under
  `${XDG_DATA_HOME:-~/.local/share}/fari/synth`. Setup uses Python 3.12 or
  newer, uv with pylock output and relocatable environments, and a Linux
  filesystem supporting atomic directory exchange. `FARI_SYNTH_PYTHON` or
  `daemon.python` selects another interpreter.
- `mpv` for playback
- `ffmpeg` with `libopus` for Opus audio; without it the audio is kept as WAV
- `codex`, only for the `codex` (alias `luna`) preparation backend
- `claude`, only for the `claude` preparation backend
- `pi`, only for the `pi` preparation backend
- `agy`, only for the `antigravity` (alias `agy`) preparation backend

```sh
make install     # install the fari command from this checkout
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
`fari doctor` and `fari status` afterward to inspect the installed command.
Each of the three install routes builds the synthesis environment first.
Uninstall removes both synthesis environments and retains configuration, runs,
the setup archive and any legacy model cache.

### Private synthesis and recovery

Synthesis is local. Daemon and one-shot processes, including those started by
`fari region`, force `ORT_DISABLE_TELEMETRY=1` before ONNX Runtime
initializes. Runtime probes and setup enforce the same policy. Speech checks the
model, tokenizer and each requested voice against pinned SHA-256 digests before
loading them. A missing or corrupt asset fails locally. Text preparation is a
separate choice. Use `--prep none` for local preparation and `--keep nothing`
to skip writing library files.

Run `make synth` with network access to provision or update synthesis. The
installer selects compatible wheels from the locked requirements, verifies the
release archives, and installs from local files with hash checking enabled.
The source-only docopt build uses the pinned setuptools and packaging wheels.
Kokoro's model and all voice hashes come from the pinned revision's LFS metadata.
The tokenizer digest covers the regular Git blob's file contents. Setup verifies
cached copies and reuses matching files from
`${XDG_CACHE_HOME:-~/.cache}/fari/kokoro-82m-v1.0`. Legacy and external runtimes
use that cache. An existing interpreter override keeps precedence after setup.

The default archive is `${XDG_DATA_HOME:-~/.local/share}/fari/synth-archive`.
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

`fari doctor` and `fari status` probe the selected interpreter and report
Python and ONNX Runtime versions, available providers, device policy, telemetry
policy and verification of the configured assets. Package provenance describes
install-time verification. Legacy and external environments without an install
receipt have unverified package provenance. `fari status` reports resident
overlay state and synthesizer socket availability together.
