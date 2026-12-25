# Changelog

Notable user-facing changes, projected from the repository's Arc ledger by `arc changelog --write`.

The format follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

## [2026.12.25] - 2026-12-25

### Added

- Made Liquid the default overlay skin, with real compositor glass via the
  `hypr-umber-glass` plugin on Hyprland (compositor blur elsewhere) and a
  braided light seam reflected across the glass rim.

- Added on-demand non-retention and reading deletion from the overlay.

- Added the `fari gui` subcommand alias for opening the overlay.

### Changed

- Start local Kokoro speech after the first sentences to cut time to first
  audio without stalling at 2x playback.

- Precompute fixed parts of the Liquid light geometry once per frame setup.

### Fixed

- Name the interpreter clearly when one-shot local speech stops early.

- Stabilized playhead timing, fixture seed tones, and overlay shutdown in
  tests.

## [2026.12.22] - 2026-12-22

### Added

- Wrap refusal and error pill text up to 3 lines with a direct Privacy
  shortcut, hide irrelevant provider tier controls behind compact inline
  Free | Paid and pass | Bitwarden pills, explain strict ZDR and badge
  zdr_blocked routes, and animate toggle switches, segmented controls, and
  Settings tabs.

- Add interactive Settings -> Privacy -> Keys setup (Paste into Keyring,
  pass and Bitwarden pickers, Tier, Unbind), Prep opt-in enable toggles and
  custom API model IDs in Add model, and clear direct-vs-OpenRouter
  provider labels in the route picker and chip.

- Add runtime keys.json pointer storage, Freedesktop keyring and optional
  Bitwarden (rbw) secret backends alongside pass, fari keys CLI, full
  5-provider passive snapshots, and consistent key-source attribution in
  usage logs.

- Added floating bottom-right quick-action pill (Paste, Select all, Clear)
  inside the compose text box with an always-reserved 26 px bottom scroll
  lane and a fade-animated inline hover hint.

- Added post-processing duration fitting (fari fit, fari.fit/1 using ffmpeg
  rubberband/atempo with misfit reporting), ElevenLabs provider dubbing
  routes (fari dub, fari.dub/1), and per-line variations with recorded
  picks (fari script vary/pick, fari.variations/1).

- Added fari.manifest/1 per-take handoff bundle (fari handoff /
  api.handoff) and additive structured script/script_file input on
  fari.speak-request/1 with idempotent digest replay.

- Added voice variety chooser (off/rotate/random), per-character and
  per-scene accents, fari cast CLI over cast.toml, offline fari estimate
  (fari.estimate/1), and fari.provenance/1 records with optional
  --embed-provenance audio metadata tags.

- Added stable line_ TypeIDs and aliases across script edits, named
  sections and FLAC/Opus chapter metadata + sidecar, --split sections|lines
  with aligned packed-batch cuts, --no-pack, and project-local settings
  with lossless FLAC retention on by default in projects.

- Added fari subtitles export (SRT, WebVTT, ASS, JSON; phrase default,
  word, and karaoke styles; rational --fps snapping; speaker labels; SDH
  non-speech cues) and fari.subtitles/1 schema.

- Added fari.lipsync/1 per-line IPA phoneme and 9-shape Rhubarb/Preston
  Blair viseme derivation over fari.timing/1 and espeak-ng G2P, plus fari
  lipsync CLI.

- Added programme-wide export mastering (--loudness presets/LUFS with
  uniform linear gain and true-peak limiting across master and stems,
  --sample-rate, --bit-depth 16|24, and reusable
  --trim-silence/--pad-ms/--fade-ms).

- Added fari.timing/1 per-take word and point-cue timing layer (espeak-ng
  DTW aligner, ElevenLabs alignment parsing, phonotope/envelope pause and
  proportional fallbacks, render-key caching, and fari timing CLI).

- Added Unix-like rotulus/capture-1 ingestion via fari region ingest (file
  or stdin) and additive capture / capture_file inputs on
  fari.speak-request/1.

- Overlay Recent readings: Compose shows your latest reading, and expands
  to the last five with when, which voice and how long. A press replays a
  reading in the overlay, and text-only readings offer "Speak again" with
  the current voice. `fari readings --json` reports `has_audio`, `voice`
  and `speakers`, and `fari storage` prints human-readable sizes.

- Settings Storage tab: choose what a reading keeps, switch the cost and
  timing log, see space used by the library and both caches with a
  two-press Clear, and optionally drop audio from default-library readings
  older than N days (`library.prune_audio_days`). New commands: `fari
  storage` and `fari library prune`.

- Exports: `fari export [REF]` writes FLAC (default), WAV or Opus. It is
  lossless when every batch of the take is still in the voice cache, and
  otherwise decodes the saved Opus and says so. `--stems` adds
  sample-aligned per-speaker files with a `fari.stems/1` manifest. Takes
  record their synthesis batches so exports can be rebuilt exactly.

- Script editing: `fari script show` prints a reading's script as plain
  text (`fari-script/1`: `[Speaker | delivery]` headers, inline `{cue}`
  marks, `---` between groups), `fari script edit` round-trips it through
  `$VISUAL` or `$EDITOR` into a new immutable script version, and `fari
  script render` (or `edit --render`) makes a new take without prep,
  resynthesizing only the groups that changed. Synthesis batches never span
  a prep chunk.

- Machine interface (experimental until the library series ends): every
  `--json` output is one `fari.result/1` envelope, and exit status follows
  a fixed table (2 invalid, 3 authentication or throttling, 4 provider
  failure or partial, 5 idempotency conflict, 6 dependency, storage or cost
  limit, 130 cancelled). `fari speak --request FILE|-` takes a strict
  `fari.speak-request/1`, with caller tags and operation-key replay that
  returns the original receipt for an identical request and refuses a
  changed one. `fari.api.speak_request` shares that path.

- Content reuse: an identical re-reading plays cached audio and reuses
  cached prep at no cost, while partial, clipped and failed audio is never
  cached. Render keys hold only acoustic inputs, so ZDR and provider pins
  do not invalidate audio. Prep chunks the same way for every voice route,
  and its first chunk defaults to 300 characters. `[cache] enabled /
  audio_max_mb / prep_max_mb` set the caches, and `fari cache info|clear`
  inspects or empties them.

- Directed readings now act on cloud voices: Gemini plays two speakers per
  request with a mood on each line and pronunciation hints for names,
  ElevenLabs uses its dialogue endpoint and audio tags, and OpenAI takes a
  delivery instruction per line. Literal brackets and pipes in the text are
  spoken safely instead of being read as tags.

- Settings, Speech gains the Expression choice (Clean, Voices, Directed)
  with a plain hint of what your voices will do, and a Cast view: speakers
  from your last reading with their voices, pinning per voice family, and a
  voice picker with previews.

- Prep can now direct a reading: with Expression set to Voices or Directed
  (the default), it finds the speakers, gives each a distinct voice
  (pinnable per voice family), splits turns at mood shifts, and verifies
  the wording stays verbatim, reading plainly where it does not. Kokoro
  renders each speaker in its own voice with natural pauses. fari voices
  preview plays a short line in any voice.

- Cloud voices render several chunks at once (Requests at once, default 3)
  within the existing render-ahead window, which also bounds spend on a
  stopped reading. Rate limits shrink the window instead of failing the
  reading. Both controls are in Settings, Speech, Rendering.

- Replace the overlay's Customize view with a four-tab Settings card
  (Appearance, Prep, Speech, Privacy). It shows config origins and reset
  marks, a Prep model list with a provider drill-in and pinning, and the
  speech fallback and privacy controls. The compose prep chip label now
  opens the Prep tab.

- Direct ElevenLabs routes (`elevenlabs:eleven-v4`,
  `elevenlabs:eleven-v4-turbo`) with the premade voices, single-voice and
  multi-voice requests, and continuity between chunks. Keys can name a
  `pass` entry as their secret and declare what they may do; fari records
  permissions a key turns out to lack and stops using those features with
  one notice, and `fari doctor` shows each key's tier, abilities and
  remaining allowance. `fari sfx` generates a sound effect when a key
  allows it. The OpenRouter ElevenLabs routes now advertise inline audio
  tags instead of style prompts, which they ignore.

- The overlay shows run notices such as "Continuing on <route>: <reason>"
  or a provider promotion ending, in the player's secondary line for a few
  seconds, and keeps the latest one under the title in the expanded player
  until the reading ends.

- OpenRouter prep entries can be pinned to a provider: `fari prep
  providers` lists zero-retention endpoints with price, promotion and
  speed, `fari prep pin` and `unpin` set the pin, and when a pinned
  promotion ends fari warns once and returns to the fastest available
  endpoint instead of drifting to a slower one.

- Speech falls back when a voice service is unavailable: a failing route
  (network, timeout, server error, rate or quota limit, rejected or missing
  key) hands the rest of the reading to `[speech] fallback_route`, then to
  local Kokoro (`[speech] local_fallback`, on by default), with a
  "Continuing on" notice. Privacy and cost refusals never fall through, and
  reaching the cost limit mid-reading finishes on Kokoro.

- Prep models are now entries: the curated list plus your own backend,
  model and effort combinations, each of which can be hidden or disabled,
  with one selected entry (`[prep] entry`) and one fallback entry (`[prep]
  fallback_entry`) tried before plain cleanup. `fari prep entries` lists
  them, and the overlay's prep dropdown saves the chosen entry.

- Choices made in the overlay are saved to a separate settings file in
  fari's state directory, layered over config.toml (which fari never
  rewrites) and under environment variables and flags. `fari settings set`,
  `unset` and `show` edit it, and `fari config explain` shows every
  effective value with the layer it came from and what config.toml alone
  would give. The overlay's saved prep switch moves into the new file once.

- fari-ui can render any view to a PNG without a display (`--offscreen WxH`
  with `--dump PATH`, or the `dump` control verb), and `make -C gui shots`
  renders compose, picker, customize and playback in every skin, light and
  dark, for visual checks that never touch a real monitor.

- docs/config.example.toml documents every configuration setting with its
  default.

- The prep chip has a dropdown segment for choosing the prep backend and,
  one level deeper, its model; the chosen model's short name shows under
  the Prep label.

- Pressing play (or the toggle keybind) after playback has finished
  restarts the reading from the beginning, and the play button shows a
  replay arrow while at the end.

- A reactive player: every skin's pill shows a sound-reactive widget (a
  prism-dispersed light band for Liquid and Glass, a VU meter, an ink
  stroke or a block spectrum), the title, a thin seek bar with elapsed and
  total time, a split speed control and a plain play button. Clicking the
  title opens a new now-playing view with the spoken text and the sentence
  being heard lit. Glass and Liquid rely on compositor blur instead of a
  desktop snapshot.

- Five live-switchable skins (Studio, Reader, Glass, Liquid Glass,
  Console), each in light and dark, chosen from Appearance. The model
  picker grows tall, filters as you type, groups routes by provider and
  shows voices, measured first-audio time and cost tier. Liquid Glass
  lenses a snapshot of the desktop behind the overlay. Hidden memory after
  playback drops back to about 6 MiB.

### Changed

- Scope routing.max_cost_usd to metered API spend only, preserve refusal
  card height when returning from Settings, add one-off Speak anyway bypass
  on CostLimitError cards, and display live Compose cost estimates beside
  the text-action pill.

- Make strict zero-retention-only opt-in (while keeping automatic ZDR on
  OpenRouter and no-training on by default), expose per-provider key tiers
  with ElevenLabs auto-detection and smart defaults, and mark zdr_blocked
  routes in the UI catalog.

- Use plain provider names (Google, OpenAI, ElevenLabs, OpenRouter) in the
  route picker and model chip without redundant '(direct)' suffixes.

- Refresh curated prep catalog: add opt-in Gemini Helium and Gemini 4 Neon
  (disabled by default), remove legacy Gemini 3.5/3.8 prep entries, add
  OpenCode DeepSeek V4.1 Flash Free (enabled by default, ZDR), and support
  OpenRouter :free custom entries cleanly.

- Kept fari-ui open and stable during region and scroll captures with a
  dedicated Finish button, automatic capture-region overlap dodging (or
  single-frame hide on fullscreen selections), and global rotulus session
  awareness.

- Changed playback wheel scrolling to step one highlight sentence per notch
  across chunks (with backward mid-sentence snap and burst anchor) and
  snapped spoken-text scroll metrics, highlight marks, split-line bearings,
  and per-frame playhead reads to eliminate scroll shimmer.

- The machine interface allows breaking changes when they improve fari,
  marked by a schema and API version bump instead of a transition period.

- The machine interface is stable version 1: the JSON envelope, error and
  exit codes, speak requests and results, replay, the Python API, and
  export and stems results now follow an additive-only compatibility
  policy, guarded by a test.

- Library: readings now live in a library root, with versioned scripts and
  takes, TypeID names, and an expendable SQLite index. `fari init [DIR]`
  creates a project. `--root` or `FARI_ROOT` picks a root, otherwise the
  nearest project above the current folder, otherwise the default library.
  `fari readings` replaces `fari runs`, and `fari library info|reindex`
  inspects the index. `library.keep` (`everything`, `text` or `nothing`;
  `--keep` per call) replaces `artifacts.retain` and `--ephemeral`, and
  `logs.keep` controls the spend and telemetry logs. Takes are Opus, so
  `artifacts.audio_format` and `fari runs compact` are removed.

- Single `fari` command: bare `fari` shows the overlay, `fari start`, `fari
  stop` and `fari status` manage the resident overlay and synthesizer, and
  bare `fari settings` opens Settings (`fari settings snapshot` prints the
  catalog). `fari open`, `fari customize` and `fari daemon` are removed,
  and `fari-ui` installs to `libexec/fari` as an internal binary.

- Cloud voices start speaking about two to three seconds sooner: Gemini
  audio now streams as it is generated, and the first chunk plays as soon
  as its audio arrives instead of after the whole chunk is synthesized.

- The curated prep models are refreshed: GPT-OSS and other aged models are
  gone; DeepSeek Flash (and its latest alias), Gemini Helium, Haiku 5.5,
  Gemini 3.5 Flash Lite, Qwen 3.8 and GPT-6 Luna remain, and GPT-6.3 Astra
  at low effort is available on Codex. A setting that names a removed model
  shows a clear error in doctor, Settings and the reading instead of
  silently changing models.

- Prep keeps provider connections open across chunks instead of
  reconnecting for each one, and a reading opens its prep and speech
  connections as soon as it starts.

- Settings gains a read-only Keys section in Privacy and a Sound effects
  switch in Speech. Narrow playback notices lead with the reason. The
  compose prep dropdown and its saved choices are removed in favour of the
  Settings view, and an overlay-wake prep override now lasts only for that
  session.

- Prep now defaults to DeepSeek V4.1 Flash on OpenRouter, routed to the
  fastest zero-retention endpoint, and every backend runs at its lowest
  effort. fari region accepts --prep-model.

- Light band in light themes: dispersed colours render at high exposure
  (vivid red, amber, cyan, violet in Liquid; coral and indigo in Glass)
  instead of dark ink, with a bright white core; dark themes unchanged.

- The model dropdown opens as a separate surface anchored to the model
  chip: the chip widens over the prep toggle and the list card grows out of
  it as one shape, and the overlay no longer resizes for it.

- Light band: one rounded opening per half that can flatten and lean with
  the sound, smoothed so it breathes; dispersion now fans through amber
  between white and red and cyan between white and violet.

- The expanded player is a drawer the title toggles on release (press and
  drag moves the overlay), with play/pause in the same spot as on the pill
  and a full-width seek bar. Region and CLI playback show the spoken text
  and prep title. The lit sentence follows pauses in the audio, the compose
  box grows with its text, labels no longer truncate, the wheel over the
  transcript scrolls in document order, the light band opens from a fixed
  seam, animation runs at each monitor's refresh rate, the overlay can be
  dragged across monitors, and loading shows the idle widget.

### Fixed

- Fixed Read aloud Recent drawer layout bouncing and text-box explosion
  during expand/collapse animations, anchored Settings, mode, skin, and
  playback pill resizes to the top edge, and clipped mode-switch and
  pill-resize morphs to prevent mid-transition squishing or stretching.

- Reload the --catalog-json snapshot inside start_catalog_refresh so Key
  detail, Privacy -> Keys, and Settings update immediately in the live
  resident overlay after saving keys or settings.

- Unify the open route-picker chip and dropdown seam, anchor Recent drawer
  expansion downward, replace Settings close buttons with Back, and let the
  OpenRouter provider list expand dynamically on resize.

- Scale the compose text-box floating quick-action pill, icons, padding,
  and reserved bottom scroll lane proportionally per skin (Liquid 28/36 px,
  Glass 26/34 px, Reader 25/33 px, Studio 24/32 px, Console 21/28 px) and
  switch the Paste label to pill_small.

- Fixed wheel sentence stepping stopping at unvisited chunk boundaries
  (before drawer open or after autoscroll) and fixed library replay text
  chunk timestamps.

- Restored concurrent cloud prefetching for regular-file stdin (overlay
  readings) and added bounded cancellable backoff retries for transient
  transport, TLS, timeout, and pre-audio truncation failures before falling
  back to local Kokoro.

- When a streaming voice fails partway through a chunk, the reading keeps
  the audio already heard, repeats that chunk from its start on the
  fallback voice with a "Voice failed mid-sentence" notice, and continues,
  instead of failing.

- Tests no longer write runs, telemetry or usage records into the real data
  and state directories when a test undoes its own patches.

- The overlay no longer reads past the prep model list when a stale or
  out-of-range index arrives, closes its dropdown before the overlay itself
  when hiding or quitting, keeps redrawing when the player is dragged
  during a resize, always closes an open dropdown on reset, and stops
  showing a leftover hover highlight after reopening.

- Gemini 3.8 TTS on the direct Gemini route no longer risks speaking
  speaker names or delivery prefixes: style travels in per-turn speech
  metadata, two-speaker readings send one turn per speaker, and the WAV
  header the 3.8 models now return is no longer played as audio. The
  OpenRouter Gemini routes stop advertising two-speaker support they cannot
  deliver.

- Screen-region captures (single and scroll) now open the overlay player
  while they are read aloud. Set [region] window = false to keep them
  windowless.

- Summoning the overlay on a different output than last time (or the first
  time after a restart) no longer shows one frame at the old position
  before it lands.

- Customize opened from a short compose card no longer overlaps its sliders
  and reset button.

- Model dropdown: opening downward no longer renders squeezed into the
  overlay; the search field shows a focus ring and a caret while the
  dropdown is open.

- Play, chevron and close icons render as clean antialiased shapes; the
  Liquid Glass appearance back button draws a chevron instead of a "<"
  character.

- Player overlay: the model dropdown and the drawer morph change shape in
  one clean frame; clicking or spam-toggling the drawer no longer freezes
  it midway or leaves the grab cursor; the dropdown opens inside a tall
  card above the model chip; customize keeps the size of the card it came
  from; Liquid Glass buttons lose the thin top highlight.

- Player overlay: no flicker when the dropdown opens or the window morphs;
  dragging across monitors moves the overlay on release instead of
  mid-drag, so the drag ends cleanly; the drawer keeps its title row in
  place; the highlight stays correct through fast wheel seeking; the light
  band reacts larger and opens at several fixed points instead of only the
  middle.

- Liquid Glass no longer refracts its own sheet when the desktop capture is
  slow; it shows the translucent surface instead.

- A resident or hidden fari-ui that cannot bind its control socket exits
  with a one-line reason instead of idling unreachable, and an open no
  longer starts a duplicate when the resident lock is held. Rendering goes
  through umber-shell's CPU layer target.

### performance

- The overlay opens in about 25 ms from every state, including the first
  press after login when `fari-ui --mode resident --hidden` runs at
  startup, and holds about 2 MiB of private memory while hidden. Kokoro
  weights load from a memory-mapped cache and the engine unloads after 2
  minutes idle.
