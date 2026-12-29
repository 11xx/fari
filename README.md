# fari

Low-latency text-to-speech for Linux: local Kokoro synthesis, a native Wayland overlay, and optional cloud routes.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/overlay-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/overlay-light.png">
    <img alt="fari compose overlay and playback pill" src="docs/images/overlay-dark.png" width="600">
  </picture>
</p>

Reading a long document or screen capture aloud usually means waiting for the whole text to synthesize, sending your words to a remote API by default, or losing the audio once the player closes.

`fari` keeps a local Kokoro ONNX synthesizer warm between runs and streams audio to the player as each chunk finishes. Drive it from the floating Wayland overlay (`fari`) or the terminal (`fari speak`, `fari region`). Runs stay in a local library so you can replay them without re-synthesizing, edit the plain-text script, or export audio and per-speaker stems.

Local synthesis (`local:kokoro`) is the default: nothing leaves the machine, ONNX Runtime telemetry is disabled, and model and voice files are verified against pinned SHA-256 digests when staged and loaded. Optional cloud speech and text-preparation routes forbid training by default and enforce a pre-flight cost ceiling; API keys come from environment variables, the desktop keyring, `pass`, or `rbw` (with legacy `~/.authinfo` fallback), never from config files.

## Overlay skins

`fari-ui` ships five skins (Liquid by default, Studio, Reader, Glass, and Console), each in dark and light themes with configurable accent, opacity, scale, and corner radius. Liquid is real glass on Hyprland with the [`umber-glass-hyprland`](https://github.com/11xx/umber-glass-hyprland) plugin: its rim bends the desktop behind it, as below. Other compositors blur it instead.

<p align="center">
  <img alt="fari-ui skins: Studio, Reader, Glass, and Console, then Liquid in dark and light bending the wallpaper at its rim" src="docs/images/skins.png" width="760">
</p>

## Install

Requires Linux, Python 3.12+, `uv`, and `mpv` for playback. `ffmpeg` (with `libopus`) handles Opus retention, FLAC and Opus export, and decoding; without `ffmpeg`, retained takes fall back to WAV.

```sh
make install      # stage the pinned Kokoro runtime and install the fari CLI via uv
make install-gui  # optional: build and install the native Wayland overlay (fari-ui)
```

Screen-region reading (`fari region`) uses [`rotulus`](https://github.com/11xx/rotulus) to take pictures and to read their text on this machine. `rotulus text --providers` lists its readers and languages, and `fari region reader` tells which one is in use. Without a reader that is ready, `tesseract` is called directly. rotulus 2026.12.27 is enough for that. A few conveniences need a newer one: its own readers for scrolls longer than one page, pictures without the overlay in them, and "Read aloud" on rotulus's pictures. With an older one, `tesseract` reads long scrolls and the overlay steps aside. `slurp` is only needed to select a region for `fari region scroll` without `--geometry`, or with another capture tool. Building `fari-ui` requires a C11 compiler, `pkg-config`, `libmpv` (>= 2.0 headers; loaded at runtime via `dlopen`), [`umber`](https://github.com/11xx/umber), [`gishur`](https://github.com/11xx/gishur), and [`umber-shell`](https://github.com/11xx/umber-shell).

### Resident overlay

Opening Fari wakes the existing overlay through a per-user socket. Closing the panel hides it and releases playback and rendering resources. A restart clears the in-memory draft. The local synthesizer runs separately and sleeps after its idle timeout.

For systemd user sessions, run `make install-service` after installing the CLI. It includes `install-gui` and reloads the user manager. With the panel hidden and idle, run `fari stop` once to retire any manually launched instance, then `systemctl --user start fari-ui.service`. Use `systemctl --user restart fari-ui.service` to restart the overlay and `journalctl --user -u fari-ui.service` to inspect failures.

On Hyprland with Lua configuration, import the [desktop settings](gui/desktop/hyprland.lua) from your configuration:

```lua
dofile(os.getenv("HOME") .. "/.local/share/fari/hyprland.lua")
```

The file applies panel blur, starts the service at login and warms the local synthesizer. Keep your own shortcut for `fari` and remove any separate `fari start` login command. On other Wayland desktops that export `WAYLAND_DISPLAY` to the user manager before starting `graphical-session.target`, use `systemctl --user enable fari-ui.service` for login startup.

### Playback output

In **Settings > Output**, choose **System default** to follow desktop routing, or select a preferred PipeWire output. Fari remembers the device name across restarts. When the device disappears during a reading, Fari switches to the system default and returns when the device is available again. This can send speech to speakers when headphones disconnect.

The overlay uses shared PipeWire or PulseAudio playback. It leaves card profiles and exclusive devices alone. If the audio service is unavailable, restore it and retry the reading. An explicit `fari-ui --audio-device` driver overrides the picker.

## Speak and replay

```sh
fari                                     # open the Wayland overlay in compose mode
fari speak -i chapter.txt                # speak a file locally with Kokoro
pandoc -t plain paper.md | fari speak    # speak piped text
fari region                              # select a screen region and read it aloud
fari region scroll                       # read a whole page as you scroll, `fari region` finishes
fari region --to-text                    # print the text of a region instead of reading it
fari region open page.png                # read a picture file in the overlay, like a capture
fari replay --speed 1.5                  # replay the latest take faster with pitch correction
```

`fari start` launches the resident overlay hidden and warms the local synthesizer (idempotent for login autostart; pass `--synth-only` if `fari-ui` is not installed). Pass `--prep` to `fari speak` for an optional text-preparation pass, or `--keep nothing` to skip saving the run to the library. In the overlay, the ghost next to Paste does the same for everything you speak until you switch it off.

## Edit a script and export

```sh
fari readings                            # list saved readings in the active library
fari library delete READING              # delete a reading and the cached audio only it used
fari script edit --render                # edit the plain-text script and re-render changed chunks
fari export --format flac --stems        # export FLAC (lossless while cached or in a project root) and speaker stems
```

Unchanged chunks reuse content-addressed audio and preparation caches. Run `fari init` in a project directory to create a local library root (`fari.json`, with lossless retention on by default) that can hold project-specific `cast.toml` and `lexicon.toml` files.

## Work on a longer project

A project keeps several chapters on one cast and one set of pronunciations. Nothing is synthesized until you ask for it.

```sh
fari init                                            # once, in the project directory
fari project prepare one.md two.md                   # chapters become scripts
fari cast list --evidence                            # who speaks, on which lines, and in which voice
fari cast audition Mara --voice Leda --voice Kore    # hear one of Mara's own lines
fari cast set Mara --family gemini --voice Leda      # keep the choice for the project
fari lexicon set Tavreth "TAV-reth"                  # in every chapter
fari project render --dry-run                        # the lines to synthesize and the estimated cost
fari project render                                  # synthesize only those lines, then check the joins
fari script vary one --line mara-02 --count 3 --out-dir takes
fari script pick one --line mara-02 --variant 2      # stays chosen while the line's text stays the same
fari project set format wav                          # also loudness, sample_rate, stems, subtitles
fari export one                                      # uses those project settings
```

After a change to a pronunciation, a voice, a delivery (`fari script edit one`) or the source text (`fari project prepare`), run `fari project render` again. Only the affected lines and the joins beside them change. `fari project check` lists the silence, clipped edges and level jump at every join.

For a cheaper overnight run on a route with batch support, `fari batch submit --ref one` sends the lines that have no audio yet, and `fari batch fetch latest` returns the audio to those lines.

## Voice and accent preferences

`fari settings set speech.accent british` sets a global preference.
Use `fari settings set speech.accents.gemini irish` to override it for Gemini
or `fari settings unset speech.accents.gemini` to restore inheritance.
For one reading, `fari speak --accent american -i chapter.txt` takes priority
over both settings. Use `--accent natural` to clear the scene preference for
that reading. A project can still pin individual characters.

`fari voices --route ROUTE` shows how the route delivers each accent, and adding
`--accent irish` lists the voices that natively have it. On direct Gemini routes
an accent reads with a native voice from the provider's regional library, unless
you chose a voice for that route or family. A chosen voice is kept and asked for
the accent. The studio voices, such as Kore, hold British, Australian and Indian
English. For any other accent the reading says that the voice may not hold it.
Kokoro has American and British voices.
When a route cannot speak with an accent, the reading says so and continues.

Select a family default voice with `fari settings set speech.voices.gemini Kore`,
and return to the general default with `fari settings unset speech.voices.gemini`.
Exact route pins take precedence.

Without a chosen voice, each text you read gets its own, with or without
preparation. `speech.voice_variety` says how:

- `random` (what you get by default): any voice with your accent and
  `speech.voice_gender`. "British" and "female" leave dozens on Gemini.
  Without an accent, the choice is among the route's own short list.
- `any`: any voice of the model, whatever its accent, gender or language.
- `rotate`: the matching voices in turn.
- `off`: always the same voice. Programs that call fari get this by default.

For one reading, `--voice-gender` and `--voice-variety` do the same, and put a
voice you chose for the family or route aside for that reading.

The same text gets the same voice again, and a project keeps its cast.

```sh
fari voices keep en-gb-tutor-13 --route gemini:gemini-3.8-flash-tts   # always this one
fari voices avoid Puck --route gemini:gemini-3.8-flash-tts            # never draw it
fari voices allow Puck --route gemini:gemini-3.8-flash-tts            # draw it again
```

## The language of a text

fari tells the language from the text, on this computer, and reads it with a
voice that speaks it. With `speech.accent` set to British, a Portuguese page
gets a Portuguese voice on Kokoro, or your usual voice without the accent on
routes whose voices speak many languages. A short or mixed text is read as
before.

Kokoro speaks English, Spanish, French, Hindi, Italian and Portuguese. When a
route cannot speak the language of a text, fari says so before it starts and
names routes that can.

```sh
fari speak --language pt "Bom dia"            # state it for one reading
fari settings set speech.language en          # never look, everything is English
```

A voice you name with `--voice` is always used. A saved voice that only speaks
another language gives way for that reading, and so do accents of English.

## Steering one reading

`--steer` takes one instruction in your own words:

```sh
fari speak --steer "slower, warm, British accent" -i chapter.txt
fari speak --prep --steer "summarize, skip the part on Venice" -i article.md
```

`fari region` takes `--steer`, `--accent`, `--voice-gender` and `--voice-variety` too.
Tone, pace and accent are understood locally and cost nothing. Pace changes the
playback speed, not the recording. A change to the text needs a preparation
model and runs before the reading starts. If it fails, nothing is read, and the
original is always kept beside the changed text. `--style`, `--speed` and
`--accent` win over the instruction. `fari estimate --steer TEXT` includes the
cost of the change.

## Where the rest is

`fari --help` and `fari <command> --help` show the effective settings across defaults,
`config.toml`, `settings.toml`, and environment variables.
Run `fari config explain` for every setting's origin layer and `fari doctor` to check the runtime and player.

For details beyond `--help`, see the annotated config in [docs/config.example.toml](docs/config.example.toml), the `fari-script/1` grammar in [doc/script-text.md](doc/script-text.md), and the v1 machine contract in [doc/contracts.md](doc/contracts.md).

## License

[Unlicense](UNLICENSE). Bundled overlay fonts under `gui/fonts/` are distributed under the SIL Open Font License 1.1.
