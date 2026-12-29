# fari-ui

`fari-ui` is the native C overlay for `fari`. It draws compose, picker,
appearance, playback, and now-playing views using `umber_cpu` (via
`umber-shell`), with five skins (`studio`, `reader`, `glass`, `liquid`,
`console`) in light and dark themes.

## Build and test

```sh
make -C gui          # build gui/build/fari-ui
make -C gui test     # run unit, ASan, and headless checks
make -C gui install  # install binary to PREFIX/libexec/fari and fonts to PREFIX/share/fari/fonts
```

## Offscreen rendering for visual checks

`--offscreen WxH` renders frames into an offscreen `umber_cpu` target and writes
8-bit RGBA PNG files (straight alpha) without opening a Wayland display, layer
surface, seat, or portal connection. Logical layout, anchoring, margins, card
sizing, shadows, catalog loading, state persistence under XDG directories, and
control-socket IPC behave as in normal mode.

### Flags

- `--offscreen WxH`: enable offscreen rendering on a logical `W` x `H` canvas
  (`1..8192`).
- `--scale S`: optional scale factor in `[0.25, 4.0]` (default `1`). Output PNG
  dimensions are `round(W * S)` x `round(H * S)`.
- `--dump PATH`: render the initial view once in its settled state, write
  `PATH`, and exit.
- `--backdrop SPEC`: background drawn behind the overlay and shadow. Accepts a
  solid hex colour (`#RRGGBB` or `#RRGGBBAA`) or an image path (PNG, JPEG,
  WebP, BMP, GIF). Defaults to a compiled-in neutral mid-grey gradient.

Compositor-supplied backdrop blur (Wayland layer blur behind translucent skins
such as `glass` and `liquid`) is skipped in offscreen mode; translucent card
fills, sheens, specular rims, and shadows composite directly over the
configured backdrop.

### One-shot capture

```sh
WAYLAND_DISPLAY= ./gui/build/fari-ui \
  --offscreen 640x480 --mode customize --skin studio --theme dark \
  --dump /tmp/customize.png
```

In `--mode playback` or `--mode nowplaying`, offscreen mode reads an optional
`FARIPCM1` stream from standard input without initializing `libmpv` or opening
an audio output device.

### Driven capture over IPC

Start `fari-ui` with `--offscreen WxH` and `--control-socket PATH`, drive state
with normal JSON-line verbs (`open`, `customize`, `skin`, `theme`, `picker`,
`set_text`, `seek`, `reset`), and capture PNGs with the `dump` verb:

```json
{"verb":"skin","arg":"console"}
{"verb":"theme","arg":"light"}
{"verb":"customize"}
{"verb":"dump","arg":"/abs/path/out.png"}
```

`dump` replies with `{"ok":true,"path":"...","w":640,"h":480}`. Running morphs,
picker transitions, spoken-text scroll easing, and initial playback widget
smoothing settle to their end state before rendering unless `"settle":false` is
included in the request.

`steer` opens, closes or toggles the one-reading instruction (`"arg"`) and sets
its words (`"text"`); `reading_accent` takes an accent id, `next` or `prev`.
`reading_voice` takes `usual`, `female`, `male` or `surprise`, and
`voice_choice` opens, closes or toggles the choice below the instruction. All of
them belong to the next reading and are never saved.
Offscreen only, `key` sends a key such as `ctrl+i` or `escape`, `hover` moves
the pointer to `"X,Y"` measured from the card's corner, and `click` presses
there.

### Keys for the voice

In the instruction line, Down enters the voice choice, the arrows move through
it, and Enter or Escape closes it. Alt+Up and Alt+Down step the accent without
opening it. While a reading plays, `k` keeps the voice chance picked, `x` never
draws it again, `u` takes either back, and Tab moves to the next speaker.

### Standard shot matrix

```sh
make -C gui shots
```

`gui/tools/shots.sh` renders `compose`, `picker`, `customize`, and `playback`
(using a synthetic `FARIPCM1` fixture stream) across all 5 skins in both dark
and light themes into `${XDG_CACHE_HOME:-$HOME/.cache}/fari/shots/` using
isolated temporary XDG directories and no Wayland display. Optional environment
variables (`SHOTS_OUT_DIR`, `SHOTS_SIZE`, `SHOTS_PICKER_SIZE`, `SHOTS_SCALE`,
`SHOTS_BACKDROP`, `SHOTS_SKINS`, `SHOTS_THEMES`) customize the matrix.

`gui/tools/readme-images/run.sh` remakes the pictures in `docs/images`, with the
Liquid skin captured over a desktop inside `umber-gallery`'s nested Hyprland. It
takes the two checkouts it needs from `UMBER_GALLERY` and `UMBER_GLASS_SO`.

`capture` captures a region the way the setting `region.then` says, and with
`"arg": "other"` the other way for once. `text` puts the recognized text in the
box, where the reading that is playing goes on undisturbed; `read` reads it at
once. With the setting `region.next` a further capture is added below the text
in the box, or replaces it. The card stays on the screen. Only when a region
overlaps it does it step aside, or show nothing for a few frames where there is
no room, and the picture is taken again. During a scroll `capture` ends that
scroll instead.
Where the capture can leave overlays out, the card stays where it is, over a
picture as over a scroll.
`open_picture` with `"arg": "CAPTURE_ID"` reads a picture that `fari region open`
holds, the way `region.then` says. It is answered with that `capture`, or with an
`error`, and not with the status. Up to eight pictures wait for the capture that
is under way.
`capture_single` and `capture_scroll` read at once whatever the setting says.
Offscreen, `scroll_float` takes `over`, `away` or `click` for the Scroll button
beside the region, and `dump` draws that button where it stands.
