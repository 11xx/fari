# fari

Speech application and native Wayland desktop overlay (`gui/fari-ui`) using the shared C11 UI stack directly.

## UI stack boundaries

Before writing rendering, text wrapping/ellipsizing, layout, hit-testing, scrolling, font, portal, or Wayland layer-shell glue in `gui/`, read the sibling library `AGENTS.md` files (and installed headers via `pkg-config --cflags umber gishur umber-shell-host`):

- `umber`: 2D painting, optics/materials, CPU rasterizer (`umber/cpu.h`), text measurement/wrapping (`umber_measure`), and UTF-8 truncation (`umber_ellipsize`).
- `gishur`: freestanding layout solver and clip-aware hit-testing (`gishur.h`; linked transitively via `umber-shell-host`).
- `umber-shell`: Wayland layer surfaces, subsurfaces, desktop controls, portal appearance, Fontconfig discovery, and atomic file utilities (`umber-shell/*.h`).
- `umber-gallery`: every visual option tried for this overlay, with the chosen one marked. New mockups are drawn there first, following its `AGENTS.md`.
- `rotulus`: companion Wayland region and scroll capture tool invoked by `fari`.

When a local workaround repeats across changes or points to a general toolkit gap, record it in the owning upstream Arc journal (or capture it in a `/consumer-study` pass) instead of silently duplicating library primitives.

## Non-obvious invariants

- **Machine interface v1 is frozen (`doc/contracts.md`, `src/fari/api.py`):** additive optional fields and new result keys only; removing, renaming, or redefining v1 shapes or exit codes requires v2 and breaks the freeze guard test.
- **Runtime key pointers live in XDG state, never config:** API keys resolve through keyring, `pass`, or `rbw` pointers stored in state; never write secret values into config files, logs, or journals.
- **Resident overlay restarts:** after `make install-gui`, restart `fari-ui` cleanly only when idle and unmapped.
- **Pre-rename history:** formerly named `tts`; older recordings and historical region journals may still reference that name.
