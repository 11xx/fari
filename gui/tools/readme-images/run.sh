#!/usr/bin/env bash
# run.sh: remakes docs/images from the built fari-ui. The Liquid skin is captured inside
# umber-gallery's nested Hyprland with the umber-glass-hyprland plugin, so its rim bends a real desktop;
# no monitor, session, or user state is touched. Needs both checkouts (UMBER_GALLERY, UMBER_GLASS_SO).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
gui="$(cd -- "$here/../.." && pwd)"
bin="${FARI_UI_BIN:-$gui/build/fari-ui}"
gallery="${UMBER_GALLERY:?set UMBER_GALLERY to an umber-gallery checkout}"
plugin="${UMBER_GLASS_SO:?set UMBER_GLASS_SO to a built umber-glass-hyprland.so}"
work="${XDG_CACHE_HOME:-$HOME/.cache}/fari/readme-images"
mkdir -p "$work"

# The same views over black and over white give each skin its transparency.
for ground in 000000 ffffff; do
    FARI_UI_BIN="$bin" SHOTS_SCALE=2 SHOTS_SKINS="studio reader glass console" SHOTS_BACKDROP="#$ground" \
        SHOTS_OUT_DIR="$work/$ground" "$here/../shots.sh" &
done
wait
python=(uv run --no-project --with pillow --with numpy python)
"${python[@]}" "$here/wallpaper.py" "$work"
cp "$bin" "$work/fari-ui"
cp "$plugin" "$work/glass.so"
cp -r "$gui/fonts" "$work/"
cp "$work/000000/fixture.faripcm" "$work/000000/catalog.json" "$work/"
"$gallery/tools/nested-hyprland/run.sh" "$here/capture.sh" "$work"
"${python[@]}" "$here/compose.py" "$work" "$gui/../docs/images"
