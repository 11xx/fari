"""Lay out docs/images from the offscreen shots and the nested Hyprland captures."""

import sys

import numpy as np
from PIL import Image, ImageDraw

WORK, OUT = sys.argv[1], sys.argv[2]
TILE_W, CARD_H, PILL_H, GAP, RADIUS = 1024, 660, 236, 32, 36


def cut(skin, theme):
    """A compose card on a transparent ground, whose alpha is what black and white backdrops disagree on."""
    black, white = (
        np.asarray(
            Image.open(f"{WORK}/{ground}/compose-{skin}-{theme}.png").convert("RGB")
        ).astype(float)
        for ground in ("000000", "ffffff")
    )
    alpha = np.clip(1 - (white - black).mean(2) / 255, 0, 1)
    alpha[alpha < 0.012] = 0
    colour = (
        np.clip(black / np.maximum(alpha, 1e-3)[..., None], 0, 255)
        * (alpha > 0)[..., None]
    )
    image = Image.fromarray(
        np.dstack([colour, alpha * 255]).round().astype("uint8"), "RGBA"
    )
    return image.crop(image.getbbox())


def body(image):
    """The box of the card itself, without its shadow."""
    ys, xs = np.where(np.asarray(image)[..., 3] > 140)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def height(image):
    box = body(image)
    return int(box[3] - box[1])


def place(canvas, image, cx, cy):
    x0, y0, x1, y1 = body(image)
    canvas.alpha_composite(
        image, (round(cx - (x0 + x1) / 2), round(cy - (y0 + y1) / 2))
    )


def tile(path, cy, h):
    """A rounded piece of the captured desktop, centred on the overlay."""
    with Image.open(path) as shot:
        piece = shot.convert("RGBA").crop(
            (
                (shot.width - TILE_W) // 2,
                cy - h // 2,
                (shot.width + TILE_W) // 2,
                cy + h // 2,
            )
        )
    mask = Image.new("L", (TILE_W * 4, h * 4))
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, TILE_W * 4 - 1, h * 4 - 1], RADIUS * 4, fill=255
    )
    piece.putalpha(mask.resize(piece.size, Image.Resampling.LANCZOS))
    return piece


for theme in ("dark", "light"):
    hero = Image.new("RGBA", (TILE_W, CARD_H + GAP + PILL_H))
    hero.alpha_composite(tile(f"{WORK}/compose-{theme}.png", 1020, CARD_H))
    hero.alpha_composite(
        tile(f"{WORK}/pill-{theme}.png", 1322, PILL_H), (0, CARD_H + GAP)
    )
    hero.save(f"{OUT}/overlay-{theme}.png", optimize=True)

rows = [
    [("studio", "dark"), ("reader", "light")],
    [("glass", "dark"), ("console", "dark")],
]
cards = [[cut(*look) for look in row] for row in rows]
tops = [40]
for row in cards:
    tops.append(tops[-1] + max(map(height, row)) + 84)
sheet = Image.new("RGBA", (2 * TILE_W + GAP, tops[-1] + CARD_H))
for top, row in zip(tops, cards):
    for column, card in enumerate(row):
        place(
            sheet,
            card,
            TILE_W / 2 + column * (TILE_W + GAP),
            top + max(map(height, row)) / 2,
        )
for column, theme in enumerate(("dark", "light")):
    card = tile(f"{WORK}/compose-{theme}.png", 1020, CARD_H)
    sheet.alpha_composite(card, (column * (TILE_W + GAP), tops[-1]))
sheet.save(f"{OUT}/skins.png", optimize=True)
