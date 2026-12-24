"""Paint the two desktops behind the Liquid skin: dunes whose long crests show how the rim bends."""

import sys

import numpy as np
from PIL import Image

W, H = 2560, 1440


def dunes(sky, colours, path):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x, y = xx / W, yy / H
    image = np.array(sky[0]) * (1 - y[..., None]) + np.array(sky[1]) * y[..., None]
    rng = np.random.default_rng(4)
    for i, colour in enumerate(colours):
        phase = rng.uniform(0, 6.28, 3)
        crest = 0.08 + 0.90 * i / len(colours) + 0.05 * (x - 0.5)
        crest = (
            crest
            + 0.07 * np.sin(x * 5.2 + phase[0] + i * 0.55)
            + 0.035 * np.sin(x * 11 + phase[1])
        )
        below = (y - crest) * H
        depth = np.clip(below / (H * 0.30), 0, 1)[..., None]
        glow = np.exp(-np.clip(below, 0, None) / 26)[..., None]
        shadow = np.exp(-np.clip(-below, 0, None) / 46)[..., None]
        body = (
            np.array(colour) * (1 - 0.55 * depth)
            + glow * (255.0 - np.array(colour)) * 0.38
        )
        cover = np.clip(below + 0.5, 0, 1)[..., None]
        image = image * (1 - 0.28 * shadow * (below < 0)[..., None])
        image = image * (1 - cover) + body * cover
    Image.fromarray(np.clip(image, 0, 255).round().astype("uint8")).save(path)


out = sys.argv[1]
dunes(
    [(14, 18, 46), (30, 32, 84)],
    [
        (38, 52, 120),
        (74, 60, 160),
        (150, 62, 150),
        (226, 84, 112),
        (246, 138, 84),
        (252, 190, 96),
    ]
    + [
        (70, 150, 170),
        (28, 84, 130),
        (96, 74, 176),
        (214, 88, 132),
        (250, 164, 96),
        (48, 132, 160),
    ],
    f"{out}/wall-dark.png",
)
dunes(
    [(226, 240, 255), (200, 224, 255)],
    [
        (150, 196, 246),
        (176, 180, 250),
        (236, 170, 220),
        (255, 164, 160),
        (255, 196, 132),
        (255, 226, 140),
    ]
    + [
        (134, 222, 210),
        (110, 186, 236),
        (178, 172, 248),
        (248, 164, 200),
        (255, 212, 150),
        (130, 214, 222),
    ],
    f"{out}/wall-light.png",
)
