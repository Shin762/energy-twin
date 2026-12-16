"""Make the dummy "aerial photo" used in week 11 (written by Claude, not an exercise).

It is NOT a real photo. It is a 400x400 picture drawn with three colours:
    gray  = road (passable)
    green = park / trees (blocked)
    blue  = river / pond (blocked)
Each cell of the 8x8 grid is 50x50 pixels. A little noise and a few
"trees" on the roads make it look less perfect, like a real photo.

Run from the project folder:  python exercises/week11/data/make_sample_town.py
"""

from pathlib import Path

import cv2
import numpy as np

CELL = 50
LAYOUT = [
    "....GG..",
    "....GG..",
    "GG......",
    "GG..BBBB",
    "BBB.BBBB",
    "........",
    "..BB....",
    "..BB....",
]
COLORS_RGB = {
    ".": (128, 128, 128),  # road
    "G": (60, 140, 60),  # park
    "B": (50, 90, 180),  # water
}


def make_sample_town(seed=0):
    rng = np.random.default_rng(seed)
    size = CELL * len(LAYOUT)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for r, line in enumerate(LAYOUT):
        for c, ch in enumerate(line):
            img[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = COLORS_RGB[ch]
    # a few small trees on the roads (less than half of a cell, so still passable)
    for r, c in [(0, 1), (2, 4), (5, 6), (7, 6)]:
        y, x = r * CELL + 10, c * CELL + 10
        img[y:y + 15, x:x + 15] = COLORS_RGB["G"]
    noise = rng.integers(-12, 13, size=img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "sample_town.png"
    rgb = make_sample_town()
    cv2.imwrite(str(out), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))  # OpenCV saves in BGR order
    print(f"saved {out}")
