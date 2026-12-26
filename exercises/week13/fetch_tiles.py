"""Download the four aerial photos (written by Claude, not an exercise).

Source: GSI Tiles, "seamlessphoto" (国土地理院 地理院タイル 全国最新写真（シームレス）)
        https://maps.gsi.go.jp/development/ichiran.html
The photos are not committed (*.png is in .gitignore).

Run from the project folder:  python exercises/week13/fetch_tiles.py
"""

import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from places import PLACES

DATA = Path(__file__).resolve().parent / "data"
URL = "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/18/{x}/{y}.jpg"
TILE_SHAPE = (256, 256, 3)


def download_tile(x, y):
    """Return one tile as a BGR array. Raise OSError if it cannot be used."""
    with urllib.request.urlopen(URL.format(x=x, y=y), timeout=30) as response:
        raw = response.read()
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape != TILE_SHAPE:
        raise OSError(f"unexpected tile: x={x}, y={y}")
    time.sleep(0.5)  # be gentle to the server
    return img


def join_tiles(tiles):
    """Join rows of tiles into one photo."""
    return np.vstack([np.hstack(row) for row in tiles])


def fetch_place(name, out_dir=DATA):
    """Make out_dir/<name>.png and return its path. Skip if it already exists."""
    path = Path(out_dir) / f"{name}.png"
    if path.exists():
        return path
    x, y = PLACES[name]["x"], PLACES[name]["y"]
    tiles = [[download_tile(x + dx, y + dy) for dx in range(2)] for dy in range(2)]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), join_tiles(tiles)):
        raise OSError(f"cannot write {path}")
    return path


if __name__ == "__main__":
    for place in PLACES:
        print(fetch_place(place))
