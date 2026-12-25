import sys
from pathlib import Path

EXERCISES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXERCISES / "week11"))

from image_map import load_rgb, mask_to_grid, grid_to_map_text

PHOTO = EXERCISES / "week12" / "data" / "expo_park.png"

def dark_mask(img, limit=80):
    average = img.mean(axis=2)
    return average < limit

def dark_photo_to_map_text(path, cell, start, goal, limit=80):
    img = load_rgb(path)
    mask = dark_mask(img, limit)
    grid = mask_to_grid(mask, cell)
    return grid_to_map_text(grid, start, goal)

if __name__ == "__main__":
    map_text = dark_photo_to_map_text(PHOTO, cell=64, start=(3, 1), goal=(4, 7), limit=80)
    print(map_text)