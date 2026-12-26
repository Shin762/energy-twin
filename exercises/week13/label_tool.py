"""Click tool for labelling cells (written by Claude, not an exercise).

Run from the project folder:
    python exercises/week13/label_tool.py tsukuba
    python exercises/week13/label_tool.py tsukuba --again    (label the same place a second time)

Left click : building <-> not building
Right click: mark / unmark "not sure" (yellow dot)
f key      : every cell not labelled yet becomes "not building" (press once, at the end)
Every action is saved at once, so you can close the window and continue later.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from places import PLACES

HERE = Path(__file__).resolve().parent
CELL = 32
GRID = 16
UNLABELLED = -1


def empty_labels():
    label = np.full((GRID, GRID), UNLABELLED, dtype=int)
    unsure = np.zeros((GRID, GRID), dtype=int)
    return label, unsure


def click_to_cell(x, y):
    """Turn a position on the photo into (row, col). None if it is outside."""
    size = CELL * GRID
    if x is None or y is None or not (0 <= x < size and 0 <= y < size):
        return None
    return int(y // CELL), int(x // CELL)


def toggle_building(label, cell):
    label[cell] = 0 if label[cell] == 1 else 1


def fill_rest(label):
    label[label == UNLABELLED] = 0


def save_table(path, label, unsure):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["row", "col", "label", "unsure"])
        for row in range(GRID):
            for col in range(GRID):
                value = label[row, col]
                writer.writerow([row, col, "" if value == UNLABELLED else value, unsure[row, col]])


def load_table(path):
    label, unsure = empty_labels()
    if Path(path).exists():
        with Path(path).open(encoding="utf-8", newline="") as f:
            for line in csv.DictReader(f):
                cell = int(line["row"]), int(line["col"])
                label[cell] = UNLABELLED if line["label"] == "" else int(line["label"])
                unsure[cell] = int(line["unsure"])
    return label, unsure


def open_window(photo_path, label_path):
    """Show the photo and return the figure. Clicks and keys change label_path."""
    import cv2
    import matplotlib.pyplot as plt

    # matplotlib uses f for full screen; we need that key
    plt.rcParams["keymap.fullscreen"] = []
    img = cv2.imread(str(photo_path))
    if img is None:
        raise FileNotFoundError(f"run fetch_tiles.py first: {photo_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    size = CELL * GRID
    label, unsure = load_table(label_path)

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(img, extent=(0, size, size, 0))
    overlay = ax.imshow(np.zeros((GRID, GRID, 4)), extent=(0, size, size, 0), interpolation="nearest")
    dots = ax.scatter([], [], c="yellow", edgecolors="black", s=50)
    ax.set_xticks(range(0, size + 1, CELL), labels=[])
    ax.set_yticks(range(0, size + 1, CELL), labels=[])
    ax.grid(color="white", linewidth=0.4)
    ax.set_xlim(0, size)
    ax.set_ylim(size, 0)

    def draw():
        colours = np.zeros((GRID, GRID, 4))
        colours[label == 1] = (1, 0, 0, 0.35)
        colours[label == 0] = (0, 0.4, 1, 0.15)
        overlay.set_data(colours)
        rows, cols = np.nonzero(unsure)
        dots.set_offsets(np.column_stack([cols, rows]) * CELL + CELL / 2)
        ax.set_title(
            f"{Path(label_path).stem}   building {(label == 1).sum()}   not building {(label == 0).sum()}   "
            f"left {(label == UNLABELLED).sum()}   not sure {unsure.sum()}\n"
            "left click: building / right click: not sure / f: rest = not building"
        )
        fig.canvas.draw_idle()

    def update():
        save_table(label_path, label, unsure)
        draw()

    def on_click(event):
        toolbar = fig.canvas.toolbar
        if toolbar is not None and toolbar.mode:
            return  # zooming or moving the photo, not labelling
        cell = click_to_cell(event.xdata, event.ydata) if event.inaxes is ax else None
        if cell is None or event.button not in (1, 3):
            return
        if event.button == 1:
            toggle_building(label, cell)
        else:
            unsure[cell] = 1 - unsure[cell]
        update()

    def on_key(event):
        if event.key == "f":
            fill_rest(label)
            update()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    draw()
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("place", choices=PLACES)
    parser.add_argument("--again", action="store_true", help="save to <place>_again.csv")
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    name = args.place + ("_again" if args.again else "")
    open_window(HERE / "data" / f"{args.place}.png", HERE / "labels" / f"{name}.csv")
    plt.show()


if __name__ == "__main__":
    main()
