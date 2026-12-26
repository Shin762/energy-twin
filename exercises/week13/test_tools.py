"""Tests for the tools in week 13 (written by Claude, not an exercise)."""

import numpy as np
import pytest

import fetch_tiles
from label_tool import click_to_cell, empty_labels, fill_rest, load_table, save_table, toggle_building
from places import PLACES


def tile(value):
    return np.full((256, 256, 3), value, dtype=np.uint8)


def test_places_split():
    uses = sorted(place["use"] for place in PLACES.values())
    assert uses == ["test", "train", "train", "valid"]


def test_join_tiles_order():
    img = fetch_tiles.join_tiles([[tile(10), tile(20)], [tile(30), tile(40)]])
    assert img.shape == (512, 512, 3)
    assert img[0, 0, 0] == 10
    assert img[0, 511, 0] == 20
    assert img[511, 0, 0] == 30
    assert img[511, 511, 0] == 40


def test_fetch_place_uses_right_tiles(tmp_path, monkeypatch):
    asked = []

    def fake(x, y):
        asked.append((x, y))
        return tile(0)

    monkeypatch.setattr(fetch_tiles, "download_tile", fake)
    path = fetch_tiles.fetch_place("tsukuba", tmp_path)
    assert path.exists()
    assert asked == [(233097, 102865), (233098, 102865), (233097, 102866), (233098, 102866)]
    # the photo is already there, so nothing is downloaded the second time
    fetch_tiles.fetch_place("tsukuba", tmp_path)
    assert len(asked) == 4


def test_fetch_place_stops_on_error(tmp_path, monkeypatch):
    def fake(x, y):
        if (x, y) == (233098, 102866):
            raise OSError("no tile")
        return tile(0)

    monkeypatch.setattr(fetch_tiles, "download_tile", fake)
    with pytest.raises(OSError):
        fetch_tiles.fetch_place("tsukuba", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_click_to_cell():
    assert click_to_cell(33, 0) == (0, 1)
    assert click_to_cell(0, 33) == (1, 0)
    assert click_to_cell(511, 511) == (15, 15)
    assert click_to_cell(512, 0) is None
    assert click_to_cell(-1, 0) is None
    assert click_to_cell(None, None) is None


def test_toggle_building():
    label, _ = empty_labels()
    toggle_building(label, (2, 3))
    assert label[2, 3] == 1
    toggle_building(label, (2, 3))
    assert label[2, 3] == 0
    toggle_building(label, (2, 3))
    assert label[2, 3] == 1


def test_fill_rest_keeps_buildings():
    label, _ = empty_labels()
    label[0, 0] = 1
    fill_rest(label)
    assert label[0, 0] == 1
    assert label.sum() == 1
    assert (label >= 0).all()


def test_labels_round_trip(tmp_path):
    label, unsure = empty_labels()
    label[0, 1] = 1
    label[1, 0] = 0
    unsure[15, 15] = 1
    path = tmp_path / "labels" / "x.csv"
    save_table(path, label, unsure)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "row,col,label,unsure"
    assert len(lines) == 257
    assert lines[1] == "0,0,,0"  # not labelled yet: empty, not 0
    assert lines[2] == "0,1,1,0"

    label2, unsure2 = load_table(path)
    assert (label2 == label).all()
    assert (unsure2 == unsure).all()


def test_load_table_without_file(tmp_path):
    label, unsure = load_table(tmp_path / "none.csv")
    assert (label == -1).all()
    assert (unsure == 0).all()
