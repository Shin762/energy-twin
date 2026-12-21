"""Tests for week 11.

上半分（Q1・Q2・Q5-a）は Claude が書いたテスト。読んで、テストの形をつかむ。
下半分（Q3・Q4・Q5-b）は、自分で書くテスト。

テストの形（どのテストも同じ3段）:
    1. 準備: 小さな入力を自分で作る（答えが手で計算できるくらい小さく）
    2. 実行: 確かめたい関数を呼ぶ
    3. 確認: assert で「こうなるはず」を書く。違っていたら、そこでテストが失敗する
"""

import inspect
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from image_map import (
    blocked_mask,
    blue_mask,
    green_mask,
    grid_to_map_text,
    load_rgb,
    mask_to_grid,
    photo_to_map_text,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "week09"))
from robot_env import train_agent  # noqa: E402

SAMPLE = Path(__file__).resolve().parent / "data" / "sample_town.png"

# 1ピクセルずつ色を決めた、2×2 の小さな画像（RGB の順）
TINY_RGB = np.array(
    [
        [[128, 128, 128], [60, 140, 60]],   # 左上: 灰色（道）   右上: 緑（公園）
        [[50, 90, 180], [250, 200, 100]],   # 左下: 青（川）     右下: 赤っぽい（どれでもない）
    ],
    dtype=np.uint8,
)


# ================================================================ Claude が書いたテスト
# ---------------------------------------------------------------- Q1
def test_q1_load_rgb(tmp_path):
    # 準備: OpenCV は BGR の順で保存するので、並べ替えてからファイルにする
    #       tmp_path は pytest が用意してくれる、使い捨ての一時フォルダ
    path = tmp_path / "tiny.png"
    cv2.imwrite(str(path), cv2.cvtColor(TINY_RGB, cv2.COLOR_RGB2BGR))
    # 実行
    img = load_rgb(path)
    # 確認: 読み込んだら、元の RGB の順に戻っているはず
    assert img.shape == (2, 2, 3)
    assert img.dtype == np.uint8
    assert img[1, 0].tolist() == [50, 90, 180]    # 左下は青。BGR のままだと [180, 90, 50] になる
    assert img[1, 1].tolist() == [250, 200, 100]  # 右下。BGR のままだと [100, 200, 250] になる


def test_q1_load_rgb_missing_file(tmp_path):
    # ファイルがないときは FileNotFoundError になるはず
    # pytest.raises(...) の中で、そのエラーが起きれば成功
    with pytest.raises(FileNotFoundError):
        load_rgb(tmp_path / "no_such_file.png")


# ---------------------------------------------------------------- Q2
def test_q2a_green_mask():
    mask = green_mask(TINY_RGB)
    assert mask.shape == (2, 2)
    assert mask.tolist() == [[False, True], [False, False]]


def test_q2a_green_mask_no_overflow():
    # 赤が 250 もあるピクセル。uint8 のまま 250 + 30 を計算すると 24 になり、
    # 「緑の方が大きい」とまちがえてしまう。.astype(int) で防げているかを確かめる
    img = np.array([[[250, 200, 0]]], dtype=np.uint8)
    assert green_mask(img).tolist() == [[False]]


def test_q2b_blue_mask():
    assert blue_mask(TINY_RGB).tolist() == [[False, False], [True, False]]
    img = np.array([[[0, 250, 255]]], dtype=np.uint8)  # 緑も強い水色。青が緑より 30 大きくない
    assert blue_mask(img).tolist() == [[False]]


def test_q2c_blocked_mask():
    assert blocked_mask(TINY_RGB).tolist() == [[False, True], [True, False]]
    # margin を大きくすると、どれも「っぽく」なくなる
    assert blocked_mask(TINY_RGB, margin=200).tolist() == [[False, False], [False, False]]


# ---------------------------------------------------------------- Q5-a（week09 の train_agent を直す）
def test_q5a_train_agent_has_max_steps():
    # max_steps を足しても、今までの呼び方（max_steps なし）は 50 のまま動くはず
    params = inspect.signature(train_agent).parameters
    assert "max_steps" in params
    assert params["max_steps"].default == 50


def test_q5a_train_agent_passes_max_steps():
    model = train_agent("S.\n.G", timesteps=64, seed=0, max_steps=7)
    env = model.get_env().envs[0].unwrapped  # AI のライブラリが包んだ中から、RobotEnv を取り出す
    assert env.max_steps == 7


# ================================================================ ここから下は、自分で書くテスト
# ---------------------------------------------------------------- Q3（穴埋め）
def test_q3_mask_to_grid():
    # 準備: 4×6 のマスク。cell=2 で区切ると、2×3 のマス目になる
    mask = np.zeros((4, 6), dtype=bool)
    mask[0:2, 0:2] = True   # 左上のマス（2×2）は、4 ピクセル全部が True
    mask[2, 4] = True       # 右下のマス（2×2）は、4 ピクセル中 1 つだけ True
    # 実行
    grid = mask_to_grid(mask, cell=2)
    # 確認: 手で計算した答えを書く
    assert grid.shape == (2, 3)
    assert grid[0, 0] == 1   # 4 つ中 4 つが True → 割合は？
    assert grid[1, 2] == 0   # 4 つ中 1 つ → 0.25 は 0.5 未満なので通れる
    assert grid.sum() == 1   # 壁（1）は全部でいくつ？


# ---------------------------------------------------------------- Q4（自分で書く）
def test_q4_grid_to_map_text():
    # 1. 準備: 2×3 くらいの小さなマス目を np.array で作る
    grid = np.array([[0, 1, 0], [1, 0, 1]], dtype=int)
    # 2. 実行: grid_to_map_text を呼ぶ（start と goal も決める）
    start = (0, 0)
    goal = (1, 1)
    map_text = grid_to_map_text(grid, start, goal)
    # 3. 確認: 返ってきた文字列が、手で書いた答えと同じか assert で確かめる
    assert map_text == "S#.\n#G#"


def test_q4_grid_to_map_text_errors():
    # start が壁の上のとき、ValueError になることを確かめる
    # goal が壁の上のときも確かめる
    # 書き方は、上の test_q1_load_rgb_missing_file の pytest.raises を見る
    grid = np.array([[1, 0, 0],[0, 0, 0]], dtype = int)          # 壁（1）が入った小さなマス目
    with pytest.raises(ValueError):
        grid_to_map_text(grid, (0, 0), (1, 1))   # start を壁の上にする
    with pytest.raises(ValueError):
        grid_to_map_text(grid, (1, 1), (0, 0))   # goal を壁の上にする

# ---------------------------------------------------------------- Q5-b（自分で書く）
def test_q5b_photo_to_map_text():
    # 練習用の画像 SAMPLE（data/sample_town.png）を、cell=50, start=(0, 0), goal=(7, 7) で変換する
    # 確認するとよいこと（どれか2つ以上）:
    #   - 行の数は 8、1行の文字数は 8
    #   - 左上は "S"、右下は "G"
    #   - 画像で緑や青のところが "#" になっている（画像を開いて、どのマスか確かめる）
    #   - 小さな木があるマスは、"." のまま（木はマスの半分より小さい）
    # 返ってきた文字列を行に分けるには、.splitlines() が使える（week07 の Q1）
    map_text = photo_to_map_text(SAMPLE, cell=50, start=(0, 0), goal=(7, 7))
    lines = map_text.splitlines()
    assert len(lines) == 8          # 行の数
    assert len(lines[0]) == 8       # 1行の文字数
    assert lines[0][0] == "S"        # 左上
    assert lines[7][7] == "G"   # 右下
