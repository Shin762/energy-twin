"""Tests for week 13. この週のテストは、全部自分で書く。

テストの形（week11 と同じ3段）:
    1. 準備: 答えが手で計算できるくらい、小さな入力を作る
    2. 実行: 確かめたい関数を呼ぶ
    3. 確認: assert で「こうなるはず」を書く

書く前に、自分に聞くこと:
    - ふつうに使ったとき、何が返ってくれば正しい？
    - どんな入力が来たら困る？ そのとき、どうなってほしい？

エラーになることを確かめる書き方（week11 の test_q1_load_rgb_missing_file と同じ）:
    with pytest.raises(ValueError):
        エラーになるはずの呼び出し
"""

import cv2
import numpy as np
import pytest

from cells import cell_position, load_labels, make_dataset, split_cells


# ---------------------------------------------------------------- Q1（穴埋め）
def test_q1_split_cells():
    # 準備: 4×6 ピクセルの小さな写真。cell=2 で切る
    img = np.zeros((4, 6, 3), dtype=np.uint8)
    img[0:2, 2:4] = 100   # 上の段の、左から2つ目のマスだけ明るくする
    img[2:4, 0:2] = 200   # 下の段の、一番左のマスだけ、もっと明るくする
    # 実行
    cells = split_cells(img, cell=2)
    # 確認: 手で数えた答えを書く
    assert cells.shape == (6, 2, 2, 3)          # (マスの数, 2, 2, 3)
    assert (cells[1] == 100).all()    # 明るくしたマスは、何番目？
    assert (cells[3] == 200).all()


def test_q1_split_cells_bad_input():
    tall = np.zeros((5, 6, 3), dtype=np.uint8)   # 縦だけ切れない
    with pytest.raises(ValueError):
        split_cells(tall, cell=2)

    wide = np.zeros((4, 7, 3), dtype=np.uint8)   # 横だけ切れない
    with pytest.raises(ValueError):
        split_cells(wide, cell=2)


# ---------------------------------------------------------------- Q2（自分で書く）
def test_q2_cell_position():
    # 確かめる番号は自分で選ぶ。行が変わる境目の前と後を入れると、間違いを見つけやすい
    assert cell_position(6, cols=4) == (1, 2)
    assert cell_position(0, cols=4) == (0, 0)
    assert cell_position(3, cols=4) == (0, 3)
    assert cell_position(4, cols=4) == (1, 0)
    assert cell_position(11, cols=4) == (2, 3)
    # 残りの4つを、同じ形で書く


# ---------------------------------------------------------------- Q3（自分で書く）
# 使い捨てのファイルの作り方の例（tmp_path は pytest が用意する一時フォルダ）:
#     path = tmp_path / "scores.csv"
#     path.write_text("name,score\nA,80\nB,65\n", encoding="utf-8")
def test_q3_load_labels(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("row,col,label,unsure\n0,0,1,0\n0,1,0,1\n1,0,0,0\n1,1,1,0\n", encoding="utf-8")   # A の残り3行
    labels = load_labels(path)
    assert labels.tolist() == [1, 0, 0, 1]


def test_q3_load_labels_bad_input(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("row,col,label,unsure\n0,0,1,0\n0,1,,1\n", encoding="utf-8")   # B
    with pytest.raises(ValueError):
        load_labels(path)


# ---------------------------------------------------------------- Q4（自分で書く）
# 小さな写真のファイルの作り方の例（week11 の Q1 のテストと同じ）:
#     cv2.imwrite(str(tmp_path / "tiny.png"), img)
def test_q4_make_dataset(tmp_path):
    # 準備: 縦2×横4の写真と、正解の CSV を作る
    img = np.zeros((2, 4, 3), dtype=np.uint8)
    img[0:2, 0:2] = 100     # 左のマス
    img[0:2, 2:4] = 200    # 右のマス
    image_path = tmp_path / "tiny.png"
    cv2.imwrite(str(image_path), img)      # 写真をファイルに保存する
    label_path = tmp_path / "labels.csv"
    label_path.write_text("row,col,label,unsure\n0,0,1,0\n0,1,0,0\n", encoding="utf-8")
    # 実行
    cells, labels = make_dataset(image_path, label_path, cell=2)
    # 確認
    assert cells.shape == (2, 2, 2, 3)
    assert (cells[0] == 100).all()        # 0番のマスの明るさ
    assert labels.tolist() == [1, 0]         # 0番と1番の正解


def test_q4_make_dataset_bad_input(tmp_path):
    img = np.zeros((2, 4, 3), dtype=np.uint8)     # 2マス分の写真
    image_path = tmp_path / "tiny.png"
    cv2.imwrite(str(image_path), img)
    label_path = tmp_path / "labels.csv"
    label_path.write_text("row,col,label,unsure\n0,0,1,0\n0,1,0,0\n1,0,0,0\n", encoding="utf-8")    # 正解を3行。空は作らない
    with pytest.raises(ValueError, match="2 cells but 3 labels"):
        make_dataset(image_path, label_path, cell=2)