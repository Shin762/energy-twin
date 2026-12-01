"""Week 5-6 (part 1): NumPy basics and "an image is an array of numbers".

Fill in each part so that `pytest exercises/week05/test_numpy_basics.py` passes.
Write it yourself. Ask Claude for hints, not answers.

各問の中身を自分で書いて、テストが全部通るようにする。
ルール：Q4 以降は for 文を使わずに書く（NumPy の「配列まとめて計算」に慣れるため）。
"""

import numpy as np


# ---------------------------------------------------------------- array basics
def to_kw_array(values):
    """Q1. 数値のリストを、小数（float）の NumPy 配列にして返す。

    例: to_kw_array([1, 2, 3]) -> array([1., 2., 3.])
    ヒントの方向: 配列の「型」は dtype という属性で確かめられる。
    """
    array = np.array(values, dtype=float)

    return array


def daily_energy_kwh(power_kw):
    """Q2-a. 1時間ごとの出力 [kW] の配列（24個）から、1日の発電量 [kWh] を返す。

    1時間ずっとその出力が続いたとみなす（kW × 1h = kWh）。
    例: 全部 100 kW なら 2400.0
    """
    return np.sum(power_kw)


def peak_hour(power_kw):
    """Q2-b. 出力がいちばん大きい時刻（配列の何番目か = 何時か）を返す。

    同じ最大値が複数あるときは、いちばん早い時刻。
    例: [10, 50, 30] -> 1
    """
    return np.argmax(power_kw)


def daytime_slice(power_kw):
    """Q3. 24個の配列から、8時〜17時（両端を含む）の部分だけを取り出して返す。

    例: 0〜23 が順に入った配列なら [8, 9, ..., 17]（10個）
    スライス（[開始:終了]）の「終了」は含まれない点に注意。
    """
    return power_kw[8:18]


# ---------------------------------------------------------------- vectorized math (no for)
def net_demand(demand_kw, pv_kw):
    """Q4. 需要 [kW] から太陽光発電 [kW] を引いた「正味の需要」を返す。

    ただし、太陽光の方が大きくてマイナスになる時刻は 0 にする（売電は考えない）。
    demand_kw と pv_kw は同じ長さの配列。for 文は使わない。
    例: demand=[100, 100, 100], pv=[0, 60, 150] -> [100, 40, 0]
    """
    return np.maximum(demand_kw - pv_kw, 0)


def daily_peaks(power_kw):
    """Q5. 何日分かの1時間値が1列に並んだ配列（長さ 24 × 日数）から、日ごとの最大値を返す。

    手順のイメージ:
      1. 形を (日数, 24) の2次元に変える
      2. 「行ごと」に最大値をとる
    例: 長さ 48 の配列 -> 長さ 2 の配列（1日目の最大, 2日目の最大）
    使うもの: 配列の shape、reshape、max の axis 引数
    """
    return power_kw.reshape(-1, 24).max(axis=1)


# ---------------------------------------------------------------- an image is an array
# 白黒画像 = 2次元の配列。1つの数字が1画素（ピクセル）の明るさ。
# 0 = 黒、255 = 白。型は uint8（0〜255 の整数しか入らない型）。
# 配列の形は (高さ, 幅) = (行の数, 列の数)。


def make_square_image(size, square):
    """Q6. size × size の真っ黒な画像の真ん中に、square × square の白い正方形を描いて返す。

    - 型は uint8
    - 正方形の左上の位置は (size - square) // 2 行目・列目
    例: make_square_image(4, 2) ->
        [[  0,   0,   0,   0],
         [  0, 255, 255,   0],
         [  0, 255, 255,   0],
         [  0,   0,   0,   0]]
    """
    img = np.zeros((size, size), dtype=np.uint8)
    top_left = (size - square) // 2
    img[top_left:top_left + square, top_left:top_left + square] = 255
    return img


def adjust_brightness(img, delta):
    """Q7. 画像の全画素に delta を足して明るさを変えた、新しい画像を返す。

    - 結果は 0〜255 の範囲におさめる（255 を超えたら 255、0 未満なら 0）
    - 返り値の型は uint8
    - 元の img は書き換えない
    落とし穴: uint8 のまま 200 + 100 を計算すると何になるか、先に print で確かめてみること。
    """
    new_img = img.astype(np.int16) + delta
    new_img = np.clip(new_img, 0, 255)
    return new_img.astype(np.uint8)


def crop(img, top, left, height, width):
    """Q8. 画像から、左上 (top, left) から高さ height・幅 width の長方形を切り抜いて返す。
    元の画像とは別の写しを返す

    例: 5×5 の画像で crop(img, 1, 2, 2, 3) -> 形が (2, 3) の配列
    """
    return img[top:top + height, left:left + width].copy()
