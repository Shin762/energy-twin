"""Week 13: cut aerial photos into cells and pair them with the answers.

Fill in each part so that `pytest exercises/week13` passes.
Write it yourself. Ask Claude for hints, not answers.

この週でやること：航空写真を 32×32 ピクセルのマスに切り、自分で付けた正解（建物か、そうでないか）と
組にする。week15 で AI に渡す「問題と答えのセット」になる。

    写真 --Q1--> マスの写真 256枚 ----+
                                      +--Q4--> (マスの写真, 正解) の組
    正解の CSV --Q3--> 0/1 が 256個 --+
    Q2: 「何番目のマスか」から「何行目・何列目か」を求める（間違えたマスを探すときに使う）

進め方（week11 と同じ）
- 小問は上から順番に解く。`____` を自分で埋める
- 先に test_cells.py の同じ小問を書いてから、関数を書くと、何を作るのかがはっきりする
- 小問ごとのテスト：例 `pytest exercises/week13 -k q1`

用語
- 正解（ラベル）：AI に教える答え。ここでは 建物 = 1、建物以外 = 0
- マスの順番：左上から右へ、右端まで行ったら次の行へ。0番から数える
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "week11"))
from image_map import load_rgb  # noqa: E402


# ---------------------------------------------------------------- Q1 split
def split_cells(img, cell=32):
    """Q1（穴埋め）. 写真を cell × cell ピクセルのマスに切り、全部を1つの配列にまとめて返す。

    - 512×512 の写真を cell=32 で切ると、形は (256, 32, 32, 3)。先頭の 256 がマスの数
    - 縦か横が cell で割り切れないときは ValueError を raise する
      （黙って切ると、端のピクセルが捨てられたことに気づけない）

    手順:
        1. 割り切れるかを確かめる（% は割り算の余り。割り切れるとき、余りは？）
        2. 行と列の for を重ねて、1マスずつ切り出す（week11 の Q3 と同じスライス）
        3. 切り出したマスをリストに足していき、最後に np.array で1つの配列にする

    似た例（1列に並んだ数字を、3個ずつの組に分ける。答えではない）:
        numbers = np.array([5, 1, 4, 2, 8, 6])
        if len(numbers) % 3 != 0:
            raise ValueError("cannot split into groups of 3")
        groups = []
        for i in range(len(numbers) // 3):
            groups.append(numbers[i * 3:(i + 1) * 3])
        np.array(groups)          # [[5, 1, 4], [2, 8, 6]]  形は (2, 3)
    """
    height, width = img.shape[0], img.shape[1]
    if height % cell != 0 or width % cell != 0:
        raise ValueError(f"cannot split {height}x{width} into {cell}x{cell} cells")
    cells = []
    for i in range(height // cell):
        for j in range(width // cell):
            cells.append(img[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell])
    return np.array(cells)


# ---------------------------------------------------------------- Q2 position
def cell_position(index, cols):
    """Q2（穴埋め）. index 番目のマスが、何行目・何列目かを (row, col) で返す。

    - cols は、1行にあるマスの数
    - 1行に4マスのとき（cols=4）、番号はこう並ぶ:
          0  1  2  3
          4  5  6  7
      6番は、1行目・2列目（どちらも 0 から数える）なので (1, 2)

    似た例（分を「何時間と何分」に直す。答えではない）:
        minutes = 135
        hours = minutes // 60     # 2   60分のまとまりが、いくつ入るか
        rest = minutes % 60       # 15  入りきらずに残った分
    """
    row = index // cols
    col = index % cols
    return row, col


# ---------------------------------------------------------------- Q3 labels
def load_labels(path):
    """Q3（穴埋め）. 正解の CSV を読み、label の列を 0/1 の整数の配列にして返す。

    - CSV の見出しは row,col,label,unsure。マスの順番は split_cells と同じ
    - まだ正解を付けていないマスは、label が空。1つでもあれば ValueError を raise する
      （空を 0 とみなすと、「建物以外」と教えることになってしまう）

    ヒント:
        - pandas は、空の値を NaN（数字がない、という印）として読み込む
        - 列.isna() で「空かどうか」の True / False、そのあとの .any() で「1つでも True があるか」

    似た例（テストの点数。欠席の人は空になっている。答えではない）:
        df = pd.read_csv("scores.csv")
        if df["score"].isna().any():
            raise ValueError("some scores are missing")
        scores = df["score"].to_numpy(dtype=int)
    """
    df = pd.read_csv(path)
    if df["label"].isna().any():
        raise ValueError(f"some cells are not labelled yet: {path}")
    return df["label"].to_numpy(dtype=int)


# ---------------------------------------------------------------- Q4 dataset
def make_dataset(image_path, label_path, cell=32):
    """Q4. 写真と正解の CSV を読み、(マスの写真の配列, 正解の配列) を返す。

    - Q1 と Q3 の関数を使う。写真を読むのは week11 の load_rgb（上で import 済み）
    - マスの数と正解の数が違えば ValueError を raise する
      （ずれたまま進むと、AI に間違った答えを教えてしまう）

    似た例（名前の一覧と点数の一覧を組にする。答えではない）:
        def load_class(name_path, score_path):
            names = load_names(name_path)
            scores = load_scores(score_path)
            if len(names) != len(scores):
                raise ValueError(f"{len(names)} names but {len(scores)} scores")
            return names, scores
    """
    img = load_rgb(image_path)          # 1. ファイルを読む
    cells = split_cells(img, cell)         # 2. 1の結果を渡して、小節に分ける
    labels = load_labels(label_path)        # 3. 正解を読む
    if len(cells) != len(labels):            # 4. 数が違えば止める
        raise ValueError(f"{len(cells)} cells but {len(labels)} labels")
    return cells, labels                     # 5. 2つを返す
