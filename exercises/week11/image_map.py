"""Week 11: turn an aerial photo into a grid map for the robot.

Fill in each part so that `pytest exercises/week11` passes.
Write it yourself. Ask Claude for hints, not answers.

この週でやること：航空写真（の練習用ダミー画像）を、week07 の parse_map が読める
文字の地図（# と . と S と G）にする。12週目の卒業課題で、本物の航空写真に使う部品になる。

    画像ファイル --Q1--> RGB の配列 --Q2--> 通れない場所のマスク --Q3--> 0/1 のマス目 --Q4--> 文字の地図

進め方（week07・week09 と同じ）
- 小問は上から順番に解く。1つの小問で考えることは1つだけ
- どの小問にも「似た例」がある（答えではなく、別の題材で同じ形のコード）
- 新しい書き方が初めて出てくる小問は「穴埋め」。`____` を自分で埋める
- 小問ごとのテスト：例 `pytest exercises/week11 -k q1`

新しいこと：テストを自分で書く
- Q1・Q2 のテストは Claude が書いた。test_image_map.py を読んで、テストの形をつかむ
- Q3 以降のテストは、test_image_map.py の下の方に、自分で書く（最初は穴埋め）

用語
- マスク（mask）：画像と同じ形の、True / False の配列。「条件に合うピクセルは True」という印
- ピクセル：画像の1つの点。カラー画像では、1つのピクセルが (赤, 緑, 青) の3つの数を持つ
"""

import cv2
import numpy as np


# ---------------------------------------------------------------- Q1 load
def load_rgb(path):
    """Q1（穴埋め）. 画像ファイルを読み込み、(赤, 緑, 青) の順の配列にして返す。

    OpenCV の決まりごと（つまずきやすい）:
        - cv2.imread は、色を (青, 緑, 赤) の順で返す（BGR）。matplotlib や NumPy の
          ふつうの順 (赤, 緑, 青)（RGB）とは逆なので、cv2.cvtColor で並べ替える
        - cv2.imread は、ファイルが見つからなくても、エラーにならずに None を返す。
          気づかずに進むと、あとで分かりにくいエラーになるので、ここで止める

    手順:
        1. cv2.imread で読む。path は Path でも文字列でも来るので、str(path) で文字列にして渡す
        2. 読めなかった（None だった）ら FileNotFoundError を raise する
        3. BGR を RGB に並べ替えて返す

    似た例（辞書から値を取る。見つからなければ None が返る。答えではない）:
        price = prices.get(name)
        if price is None:
            raise KeyError(f"no price for {name}")
        return round(price * 1.1)
    """
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- Q2 colour masks
def green_mask(img, margin=30):
    """Q2-a（穴埋め）. 緑っぽいピクセル（公園・木）を True にしたマスクを返す。

    「緑っぽい」= 緑が、赤より margin 以上大きく、青より margin 以上大きい。

    手順:
        1. 赤・緑・青を、それぞれ2次元の配列として取り出す。img[:, :, 0] が赤
        2. .astype(int) で、ふつうの整数に直す（下の「注意」）
        3. 2つの条件を & でつなぐ

    注意（week05 のオーバーフローの話）:
        img は uint8（0〜255）。そのまま r + margin を計算すると、250 + 30 が 24 になってしまい、
        「赤が 250 もあるのに、緑の方が大きい」とまちがえる。.astype(int) で先に直しておく。

    似た例（気温の配列から「真夏日」を探す。答えではない）:
        temps = data[:, :, 0].astype(int)
        humid = data[:, :, 1].astype(int)
        return (temps >= 30) & (humid > 70)

    & は「配列の、ピクセルごとの and」。ふつうの and は配列には使えない。
    """
    r = img[:, :, 0].astype(int)
    g = img[:, :, 1].astype(int)
    b = img[:, :, 2].astype(int)
    return (g > r + margin) & (g > b + margin)


def blue_mask(img, margin=30):
    """Q2-b. 青っぽいピクセル（川・池）を True にしたマスクを返す。

    「青っぽい」= 青が、赤より margin 以上大きく、緑より margin 以上大きい。
    Q2-a とまったく同じ形。主役を緑から青に入れ替えるだけ。
    """
    r = img[:, :, 0].astype(int)
    g = img[:, :, 1].astype(int)
    b = img[:, :, 2].astype(int)
    return (b > r + margin) & (b > g + margin)


def blocked_mask(img, margin=30):
    """Q2-c. 通れないピクセル（緑っぽい、または青っぽい）を True にしたマスクを返す。

    似た例（真夏日、または大雨の日。答えではない）:
        return hot_days(data) | rainy_days(data)

    | は「配列の、ピクセルごとの or」。Q2-a・Q2-b の関数を呼んで、| でつなぐ。margin も渡す。
    """
    return green_mask(img, margin) | blue_mask(img, margin)


# ---------------------------------------------------------------- Q3 grid
def mask_to_grid(mask, cell, threshold=0.5):
    """Q3（穴埋め）. マスクを cell × cell ピクセルのマスに区切り、0/1 のマス目（2次元の配列）にして返す。

    - マスの中で、通れないピクセルの割合が threshold 以上なら 1（壁）、それ未満なら 0（通れる）
    - 400×400 のマスクを cell=50 で区切ると、8×8 のマス目になる

    手順:
        1. マス目の行の数・列の数を求める（// は割り算の商。week09 の Q1-b）
        2. 行と列の for を重ねて、1マスずつ見る（week07 の Q1 と同じ形）
        3. そのマスの部分を、スライスで切り出す（week05 の crop と同じ形）
        4. 切り出した部分の .mean() が、通れないピクセルの割合（True は 1、False は 0 として平均）

    似た例（教室の座席表。4人×4人の班ごとに、出席している人の割合を求める。答えではない）:
        rows = attendance.shape[0] // 4
        for i in range(rows):
            for j in range(cols):
                team = attendance[i * 4:(i + 1) * 4, j * 4:(j + 1) * 4]
                ratio = team.mean()
    """
    rows = mask.shape[0] // cell
    cols = mask.shape[1] // cell
    grid = np.zeros((rows, cols), dtype=int)
    for i in range(rows):
        for j in range(cols):
            block = mask[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell]
            if block.mean() >= threshold:
                grid[i, j] = 1
    return grid


# ---------------------------------------------------------------- Q4 text
def grid_to_map_text(grid, start, goal):
    r"""Q4. 0/1 のマス目を、week07 の parse_map が読める文字の地図にして返す。

    - 1 は "#"、0 は "."。start の位置は "S"、goal の位置は "G"
    - 行は "\n"（改行）でつなぐ。最後の行のあとに改行はいらない
    - start か goal が壁（1）の上なら ValueError を raise する

        grid_to_map_text(np.array([[0, 1], [0, 0]]), (0, 0), (1, 1)) -> "S#\n.G"

    似た例（座席表を文字にする。1 は予約済み "x"、0 は空き "o"、自分の席は "M"。答えではない）:
        def seats_to_text(seats, mine):
            if seats[mine] == 1:
                raise ValueError("my seat is already taken")
            lines = []
            for i in range(seats.shape[0]):
                line = ""
                for j in range(seats.shape[1]):
                    if (i, j) == mine:
                        line = line + "M"
                    elif seats[i, j] == 1:
                        line = line + "x"
                    else:
                        line = line + "o"
                lines.append(line)
            return "\n".join(lines)

    "\n".join(lines) は、リストの文字列を、改行をはさんで1つにつなぐ書き方。
    """
    if grid[start] == 1:
        raise ValueError("start position is blocked")
    if grid[goal] == 1:
        raise ValueError("goal position is blocked")
    lines = []
    for i in range(grid.shape[0]):
        line = ""
        for j in range(grid.shape[1]):
            if (i, j) == start:
                line = line + "S"
            elif (i, j) == goal:
                line = line + "G"
            elif grid[i, j] == 1:
                line = line + "#"
            else:
                line = line + "."
        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------- Q5 pipeline
def photo_to_map_text(path, cell, start, goal, margin=30, threshold=0.5):
    """Q5-b. 画像ファイルから、文字の地図までを1回で作って返す（Q1〜Q4 をつなぐ）。

    似た例（料理。洗う → 切る → 焼く → 盛り付ける。答えではない）:
        def cook(vegetable):
            washed = wash(vegetable)
            pieces = cut(washed)
            cooked = fry(pieces)
            return serve(cooked)

    前の関数の返したものを、次の関数に渡していく。
    margin は Q2-c に、threshold は Q3 に渡す。
    """
    img = load_rgb(path)
    mask = blocked_mask(img, margin)
    grid = mask_to_grid(mask, cell, threshold)
    return grid_to_map_text(grid, start, goal)


if __name__ == "__main__":
    # 全部解けたら、プロジェクトのフォルダで実行してみる:
    #     python exercises/week11/image_map.py
    # 練習用の画像（data/sample_town.png）を、文字の地図にして表示する。
    from pathlib import Path

    sample = Path(__file__).resolve().parent / "data" / "sample_town.png"
    print(photo_to_map_text(sample, cell=50, start=(0, 0), goal=(7, 7)))
