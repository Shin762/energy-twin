"""Week 7-8: classes, exceptions and animation with a grid-world robot.

Fill in each part so that `pytest exercises/week07` passes.
Write it yourself. Ask Claude for hints, not answers.

各問の中身を自分で書いて、`pytest exercises/week07` が全部通るようにする。

この2週間で作るもの：マス目の世界を動くロボット。
9–10週目には、この世界をそのまま「AI が練習する場所」に使う。

決まりごと（全問共通）
- 位置は (行, 列) のタプル。左上が (0, 0)。行は下に行くほど増え、列は右に行くほど増える
- 地図は NumPy の2次元配列。0 = 通れる床、1 = 壁
- 動きは "up" / "down" / "left" / "right" の4つの文字列
"""

import numpy as np

ACTIONS = ("up", "down", "left", "right")


# ---------------------------------------------------------------- map
def parse_map(text):
    """Q1. 文字で描いた地図を読み取り、(grid, start, goal) のタプルを返す。

    text の例（前後の空行や、各行の前後の空白は無視する）:
        S..#
        .#..
        ...G

    - "#" は壁（1）、"."・"S"・"G" は床（0）
    - grid: int の NumPy 配列。上の例なら shape は (3, 4)
    - start: "S" の位置。上の例なら (0, 0)
    - goal: "G" の位置。上の例なら (2, 3)
    - "S" か "G" が地図にないときは ValueError を出す
    - 行ごとに長さがちがう（四角形になっていない）ときも ValueError を出す

    ヒントの方向: 文字列を行に分けるメソッドと、前後の空白を取るメソッドがある。
    """
    lines = text.strip().splitlines()
    lines = [line.strip() for line in lines]
    for line in lines:
        if len(line) != len(lines[0]):
            raise ValueError("All rows must have the same length.")

    grid = []
    start = None
    goal = None
    for i in range(len(lines)):
        row = []
        for j in range(len(lines[i])):
            if lines[i][j] == "S":
                start = (i, j)
            elif lines[i][j] == "G":
                goal = (i, j)
            if lines[i][j] == "#":
                row.append(1)
            else:
                row.append(0)
        grid.append(row)

    if start is None or goal is None:
        raise ValueError("Start or goal position not found in the map.")
    return np.array(grid), start, goal

# ---------------------------------------------------------------- world
class World:
    """Q2. マス目の世界を表すクラス。

    - World(grid, goal) で作る。属性 grid・goal・height（行の数）・width（列の数）を持つ
    - goal が地図の外、または壁の上なら ValueError を出す
    - in_bounds(pos): pos が地図の内側なら True
    - is_wall(pos): pos が壁なら True（地図の外のときは考えなくてよい）
    - is_free(pos): pos が「地図の内側」かつ「壁ではない」なら True
    - is_goal(pos): pos がゴールなら True

    例（Q1 の地図）:
        world = World(grid, (2, 3))
        world.height -> 3、world.width -> 4
        world.is_free((0, 3)) -> False（壁）
        world.is_free((-1, 0)) -> False（地図の外）
    """

    def __init__(self, grid, goal):
        raise NotImplementedError


# ---------------------------------------------------------------- move
def move(pos, action):
    """Q3. pos から action の方向に1マス進んだ位置を返す。

    壁や地図の外かどうかは気にしない（それは World の仕事）。
    例:
        move((2, 3), "up")    -> (1, 3)
        move((2, 3), "right") -> (2, 4)
        move((0, 0), "left")  -> (0, -1)   ← 地図の外でもそのまま返す
    action が ACTIONS のどれでもないときは ValueError を出す。
    """
    raise NotImplementedError


# ---------------------------------------------------------------- robot
class Robot:
    """Q4. 世界の中を動くロボット。

    - Robot(world, start) で作る。start が通れない場所なら ValueError を出す
    - 属性:
        world  … 動いている World
        pos    … 今の位置
        steps  … step() を呼んだ回数（はじめは 0）
        path   … 通った位置のリスト。はじめは [start]
    - step(action): move() で次の位置を求め、
        通れる場所なら進む。壁や地図の外なら、その場にとどまる。
        どちらの場合も steps を 1 増やし、path に「step 後の今の位置」を足す。
        進めたら True、とどまったら False を返す。
    - reached_goal(): 今の位置がゴールなら True

    例（Q1 の地図、スタート (0, 0)）:
        robot.step("left")  -> False（地図の外なので動かない）
        robot.step("right") -> True （(0, 1) に進む）
        robot.path          -> [(0, 0), (0, 0), (0, 1)]
    """

    def __init__(self, world, start):
        raise NotImplementedError


# ---------------------------------------------------------------- policy
def run_policy(robot, policy, max_steps=100):
    """Q5. 「次にどう動くか」を決める関数 policy にしたがって、ロボットを動かす。

    - policy は policy(world, pos) の形で呼ぶと、動き（"up" など）を1つ返す関数
    - ゴールに着くか、steps が max_steps に達したら止める
    - ゴールに着いたら True、着けなかったら False を返す
    - はじめからゴールにいるなら、1歩も動かずに True

    ポイント: 関数も、数値や文字列と同じように引数として渡せる。
    9–10週目では、この policy のところに「学習した AI」を入れる。
    """
    raise NotImplementedError


def toward_goal_policy(world, pos):
    """Q6. 「ゴールの方へまっすぐ向かう」ルールの policy。

    ルール:
    1. 今の行とゴールの行がちがうなら、ゴールの行に近づく方向（"up" か "down"）
    2. 行が同じなら、ゴールの列に近づく方向（"left" か "right"）
    壁のことは考えない（考えないとどうなるかを、テストで確かめる）。

    例: pos (0, 0)、goal (2, 3) -> "down"
        pos (2, 0)、goal (2, 3) -> "right"
    """
    raise NotImplementedError


# ---------------------------------------------------------------- picture
def world_to_image(world, pos):
    """Q7-a. 世界とロボットの位置を、1枚の画像（2次元配列）にして返す。

    - 床 0、壁 1、ゴール 2、ロボット 3 の int 配列
    - ロボットがゴールの上にいるときは 3（ロボット）にする
    - world.grid そのものを書き換えてはいけない

    ポイント: 週5で見た「画像は数字の配列」をそのまま使う。
    plt.imshow(world_to_image(world, pos)) で表示できる。
    """
    raise NotImplementedError


def save_animation(world, path, out_path):
    """Q7-b. ロボットの通り道 path を、GIF アニメーションにして out_path に保存する。

    - path の位置1つにつき1コマ（コマ数 = len(path)）
    - 各コマは world_to_image() の画像を表示したもの
    - 保存先のフォルダがなければ作る

    使うもの（名前だけ）: matplotlib.animation の FuncAnimation と PillowWriter、
    pathlib.Path の mkdir。
    """
    raise NotImplementedError


if __name__ == "__main__":
    # 全部解けたら実行してみる: python exercises/week07/robot_world.py
    # out/robot.gif ができるので、開いてロボットが動くのを見る。
    MAP = """
    S...
    .##.
    ...G
    """
    grid, start, goal = parse_map(MAP)
    world = World(grid, goal)
    robot = Robot(world, start)
    print("reached:", run_policy(robot, toward_goal_policy))
    save_animation(world, robot.path, "out/robot.gif")
    print("saved out/robot.gif")
