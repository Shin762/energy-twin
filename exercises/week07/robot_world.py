"""Week 7-8: classes, exceptions and animation with a grid-world robot.

Fill in each part so that `pytest exercises/week07` passes.
Write it yourself. Ask Claude for hints, not answers.

この2週間で作るもの：マス目の世界を動くロボット。
9–10週目には、この世界をそのまま「AI が練習する場所」に使う。

進め方（2026-12-04 に作り直し）
- 1つの小問（Q2-a、Q2-b …）で考えることは1つだけ。上から順番に解く
- どの小問にも「似た例」がある。答えではなく、別の題材で同じ形のコード。
  「置き換えるもの」を見ながら、自分の問題に書き換える
- 新しい書き方が初めて出てくる小問は「穴埋め」になっている。`____` を自分で埋める
  （埋めないまま動かすと NameError: name '____' is not defined になる）
- 小問ごとにテストがある。たとえば Q2-a だけなら `pytest exercises/week07 -k q2a`

決まりごと（全問共通）
- 位置は (行, 列) のタプル。左上が (0, 0)。行は下に行くほど増え、列は右に行くほど増える
- 地図は NumPy の2次元配列。0 = 通れる床、1 = 壁
- 動きは "up" / "down" / "left" / "right" の4つの文字列
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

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
    """Q2. マス目の世界を表すクラス。Q2-a 〜 Q2-f の6つの小問に分かれている。

    使い方の例（Q1 の地図）:
        grid, start, goal = parse_map(...)
        world = World(grid, goal)
        world.height -> 3、world.width -> 4
        world.is_free((0, 3)) -> False（壁）
    """

    def __init__(self, grid, goal):
        """Q2-a（穴埋め）. 受け取ったものを、属性として覚えておく。

        持たせる属性:
            grid   … 受け取った地図
            goal   … 受け取ったゴールの位置
            height … 行の数
            width  … 列の数

        似た例（本棚のクラス。答えではない）:
            class Bookshelf:
                def __init__(self, books, owner):
                    self.books = books          # 受け取ったものをそのまま覚える
                    self.owner = owner
                    self.count = len(books)     # 受け取ったものから計算して覚える

        置き換えるもの: books → grid、owner → goal。
        height と width は「grid から計算して覚える」方。
        week05 で配列の形を調べたときの属性（shape）を思い出す。
        shape は (行の数, 列の数) のタプルなので、[0] と [1] で取り出せる。

        Q2-f は、この下に足していく（今は Q2-a だけでよい）。
        """
        self.grid = grid
        self.goal = goal
        self.height = len(grid)
        self.width = len(grid[0])

        if not self.is_free(goal):
            raise ValueError("Goal position is out of bounds or on a wall.")

    def in_bounds(self, pos):
        """Q2-b（穴埋め）. pos が地図の内側なら True、外なら False を返す。

        「内側」とは: 行が 0 以上 height 未満、かつ、列が 0 以上 width 未満。

        似た例（カレンダーの日付が正しいか。答えではない）:
            def is_valid_date(date):
                month, day = date               # タプルを2つの変数に分ける
                return 1 <= month <= 12 and 1 <= day <= 31

        ポイント:
        - `month, day = date` のように、タプルは「左に変数を並べる」と1行で分けられる
        - `1 <= month <= 12` のように、比べる式はつなげて書ける
        - `and` で「両方とも」を表す
        - 比べた結果（True か False）を、そのまま return できる
        置き換えるもの: month → row、day → col。
        「以上」は <=、「未満」は < になる点に注意（未満には = が付かない）。
        属性は、メソッドの中では self.height のように self. を付けて使う。
        """
        row, col = pos
        return 0 <= row < self.height and 0 <= col < self.width

    def is_wall(self, pos):
        """Q2-c. pos が壁なら True を返す（地図の外のときは考えなくてよい）。

        似た例（映画館の座席表。1 = 予約済み。答えではない）:
            def is_reserved(self, seat):
                row, col = seat
                return self.seats[row, col] == 1

        NumPy の2次元配列は、[行, 列] で1マスを取り出せる。
        置き換えるもの: seats → grid、seat → pos。
        """
        row, col = pos
        return self.grid[row, col] == 1

    def is_free(self, pos):
        """Q2-d. pos が「地図の内側」かつ「壁ではない」なら True を返す。

        Q2-b と Q2-c で作ったメソッドを、このメソッドの中から呼んで使う。
        自分のクラスのメソッドは self.メソッド名(...) で呼べる。

        似た例（答えではない）:
            def can_sit(self, seat):
                return self.exists(seat) and not self.is_reserved(seat)

        注意: 順番が大事。地図の外の位置で is_wall を先に呼ぶと、
        grid の外を見に行ってエラーになったり、反対側の端を見たりする。
        `and` は左が False なら右を調べない。だから in_bounds を左に書く。
        """
        return self.in_bounds(pos) and not self.is_wall(pos)

    def is_goal(self, pos):
        """Q2-e. pos がゴールなら True を返す。

        タプルどうしは == で比べられる。例: (2, 3) == (2, 3) は True。
        ゴールの位置は、Q2-a で属性として覚えてある。
        """
        return pos == self.goal

    # Q2-f. __init__ の最後に、ゴールのチェックを足す（新しいメソッドは作らない）。
    #
    # - goal が地図の外、または壁の上なら ValueError を出す
    # - Q2-d の is_free がそのまま使える（「通れる場所でなければエラー」）
    #
    # 似た例（答えではない）:
    #     class Theater:
    #         def __init__(self, seats, my_seat):
    #             self.seats = seats
    #             if not self.can_sit(my_seat):
    #                 raise ValueError("this seat is not available")
    #
    # 注意: チェックは、属性（self.grid など）を全部覚えたあとに書く。
    # 先に書くと、is_free の中で使う self.height がまだ無くてエラーになる。


# ---------------------------------------------------------------- move
def move(pos, action):
    """Q3-a, Q3-b. pos から action の方向に1マス進んだ位置を返す。

    壁や地図の外かどうかは気にしない（それは World の仕事）。
        move((2, 3), "up")    -> (1, 3)   行が1つ減る
        move((2, 3), "down")  -> (3, 3)   行が1つ増える
        move((2, 3), "left")  -> (2, 2)   列が1つ減る
        move((2, 3), "right") -> (2, 4)   列が1つ増える
        move((0, 0), "left")  -> (0, -1)  地図の外でもそのまま返す

    Q3-a: 4つの方向を if / elif で書く。
    Q3-b: 4つのどれでもないとき（たとえば "jump"）は ValueError を出す。
          if / elif の最後に else を付ける。

    似た例（エレベーター。答えではない）:
        def next_position(floor, room, button):
            if button == "up":
                return (floor + 1, room)
            elif button == "down":
                return (floor - 1, room)
            else:
                raise ValueError("unknown button")

    まず `row, col = pos` で分けてから、新しいタプルを作って return する。
    """
    row, col = pos
    if action == "up":
        return (row - 1, col)
    elif action == "down":
        return (row + 1, col)
    elif action == "left":
        return (row, col - 1)
    elif action == "right":
        return (row, col + 1)
    else:
        raise ValueError(f"Unknown action: {action}")


# ---------------------------------------------------------------- robot
class Robot:
    """Q4. 世界の中を動くロボット。Q4-a 〜 Q4-d の4つの小問に分かれている。

    使い方の例（Q1 の地図、スタート (0, 0)）:
        robot = Robot(world, (0, 0))
        robot.step("left")  -> False（地図の外なので動かない）
        robot.step("right") -> True （(0, 1) に進む）
        robot.path          -> [(0, 0), (0, 0), (0, 1)]
    """

    def __init__(self, world, start):
        """Q4-a（穴埋め）. 属性を用意する。

            world … 動いている World
            pos   … 今の位置。はじめは start
            steps … step() を呼んだ回数。はじめは 0
            path  … 通った位置のリスト。はじめは start が1つだけ入ったリスト

        Q2-a と同じ形。違うのは、「受け取っていないもの」（steps）も、
        自分で決めた最初の値で覚えておくところ。

        Q4-b: この下に、start のチェックを足す（Q2-f と同じ形）。
              start が通れない場所（壁・地図の外）なら ValueError を出す。
              通れるかどうかは、world が知っている（world の is_free が使える）。
        """
        self.world = world
        self.pos = start
        self.steps = 0
        self.path = [start]

        if not self.world.is_free(start):
            raise ValueError("Start position is out of bounds or on a wall.")

    def reached_goal(self):
        """Q4-c. 今の位置がゴールなら True を返す。

        ゴールかどうかは world が知っている。自分の world に聞けばよい。
        「属性に入っている物の、メソッドを呼ぶ」ときは . を2回つなぐ。

        似た例（答えではない）:
            class Student:
                def __init__(self, school, name):
                    self.school = school
                    self.name = name

                def is_enrolled(self):
                    return self.school.has_student(self.name)
        """
        return self.world.is_goal(self.pos)

    def step(self, action):
        """Q4-d（穴埋め）. action の方向に1歩動こうとする。

        手順:
            1. move() で、次の位置を求める
            2. 次の位置が通れるなら、今の位置を次の位置にする
            3. 通れても通れなくても、steps を 1 増やす
            4. 通れても通れなくても、path の最後に「今の位置」を足す
            5. 進めたら True、とどまったら False を返す

        注意: 4 で足すのは「動いたあとの今の位置」。動けなかったときは、
        同じ位置がもう一度 path に入る（上の使い方の例の path を見る）。
        """
        next_pos = move(self.pos, action)
        moved = self.world.is_free(next_pos)
        if moved:
            self.pos = next_pos
        self.steps = self.steps + 1  # 今の steps より 1 大きい数
        self.path.append(self.pos)
        return moved


# ---------------------------------------------------------------- policy
def run_policy(robot, policy, max_steps=100):
    """Q5（穴埋め）. 「次にどう動くか」を決める関数 policy にしたがって、ロボットを動かす。

    - policy は policy(world, pos) の形で呼ぶと、動き（"up" など）を1つ返す関数
    - ゴールに着くか、steps が max_steps に達したら止める
    - ゴールに着いたら True、着けなかったら False を返す
    - はじめからゴールにいるなら、1歩も動かずに True

    関数も、数や文字列と同じように、引数として渡せる。
    受け取った関数は、ふつうの関数と同じように policy(...) で呼べる。

    似た例（植物に水をやる。答えではない）:
        def grow(plant, watering_rule, max_days=30):
            while plant.days < max_days:
                if plant.is_flowering():
                    return True
                amount = watering_rule(plant.height)
                plant.water(amount)
            return plant.is_flowering()

    ポイント:
    - while は「条件が True のあいだ、くり返す」
    - ゴールのチェックは、動く「前」にする。こうすると、はじめからゴールにいるときは
      1歩も動かずに True を返せる
    - 9–10週目では、この policy のところに「学習した AI」を入れる
    """
    while robot.steps < max_steps:
        if robot.reached_goal():
            return True
        action = policy(robot.world, robot.pos)
        robot.step(action)
    return robot.reached_goal()


def toward_goal_policy(world, pos):
    """Q6-a, Q6-b（Q6-c, Q6-d はテストで確かめるだけ）. 「ゴールの方へまっすぐ向かう」ルールの policy。

    ルール:
    Q6-a: 今の行とゴールの行がちがうなら、ゴールの行に近づく方向（"up" か "down"）
    Q6-b: 行が同じなら、ゴールの列に近づく方向（"left" か "right"）
    壁のことは考えない（考えないとどうなるかを、Q6-d のテストで確かめる）。

        pos (0, 0)、goal (2, 3) -> "down"   （ゴールの行の方が大きい = 下）
        pos (2, 0)、goal (2, 3) -> "right"  （行は同じ。ゴールの列の方が大きい = 右）

    似た例（エアコン。答えではない）:
        def aircon_mode(room_temp, target_temp):
            if room_temp < target_temp:
                return "heat"
            elif room_temp > target_temp:
                return "cool"
            else:
                return "fan"

    ゴールの位置は world.goal。pos と同じように (行, 列) に分けてから比べる。
    「行が下へ行くほど増える」ので、ゴールの行の方が大きいときは "down"。
    """
    row, col = pos
    goal_row, goal_col = world.goal

    if row < goal_row:
        return "down"
    elif row > goal_row:
        return "up"
    elif col < goal_col:
        return "right"
    else:
        return "left"


# ---------------------------------------------------------------- picture
def world_to_image(world, pos):
    """Q7-a. 世界とロボットの位置を、1枚の画像（2次元配列）にして返す。

    - 床 0、壁 1、ゴール 2、ロボット 3 の int 配列
    - ロボットがゴールの上にいるときは 3（ロボット）にする
    - world.grid そのものを書き換えてはいけない

    手順:
        1. world.grid の「写し」を作る（week05 の crop と同じ道具）
        2. 写しの、ゴールの位置を 2 にする
        3. 写しの、ロボットの位置を 3 にする
        4. 写しを返す

    似た例（座席表に印をつける。答えではない）:
        def mark_my_seat(seats, my_seat):
            picture = seats.copy()
            picture[my_seat] = 9        # タプルの位置で、そのマスを書き換えられる
            return picture

    考えてほしいこと: 2 と 3 の順番を逆にすると、ロボットがゴールの上にいるとき
    何が表示される？
    """
    picture = world.grid.copy()
    picture[world.goal] = 2
    picture[pos] = 3
    return picture


def save_animation(world, path, out_path):
    """Q7-b（読む課題）. ロボットの通り道 path を、GIF アニメーションにして保存する。

    このコードは Claude が書いた。自分で書く必要はない。
    Q7-a ができれば、このままでテストが通る。

    課題: 下の確認テストに、自分の言葉で答える（コードは変えなくてよい）。
        1. out_path.parent.mkdir(parents=True, exist_ok=True) は何をしている？
           parents=True と exist_ok=True を消すと、どんなときに困る？
        2. update(frame) の frame には、何が順番に入ってくる？
           （ヒント: FuncAnimation の frames=len(path)）
        3. 1コマごとに画像を作り直さず、image.set_data で中身だけ入れ替えているのはなぜ？
        4. vmin=0, vmax=3 を消すと、どんなコマで色がおかしくなる？（week05 の imshow の話）
        5. 最後の plt.close(fig) を消すと、何が起きる？（week05 の Q12 の話）
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots()
    image = ax.imshow(world_to_image(world, path[0]), vmin=0, vmax=3)
    ax.set_xticks([])
    ax.set_yticks([])

    def update(frame):
        image.set_data(world_to_image(world, path[frame]))
        ax.set_title(f"step {frame}")
        return [image]

    animation = FuncAnimation(fig, update, frames=len(path), interval=300)
    animation.save(out_path, writer=PillowWriter(fps=3))
    plt.close(fig)


if __name__ == "__main__":
    # 全部解けたら、プロジェクトのフォルダで実行してみる:
    #     python exercises/week07/robot_world.py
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
