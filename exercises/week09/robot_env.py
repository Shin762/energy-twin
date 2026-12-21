"""Week 9-10: turn the grid world into a Gymnasium environment and let an AI learn it.

Fill in each part so that `pytest exercises/week09` passes.
Write it yourself. Ask Claude for hints, not answers.

この2週間でやること：week07 で作ったマス目の世界を、強化学習の「練習場」の形にして、
AI（Stable-Baselines3 の PPO）にゴールまでの動き方を練習させる。
最後に「でたらめ」「自分のルール」「AI」の3つの運転手を比べる。

進め方（week07 と同じ）
- 小問は上から順番に解く。1つの小問で考えることは1つだけ
- どの小問にも「似た例」がある（答えではなく、別の題材で同じ形のコード）
- 新しい書き方が初めて出てくる小問は「穴埋め」。`____` を自分で埋める
- 「読む課題」は Claude が書いたコード。確認テストに自分の言葉で答える
- 小問ごとのテスト：例 `pytest exercises/week09 -k q1a`

用語
- 状態（state）：AI に見せる「今の様子」。ここではロボットの位置を1つの番号にしたもの
- 行動（action）：AI が選ぶ動き。0=up, 1=down, 2=left, 3=right の番号
- 報酬（reward）：1歩ごとに AI に渡す点数。AI は、この合計が大きくなる動き方を覚える
- エピソード（episode）：スタートからゴール（または時間切れ）までの1回分
"""

import random
import sys
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

# week07 で自分が書いたコードを、ここから使えるようにする（Claude が書いた設定。変えなくてよい）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "week07"))
from robot_world import ACTIONS, Robot, World, parse_map, run_policy, toward_goal_policy  # noqa: E402

# 報酬の大きさ（Q3-a で使う）
GOAL_REWARD = 1.0       # ゴールに着いた
BUMP_PENALTY = -0.1     # 壁や地図の外にぶつかって動けなかった
STEP_PENALTY = -0.01    # 1歩動いた（早く着くほど良い、と AI に伝えるための小さなマイナス）


# ---------------------------------------------------------------- state
def pos_to_state(pos, width):
    """Q1-a（穴埋め）. 位置 (行, 列) を、1つの番号（状態）にして返す。

    左上から右へ、端まで行ったら次の行へ、と番号をふる。幅 4 の地図なら:
        (0, 0) -> 0   (0, 1) -> 1   (0, 2) -> 2   (0, 3) -> 3
        (1, 0) -> 4   (1, 1) -> 5   ...
        (2, 3) -> 11

    似た例（映画館の座席番号。1列に 20 席。答えではない）:
        def seat_number(row, col):
            return row * 20 + col       # 前の列の席の数をまとめて足してから、列の中の位置を足す

    置き換えるもの: 20 → width（1行のマスの数）。
    """
    row, col = pos
    return row * width + col


def state_to_pos(state, width):
    """Q1-b. Q1-a の逆。番号（状態）から、位置 (行, 列) を求めて返す。

        state_to_pos(6, 4) -> (1, 2)
        state_to_pos(11, 4) -> (2, 3)

    似た例（分を「時間と分」に分ける。答えではない）:
        def to_hours(total_minutes):
            return (total_minutes // 60, total_minutes % 60)    # 150 分 -> (2, 30)

    // は「割り算の商（あまりを捨てた答え）」、% は「割り算のあまり」。
    置き換えるもの: 60 → width。
    """
    row = state // width
    col = state % width
    return (row, col)


# ---------------------------------------------------------------- environment
class RobotEnv(gym.Env):
    """マス目の世界を、強化学習の練習場（Gymnasium の環境）にしたもの。

    Gymnasium の環境は、決まった2つのメソッドを持つ:
        reset()      -> (状態, 追加の情報)          1回分の練習を、はじめからやり直す
        step(action) -> (状態, 報酬, 終わり?, 時間切れ?, 追加の情報)   1歩進める
    この形さえ守れば、どんな AI のライブラリでも練習に使える。
    """

    def __init__(self, map_text, max_steps=50):
        """（読む課題・Claude が書いた）. 地図を読み、AI に「選べる行動」と「見える状態」を伝える。

        確認テスト（言葉で答える）:
            1. action_space が Discrete(4) なのはなぜ？ 4 は何の数？
            2. observation_space の Discrete(...) の中は、Q1 の地図なら いくつになる？ なぜ？
            3. self.robot をここで作らず None にしておくのはなぜ？（reset の役目を考える）
        """
        grid, start, goal = parse_map(map_text)
        self.world = World(grid, goal)
        self.start = start
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Discrete(self.world.height * self.world.width)
        self.robot = None

    def reset(self, seed=None, options=None):
        """Q2（穴埋め）. ロボットをスタートに戻し、(状態, {}) を返す。

        手順:
            1. 新しい Robot を、自分の world の、スタートの位置に作る
            2. ロボットの今の位置を、Q1-a で番号（状態）にする
            3. (状態, {}) を返す。{} は「追加の情報はなし」という空の辞書

        似た例（すごろくを、はじめからやり直す。答えではない）:
            def restart(self):
                self.player = Player(self.board, self.first_square)
                return self.player.square

        1行目の super().reset(seed=seed) は Gymnasium の決まりごと（乱数の準備）。消さない。
        """
        super().reset(seed=seed)
        self.robot = Robot(self.world, self.start)
        state = pos_to_state(self.robot.pos, self.world.width)
        return state, {}

    def reward_for(self, moved):
        """Q3-a. 今の1歩の報酬を返す。moved は「動けたか」（Robot.step の返り値）。

        ルール（上から順に調べる）:
            1. ゴールに着いている         -> GOAL_REWARD
            2. 動けなかった（ぶつかった）  -> BUMP_PENALTY
            3. それ以外（ふつうに1歩動いた）-> STEP_PENALTY

        似た例（ゲームの点数。答えではない）:
            def score(self, hit):
                if self.target.is_destroyed():
                    return BONUS
                elif not hit:
                    return MISS_PENALTY
                else:
                    return HIT_POINT

        ゴールかどうかは、自分の robot に聞く（week07 の Q4-c で作ったメソッド）。
        """
        if self.robot.reached_goal():
            return GOAL_REWARD
        elif not moved:
            return BUMP_PENALTY
        else:
            return STEP_PENALTY

    def step(self, action):
        """Q3-b（穴埋め）. action（0〜3 の番号）の方向に1歩動き、5つの値を返す。

        手順:
            1. 番号を動きの名前にする。ACTIONS は ("up", "down", "left", "right") なので、
               ACTIONS[1] は "down"。その名前で robot を1歩動かし、動けたかを受け取る
            2. Q3-a で報酬を求める
            3. terminated（終わり?）: ゴールに着いたか
            4. truncated（時間切れ?）: 歩数が max_steps に達したか
            5. 今の位置を番号（状態）にする
        """
        moved = self.robot.step(ACTIONS[action])
        reward = self.reward_for(moved)
        terminated = self.robot.reached_goal()
        truncated = self.robot.steps >= self.max_steps
        state = pos_to_state(self.robot.pos, self.world.width)
        return state, reward, terminated, truncated, {}


# ---------------------------------------------------------------- drivers
def random_policy(world, pos):
    """Q4. でたらめに動く運転手。ACTIONS の中から1つを、でたらめに選んで返す。

    week07 の toward_goal_policy と同じ形（world と pos を受け取り、動きの名前を返す）。
    world と pos は受け取るだけで、使わなくてよい。

    似た例（サイコロ。答えではない）:
        import random
        def roll(dice_faces):
            return random.choice(dice_faces)    # ("1", "2", ..., "6") から1つを選ぶ

    random.choice は、タプルやリストから1つをでたらめに選ぶ関数。
    """
    return random.choice(ACTIONS)


def evaluate(policy, map_text, episodes=20, max_steps=50):
    """Q5（穴埋め）. 運転手 policy を episodes 回走らせて、(成功率, 平均歩数) を返す。

    - 成功率: ゴールに着けた回数 ÷ episodes（0.0〜1.0）
    - 平均歩数: 全部の回の歩数の合計 ÷ episodes
    - 毎回、新しい Robot をスタートに置いてから走らせる
    - 走らせるのは week07 の run_policy（ゴールに着いたら True を返す）

    似た例（テストの平均点と合格率。答えではない）:
        passed = 0
        total = 0
        for score in scores:
            if score >= 60:
                passed = passed + 1
            total = total + score
        return passed / len(scores), total / len(scores)
    """
    grid, start, goal = parse_map(map_text)
    world = World(grid, goal)
    successes = 0
    total_steps = 0
    for _ in range(episodes):
        robot = Robot(world, start)
        if run_policy(robot, policy, max_steps=max_steps):
            successes = successes + 1
        total_steps = total_steps + robot.steps
    return successes / episodes, total_steps / episodes


# ---------------------------------------------------------------- AI
def train_agent(map_text, timesteps=10000, seed=0, max_steps=50):
    """Q6（穴埋め）. 地図の練習場で、AI（PPO）に timesteps 歩ぶん練習させて返す。

    手順:
        1. 練習場（Q2・Q3 の RobotEnv）を作る
        2. AI を作る: PPO("MlpPolicy", 練習場, seed=seed, verbose=0)
           "MlpPolicy" は AI の頭の形（小さなニューラルネットワーク）の名前。今は気にしなくてよい
           seed は乱数の種。同じ seed なら毎回同じ練習結果になる
        3. 練習させる: model.learn(total_timesteps=何歩ぶん練習するか)
        4. 練習した AI（model）を返す

    似た例（犬にお手を教える。答えではない。Python のコードとしては動かない）:
        def teach_dog(trick, days):
            room = TrainingRoom(trick)          # 練習場を作る
            dog = Dog("shiba", room)            # 犬を練習場に連れてくる
            dog.practice(total_days=days)       # 練習させる
            return dog

    練習には 20〜60 秒くらいかかる。
    """
    env = RobotEnv(map_text, max_steps=max_steps)
    model = PPO("MlpPolicy", env, seed=seed, verbose=0)
    model.learn(total_timesteps=timesteps)
    return model


def make_ai_policy(model, width):
    """Q7（読む課題・Claude が書いた）. 練習した AI を、week07 の運転手の形にして返す。

    week07 の run_policy は「policy(world, pos) を呼ぶと動きの名前が返る関数」を受け取る。
    AI（model）は「状態の番号を渡すと、行動の番号を返す」ので、形がちがう。
    そこで、形を変換する関数を中で作って、それを返す（関数を返す関数）。

    確認テスト（言葉で答える）:
        1. ai_policy の中で pos_to_state を呼んでいるのはなぜ？
        2. ACTIONS[int(action)] は何をしている？
        3. deterministic=True を False にすると、AI の動き方はどう変わりそう？
        4. make_ai_policy が返すのは、ai_policy を「呼んだ結果」？ それとも「関数そのもの」？
           （week07 の「関数を引数として渡す」の話を思い出す）
    """

    def ai_policy(world, pos):
        state = pos_to_state(pos, width)
        action, _ = model.predict(state, deterministic=True)
        return ACTIONS[int(action)]

    return ai_policy


if __name__ == "__main__":
    # 全部解けたら、プロジェクトのフォルダで実行してみる:
    #     python exercises/week09/robot_env.py
    # 3つの運転手を、2つの地図で比べる。AI の練習があるので1〜2分かかる。
    MAPS = {
        "open": """
        S...
        ....
        ...G
        """,
        "bad": """
        S...
        ###.
        #..G
        """,
    }
    for name, text in MAPS.items():
        width = len(text.strip().splitlines()[0].strip())
        model = train_agent(text)
        drivers = {
            "random": random_policy,
            "rule": toward_goal_policy,
            "ai": make_ai_policy(model, width),
        }
        print(f"--- map: {name}")
        for driver_name, policy in drivers.items():
            rate, steps = evaluate(policy, text)
            print(f"{driver_name:>6}: success {rate:.0%}, average steps {steps:.1f}")
