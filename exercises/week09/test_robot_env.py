import pytest

from robot_env import (
    ACTIONS,
    BUMP_PENALTY,
    GOAL_REWARD,
    STEP_PENALTY,
    RobotEnv,
    evaluate,
    make_ai_policy,
    pos_to_state,
    random_policy,
    state_to_pos,
    toward_goal_policy,
    train_agent,
)
from robot_world import Robot, run_policy

OPEN_MAP = """
S...
....
...G
"""

BAD_MAP = """
S...
###.
#..G
"""


# ---------------------------------------------------------------- Q1
def test_q1a_pos_to_state():
    assert pos_to_state((0, 0), 4) == 0
    assert pos_to_state((0, 3), 4) == 3
    assert pos_to_state((1, 0), 4) == 4
    assert pos_to_state((1, 2), 4) == 6
    assert pos_to_state((2, 3), 4) == 11
    assert pos_to_state((1, 1), 5) == 6


def test_q1b_state_to_pos():
    assert state_to_pos(0, 4) == (0, 0)
    assert state_to_pos(6, 4) == (1, 2)
    assert state_to_pos(11, 4) == (2, 3)
    assert state_to_pos(6, 5) == (1, 1)
    for state in range(12):
        assert pos_to_state(state_to_pos(state, 4), 4) == state


# ---------------------------------------------------------------- Q2
def test_q2_reset():
    env = RobotEnv(OPEN_MAP)
    state, info = env.reset()
    assert state == 0
    assert info == {}
    assert env.robot.pos == (0, 0)
    assert env.robot.steps == 0

    env.robot.step("down")
    state, info = env.reset()
    assert state == 0
    assert env.robot.pos == (0, 0)
    assert env.robot.steps == 0


# ---------------------------------------------------------------- Q3
def test_q3a_reward_for():
    env = RobotEnv(OPEN_MAP)
    env.reset()
    assert env.reward_for(True) == STEP_PENALTY
    assert env.reward_for(False) == BUMP_PENALTY
    env.robot.pos = (2, 3)  # put the robot on the goal
    assert env.reward_for(True) == GOAL_REWARD


def test_q3b_step_moves_and_bumps():
    env = RobotEnv(OPEN_MAP)
    env.reset()
    down = ACTIONS.index("down")
    up = ACTIONS.index("up")

    state, reward, terminated, truncated, info = env.step(down)
    assert (state, reward, terminated, truncated, info) == (4, STEP_PENALTY, False, False, {})

    state, reward, terminated, truncated, info = env.step(up)
    assert state == 0
    state, reward, terminated, truncated, info = env.step(up)  # (0, 0) から上は地図の外
    assert (state, reward, terminated, truncated) == (0, BUMP_PENALTY, False, False)


def test_q3b_step_reaches_goal():
    env = RobotEnv(OPEN_MAP)
    env.reset()
    for name in ["down", "down", "right", "right"]:
        state, reward, terminated, truncated, info = env.step(ACTIONS.index(name))
        assert terminated is False
    state, reward, terminated, truncated, info = env.step(ACTIONS.index("right"))
    assert state == 11
    assert reward == GOAL_REWARD
    assert terminated is True


def test_q3b_step_time_limit():
    env = RobotEnv(OPEN_MAP, max_steps=2)
    env.reset()
    _, _, _, truncated, _ = env.step(ACTIONS.index("left"))
    assert truncated is False
    _, _, _, truncated, _ = env.step(ACTIONS.index("left"))
    assert truncated is True


def test_q3c_passes_gymnasium_check():
    from stable_baselines3.common.env_checker import check_env

    check_env(RobotEnv(OPEN_MAP), warn=False)


# ---------------------------------------------------------------- Q4
def test_q4_random_policy():
    seen = set()
    for _ in range(200):
        action = random_policy(None, (0, 0))
        assert action in ACTIONS
        seen.add(action)
    assert seen == set(ACTIONS)


# ---------------------------------------------------------------- Q5
def test_q5_evaluate_rule_policy():
    assert evaluate(toward_goal_policy, OPEN_MAP) == (1.0, 5.0)
    assert evaluate(toward_goal_policy, BAD_MAP, episodes=3, max_steps=10) == (0.0, 10.0)


def test_q5_evaluate_random_policy():
    rate, steps = evaluate(random_policy, OPEN_MAP, episodes=10, max_steps=30)
    assert 0.0 <= rate <= 1.0
    assert 5.0 <= steps <= 30.0


# ---------------------------------------------------------------- Q6 (slow: 20-60 s)
@pytest.fixture(scope="module")
def trained_on_bad_map():
    return train_agent(BAD_MAP, timesteps=10000, seed=0)


def test_q6_ai_learns_bad_map(trained_on_bad_map):
    from stable_baselines3 import PPO

    assert isinstance(trained_on_bad_map, PPO)
    env = RobotEnv(BAD_MAP)
    robot = Robot(env.world, env.start)
    policy = make_ai_policy(trained_on_bad_map, env.world.width)
    assert run_policy(robot, policy, max_steps=20) is True
    assert robot.steps == 5
