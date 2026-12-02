import numpy as np
import pytest

from robot_world import (
    Robot,
    World,
    move,
    parse_map,
    run_policy,
    save_animation,
    toward_goal_policy,
    world_to_image,
)

SMALL_MAP = """
S..#
.#..
...G
"""

# toward_goal_policy goes straight down and hits the wall on row 1.
BLOCKED_MAP = """
S...
###.
G...
"""


def make_world(text):
    grid, start, goal = parse_map(text)
    return World(grid, goal), start


# ---------------------------------------------------------------- Q1
def test_q1_parse_map():
    grid, start, goal = parse_map(SMALL_MAP)
    assert isinstance(grid, np.ndarray)
    assert grid.shape == (3, 4)
    assert grid.tolist() == [
        [0, 0, 0, 1],
        [0, 1, 0, 0],
        [0, 0, 0, 0],
    ]
    assert start == (0, 0)
    assert goal == (2, 3)


def test_q1_parse_map_errors():
    with pytest.raises(ValueError):
        parse_map("S..\n...")  # no goal
    with pytest.raises(ValueError):
        parse_map("...\n..G")  # no start
    with pytest.raises(ValueError):
        parse_map("S..\n.G")  # rows of different length


# ---------------------------------------------------------------- Q2
def test_q2_world():
    world, _ = make_world(SMALL_MAP)
    assert world.height == 3
    assert world.width == 4
    assert world.goal == (2, 3)
    assert world.in_bounds((2, 3))
    assert not world.in_bounds((3, 0))
    assert not world.in_bounds((0, -1))
    assert world.is_wall((0, 3))
    assert not world.is_wall((0, 0))
    assert world.is_free((0, 0))
    assert not world.is_free((0, 3))  # wall
    assert not world.is_free((-1, 0))  # outside
    assert world.is_goal((2, 3))
    assert not world.is_goal((0, 0))


def test_q2_world_bad_goal():
    grid, _, _ = parse_map(SMALL_MAP)
    with pytest.raises(ValueError):
        World(grid, (0, 3))  # on a wall
    with pytest.raises(ValueError):
        World(grid, (5, 5))  # outside


# ---------------------------------------------------------------- Q3
def test_q3_move():
    assert move((2, 3), "up") == (1, 3)
    assert move((2, 3), "down") == (3, 3)
    assert move((2, 3), "left") == (2, 2)
    assert move((2, 3), "right") == (2, 4)
    assert move((0, 0), "left") == (0, -1)
    with pytest.raises(ValueError):
        move((0, 0), "jump")


# ---------------------------------------------------------------- Q4
def test_q4_robot_step():
    world, start = make_world(SMALL_MAP)
    robot = Robot(world, start)
    assert robot.pos == (0, 0)
    assert robot.steps == 0
    assert robot.path == [(0, 0)]

    assert robot.step("left") is False  # outside
    assert robot.step("right") is True
    assert robot.pos == (0, 1)
    assert robot.step("down") is False  # wall at (1, 1)
    assert robot.pos == (0, 1)
    assert robot.steps == 3
    assert robot.path == [(0, 0), (0, 0), (0, 1), (0, 1)]
    assert not robot.reached_goal()


def test_q4_robot_reaches_goal():
    world, start = make_world(SMALL_MAP)
    robot = Robot(world, start)
    for action in ["down", "down", "right", "right", "right"]:
        robot.step(action)
    assert robot.pos == (2, 3)
    assert robot.reached_goal()


def test_q4_robot_bad_start():
    world, _ = make_world(SMALL_MAP)
    with pytest.raises(ValueError):
        Robot(world, (1, 1))  # wall
    with pytest.raises(ValueError):
        Robot(world, (9, 9))  # outside


# ---------------------------------------------------------------- Q5
def test_q5_run_policy_reaches_goal():
    world, start = make_world(SMALL_MAP)
    robot = Robot(world, start)
    plan = iter(["down", "down", "right", "right", "right"])

    def scripted_policy(world, pos):
        return next(plan)

    assert run_policy(robot, scripted_policy) is True
    assert robot.steps == 5
    assert robot.reached_goal()


def test_q5_run_policy_stops_at_max_steps():
    world, start = make_world(SMALL_MAP)
    robot = Robot(world, start)

    def always_left(world, pos):
        return "left"

    assert run_policy(robot, always_left, max_steps=7) is False
    assert robot.steps == 7
    assert robot.pos == (0, 0)


def test_q5_run_policy_already_at_goal():
    world, _ = make_world(SMALL_MAP)
    robot = Robot(world, (2, 3))

    def never_called(world, pos):
        raise AssertionError("policy should not be called at the goal")

    assert run_policy(robot, never_called) is True
    assert robot.steps == 0


# ---------------------------------------------------------------- Q6
def test_q6_toward_goal_policy_directions():
    world, _ = make_world(SMALL_MAP)  # goal (2, 3)
    assert toward_goal_policy(world, (0, 0)) == "down"
    assert toward_goal_policy(world, (2, 0)) == "right"
    world_up = World(np.zeros((3, 3), dtype=int), (0, 0))
    assert toward_goal_policy(world_up, (2, 2)) == "up"
    assert toward_goal_policy(world_up, (0, 2)) == "left"


def test_q6_toward_goal_policy_open_map():
    world, start = make_world("S...\n....\n...G")
    robot = Robot(world, start)
    assert run_policy(robot, toward_goal_policy) is True
    assert robot.steps == 5  # 2 down + 3 right: the shortest way


def test_q6_toward_goal_policy_gets_stuck():
    # The rule ignores walls, so it keeps bumping into the wall below.
    # This is the limit of a simple rule, and the reason to try AI in week 9.
    world, start = make_world(BLOCKED_MAP)
    robot = Robot(world, start)
    assert run_policy(robot, toward_goal_policy, max_steps=20) is False
    assert robot.pos == (0, 0)


# ---------------------------------------------------------------- Q7
def test_q7a_world_to_image():
    world, start = make_world(SMALL_MAP)
    image = world_to_image(world, start)
    assert image.tolist() == [
        [3, 0, 0, 1],
        [0, 1, 0, 0],
        [0, 0, 0, 2],
    ]
    # the robot on the goal is drawn as the robot
    assert world_to_image(world, (2, 3))[2, 3] == 3
    # the original grid must not change
    assert world.grid.tolist() == [
        [0, 0, 0, 1],
        [0, 1, 0, 0],
        [0, 0, 0, 0],
    ]


def test_q7b_save_animation(tmp_path):
    from PIL import Image

    world, _ = make_world(SMALL_MAP)
    path = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (2, 3)]
    out = tmp_path / "new_folder" / "robot.gif"
    save_animation(world, path, out)
    assert out.exists()
    with Image.open(out) as gif:
        assert gif.n_frames == len(path)
