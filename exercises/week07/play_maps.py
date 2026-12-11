from robot_world import World, Robot, parse_map, run_policy, save_animation, toward_goal_policy

MAP = """
S...
.##.
...G
"""

GOOD = """
S...
.#..
...G
"""

BAD = """
S...
###.
#..G
"""

for name, text in [("good", GOOD), ("bad", BAD)]:
    grid, start, goal = parse_map(text)
    world = World(grid, goal)
    robot = Robot(world, start)
    print("reached:", run_policy(robot, toward_goal_policy, max_steps=30))
    print("path:", robot.path)
    save_animation(world, robot.path, f"../../out/play_{name}.gif")

