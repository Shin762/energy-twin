import sys
from pathlib import Path

EXERCISES = Path(__file__).resolve().parent.parent
for week in ["week07", "week09", "week11"]:
    sys.path.insert(0, str(EXERCISES / week))

from robot_env import make_ai_policy, train_agent
from robot_world import Robot, World, parse_map, run_policy, save_animation
from photo_rules import dark_photo_to_map_text, PHOTO

map_text = dark_photo_to_map_text(PHOTO, cell=64, start=(3, 1), goal=(4, 7), limit=80)
print(map_text)

model = train_agent(map_text, timesteps=20000, max_steps=1000)
grid, start, goal = parse_map(map_text)
policy = make_ai_policy(model, width=grid.shape[1])
world = World(grid, goal)
robot = Robot(world, start)
policy_result = run_policy(robot, policy, max_steps=1000)
print("Success:", policy_result)
save_animation(world, path=robot.path, out_path="out/expo_robot.gif")