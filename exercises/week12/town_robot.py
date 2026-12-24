import sys
from pathlib import Path

EXERCISES = Path(__file__).resolve().parent.parent
for week in ["week07", "week09", "week11"]:
    sys.path.insert(0, str(EXERCISES / week))

from image_map import photo_to_map_text
from robot_env import make_ai_policy, train_agent
from robot_world import Robot, World, parse_map, run_policy, save_animation

PHOTO = EXERCISES / "week11" / "data" / "sample_town.png"

#photo_to_map_text を呼んで、結果を変数に入れる。画像の場所は PHOTO、1マスは 50 ピクセル、スタートは左上、ゴールは右下です
map_text = photo_to_map_text(PHOTO, 50, start=(0, 0), goal=(7, 7))
print(map_text)

model = train_agent(map_text, timesteps=20000, max_steps=1000)
policy = make_ai_policy(model, width=8)
grid, start, goal = parse_map(map_text)
world = World(grid, goal)
robot = Robot(world, start)
policy_result = run_policy(robot, policy, max_steps=1000)
print("Success:", policy_result)
save_animation(world, path=robot.path, out_path="out/town_robot.gif")