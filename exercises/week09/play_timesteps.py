from robot_env import train_agent, make_ai_policy, evaluate

BAD = """
S...
###.
#..G
"""

for timesteps in [2048, 4096, 10000]:
    for seed in [0, 1, 2]:
        model = train_agent(BAD, timesteps=timesteps, seed=seed)
        policy = make_ai_policy(model, 4)
        rate, steps = evaluate(policy, BAD, episodes=5)
        print(f"timesteps {timesteps:>5}, seed {seed}: success {rate:.0%}, average steps {steps:.1f}")