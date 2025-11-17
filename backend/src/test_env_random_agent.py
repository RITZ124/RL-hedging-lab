import numpy as np
from src.envs.option_hedging_env import OptionHedgingEnv



def run_random_episode():
    env = OptionHedgingEnv()
    obs, info = env.reset()
    done = False
    total_reward = 0.0

    while not done:
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward

    print("Final portfolio value:", info["portfolio_value"])
    print("Total reward:", total_reward)
    print("Final underlying price:", info["S_t"])
    print("Final option value:", info["option_value"])


if __name__ == "__main__":
    np.random.seed(42)
    run_random_episode()
