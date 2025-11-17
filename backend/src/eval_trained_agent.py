import numpy as np

from stable_baselines3 import PPO
from src.envs.option_hedging_env import OptionHedgingEnv


def run_episode_with_agent(model):
    env = OptionHedgingEnv()
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    final_info = None

    while not done:
        # Stable-Baselines3 expects obs shape (n_envs, obs_dim)
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated
        total_reward += reward
        final_info = info

    env.close()
    return total_reward, final_info


def run_episode_no_hedge():
    """
    Baseline: short 1 call, never hedge (position=0 always).
    We just let the option run to maturity.
    """
    env = OptionHedgingEnv()
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    final_info = None

    # We take no action (0) at every step
    while not done:
        action = 0  # hold / no trade
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        final_info = info

    env.close()
    return total_reward, final_info


def main():
    np.random.seed(123)

    # Load trained model
    model_path = "models/ppo_hedging"
    model = PPO.load(model_path)

    n_episodes = 50

    # Evaluate RL hedging
    rl_rewards = []
    rl_errors = []

    for _ in range(n_episodes):
        total_reward, info = run_episode_with_agent(model)
        rl_rewards.append(total_reward)
        rl_errors.append(info["portfolio_value"])

    # Evaluate no-hedge baseline
    nh_rewards = []
    nh_errors = []

    for _ in range(n_episodes):
        total_reward, info = run_episode_no_hedge()
        nh_rewards.append(total_reward)
        nh_errors.append(info["portfolio_value"])

    print("=== RL Hedging (PPO) ===")
    print("Average total reward:", np.mean(rl_rewards))
    print("Std of total reward:", np.std(rl_rewards))
    print("Average final portfolio error:", np.mean(np.abs(rl_errors)))

    print("\n=== No-Hedge Baseline ===")
    print("Average total reward:", np.mean(nh_rewards))
    print("Std of total reward:", np.std(nh_rewards))
    print("Average final portfolio error:", np.mean(np.abs(nh_errors)))


if __name__ == "__main__":
    main()
