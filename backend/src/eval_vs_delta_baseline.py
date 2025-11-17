import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from src.envs.option_hedging_env import OptionHedgingEnv


def run_episode_with_agent(model):
    env = OptionHedgingEnv()
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    final_info = None

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated
        total_reward += reward
        final_info = info

    env.close()
    return total_reward, final_info


def run_episode_no_hedge():
    """
    Baseline: short 1 call, never hedge.
    We always take action 0 (do nothing).
    """
    env = OptionHedgingEnv()
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    final_info = None

    while not done:
        action = 0  # hold, no trade
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        final_info = info

    env.close()
    return total_reward, final_info


def run_episode_delta_hedge():
    """
    Classical delta-hedging baseline:
    - At each step, target_position ≈ option delta.
    - We move the position gradually using the discrete action space {-1, 0, +1}.
    - Observation: [time_frac, S/S0, delta, position]
    """
    env = OptionHedgingEnv()
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    final_info = None

    while not done:
        time_frac, S_scaled, delta, position = obs

        # Target: hedge according to delta (clipped within env's max_position)
        max_pos = env.max_position
        target_pos = float(np.clip(delta, -max_pos, max_pos))

        # Move position towards target using discrete actions
        # env.unit_trade is how many shares per action step
        eps = env.unit_trade / 2.0

        if position < target_pos - eps:
            action = 1  # buy
        elif position > target_pos + eps:
            action = 2  # sell
        else:
            action = 0  # close enough

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        final_info = info

    env.close()
    return total_reward, final_info


def summarize_results(name, rewards, errors):
    print(f"\n=== {name} ===")
    print("Episodes:", len(rewards))
    print("Average total reward:", np.mean(rewards))
    print("Std of total reward:", np.std(rewards))
    print("Average |final portfolio error|:", np.mean(np.abs(errors)))
    print("Median |final portfolio error|:", np.median(np.abs(errors)))


def main():
    np.random.seed(123)

    # Load trained PPO model
    model_path = "models/ppo_hedging"
    model = PPO.load(model_path)

    n_episodes = 100

    rl_rewards, rl_errors = [], []
    nh_rewards, nh_errors = [], []
    dh_rewards, dh_errors = [], []

    # RL hedging
    for _ in range(n_episodes):
        total_reward, info = run_episode_with_agent(model)
        rl_rewards.append(total_reward)
        rl_errors.append(info["portfolio_value"])

    # No hedge
    for _ in range(n_episodes):
        total_reward, info = run_episode_no_hedge()
        nh_rewards.append(total_reward)
        nh_errors.append(info["portfolio_value"])

    # Delta hedge
    for _ in range(n_episodes):
        total_reward, info = run_episode_delta_hedge()
        dh_rewards.append(total_reward)
        dh_errors.append(info["portfolio_value"])

    # Print stats
    summarize_results("RL Hedging (PPO)", rl_rewards, rl_errors)
    summarize_results("No-Hedge Baseline", nh_rewards, nh_errors)
    summarize_results("Delta-Hedge Baseline", dh_rewards, dh_errors)

    # Plot comparison of |final error|
    abs_rl = np.abs(rl_errors)
    abs_nh = np.abs(nh_errors)
    abs_dh = np.abs(dh_errors)

    plt.figure()
    plt.boxplot(
        [abs_rl, abs_dh, abs_nh],
        labels=["RL hedge", "Delta hedge", "No hedge"],
        showmeans=True,
    )
    plt.ylabel("|Final portfolio value| (hedging error)")
    plt.title("Hedging Error Comparison")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
