import os
import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from src.envs.option_hedging_env import OptionHedgingEnv


def make_env():
    """
    Factory to create new environment instances.
    Required for vectorized training.
    """
    def _init():
        env = OptionHedgingEnv(
            n_steps=50,
            S0=100.0,
            K=100.0,
            r=0.0,
            mu=0.0,
            sigma=0.2,
            dt=1.0 / 252,
            transaction_cost=0.0005,
            max_position=2.0,
            unit_trade=0.1,
        )
        return env
    return _init


def main():
    # Make sure models directory exists
    os.makedirs("models", exist_ok=True)

    # Set seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)

    # Create a vectorized environment with 8 parallel envs
    env = DummyVecEnv([make_env() for _ in range(8)])

    # Initialize PPO agent
    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=256,
        gae_lambda=0.95,
        gamma=0.99,
        n_epochs=10,
        clip_range=0.2,
        ent_coef=0.0,
        tensorboard_log="./tb_logs/",
    )

    # Train the agent
    total_timesteps = 200_000   # you can later increase e.g. to 1_000_000
    model.learn(total_timesteps=total_timesteps)

    # Save the model
    model_path = "models/ppo_hedging"
    model.save(model_path)
    print(f"Saved trained model to: {model_path}")

    env.close()


if __name__ == "__main__":
    main()
