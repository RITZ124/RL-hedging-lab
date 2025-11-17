from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Literal

import numpy as np
from fastapi.middleware.cors import CORSMiddleware

from stable_baselines3 import PPO
from src.envs.option_hedging_env import OptionHedgingEnv

app = FastAPI(title="RL Hedging API")
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "*",  # optional, for development; you can remove in production
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,        # or ["*"] for any origin in dev
    allow_credentials=True,
    allow_methods=["*"],          # allow GET, POST, OPTIONS, etc.
    allow_headers=["*"],
)

# --------- Request / Response Schemas --------- #
class SimulationRequest(BaseModel):
    strategy: Literal["rl", "delta", "no_hedge"] = "rl"
    n_episodes: int = 50

    # market / option params
    S0: float = 100.0
    K: float = 100.0
    r: float = 0.0
    mu: float = 0.0
    sigma: float = 0.2
    n_steps: int = 50
    dt: float = 1.0 / 252

    transaction_cost: float = 0.0005
    max_position: float = 2.0
    unit_trade: float = 0.1


class EpisodeResult(BaseModel):
    total_reward: float
    final_portfolio_value: float


class SimulationResponse(BaseModel):
    strategy: str
    n_episodes: int
    avg_total_reward: float
    std_total_reward: float
    avg_abs_final_error: float
    median_abs_final_error: float
    episodes: List[EpisodeResult]


# --------- Load model at startup --------- #
ppo_model: PPO | None = None


@app.on_event("startup")
def load_model():
    global ppo_model
    try:
        ppo_model = PPO.load("models/ppo_hedging")
        print("Loaded PPO hedging model successfully.")
    except Exception as e:
        print("Could not load PPO model:", e)
        ppo_model = None


# --------- Strategy runners --------- #
def make_env_from_request(req: SimulationRequest):
    return OptionHedgingEnv(
        n_steps=req.n_steps,
        S0=req.S0,
        K=req.K,
        r=req.r,
        mu=req.mu,
        sigma=req.sigma,
        dt=req.dt,
        transaction_cost=req.transaction_cost,
        max_position=req.max_position,
        unit_trade=req.unit_trade,
    )


def run_episode_rl(req: SimulationRequest) -> EpisodeResult:
    if ppo_model is None:
        raise RuntimeError("RL model not loaded on server.")

    env = make_env_from_request(req)
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    final_info = None

    while not done:
        action, _ = ppo_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated
        total_reward += reward
        final_info = info

    env.close()
    return EpisodeResult(
        total_reward=float(total_reward),
        final_portfolio_value=float(final_info["portfolio_value"]),
    )


def run_episode_no_hedge(req: SimulationRequest) -> EpisodeResult:
    env = make_env_from_request(req)
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    final_info = None

    while not done:
        action = 0  # do nothing
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        final_info = info

    env.close()
    return EpisodeResult(
        total_reward=float(total_reward),
        final_portfolio_value=float(final_info["portfolio_value"]),
    )


def run_episode_delta(req: SimulationRequest) -> EpisodeResult:
    env = make_env_from_request(req)
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    final_info = None

    while not done:
        time_frac, S_scaled, delta, position = obs
        max_pos = env.max_position
        target_pos = float(np.clip(delta, -max_pos, max_pos))
        eps = env.unit_trade / 2.0

        if position < target_pos - eps:
            action = 1  # buy
        elif position > target_pos + eps:
            action = 2  # sell
        else:
            action = 0  # hold

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        final_info = info

    env.close()
    return EpisodeResult(
        total_reward=float(total_reward),
        final_portfolio_value=float(final_info["portfolio_value"]),
    )


# --------- API Routes --------- #
@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": ppo_model is not None}


@app.post("/api/simulate", response_model=SimulationResponse)
def simulate(req: SimulationRequest):
    episodes: list[EpisodeResult] = []

    for _ in range(req.n_episodes):
        if req.strategy == "rl":
            ep = run_episode_rl(req)
        elif req.strategy == "delta":
            ep = run_episode_delta(req)
        else:
            ep = run_episode_no_hedge(req)
        episodes.append(ep)

    rewards = np.array([e.total_reward for e in episodes])
    errors = np.array([e.final_portfolio_value for e in episodes])

    resp = SimulationResponse(
        strategy=req.strategy,
        n_episodes=req.n_episodes,
        avg_total_reward=float(np.mean(rewards)),
        std_total_reward=float(np.std(rewards)),
        avg_abs_final_error=float(np.mean(np.abs(errors))),
        median_abs_final_error=float(np.median(np.abs(errors))),
        episodes=episodes,
    )
    return resp
