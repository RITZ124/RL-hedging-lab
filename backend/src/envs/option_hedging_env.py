import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from scipy.stats import norm



class OptionHedgingEnv(gym.Env):
    """
    RL environment for delta-like hedging of a European call option
    using the underlying stock.

    - Underlying follows GBM.
    - Agent is short 1 call and can trade the underlying.
    - Goal: keep portfolio (cash + shares * S - option_value) close to 0
      while minimizing transaction costs.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        n_steps: int = 50,
        S0: float = 100.0,
        K: float = 100.0,
        r: float = 0.0,
        mu: float = 0.0,
        sigma: float = 0.2,
        dt: float = 1.0 / 252,
        transaction_cost: float = 0.0005,  # 5 bps per notional traded
        max_position: float = 2.0,         # max |shares|
        unit_trade: float = 0.1            # shares traded per action step
    ):
        super(OptionHedgingEnv, self).__init__()

        # Market / option parameters
        self.n_steps = n_steps
        self.S0 = S0
        self.K = K
        self.r = r
        self.mu = mu
        self.sigma = sigma
        self.dt = dt
        self.T = n_steps * dt

        # Trading / risk parameters
        self.transaction_cost = transaction_cost
        self.max_position = max_position
        self.unit_trade = unit_trade

        # Action space: {-1, 0, +1} → sell, hold, buy unit_trade shares
        self.action_space = spaces.Discrete(3)

        # Observation space:
        # [ time_remaining, S_t / S0, option_delta, current_position ]
        low = np.array([0.0, 0.0, -5.0, -max_position], dtype=np.float32)
        high = np.array([1.0, np.inf, 5.0, max_position], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Internal state variables
        self.S_path = None        # simulated prices
        self.current_step = None
        self.position = None      # shares of underlying
        self.cash = None
        self.done = None

    # ---------- Black–Scholes helpers ---------- #
    def bs_call_price(self, S, K, T, r, sigma):
        if T <= 0:
            return max(S - K, 0.0)
        if S <= 0 or sigma <= 0:
            # Fallback: intrinsic value
            return max(S - K, 0.0)
        d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)

    def bs_call_delta(self, S, K, T, r, sigma):
        if T <= 0:
            return 1.0 if S > K else 0.0
        if S <= 0 or sigma <= 0:
            return 0.0
        d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
        return norm.cdf(d1)

    # ---------- GBM price path simulation ---------- #
    def _simulate_price_path(self):
        S = np.zeros(self.n_steps + 1)
        S[0] = self.S0
        for t in range(self.n_steps):
            z = np.random.normal()
            drift = (self.mu - 0.5 * self.sigma**2) * self.dt
            diffusion = self.sigma * math.sqrt(self.dt) * z
            S[t + 1] = S[t] * math.exp(drift + diffusion)
        return S

    # ---------- Gym API ---------- #
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # simulate new price path
        self.S_path = self._simulate_price_path()
        self.current_step = 0
        self.position = 0.0  # no underlying at start

        # At t=0, we sell 1 call
        S0 = self.S_path[0]
        option_price_0 = self.bs_call_price(
            S=S0, K=self.K, T=self.T, r=self.r, sigma=self.sigma
        )
        self.cash = option_price_0  # premium received
        self.done = False

        obs = self._get_observation()
        return obs, {}

    def _get_observation(self):
        S_t = self.S_path[self.current_step]
        time_remaining = self.T - self.current_step * self.dt
        time_frac = max(time_remaining, 0.0) / self.T if self.T > 0 else 0.0

        delta = self.bs_call_delta(
            S=S_t,
            K=self.K,
            T=max(time_remaining, 0.0),
            r=self.r,
            sigma=self.sigma,
        )

        obs = np.array(
            [
                time_frac,
                S_t / self.S0,
                delta,
                self.position,
            ],
            dtype=np.float32,
        )
        return obs

    def step(self, action):
        if self.done:
            raise RuntimeError("Step called on terminated episode. Call reset().")

        S_t = self.S_path[self.current_step]

        # Convert discrete action {-1,0,1} to trade in shares
        if action == 0:
            trade = 0.0
        elif action == 1:
            trade = self.unit_trade       # buy
        elif action == 2:
            trade = -self.unit_trade      # sell
        else:
            raise ValueError("Invalid action")

        # Update position with clipping
        new_position = np.clip(self.position + trade, -self.max_position, self.max_position)
        actual_trade = new_position - self.position

        # Transaction cost proportional to notional traded
        transaction_cost = self.transaction_cost * abs(actual_trade) * S_t

        # Update cash: we pay S_t * actual_trade + costs
        self.cash -= actual_trade * S_t + transaction_cost

        # Move to next step
        self.position = new_position
        self.current_step += 1
        done = self.current_step >= self.n_steps

        S_next = self.S_path[self.current_step] if not done else self.S_path[-1]
        time_remaining = max(self.T - self.current_step * self.dt, 0.0)

        # Option value (liability)
        option_value = self.bs_call_price(
            S=S_next, K=self.K, T=time_remaining, r=self.r, sigma=self.sigma
        )

        # Net portfolio value: cash + underlying - option liability
        portfolio_value = self.cash + self.position * S_next - option_value

        # Reward: we want portfolio_value ~ 0 and low transaction costs.
        # So penalty = squared deviation from 0.
        # Reward is negative penalty.
        squared_error = portfolio_value**2
        reward = -squared_error

        # At maturity, we may highlight final error (kept in info)
        if done:
            self.done = True

        obs = self._get_observation()
        info = {
            "S_t": S_next,
            "option_value": option_value,
            "portfolio_value": portfolio_value,
            "transaction_cost": transaction_cost,
            "squared_error": squared_error,
        }

        return obs, reward, done, False, info

    def render(self, mode="human"):
        # Minimal render: print step summary
        S_t = self.S_path[self.current_step]
        print(
            f"step={self.current_step}, S={S_t:.2f}, pos={self.position:.2f}, cash={self.cash:.2f}"
        )

    def close(self):
        pass
