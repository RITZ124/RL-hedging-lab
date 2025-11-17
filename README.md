🚀 RL Derivative Hedging Lab

Reinforcement Learning vs Classical Delta Hedging for Options — Full Stack Quant Project

This project implements an RL-based derivative hedging engine to dynamically hedge European options under realistic market conditions.
It includes:

🔥 Custom RL environment with GBM price paths & Black–Scholes Greeks

🧠 PPO agent that learns to hedge with transaction costs

📊 Classical delta-hedging baseline

❌ No-hedge baseline

🖥 FastAPI backend exposing a simulation API

🌐 React-based frontend dashboard to compare strategies

📦 Full-stack deployable system

📸 Demo Preview

Compare 3 strategies in one click

RL Hedging (PPO)

Delta Hedge

No Hedge

Shows:

Avg reward

Hedging error

Boxplots / Bar charts

Metrics over multiple episodes

📘 Project Motivation

Traditional hedging methods like delta hedging assume:
✔ constant volatility
✔ continuous rebalancing
✔ perfect liquidity
✔ zero transaction costs

But real markets involve:
❌ volatility spikes
❌ jumps
❌ trading limits
❌ execution costs

Reinforcement Learning provides an adaptive way to decide:

when to hedge

how much to hedge

when not to hedge because costs > benefit

This project builds a realistic environment to test RL-based hedging.

🧠 Core Idea

Train an RL agent to dynamically adjust hedge ratios so that:

portfolio_value = cash + position * price - option_value


stays as close to zero as possible.

The agent is rewarded for reducing hedging error while avoiding unnecessary trades (which cost money).

📊 Results Summary

| Strategy | Avg |final error| | Avg Reward | Interpretation |
|----------------|----------------|-------------|----------------|
| RL Hedging (PPO) | ~0.8 | -33 | Learns near-delta hedging policy with cost awareness |
| Delta Hedging | ~0.7 | -30 | Gold standard; continuous model approximation |
| No Hedge | ~4.0 | -600 | Uncontrolled exposure to underlying |

🟢 RL performs close to classical delta hedging
🔵 Handles transaction costs & discrete trading
🔴 Huge improvement over unhedged position (~80% less error)

🏗 Project Architecture
rl-hedging-lab/
│
├── backend/               # FastAPI + PPO model
│   ├── models/            # Trained agent (ppo_hedging.zip)
│   ├── src/
│   │   ├── envs/          # RL environment (GBM + Black–Scholes)
│   │   ├── api_app.py     # Simulation API
│   │   ├── train_ppo_hedging.py
│   │   ├── eval_vs_delta_baseline.py
│   └── requirements.txt
│
├── frontend/              # React Dashboard (Vite)
│   ├── src/App.jsx        # UI for running simulations
│   └── package.json
│
└── README.md              # You are reading this :)

🧪 Backend Features (FastAPI)
Endpoints:
▶ /api/simulate

Run a simulation for one strategy:

RL Hedge

Delta Hedge

No Hedge

▶ /api/health

Check model & API health.

🧩 Reinforcement Learning Environment

Custom environment built using Gymnasium API, including:

✔ Geometric Brownian Motion price simulation
✔ Black–Scholes option pricing
✔ Transaction costs
✔ Position limits
✔ Discrete trading
✔ Reward = -portfolio_value^2

📈 RL Algorithm: PPO (Stable-Baselines3)

Chosen because:

robust in noisy environments

handles continuous-ish action settings

stable policy updates

works well for finance simulations

Training:

python -m src.train_ppo_hedging

🌐 Frontend Features (React)

Built with React + Vite + Axios + Recharts

User can:

Select strategy

Pick number of episodes

Run simulation

Compare RL vs Delta vs No Hedge

View charts & metrics

🧠 Example Output
=== RL Hedging (PPO) ===
Avg |final error|: 0.84

=== Delta Hedge ===
Avg |final error|: 0.73

=== No Hedge ===
Avg |final error|: 4.06

📦 Installation & Running
1. Backend
cd backend
pip install -r requirements.txt
uvicorn src.api_app:app --reload


Backend runs on:

http://127.0.0.1:8000

2. Frontend
cd frontend
npm install
npm run dev


Frontend runs on:

http://127.0.0.1:5173

🚀 Deployment
Backend

Deploy on:

Render

Railway

AWS

Start command:

uvicorn src.api_app:app --host 0.0.0.0 --port 8000

Frontend

Deploy on:

Vercel

Netlify

Update API URL in App.jsx:

const backendBaseUrl = "https://your-backend-url";

📚 Skills Demonstrated

✔ Reinforcement Learning (PPO, reward engineering)
✔ Option pricing & Greeks (Black–Scholes)
✔ Simulation modeling (GBM, risk modeling)
✔ API development (FastAPI)
✔ Frontend engineering (React + Vite)
✔ Full-stack ML system design
✔ RL evaluation & benchmarking

📝 Why This Project Is Valuable

This is not just an ML model — it’s a production-style quant system.

It shows:

Quant finance knowledge

Reinforcement learning mastery

Backend & API engineering

Frontend/dashboard development

Model evaluation & visualization

Clean code & architecture

This is exactly the kind of cross-disciplinary project that impresses quant firms, ML teams, and fintech companies.

⭐ Author

Rhitik Prajapati
ML Engineer | Quant Enthusiast | Full-Stack Developer
