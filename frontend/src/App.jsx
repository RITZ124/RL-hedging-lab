
import { useState } from "react";
import axios from "axios";
import { BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer } from "recharts";

function App() {
  const [strategy, setStrategy] = useState("rl");
  const [nEpisodes, setNEpisodes] = useState(50);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [compareData, setCompareData] = useState(null);
  const [error, setError] = useState("");

  // change later to deployed API URL
  const backendBaseUrl = "http://127.0.0.1:8000";

  const runSingleSimulation = async () => {
    setLoading(true);
    setError("");
    setResult(null);
    setCompareData(null);

    try {
      const payload = {
        strategy,
        n_episodes: Number(nEpisodes),
        S0: 100.0,
        K: 100.0,
        sigma: 0.2,
        mu: 0.0,
        r: 0.0,
        n_steps: 50,
        dt: 1.0 / 252,
        transaction_cost: 0.0005,
        max_position: 2.0,
        unit_trade: 0.1,
      };

      const res = await axios.post(`${backendBaseUrl}/api/simulate`, payload);
      setResult(res.data);
    } catch (err) {
      console.error(err);
      setError("Failed to run simulation. Check backend / network.");
    } finally {
      setLoading(false);
    }
  };

  const runCompareAll = async () => {
    setLoading(true);
    setError("");
    setResult(null);
    setCompareData(null);

    const strategies = ["rl", "delta", "no_hedge"];
    const labels = {
      rl: "RL hedge",
      delta: "Delta hedge",
      no_hedge: "No hedge",
    };

    try {
      const payloadBase = {
        n_episodes: Number(nEpisodes),
        S0: 100.0,
        K: 100.0,
        sigma: 0.2,
        mu: 0.0,
        r: 0.0,
        n_steps: 50,
        dt: 1.0 / 252,
        transaction_cost: 0.0005,
        max_position: 2.0,
        unit_trade: 0.1,
      };

      const results = [];
      for (const strat of strategies) {
        const res = await axios.post(`${backendBaseUrl}/api/simulate`, {
          ...payloadBase,
          strategy: strat,
        });
        results.push(res.data);
      }

      // For table + chart
      const dataForChart = results.map((r) => ({
        name: labels[r.strategy],
        avgAbsError: r.avg_abs_final_error,
        avgReward: r.avg_total_reward,
      }));

      setCompareData({
        raw: results,
        chart: dataForChart,
      });
    } catch (err) {
      console.error(err);
      setError("Failed to run comparison. Check backend / network.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: 1000, margin: "0 auto", padding: 24, fontFamily: "system-ui, sans-serif" }}>
      <h1 style={{ fontSize: 28, marginBottom: 4 }}>RL Derivative Hedging Lab</h1>
      <p style={{ color: "#555" }}>
        Compare RL hedging vs delta hedging and no hedge under different market settings.
      </p>

      <div
        style={{
          marginTop: 24,
          padding: 16,
          border: "1px solid #ddd",
          borderRadius: 10,
          display: "flex",
          flexDirection: "column",
          gap: 12,
        }}
      >
        <h2 style={{ margin: 0 }}>Simulation Settings</h2>

        <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
          <div>
            <label>Strategy:&nbsp;</label>
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value)}
              style={{ padding: 4 }}
            >
              <option value="rl">RL Hedging (PPO)</option>
              <option value="delta">Delta Hedge</option>
              <option value="no_hedge">No Hedge</option>
            </select>
          </div>

          <div>
            <label>Episodes:&nbsp;</label>
            <input
              type="number"
              min={1}
              max={500}
              value={nEpisodes}
              onChange={(e) => setNEpisodes(e.target.value)}
              style={{ width: 80, padding: 4 }}
            />
          </div>
        </div>

        <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
          <button onClick={runSingleSimulation} disabled={loading}>
            {loading ? "Running..." : "Run Single Strategy"}
          </button>
          <button onClick={runCompareAll} disabled={loading}>
            {loading ? "Running..." : "Compare All Strategies"}
          </button>
        </div>
      </div>

      {error && (
        <div style={{ marginTop: 16, color: "red" }}>
          {error}
        </div>
      )}

      {result && (
        <div style={{ marginTop: 24 }}>
          <h2>Results</h2>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 12 }}>
            <div style={{ padding: 12, border: "1px solid #eee", borderRadius: 8 }}>
              <div style={{ fontSize: 12, color: "#888" }}>Strategy</div>
              <div style={{ fontWeight: 600 }}>{result.strategy}</div>
            </div>
            <div style={{ padding: 12, border: "1px solid #eee", borderRadius: 8 }}>
              <div style={{ fontSize: 12, color: "#888" }}>Episodes</div>
              <div>{result.n_episodes}</div>
            </div>
            <div style={{ padding: 12, border: "1px solid #eee", borderRadius: 8 }}>
              <div style={{ fontSize: 12, color: "#888" }}>Avg total reward</div>
              <div>{result.avg_total_reward.toFixed(2)}</div>
            </div>
            <div style={{ padding: 12, border: "1px solid #eee", borderRadius: 8 }}>
              <div style={{ fontSize: 12, color: "#888" }}>Avg |final error|</div>
              <div>{result.avg_abs_final_error.toFixed(4)}</div>
            </div>
            <div style={{ padding: 12, border: "1px solid #eee", borderRadius: 8 }}>
              <div style={{ fontSize: 12, color: "#888" }}>Median |final error|</div>
              <div>{result.median_abs_final_error.toFixed(4)}</div>
            </div>
          </div>
        </div>
      )}

      {compareData && (
        <div style={{ marginTop: 32 }}>
          <h2>Strategy Comparison</h2>

          <div style={{ height: 300 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={compareData.chart}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" />
                <YAxis />
                <Tooltip />
                <Bar dataKey="avgAbsError" />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <p style={{ marginTop: 8, fontSize: 13, color: "#666" }}>
            Lower average |final portfolio error| indicates better hedging performance.
          </p>
        </div>
      )}
    </div>
  );
}

export default App;
