import React, { useEffect, useState } from "react";
import { api } from "../api/client";

export const AlgorithmsLab: React.FC = () => {
  const [gaBudget, setGaBudget] = useState(75);
  const [dpBudget, setDpBudget] = useState(35);
  const [boIter, setBoIter] = useState(10);
  const [algoResult, setAlgoResult] = useState<any>(null);

  const [severity, setSeverity] = useState(0.88);
  const [confidence, setConfidence] = useState(0.94);
  const [anomaly, setAnomaly] = useState(0.75);
  const [rlResult, setRlResult] = useState<any>(null);

  const runSolvers = async () => {
    const res = await api.runAlgorithms({
      ga_budget: gaBudget,
      dp_sla_budget: dpBudget,
      bo_iterations: boIter,
      attack_source: "internet_gw",
      attack_target: "db_vault",
    });
    setAlgoResult(res);
  };

  const runDQN = async () => {
    const res = await api.recommendRL({
      severity,
      confidence,
      anomaly_score: anomaly,
      propagation_risk: 0.7,
      asset_criticality: 0.9,
    });
    setRlResult(res);
  };

  useEffect(() => {
    runSolvers();
    runDQN();
  }, []);

  return (
    <div className="space-y-6">
      {/* DQN Reinforcement Learning Section */}
      <div className="rounded-xl border border-cyber-border bg-cyber-card p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-xl font-bold text-white">Deep Q-Network (DQN) Adaptive Response Engine</h2>
            <p className="text-sm text-slate-300">
              Reinforcement Learning selects proportional containment actions balancing breach damage vs disruption SLA cost.
            </p>
          </div>
          <button
            onClick={runDQN}
            className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500"
          >
            Evaluate DQN Policy
          </button>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
          <label className="rounded-lg bg-cyber-panel p-3 text-sm">
            <span className="text-slate-300">Threat Severity ({severity.toFixed(2)})</span>
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={severity}
              onChange={(e) => setSeverity(parseFloat(e.target.value))}
              className="mt-2 w-full"
            />
          </label>
          <label className="rounded-lg bg-cyber-panel p-3 text-sm">
            <span className="text-slate-300">Model Confidence ({confidence.toFixed(2)})</span>
            <input
              type="range"
              min="0.5"
              max="1"
              step="0.02"
              value={confidence}
              onChange={(e) => setConfidence(parseFloat(e.target.value))}
              className="mt-2 w-full"
            />
          </label>
          <label className="rounded-lg bg-cyber-panel p-3 text-sm">
            <span className="text-slate-300">Anomaly Score ({anomaly.toFixed(2)})</span>
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={anomaly}
              onChange={(e) => setAnomaly(parseFloat(e.target.value))}
              className="mt-2 w-full"
            />
          </label>
        </div>

        {rlResult && (
          <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="rounded-lg border border-emerald-500/40 bg-emerald-950/30 p-4">
              <div className="text-xs uppercase text-emerald-300">DQN Selected Strategy</div>
              <div className="mt-1 text-lg font-bold text-white">{rlResult.action_label}</div>
              <div className="mt-1 text-xs font-mono text-emerald-400">{rlResult.recommended_action}</div>
              <p className="mt-2 text-sm text-slate-300">{rlResult.description}</p>
            </div>
            <div className="space-y-2 rounded-lg bg-cyber-panel p-4">
              <div className="text-xs font-semibold uppercase text-sky-400">Action Q-Values</div>
              {rlResult.q_values.map((q: any) => (
                <div key={q.code} className="flex items-center justify-between text-xs">
                  <span className={q.selected ? "font-bold text-emerald-400" : "text-slate-300"}>
                    {q.selected ? "▶ " : ""}
                    {q.label}
                  </span>
                  <span className="font-mono text-sky-300">Q = {q.q_value}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Optimization Algorithms Controls */}
      <div className="rounded-xl border border-cyber-border bg-cyber-card p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-xl font-bold text-white">Cyber Defense Optimization Solvers</h2>
            <p className="text-sm text-slate-300">
              Genetic Algorithm, Bayesian Optimization (Gaussian Process), and Dynamic Programming planners.
            </p>
          </div>
          <button
            onClick={runSolvers}
            className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-500"
          >
            Run All Solvers
          </button>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
          <label className="rounded-lg bg-cyber-panel p-3 text-sm">
            <span className="text-slate-300">Genetic Algorithm Budget ({gaBudget})</span>
            <input
              type="range"
              min="30"
              max="130"
              step="5"
              value={gaBudget}
              onChange={(e) => setGaBudget(parseInt(e.target.value, 10))}
              className="mt-2 w-full"
            />
          </label>
          <label className="rounded-lg bg-cyber-panel p-3 text-sm">
            <span className="text-slate-300">DP SLA Downtime Budget ({dpBudget})</span>
            <input
              type="range"
              min="10"
              max="65"
              step="5"
              value={dpBudget}
              onChange={(e) => setDpBudget(parseInt(e.target.value, 10))}
              className="mt-2 w-full"
            />
          </label>
          <label className="rounded-lg bg-cyber-panel p-3 text-sm">
            <span className="text-slate-300">Bayesian Optimization Trials ({boIter})</span>
            <input
              type="range"
              min="5"
              max="20"
              step="1"
              value={boIter}
              onChange={(e) => setBoIter(parseInt(e.target.value, 10))}
              className="mt-2 w-full"
            />
          </label>
        </div>

        {algoResult && (
          <div className="mt-5 grid grid-cols-1 gap-4 lg:grid-cols-3">
            {/* GA */}
            <div className="rounded-lg bg-cyber-panel p-4">
              <h3 className="text-sm font-bold text-sky-400">Genetic Algorithm Allocation</h3>
              <p className="mt-1 text-xs text-slate-400">
                Risk Reduction: <strong className="text-emerald-400">{algoResult.genetic_algorithm.total_risk_reduction_score}</strong> | Cost:{" "}
                <strong>{algoResult.genetic_algorithm.total_cost_used}/{algoResult.genetic_algorithm.budget_limit}</strong>
              </p>
              <ul className="mt-3 space-y-1.5 text-xs">
                {algoResult.genetic_algorithm.selected_controls.map((c: any) => (
                  <li key={c.id} className="rounded bg-cyber-card px-2.5 py-1.5 text-slate-200">
                    {c.name} <span className="text-sky-400">({c.agent})</span>
                  </li>
                ))}
              </ul>
            </div>

            {/* Bayesian Opt */}
            <div className="rounded-lg bg-cyber-panel p-4">
              <h3 className="text-sm font-bold text-purple-400">Bayesian Hyperparameter Tuning</h3>
              <div className="mt-2 space-y-2 text-xs">
                <div className="flex justify-between rounded bg-cyber-card p-2">
                  <span>Optimal Threshold</span>
                  <strong className="text-purple-300">{algoResult.bayesian_optimization.best_anomaly_threshold}</strong>
                </div>
                <div className="flex justify-between rounded bg-cyber-card p-2">
                  <span>Optimal Confidence Weight</span>
                  <strong className="text-purple-300">{algoResult.bayesian_optimization.best_confidence_weight}</strong>
                </div>
                <div className="flex justify-between rounded bg-cyber-card p-2">
                  <span>Estimated Best F1</span>
                  <strong className="text-emerald-400">{algoResult.bayesian_optimization.best_estimated_f1}</strong>
                </div>
              </div>
            </div>

            {/* Dynamic Programming */}
            <div className="rounded-lg bg-cyber-panel p-4">
              <h3 className="text-sm font-bold text-amber-400">Dynamic Programming Response Plan</h3>
              <p className="mt-1 text-xs text-slate-400">
                Total Impact: <strong className="text-amber-300">{algoResult.dynamic_programming.optimal_mitigation_impact}</strong> | SLA Used:{" "}
                <strong>{algoResult.dynamic_programming.sla_cost_used}/{algoResult.dynamic_programming.max_sla_downtime_budget}</strong>
              </p>
              <ul className="mt-3 space-y-1.5 text-xs">
                {algoResult.dynamic_programming.ordered_response_plan.map((s: any) => (
                  <li key={s.id} className="flex justify-between rounded bg-cyber-card px-2.5 py-1.5 text-slate-200">
                    <span>{s.action}</span>
                    <span className="text-amber-400">+{s.impact}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

