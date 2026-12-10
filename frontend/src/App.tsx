import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  Brain,
  Cpu,
  LogOut,
  Network,
  Radio,
  Shield,
  Upload,
} from "lucide-react";
import {
  CategoryScale,
  Chart as ChartJS,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
  BarElement,
} from "chart.js";
import { Line, Bar } from "react-chartjs-2";
import { api } from "./api/client";
import { OverviewResponse, PredictionRecord } from "./types";
import { AttackGraphPanel } from "./components/AttackGraphPanel";
import { AlgorithmsLab } from "./components/AlgorithmsLab";

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, BarElement, Tooltip, Legend);

type TabKey = "predict" | "stream" | "graph" | "algorithms" | "federated";
type AuthStatus = "checking" | "required" | "authenticated" | "unavailable";

function messageFromError(error: unknown): string {
  return error instanceof Error ? error.message : "An unexpected error occurred.";
}

const SEVERITY_STYLE: Record<string, string> = {
  CRITICAL: "bg-red-700/80 text-red-100 border-red-500",
  HIGH: "bg-orange-700/80 text-orange-100 border-orange-500",
  MEDIUM: "bg-amber-700/80 text-amber-100 border-amber-500",
  LOW: "bg-blue-700/80 text-blue-100 border-blue-500",
  SAFE: "bg-emerald-700/80 text-emerald-100 border-emerald-500",
};

export default function App() {
  const [authStatus, setAuthStatus] = useState<AuthStatus>("checking");
  const [authError, setAuthError] = useState("");
  const [apiError, setApiError] = useState("");
  const [username, setUsername] = useState("");
  const [loginUsername, setLoginUsername] = useState("");
  const [loginPassword, setLoginPassword] = useState("");
  const [loginBusy, setLoginBusy] = useState(false);
  const [activeTab, setActiveTab] = useState<TabKey>("predict");
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [predictions, setPredictions] = useState<PredictionRecord[]>([]);
  const [summary, setSummary] = useState({
    total: 0,
    uploaded: 0,
    skipped: 0,
    attacks: 0,
    critical: 0,
    benign: 0,
    file: "",
  });
  const [selectedPred, setSelectedPred] = useState<PredictionRecord | null>(null);
  const [predictionSource, setPredictionSource] = useState<"sample" | "csv" | null>(null);
  const [loadingPred, setLoadingPred] = useState(false);

  const [wsConnected, setWsConnected] = useState(false);
  const [liveFeed, setLiveFeed] = useState<PredictionRecord[]>([]);
  const wsRef = useRef<WebSocket | null>(null);

  const [flRoundResult, setFlRoundResult] = useState<any>(null);

  useEffect(() => {
    let active = true;
    api.getSession()
      .then((session) => {
        if (active) {
          setUsername(session.username);
          setAuthStatus("authenticated");
        }
      })
      .catch((error: unknown) => {
        if (active) {
          const message = messageFromError(error);
          const requiresLogin = message.includes("(401)");
          setAuthError(requiresLogin ? "" : message);
          setAuthStatus(requiresLogin ? "required" : "unavailable");
        }
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (authStatus !== "authenticated") return;
    let active = true;
    api.getOverview()
      .then((data) => {
        if (active) setOverview(data);
      })
      .catch((error: unknown) => {
        if (active) setApiError(messageFromError(error));
      });
    return () => {
      active = false;
    };
  }, [authStatus]);

  useEffect(() => {
    const expireSession = () => {
      setAuthStatus("required");
      setOverview(null);
      setUsername("");
      wsRef.current?.close();
    };
    window.addEventListener("cognishield:auth-expired", expireSession);
    return () => window.removeEventListener("cognishield:auth-expired", expireSession);
  }, []);

  const submitLogin = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setLoginBusy(true);
    setAuthError("");
    try {
      const session = await api.login(loginUsername, loginPassword);
      setUsername(session.username);
      setLoginPassword("");
      setAuthStatus("authenticated");
    } catch (error) {
      setAuthError(messageFromError(error));
    } finally {
      setLoginBusy(false);
    }
  };

  const signOut = async () => {
    try {
      await api.logout();
      wsRef.current?.close();
      setUsername("");
      setOverview(null);
      setAuthStatus("required");
    } catch (error) {
      setApiError(messageFromError(error));
    }
  };

  const runSamplePrediction = async () => {
    setLoadingPred(true);
    setApiError("");
    try {
      const res = await api.predictSample();
      setPredictions(res.predictions);
      setSelectedPred(res.predictions[0] || null);
      setPredictionSource("sample");
      setSummary({
        total: res.total_rows_analyzed,
        uploaded: res.total_rows_analyzed,
        skipped: 0,
        attacks: res.attacks_detected,
        critical: res.critical_threats,
        benign: res.benign_count,
        file: res.filename,
      });
    } catch (error) {
      setApiError(messageFromError(error));
    } finally {
      setLoadingPred(false);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoadingPred(true);
    setApiError("");
    try {
      const res = await api.predictCsv(file);
      setPredictions(res.predictions);
      setSelectedPred(res.predictions[0] || null);
      setPredictionSource("csv");
      setSummary({
        total: res.total_rows_analyzed,
        uploaded: res.total_rows_uploaded,
        skipped: res.rows_skipped_invalid_features,
        attacks: res.attacks_detected,
        critical: res.critical_threats,
        benign: res.benign_count,
        file: res.filename,
      });
    } catch (error) {
      setApiError(messageFromError(error));
    } finally {
      setLoadingPred(false);
    }
  };

  const inspectXAI = async (sampleIdx: number) => {
    const prediction = predictions.find((item) => item.sample_id === sampleIdx);
    if (!prediction) return;
    setSelectedPred(prediction);
    if (predictionSource !== "sample") return;

    try {
      const detailed = await api.explainSample(sampleIdx - 1);
      setSelectedPred(detailed);
    } catch (error) {
      setApiError(messageFromError(error));
    }
  };

  const toggleWebSocket = () => {
    if (wsConnected && wsRef.current) {
      wsRef.current.close();
      setWsConnected(false);
      return;
    }
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const wsUrl = `${proto}://${window.location.host}/ws/live-feed`;
    const ws = new WebSocket(wsUrl);
    ws.onopen = () => setWsConnected(true);
    ws.onclose = (event) => {
      setWsConnected(false);
      if (event.code === 1008) {
        window.dispatchEvent(new Event("cognishield:auth-expired"));
      }
    };
    ws.onerror = () => setApiError("Live telemetry WebSocket connection failed.");
    ws.onmessage = (evt) => {
      const rec: PredictionRecord = JSON.parse(evt.data);
      setLiveFeed((prev) => [rec, ...prev].slice(0, 40));
    };
    wsRef.current = ws;
  };

  const triggerFLRound = async () => {
    try {
      setApiError("");
      const res = await api.runFLRound();
      setFlRoundResult(res);
    } catch (error) {
      setApiError(messageFromError(error));
    }
  };

  const tabs: { key: TabKey; label: string; icon: React.ReactNode }[] = [
    { key: "predict", label: "Dataset Prediction & XAI", icon: <Upload className="h-4 w-4" /> },
    { key: "stream", label: "Live telemetry", icon: <Radio className="h-4 w-4" /> },
    { key: "graph", label: "GNN & Attack Graph", icon: <Network className="h-4 w-4" /> },
    { key: "algorithms", label: "DQN RL & Algorithms", icon: <Cpu className="h-4 w-4" /> },
    { key: "federated", label: "Federated Learning Demo", icon: <Brain className="h-4 w-4" /> },
  ];

  if (authStatus === "checking") {
    return (
      <main className="flex min-h-screen items-center justify-center text-slate-200">
        Checking your CogniShield session…
      </main>
    );
  }

  if (authStatus !== "authenticated") {
    return (
      <main className="flex min-h-screen items-center justify-center px-6 py-10">
        <form
          onSubmit={submitLogin}
          className="w-full max-w-md space-y-5 rounded-2xl border border-cyber-border bg-cyber-panel p-8 shadow-xl"
        >
          <div className="flex items-center gap-3">
            <Shield className="h-8 w-8 text-sky-400" />
            <div>
              <h1 className="text-xl font-bold text-white">CogniShield sign in</h1>
              <p className="text-sm text-slate-400">Local research workspace</p>
            </div>
          </div>
          {(authError || authStatus === "unavailable") && (
            <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-950/40 p-3 text-sm text-rose-200">
              {authError || "Authentication is unavailable. Check the API configuration."}
            </div>
          )}
          {authStatus === "unavailable" && (
            <p className="text-xs text-amber-200">
              Configure COGNISHIELD_AUTH_USERNAME, COGNISHIELD_AUTH_PASSWORD, and
              COGNISHIELD_AUTH_SECRET, then restart the API.
            </p>
          )}
          <label className="block space-y-1 text-sm text-slate-200">
            <span>Username</span>
            <input
              autoComplete="username"
              value={loginUsername}
              onChange={(event) => setLoginUsername(event.target.value)}
              className="w-full rounded-lg border border-cyber-border bg-cyber-card px-3 py-2 text-white"
              required
            />
          </label>
          <label className="block space-y-1 text-sm text-slate-200">
            <span>Password</span>
            <input
              type="password"
              autoComplete="current-password"
              value={loginPassword}
              onChange={(event) => setLoginPassword(event.target.value)}
              className="w-full rounded-lg border border-cyber-border bg-cyber-card px-3 py-2 text-white"
              required
            />
          </label>
          <button
            type="submit"
            disabled={loginBusy || authStatus === "unavailable"}
            className="w-full rounded-lg bg-sky-600 px-4 py-2.5 font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
          >
            {loginBusy ? "Signing in..." : "Sign in"}
          </button>
        </form>
      </main>
    );
  }

  return (
    <div className="min-h-screen px-6 py-6">
      <div className="mx-auto max-w-7xl space-y-6">
        {/* Top Bar */}
        <header className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-cyber-border bg-cyber-panel/90 px-6 py-4 shadow-xl">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-sky-600/20 border border-sky-500/40">
              <Shield className="h-6 w-6 text-sky-400" />
            </div>
            <div>
              <h1 className="text-2xl font-extrabold tracking-tight text-white">CogniShield AI v2.0</h1>
              <p className="text-xs text-slate-300">
                Explainable Federated Multi-Agent Cyber Threat Prediction System
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            {overview &&
              Object.entries(overview.storage_backends).map(([k, v]) => (
                <span key={k} className="rounded-lg border border-cyber-border bg-cyber-card px-3 py-1.5 text-sky-300">
                  {v}
                </span>
              ))}
            <span className="rounded-lg border border-cyber-border bg-cyber-card px-3 py-1.5 text-slate-300">
              {username}
            </span>
            <button
              onClick={signOut}
              className="flex items-center gap-1 rounded-lg border border-cyber-border bg-cyber-card px-3 py-1.5 text-slate-300 hover:text-white"
            >
              <LogOut className="h-3.5 w-3.5" />
              Sign out
            </button>
          </div>
        </header>

        {apiError && (
          <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
            {apiError}
          </div>
        )}

        {overview && (
          <aside className="rounded-xl border border-amber-500/40 bg-amber-950/30 px-4 py-3 text-sm text-amber-100">
            <strong>Prototype status:</strong> model {overview.model_status}; preprocessing{" "}
            {overview.preprocessing_status}; reference input {overview.reference_data_mode}.{" "}
            {overview.model_status === "ready_for_research_evaluation"
              ? "Research results still require independent validation."
              : "Predictions are demo-only and are not validated threat detections."}
          </aside>
        )}

        {/* Navigation Tabs */}
        <nav className="flex flex-wrap gap-2">
          {tabs.map((t) => (
            <button
              key={t.key}
              onClick={() => setActiveTab(t.key)}
              className={`flex items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold transition ${
                activeTab === t.key
                  ? "bg-gradient-to-r from-blue-700 to-sky-600 text-white shadow-lg shadow-sky-900/40"
                  : "border border-cyber-border bg-cyber-card text-slate-300 hover:border-sky-500 hover:text-white"
              }`}
            >
              {t.icon}
              {t.label}
            </button>
          ))}
        </nav>

        {/* TAB 1: PREDICTION & XAI */}
        {activeTab === "predict" && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-cyber-border bg-cyber-card p-5">
              <div>
                <h2 className="text-lg font-bold text-white">Multi-Model Threat Detection (IDSNet + Transformer + Isolation Forest + DQN)</h2>
                <p className="text-sm text-slate-300">
                  Upload any CICIDS2017-compatible CSV file or run the built-in multi-attack validation slice.
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Large CSVs are streamed and fully analyzed; detailed predictions show the first 200 flows.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <label className="cursor-pointer rounded-lg border border-sky-500/60 bg-cyber-panel px-4 py-2 text-sm font-semibold text-sky-300 hover:bg-sky-950">
                  Upload CSV File
                  <input type="file" accept=".csv" onChange={handleFileUpload} className="hidden" />
                </label>
                <button
                  onClick={runSamplePrediction}
                  disabled={loadingPred}
                  className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
                >
                  {loadingPred ? "Analyzing..." : "Run Built-In Sample"}
                </button>
              </div>
            </div>

            {summary.total > 0 && (
              <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
                <div className="rounded-xl border border-cyber-border bg-cyber-card p-4">
                  <div className="text-xs text-slate-400">Flows Analyzed ({summary.file})</div>
                  <div className="mt-1 text-2xl font-extrabold text-sky-400">{summary.total}</div>
                </div>
                <div className="rounded-xl border border-cyber-border bg-cyber-card p-4">
                  <div className="text-xs text-slate-400">Threats Detected</div>
                  <div className="mt-1 text-2xl font-extrabold text-rose-400">{summary.attacks}</div>
                </div>
                <div className="rounded-xl border border-cyber-border bg-cyber-card p-4">
                  <div className="text-xs text-slate-400">Critical Severity</div>
                  <div className="mt-1 text-2xl font-extrabold text-amber-400">{summary.critical}</div>
                </div>
                <div className="rounded-xl border border-cyber-border bg-cyber-card p-4">
                  <div className="text-xs text-slate-400">Benign Flows</div>
                  <div className="mt-1 text-2xl font-extrabold text-emerald-400">{summary.benign}</div>
                </div>
              </div>
            )}

            {predictionSource === "csv" && summary.skipped > 0 && (
              <p className="text-sm text-amber-300" role="status">
                Skipped {summary.skipped.toLocaleString()} of {summary.uploaded.toLocaleString()} rows with missing, non-numeric, or non-finite model features. The remaining {summary.total.toLocaleString()} rows were analyzed.
              </p>
            )}

            {predictions.length > 0 && (
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
                <div className="lg:col-span-2 overflow-x-auto rounded-xl border border-cyber-border bg-cyber-card">
                  {predictionSource === "csv" && predictions.length < summary.total && (
                    <p className="px-4 pt-3 text-xs text-slate-400">
                      All {summary.total.toLocaleString()} flows were analyzed. Showing the first {predictions.length.toLocaleString()} prediction details.
                    </p>
                  )}
                  <table className="w-full text-left text-xs">
                    <thead className="bg-cyber-panel text-sky-400 uppercase">
                      <tr>
                        <th className="px-4 py-3">#</th>
                        <th className="px-4 py-3">Attack (FL / Transf.)</th>
                        <th className="px-4 py-3">Risk</th>
                        <th className="px-4 py-3">IForest Anom</th>
                        <th className="px-4 py-3">DQN Action</th>
                        <th className="px-4 py-3">XAI</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800">
                      {predictions.map((p) => (
                        <tr key={p.sample_id} className="hover:bg-slate-800/40">
                          <td className="px-4 py-3 text-slate-300">{p.sample_id}</td>
                          <td className="px-4 py-3">
                            <div className="font-bold text-white">{p.predicted_attack}</div>
                            <div className="text-[11px] text-slate-400">
                              Conf {p.confidence}% | Transf: {p.transformer_prediction}
                            </div>
                          </td>
                          <td className="px-4 py-3">
                            <span className={`rounded border px-2 py-0.5 font-bold ${SEVERITY_STYLE[p.severity_tier]}`}>
                              {p.threat_risk_score} ({p.severity_tier})
                            </span>
                          </td>
                          <td className="px-4 py-3 font-mono text-slate-200">{p.iforest_anomaly_score}</td>
                          <td className="px-4 py-3 text-emerald-300">{p.dqn_action_label}</td>
                          <td className="px-4 py-3">
                            <button
                              onClick={() => inspectXAI(p.sample_id)}
                              className="rounded bg-sky-700/60 px-2.5 py-1 text-xs font-semibold text-sky-200 hover:bg-sky-600"
                            >
                              Explain
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* XAI Inspector Panel */}
                <div className="rounded-xl border border-cyber-border bg-cyber-card p-5 space-y-4">
                  <h3 className="text-sm font-bold uppercase tracking-wider text-sky-400">
                    Integrated Gradients & LIME Explanation
                  </h3>
                  {selectedPred ? (
                    <>
                      <div className="rounded-lg bg-cyber-panel p-3 text-xs">
                        <div className="text-slate-400">Selected Sample #{selectedPred.sample_id}</div>
                        <div className="mt-1 text-base font-bold text-white">{selectedPred.predicted_attack}</div>
                        <div className="text-slate-300">{selectedPred.responsible_agent}</div>
                      </div>
                      {selectedPred.feature_attributions.length > 0 && (
                        <Bar
                          data={{
                            labels: selectedPred.feature_attributions.map((f) => f.feature),
                            datasets: [
                              {
                                label: "Signed Integrated Gradients attribution",
                                data: selectedPred.feature_attributions.map((f) => f.feature_attribution),
                                backgroundColor: selectedPred.feature_attributions.map((f) =>
                                  f.feature_attribution >= 0 ? "#38bdf8" : "#f97316"
                                ),
                              },
                            ],
                          }}
                          options={{
                            indexAxis: "y",
                            plugins: { legend: { display: false } },
                            scales: {
                              x: { ticks: { color: "#94a3b8" } },
                              y: { ticks: { color: "#e2e8f0", font: { size: 10 } } },
                            },
                          }}
                        />
                      )}
                      <p className="text-[11px] text-slate-400">
                        Positive values support the predicted class; negative values oppose it.
                        Bulk CSV rows show Integrated Gradients; LIME is available for single-flow explanations.
                      </p>
                      {selectedPred.lime_rules && (
                        <div className="space-y-1.5">
                          <div className="text-xs font-semibold text-purple-300">LIME Surrogate Rules</div>
                          {selectedPred.lime_rules.map((r, idx) => (
                            <div key={idx} className="flex justify-between rounded bg-cyber-panel px-2.5 py-1 text-[11px]">
                              <span className="text-slate-200 truncate mr-2">{r.rule}</span>
                              <span className="font-mono text-purple-300">{r.lime_weight}</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </>
                  ) : (
                    <p className="text-xs text-slate-400">Run a prediction and click Explain on any row.</p>
                  )}
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 2: WEBSOCKET LIVE STREAM */}
        {activeTab === "stream" && (
          <div className="space-y-4 rounded-xl border border-cyber-border bg-cyber-card p-5">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-xl font-bold text-white">Authorized Live Flow Telemetry</h2>
                <p className="text-sm text-slate-300">
                  Receives scored flow records from an authorized sensor. This API does not capture packets.
                </p>
              </div>
              <button
                onClick={toggleWebSocket}
                className={`flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold text-white ${
                  wsConnected ? "bg-rose-600 hover:bg-rose-500" : "bg-emerald-600 hover:bg-emerald-500"
                }`}
              >
                <Activity className="h-4 w-4" />
                {wsConnected ? "Disconnect Stream" : "Connect Live Feed"}
              </button>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-cyber-panel text-sky-400 uppercase">
                  <tr>
                    <th className="px-4 py-2">Time</th>
                    <th className="px-4 py-2">Predicted Attack</th>
                    <th className="px-4 py-2">Risk Score</th>
                    <th className="px-4 py-2">Agent</th>
                    <th className="px-4 py-2">DQN Response</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {liveFeed.length === 0 && (
                    <tr>
                      <td colSpan={5} className="px-4 py-8 text-center text-slate-400">
                        No flow records received. Start the authorized flow-ingest agent to publish events.
                      </td>
                    </tr>
                  )}
                  {liveFeed.map((item, idx) => (
                    <tr key={idx}>
                      <td className="px-4 py-2 font-mono text-slate-400">{item.timestamp}</td>
                      <td className="px-4 py-2 font-bold text-white">{item.predicted_attack}</td>
                      <td className="px-4 py-2">{item.threat_risk_score} ({item.severity_tier})</td>
                      <td className="px-4 py-2 text-slate-300">{item.responsible_agent}</td>
                      <td className="px-4 py-2 text-emerald-300">{item.dqn_action_label}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* TAB 3: GNN & ATTACK GRAPH */}
        {activeTab === "graph" && <AttackGraphPanel />}

        {/* TAB 4: ALGORITHMS & DQN RL */}
        {activeTab === "algorithms" && <AlgorithmsLab />}

        {/* TAB 5: FEDERATED MULTI-AGENT HUB */}
        {activeTab === "federated" && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-cyber-border bg-cyber-card p-5">
              <div>
                <h2 className="text-xl font-bold text-white">In-Process Federated Learning Demonstration</h2>
                <p className="text-sm text-slate-300">
                  Five simulated client shards run a local FedAvg round. Updates are not encrypted and no formal privacy guarantee is provided.
                </p>
              </div>
              <button
                onClick={triggerFLRound}
                className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-500"
              >
                Simulate Live FL Round
              </button>
            </div>

            {overview && (
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <div className="rounded-xl border border-cyber-border bg-cyber-card p-5">
                  <h3 className="mb-3 text-sm font-bold text-sky-400">FL Accuracy & F1 Progression</h3>
                  <Line
                    data={{
                      labels: overview.fl_history.map((r) => `R${r.Round}`),
                      datasets: [
                        {
                          label: "Accuracy",
                          data: overview.fl_history.map((r) => r.Accuracy),
                          borderColor: "#38bdf8",
                          tension: 0.3,
                        },
                        {
                          label: "F1 Score",
                          data: overview.fl_history.map((r) => r.F1),
                          borderColor: "#10b981",
                          tension: 0.3,
                        },
                      ],
                    }}
                  />
                </div>
                <div className="space-y-2 rounded-xl border border-cyber-border bg-cyber-card p-5">
                  <h3 className="mb-2 text-sm font-bold text-sky-400">Active Federated Agents</h3>
                  {overview.agents.map((a) => (
                    <div key={a.id} className="flex items-center justify-between rounded-lg bg-cyber-panel px-4 py-2.5 text-xs">
                      <div>
                        <div className="font-bold text-white">{a.name}</div>
                        <div className="text-slate-400">{a.specialty}</div>
                      </div>
                      <span className="rounded bg-sky-900/60 px-2.5 py-1 text-sky-300">{a.samples} flows</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {flRoundResult && (
              <div className="rounded-xl border border-sky-500/40 bg-cyber-card p-5 space-y-3">
                <div className="text-sm font-bold text-white">
                  Round #{flRoundResult.round} Complete — {flRoundResult.framework} | Global Digest:{" "}
                  <span className="font-mono text-sky-400">{flRoundResult.global_model_digest}</span>
                </div>
                <p className="text-xs text-amber-300">{flRoundResult.privacy_status}</p>
                <div className="grid grid-cols-1 gap-3 md:grid-cols-5">
                  {flRoundResult.agent_reports.map((rep: any, i: number) => (
                    <div key={i} className="rounded-lg bg-cyber-panel p-3 text-xs">
                      <div className="font-bold text-white">{rep.agent}</div>
                      <div className="mt-1 text-slate-400">Loss: {rep.local_loss}</div>
                      <div className="font-mono text-[10px] text-emerald-400">Update digest: {rep.update_digest}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

