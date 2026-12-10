import { AttackPathResult, OverviewResponse, PredictionRecord, TopologyEdge, TopologyNode } from "../types";

const API_BASE = import.meta.env.VITE_API_URL || "";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    ...init,
    credentials: "include",
  });
  if (!res.ok) {
    if (res.status === 401) {
      window.dispatchEvent(new Event("cognishield:auth-expired"));
    }
    throw new Error(`API error (${res.status}): ${await res.text()}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getSession: () =>
    requestJson<{ authenticated: boolean; username: string }>("/api/auth/session"),

  login: (username: string, password: string) =>
    requestJson<{ authenticated: boolean; username: string }>("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    }),

  logout: () =>
    requestJson<{ authenticated: boolean }>("/api/auth/logout", { method: "POST" }),

  getOverview: () => requestJson<OverviewResponse>("/api/overview"),

  predictSample: () =>
    requestJson<{
      filename: string;
      total_rows_analyzed: number;
      attacks_detected: number;
      critical_threats: number;
      benign_count: number;
      predictions: PredictionRecord[];
    }>("/api/predict/sample"),

  predictCsv: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return requestJson<{
      filename: string;
      total_rows_analyzed: number;
      total_rows_uploaded: number;
      rows_skipped_invalid_features: number;
      attacks_detected: number;
      critical_threats: number;
      benign_count: number;
      predictions_returned: number;
      predictions_preview_limit: number;
      predictions: PredictionRecord[];
    }>("/api/predict/csv", { method: "POST", body: form });
  },

  explainSample: (idx: number) => requestJson<PredictionRecord>(`/api/xai/sample/${idx}`),

  getTopology: (source = "internet_gw", target = "db_vault") =>
    requestJson<{
      topology: { backend: string; nodes: TopologyNode[]; edges: TopologyEdge[] };
      attack_path_analysis: AttackPathResult;
    }>(`/api/graph/topology?source=${source}&target=${target}`),

  runAlgorithms: (payload: {
    ga_budget: number;
    dp_sla_budget: number;
    bo_iterations: number;
    attack_source: string;
    attack_target: string;
  }) =>
    requestJson<any>("/api/algorithms/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  recommendRL: (payload: {
    severity: number;
    confidence: number;
    anomaly_score: number;
    propagation_risk: number;
    asset_criticality: number;
  }) =>
    requestJson<any>("/api/rl/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  runFLRound: () => requestJson<any>("/api/fl/round", { method: "POST" }),
};

