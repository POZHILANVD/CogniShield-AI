export interface FeatureAttribution {
  feature: string;
  feature_attribution: number;
  abs_importance: number;
  scaled_value: number;
  direction: string;
}

export interface LimeRule {
  rule: string;
  lime_weight: number;
  direction: string;
}

export interface PredictionRecord {
  sample_id: number;
  prediction_mode: "research_model" | "demo_only";
  predicted_attack: string;
  confidence: number;
  transformer_prediction: string;
  transformer_anomaly: number;
  iforest_is_anomaly: boolean;
  iforest_anomaly_score: number;
  threat_risk_score: number;
  severity_tier: "CRITICAL" | "HIGH" | "MEDIUM" | "LOW" | "SAFE";
  responsible_agent: string;
  rule_mitigation: string;
  dqn_action: string;
  dqn_action_label: string;
  feature_attributions: FeatureAttribution[];
  lime_rules?: LimeRule[];
  timestamp?: string;
  stream_seq?: number;
}

export interface TopologyNode {
  id: string;
  label: string;
  role: string;
  criticality: number;
  agent: string;
  direct_alert: number;
  gnn_propagation_risk: number;
  status: "CRITICAL" | "ELEVATED" | "NORMAL";
}

export interface TopologyEdge {
  source: string;
  target: string;
  traversal_cost: number;
  propagation_likelihood: number;
}

export interface AttackPathResult {
  algorithm: string;
  source: string;
  target: string;
  shortest_attack_path: string[];
  total_traversal_cost: number;
  compromise_probability: number;
  hops: { from: string; to: string; cost: number }[];
  bfs_blast_radius: { node: string; hop: number }[];
  alternate_paths_count: number;
}

export interface OverviewResponse {
  system: string;
  model_status: string;
  preprocessing_status: string;
  reference_data_mode: string;
  storage_backends: Record<string, string>;
  models_active: Record<string, string>;
  agents: { id: number; name: string; specialty: string; samples: number }[];
  fl_history: { Round: number; Accuracy: number; F1: number; Heuristic_Noise_Indicator?: number }[];
}

