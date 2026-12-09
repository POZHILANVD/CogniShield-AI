"""CogniShield AI FastAPI + WebSocket Backend.

Serves:
- Multi-model inference (FL IDSNet, Temporal Transformer, Isolation Forest, Autoencoder threshold)
- GNN Attack Propagation & Dijkstra / BFS / DFS Attack Path Analysis
- Deep Q-Network (DQN) Adaptive Response Recommendations
- Integrated Gradients and LIME explainability
- Genetic Algorithm, Bayesian Optimization, Dynamic Programming Solvers
- In-process synthetic FedAvg demonstration rounds (not secure aggregation or formal DP)
- WebSocket Real-Time Telemetry Stream (/ws/live-feed)
"""

import asyncio
import io
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from algorithms.security_algorithms import (
    analyze_attack_paths,
    run_bayesian_optimization,
    run_dynamic_programming_response,
    run_genetic_resource_optimization,
)
from api.storage import CogniShieldStorage
from core.config import (
    AGENT_MAP,
    BASE_DIR,
    MITIGATION_ACTIONS,
    MODEL_DIR,
    RESULT_DIR,
    SEVERITY_LEVELS,
    calculate_threat_score,
    load_classes,
    load_feature_cols,
    load_fl_classifier,
    load_model_config,
    load_scaler,
)
from federated.flower_coordinator import AGENT_PROFILES, MultiAgentFLCoordinator
from models.dqn_response import DQNResponseEngine
from models.gnn_propagation import GNNPropagationEngine
from models.isolation_forest_ids import IsolationForestEngine
from models.transformer_ids import TransformerIDSEngine
from models.xai_engine import RealTimeXAIEngine

logger = logging.getLogger(__name__)

# ── Initialize Core Models & Engines ──────────────────────────────────
classes = load_classes()
feature_cols = load_feature_cols()
scaler = load_scaler()
model_config = load_model_config()
ids_model, ids_pretrained = load_fl_classifier()
storage = CogniShieldStorage()
preprocessing_ready = (
    scaler is not None
    and getattr(scaler, "n_features_in_", len(feature_cols)) == len(feature_cols)
)
model_status = (
    "ready_for_research_evaluation"
    if ids_pretrained and preprocessing_ready
    else "demo_only_missing_model_or_preprocessing"
)
prediction_mode = "research_model" if model_status == "ready_for_research_evaluation" else "demo_only"

# Load sample reference data for fast model calibration & replay
SAMPLE_CSV_PATH = os.path.join(BASE_DIR, "sample_upload_test.csv")
_ref_X_scaled: Optional[np.ndarray] = None
_reference_data_mode = "synthetic_demo"
if os.path.exists(SAMPLE_CSV_PATH):
    try:
        _df_ref = pd.read_csv(SAMPLE_CSV_PATH)
        _df_ref.columns = _df_ref.columns.str.strip()
        _mat = np.zeros((len(_df_ref), len(feature_cols)), dtype=np.float32)
        for i, col in enumerate(feature_cols):
            if col in _df_ref.columns:
                _mat[:, i] = pd.to_numeric(_df_ref[col], errors="coerce").fillna(0.0).replace([np.inf, -np.inf], 0.0).values
        _ref_X_scaled = scaler.transform(_mat).astype(np.float32) if scaler is not None else _mat
        _reference_data_mode = "bundled_csv"
    except Exception:
        logger.exception("Could not load reference CSV at %s; using synthetic demo data.", SAMPLE_CSV_PATH)
        _ref_X_scaled = None

if _ref_X_scaled is None:
    rng = np.random.default_rng(42)
    _ref_X_scaled = rng.normal(0.0, 0.8, size=(30, len(feature_cols))).astype(np.float32)

gnn_engine = GNNPropagationEngine()
transformer_engine = TransformerIDSEngine(input_size=len(feature_cols), num_classes=len(classes))
transformer_calibration = transformer_engine.calibrate_with_teacher(ids_model, _ref_X_scaled)
iforest_engine = IsolationForestEngine()
iforest_calibration = iforest_engine.fit_baseline(_ref_X_scaled)
dqn_engine = DQNResponseEngine()
xai_engine = RealTimeXAIEngine(ids_model, feature_cols, classes, background_X=_ref_X_scaled)
fl_coordinator = MultiAgentFLCoordinator(input_size=len(feature_cols), num_classes=len(classes))

# ── FastAPI App ───────────────────────────────────────────────────────
app = FastAPI(
    title="CogniShield AI — Explainable Federated Multi-Agent Cyber Threat API",
    version="2.0.0",
    description="Full-stack Cyber Threat Prediction Platform (FL + GNN + Transformer + Isolation Forest + DQN + XAI + Algorithms)",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FlowRequest(BaseModel):
    features: List[float]
    src_ip: Optional[str] = "192.168.1.50"
    dst_ip: Optional[str] = "10.0.0.12"
    port: Optional[int] = 443


class RLRequest(BaseModel):
    severity: float = 0.85
    confidence: float = 0.92
    anomaly_score: float = 0.78
    propagation_risk: float = 0.65
    asset_criticality: float = 0.90


class AlgoRequest(BaseModel):
    ga_budget: int = 75
    dp_sla_budget: int = 35
    bo_iterations: int = 10
    attack_source: str = "internet_gw"
    attack_target: str = "db_vault"


def _scale_dataframe(df: pd.DataFrame) -> np.ndarray:
    df_clean = df.copy()
    df_clean.columns = df_clean.columns.str.strip()
    X_mat = np.zeros((len(df_clean), len(feature_cols)), dtype=np.float32)
    for i, col in enumerate(feature_cols):
        if col in df_clean.columns:
            s = pd.to_numeric(df_clean[col], errors="coerce").fillna(0.0).replace([np.inf, -np.inf], 0.0)
            X_mat[:, i] = s.values
    if scaler is not None:
        return scaler.transform(X_mat).astype(np.float32)
    return X_mat


def _evaluate_batch(X_scaled: np.ndarray, include_xai_first_n: int = 5) -> List[Dict[str, Any]]:
    if len(X_scaled) == 0:
        return []

    with torch.no_grad():
        logits = ids_model(torch.from_numpy(X_scaled))
        probs = torch.softmax(logits, dim=1).numpy()
        pred_indices = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1)

    trans_results = transformer_engine.predict_batch(X_scaled, classes)
    ifor_results = iforest_engine.score_batch(X_scaled)

    sev_weight_norm = {"CRITICAL": 1.0, "HIGH": 0.78, "MEDIUM": 0.55, "LOW": 0.35, "SAFE": 0.05}
    records: List[Dict[str, Any]] = []

    for i in range(len(X_scaled)):
        p_idx = int(pred_indices[i])
        pred_label = classes[p_idx] if p_idx < len(classes) else str(p_idx)
        conf = float(confidences[i])
        anom_comb = float(0.5 * ifor_results[i]["iforest_anomaly_score"] + 0.5 * trans_results[i]["temporal_anomaly_score"])
        risk_score, risk_tier = calculate_threat_score(pred_label, conf, anom_comb)
        sev_norm = sev_weight_norm.get(risk_tier, 0.2)
        dqn_rec = dqn_engine.recommend(sev_norm, conf, anom_comb, propagation_risk=risk_score / 100.0, asset_criticality=0.8)

        xai_top = xai_engine.explain_integrated_gradients(X_scaled[i], top_k=5) if i < include_xai_first_n else []

        records.append(
            {
                "sample_id": i + 1,
                "prediction_mode": prediction_mode,
                "predicted_attack": pred_label,
                "confidence": round(conf * 100.0, 2),
                "transformer_prediction": trans_results[i]["transformer_label"],
                "transformer_anomaly": trans_results[i]["temporal_anomaly_score"],
                "iforest_is_anomaly": ifor_results[i]["iforest_is_anomaly"],
                "iforest_anomaly_score": ifor_results[i]["iforest_anomaly_score"],
                "threat_risk_score": risk_score,
                "severity_tier": risk_tier,
                "responsible_agent": AGENT_MAP.get(pred_label, "Agent 1 (Endpoint Monitoring Agent)"),
                "rule_mitigation": MITIGATION_ACTIONS.get(pred_label, "Monitor flow."),
                "dqn_action": dqn_rec["recommended_action"],
                "dqn_action_label": dqn_rec["action_label"],
                "feature_attributions": xai_top,
            }
        )
    return records


@app.get("/", tags=["General"])
def root():
    return {
        "name": "CogniShield AI",
        "version": "2.0.0",
        "docs": "/docs",
        "websocket": "/ws/live-feed",
    }


@app.get("/api/health", tags=["System"])
def health():
    return {
        "status": "online",
        "fl_pretrained_loaded": ids_pretrained,
        "model_status": model_status,
        "preprocessing_status": "scaler_loaded" if preprocessing_ready else "scaler_missing_or_feature_mismatch",
        "reference_data_mode": _reference_data_mode,
        "features": len(feature_cols),
        "classes": len(classes),
        "storage": storage.status(),
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/overview", tags=["System"])
def get_overview():
    """Return full CogniShield AI system telemetry, model inventory, and FL history."""
    fl_history = []
    fl_log_path = os.path.join(RESULT_DIR, "fl_log.txt")
    if os.path.exists(fl_log_path):
        try:
            fl_history = pd.read_csv(fl_log_path).to_dict(orient="records")
        except Exception:
            fl_history = []

    return {
        "system": "CogniShield AI v2.0",
        "reference_data_mode": _reference_data_mode,
        "model_status": model_status,
        "preprocessing_status": "scaler_loaded" if preprocessing_ready else "scaler_missing_or_feature_mismatch",
        "storage_backends": storage.status(),
        "models_active": {
            "Federated IDSNet (PyTorch)": "Artifact loaded; metrics not verified" if ids_pretrained else "Initialized; untrained",
            "LSTM Autoencoder": "Artifact present; not used by API inference" if os.path.exists(os.path.join(MODEL_DIR, "lstm_autoencoder.pth")) else "Not trained",
            "Temporal Transformer IDS": transformer_calibration["status"] + " on reference/demo data",
            "Isolation Forest": iforest_calibration["status"] + " on reference/demo data",
            "Attack Propagation GNN": "Synthetic-topology demonstration",
            "DQN Adaptive Response Agent": "Trained on simulated scenarios",
            "XAI Engine": "Integrated Gradients + LIME",
        },
        "agents": AGENT_PROFILES,
        "fl_history": fl_history,
        "db_stats": storage.get_summary_stats(),
        "recent_alerts": storage.get_recent_attacks(15),
    }


@app.post("/api/predict/csv", tags=["Detection"])
async def predict_csv(file: UploadFile = File(...)):
    """Upload a network flow CSV and run full multi-model + RL + XAI assessment."""
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content), low_memory=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    df_slice = df.head(200)
    X_scaled = _scale_dataframe(df_slice)
    predictions = _evaluate_batch(X_scaled, include_xai_first_n=10)

    # Aggregate alert pressure per node for GNN propagation update
    attack_count = sum(1 for r in predictions if r["predicted_attack"] != "BENIGN")
    critical_count = sum(1 for r in predictions if r["severity_tier"] == "CRITICAL")
    node_alerts = _derive_node_alerts(predictions)
    topology = gnn_engine.predict_topology_risk(node_alerts)

    for r in predictions[:5]:
        if r["predicted_attack"] != "BENIGN":
            storage.log_attack(
                attack_type=r["predicted_attack"],
                severity=r["severity_tier"],
                confidence=r["confidence"],
                recon_error=r["iforest_anomaly_score"],
            )

    return {
        "filename": file.filename,
        "total_rows_analyzed": len(predictions),
        "attacks_detected": attack_count,
        "critical_threats": critical_count,
        "benign_count": len(predictions) - attack_count,
        "predictions": predictions,
        "gnn_topology": topology,
    }


@app.get("/api/predict/sample", tags=["Detection"])
def predict_builtin_sample():
    """Run full multi-model pipeline on the built-in CICIDS2017 sample dataset."""
    predictions = _evaluate_batch(_ref_X_scaled[:20], include_xai_first_n=15)
    attack_count = sum(1 for r in predictions if r["predicted_attack"] != "BENIGN")
    critical_count = sum(1 for r in predictions if r["severity_tier"] == "CRITICAL")
    node_alerts = _derive_node_alerts(predictions)
    topology = gnn_engine.predict_topology_risk(node_alerts)
    return {
        "filename": "sample_upload_test.csv" if _reference_data_mode == "bundled_csv" else "synthetic-demo-data",
        "total_rows_analyzed": len(predictions),
        "attacks_detected": attack_count,
        "critical_threats": critical_count,
        "benign_count": len(predictions) - attack_count,
        "predictions": predictions,
        "gnn_topology": topology,
    }


@app.post("/api/predict/explain", tags=["Explainability"])
def explain_flow(req: FlowRequest):
    """Classify a single 78-feature flow and return SHAP + LIME explanations + DQN action."""
    if len(req.features) != len(feature_cols):
        raise HTTPException(status_code=422, detail=f"Expected {len(feature_cols)} features, got {len(req.features)}")
    arr = np.array(req.features, dtype=np.float32).reshape(1, -1)
    X_scaled = scaler.transform(arr).astype(np.float32) if scaler is not None else arr
    res = _evaluate_batch(X_scaled, include_xai_first_n=1)[0]
    res["lime_rules"] = xai_engine.explain_lime(X_scaled[0], top_k=6)
    return res


@app.get("/api/xai/sample/{sample_idx}", tags=["Explainability"])
def explain_sample_index(sample_idx: int = 1):
    """Explain a specific sample from the reference dataset with both SHAP and LIME."""
    idx = max(0, min(sample_idx, len(_ref_X_scaled) - 1))
    x_row = _ref_X_scaled[idx : idx + 1]
    res = _evaluate_batch(x_row, include_xai_first_n=1)[0]
    res["lime_rules"] = xai_engine.explain_lime(x_row[0], top_k=6)
    return res


@app.get("/api/graph/topology", tags=["Graph & Algorithms"])
def get_graph_topology(source: str = "internet_gw", target: str = "db_vault"):
    """Compute GNN node propagation risks and Dijkstra / BFS / DFS attack path."""
    cached = storage.cache_get(f"topo:{source}:{target}")
    if cached:
        return cached
    preds = _evaluate_batch(_ref_X_scaled[:15], include_xai_first_n=0)
    node_alerts = _derive_node_alerts(preds)
    topo = gnn_engine.predict_topology_risk(node_alerts)
    risk_map = {n["id"]: n["gnn_propagation_risk"] for n in topo["nodes"]}
    paths = analyze_attack_paths(source=source, target=target, node_risks=risk_map)
    out = {"topology": topo, "attack_path_analysis": paths}
    storage.cache_set(f"topo:{source}:{target}", out, ttl_seconds=30)
    return out


@app.post("/api/rl/recommend", tags=["Reinforcement Learning"])
def rl_recommend(req: RLRequest):
    return dqn_engine.recommend(
        severity_norm=req.severity,
        confidence=req.confidence,
        anomaly_score=req.anomaly_score,
        propagation_risk=req.propagation_risk,
        asset_criticality=req.asset_criticality,
    )


@app.post("/api/algorithms/run", tags=["Graph & Algorithms"])
def run_all_algorithms(req: AlgoRequest):
    preds = _evaluate_batch(_ref_X_scaled[:15], include_xai_first_n=0)
    topo = gnn_engine.predict_topology_risk(_derive_node_alerts(preds))
    risk_map = {n["id"]: n["gnn_propagation_risk"] for n in topo["nodes"]}
    return {
        "dijkstra_attack_path": analyze_attack_paths(req.attack_source, req.attack_target, risk_map),
        "genetic_algorithm": run_genetic_resource_optimization(budget=req.ga_budget),
        "bayesian_optimization": run_bayesian_optimization(n_iterations=req.bo_iterations),
        "dynamic_programming": run_dynamic_programming_response(max_sla_budget=req.dp_sla_budget),
    }


@app.post("/api/fl/round", tags=["Federated Learning"])
def simulate_fl_round():
    """Run one synthetic in-process FedAvg demonstration round."""
    return fl_coordinator.run_federated_round()


@app.websocket("/ws/live-feed")
async def websocket_live_feed(websocket: WebSocket):
    """Stream real-time multi-model threat telemetry over WebSocket."""
    await websocket.accept()
    idx = 0
    try:
        while True:
            row = _ref_X_scaled[idx : idx + 1]
            pred = _evaluate_batch(row, include_xai_first_n=1)[0]
            pred["timestamp"] = datetime.now().strftime("%H:%M:%S")
            pred["stream_seq"] = idx + 1
            await websocket.send_json(pred)
            idx = (idx + 1) % len(_ref_X_scaled)
            await asyncio.sleep(1.5)
    except WebSocketDisconnect:
        pass


def _derive_node_alerts(predictions: List[Dict[str, Any]]) -> Dict[str, float]:
    counts: Dict[str, float] = {
        "internet_gw": 0.15,
        "dmz_web": 0.12,
        "endpoint_ws": 0.10,
        "iot_hub": 0.10,
        "auth_iam": 0.12,
        "app_cluster": 0.10,
        "db_vault": 0.08,
        "backup_nas": 0.05,
    }
    for p in predictions:
        lbl = p["predicted_attack"]
        if lbl == "BENIGN":
            continue
        boost = min(0.25, p["threat_risk_score"] / 400.0)
        if lbl in ("DDoS", "DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest"):
            counts["internet_gw"] = min(1.0, counts["internet_gw"] + boost)
            counts["dmz_web"] = min(1.0, counts["dmz_web"] + boost * 0.8)
        elif lbl in ("PortScan", "Web Attack  Brute Force"):
            counts["endpoint_ws"] = min(1.0, counts["endpoint_ws"] + boost)
        elif lbl in ("FTP-Patator", "SSH-Patator"):
            counts["auth_iam"] = min(1.0, counts["auth_iam"] + boost)
        elif lbl in ("Bot", "Heartbleed"):
            counts["iot_hub"] = min(1.0, counts["iot_hub"] + boost)
        else:
            counts["app_cluster"] = min(1.0, counts["app_cluster"] + boost)
            counts["db_vault"] = min(1.0, counts["db_vault"] + boost * 0.7)
    return counts


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
