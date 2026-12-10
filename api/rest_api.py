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
import json
import logging
import os
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from algorithms.security_algorithms import (
    analyze_attack_paths,
    run_bayesian_optimization,
    run_dynamic_programming_response,
    run_genetic_resource_optimization,
)
from api.auth import (
    COOKIE_NAME,
    AuthConfigurationError,
    LoginRateLimiter,
    allowed_origins,
    create_session_token,
    is_allowed_origin,
    load_auth_settings,
    verify_credentials,
    verify_session_token,
)
from api.storage import CogniShieldStorage
from core.anomaly_baseline import load_benign_training_rows
from core.feature_schema import resolve_feature_positions
from core.config import (
    AGENT_MAP,
    BASE_DIR,
    DATA_DIR,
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

CSV_UPLOAD_CHUNK_SIZE = 4096
CSV_PREDICTION_PREVIEW_LIMIT = 200

# ── Initialize Core Models & Engines ──────────────────────────────────
with open(
    os.path.join(BASE_DIR, "evaluation", "cicids2018_feature_map.json"),
    encoding="utf-8",
) as aliases_file:
    feature_aliases = json.load(aliases_file)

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
_ref_benign_scaled: Optional[np.ndarray] = None
_df_ref: Optional[pd.DataFrame] = None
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
        label_column = next(
            (
                column
                for column in _df_ref.columns
                if "".join(character for character in column.casefold() if character.isalnum())
                == "groundtruthlabel"
            ),
            None,
        )
        if label_column is not None:
            benign_mask = (
                _df_ref[label_column]
                .astype("string")
                .str.strip()
                .str.casefold()
                .eq("benign")
                .to_numpy()
            )
            _ref_benign_scaled = _ref_X_scaled[benign_mask]
    except Exception:
        logger.exception("Could not load reference CSV at %s; using synthetic demo data.", SAMPLE_CSV_PATH)
        _ref_X_scaled = None

if _ref_X_scaled is None:
    rng = np.random.default_rng(42)
    _ref_X_scaled = rng.normal(0.0, 0.8, size=(30, len(feature_cols))).astype(np.float32)

gnn_engine = GNNPropagationEngine()
transformer_engine = TransformerIDSEngine(input_size=len(feature_cols), num_classes=len(classes))
transformer_calibration = transformer_engine.calibrate_with_teacher(ids_model, _ref_X_scaled)
_iforest_baseline = load_benign_training_rows(
    Path(DATA_DIR),
    benign_index=classes.index("BENIGN"),
    feature_count=len(feature_cols),
)
if _iforest_baseline is not None and len(_iforest_baseline) >= 10:
    iforest_baseline_mode = "benign_training_shards"
else:
    _iforest_baseline = None
    if _ref_benign_scaled is not None and len(_ref_benign_scaled) >= 10:
        _iforest_baseline = _ref_benign_scaled
        iforest_baseline_mode = "bundled_benign_reference"
    else:
        iforest_baseline_mode = "synthetic_demo"
iforest_engine = IsolationForestEngine()
iforest_calibration = iforest_engine.fit_baseline(_iforest_baseline)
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
    allow_origins=sorted(allowed_origins()),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

login_rate_limiter = LoginRateLimiter()
telemetry_subscribers: set[asyncio.Queue[Dict[str, Any]]] = set()
telemetry_events_received = 0
telemetry_events_dropped = 0
telemetry_last_event_at: Optional[str] = None


@app.middleware("http")
async def require_authenticated_session(request: Request, call_next):
    if request.method == "OPTIONS" or request.url.path in {
        "/api/health",
        "/api/auth/login",
    }:
        response = await call_next(request)
    else:
        try:
            settings = load_auth_settings()
        except AuthConfigurationError as exc:
            return JSONResponse(
                status_code=503,
                content={"detail": f"Authentication configuration error: {exc}"},
            )
        if settings is None:
            return JSONResponse(
                status_code=503,
                content={"detail": "Authentication is not configured."},
            )
        username = verify_session_token(
            request.cookies.get(COOKIE_NAME), settings.secret
        )
        if username is None:
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required."},
            )
        origin = request.headers.get("origin")
        if origin and not is_allowed_origin(origin):
            return JSONResponse(status_code=403, content={"detail": "Origin denied."})
        request.state.authenticated_user = username
        response = await call_next(request)

    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'",
    )
    return response

@app.on_event("shutdown")
def close_storage_connections() -> None:
    storage.close()


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)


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


class FlowTelemetryRequest(BaseModel):
    features: List[float]
    sensor_id: str = Field(min_length=1, max_length=64)
    observed_at: Optional[datetime] = None


@app.post("/api/auth/login", tags=["Authentication"])
def login(request: Request, body: LoginRequest, response: Response):
    try:
        settings = load_auth_settings()
    except AuthConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if settings is None:
        raise HTTPException(
            status_code=503, detail="Authentication is not configured."
        )

    address = request.client.host if request.client else "unknown"
    if login_rate_limiter.is_limited(address):
        raise HTTPException(
            status_code=429,
            detail="Too many failed sign-in attempts. Try again in one minute.",
            headers={"Retry-After": "60"},
        )
    if not verify_credentials(body.username, body.password, settings):
        login_rate_limiter.record_failure(address)
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    login_rate_limiter.reset(address)
    token = create_session_token(
        settings.username, settings.secret, settings.session_ttl
    )
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=settings.session_ttl,
        httponly=True,
        secure=settings.secure_cookie,
        samesite="strict",
        path="/",
    )
    return {"authenticated": True, "username": settings.username}


@app.get("/api/auth/session", tags=["Authentication"])
def get_session(request: Request):
    return {
        "authenticated": True,
        "username": request.state.authenticated_user,
    }


@app.post("/api/auth/logout", tags=["Authentication"])
def logout(response: Response):
    try:
        settings = load_auth_settings()
    except AuthConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if settings is None:
        raise HTTPException(
            status_code=503, detail="Authentication is not configured."
        )
    response.delete_cookie(
        key=COOKIE_NAME,
        path="/",
        httponly=True,
        secure=settings.secure_cookie,
        samesite="strict",
    )
    return {"authenticated": False}


def _dataframe_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    df_clean = df.copy()
    df_clean.columns = df_clean.columns.str.strip()
    positions = resolve_feature_positions(
        df_clean.columns,
        feature_cols,
        feature_aliases,
        source_description="CSV",
    )
    numeric = df_clean.iloc[:, positions].apply(pd.to_numeric, errors="coerce")
    return numeric.to_numpy(dtype=np.float64)


def _transform_feature_matrix(X_mat: np.ndarray) -> np.ndarray:
    if scaler is not None:
        return scaler.transform(X_mat).astype(np.float32)
    return X_mat.astype(np.float32)


def _scale_dataframe(df: pd.DataFrame) -> np.ndarray:
    X_mat = _dataframe_feature_matrix(df)
    if not np.isfinite(X_mat).all():
        raise ValueError("CSV contains missing, non-numeric, or non-finite features.")
    return _transform_feature_matrix(X_mat)


def _scale_valid_dataframe_rows(df: pd.DataFrame) -> tuple[np.ndarray, int]:
    X_mat = _dataframe_feature_matrix(df)
    valid_rows = np.isfinite(X_mat).all(axis=1)
    skipped_rows = int((~valid_rows).sum())
    valid_features = X_mat[valid_rows]
    if not len(valid_features):
        return np.empty((0, len(feature_cols)), dtype=np.float32), skipped_rows
    return _transform_feature_matrix(valid_features), skipped_rows


def _evaluate_batch(
    X_scaled: np.ndarray, include_xai_first_n: int = 5
) -> List[Dict[str, Any]]:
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
    try:
        authentication_configured = load_auth_settings() is not None
    except AuthConfigurationError:
        authentication_configured = False
    return {
        "status": "online",
        "authentication_configured": authentication_configured,
        "fl_pretrained_loaded": ids_pretrained,
        "model_status": model_status,
        "preprocessing_status": "scaler_loaded" if preprocessing_ready else "scaler_missing_or_feature_mismatch",
        "reference_data_mode": _reference_data_mode,
        "iforest_baseline_mode": iforest_baseline_mode,
        "features": len(feature_cols),
        "classes": len(classes),
        "storage": storage.status(),
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/telemetry/schema", tags=["Authorized telemetry"])
def telemetry_schema():
    return {
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "feature_aliases": feature_aliases,
        "model_status": model_status,
        "input_contract": "one raw numeric flow row using canonical feature names or listed aliases",
    }


@app.get("/api/telemetry/status", tags=["Authorized telemetry"])
def telemetry_status():
    return {
        "ingestion_mode": "authorized_flow_records",
        "active_websocket_clients": len(telemetry_subscribers),
        "events_received": telemetry_events_received,
        "events_dropped_for_slow_clients": telemetry_events_dropped,
        "last_event_at": telemetry_last_event_at,
    }


def _publish_telemetry_event(event: Dict[str, Any]) -> None:
    global telemetry_events_dropped
    for queue in tuple(telemetry_subscribers):
        if queue.full():
            try:
                queue.get_nowait()
                telemetry_events_dropped += 1
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            telemetry_events_dropped += 1


@app.post("/api/telemetry/flows", tags=["Authorized telemetry"])
async def ingest_authorized_flow(flow: FlowTelemetryRequest):
    global telemetry_events_received, telemetry_last_event_at
    if not ids_pretrained or not preprocessing_ready:
        raise HTTPException(
            status_code=503,
            detail="Authorized flow scoring requires a trained model and matching scaler.",
        )
    if len(flow.features) != len(feature_cols):
        raise HTTPException(
            status_code=422,
            detail=f"Expected {len(feature_cols)} features, got {len(flow.features)}.",
        )
    if not np.isfinite(np.asarray(flow.features, dtype=np.float64)).all():
        raise HTTPException(status_code=422, detail="Flow features must be finite numbers.")
    if flow.observed_at and flow.observed_at.tzinfo is None:
        raise HTTPException(
            status_code=422,
            detail="observed_at must include a timezone offset.",
        )

    raw_features = pd.DataFrame([flow.features], columns=feature_cols)
    prediction = _evaluate_batch(
        _scale_dataframe(raw_features), include_xai_first_n=1
    )[0]
    telemetry_events_received += 1
    observed_at = flow.observed_at or datetime.now(timezone.utc)
    telemetry_last_event_at = observed_at.astimezone(timezone.utc).isoformat()
    prediction.update(
        {
            "sensor_id": flow.sensor_id.strip(),
            "timestamp": telemetry_last_event_at,
            "stream_seq": telemetry_events_received,
            "telemetry_mode": "authorized_flow_ingest",
        }
    )
    if prediction["predicted_attack"] != "BENIGN":
        storage.log_attack(
            attack_type=prediction["predicted_attack"],
            severity=prediction["severity_tier"],
            recon_error=prediction["iforest_anomaly_score"],
            confidence=prediction["confidence"],
        )
    _publish_telemetry_event(prediction)
    return {"accepted": True, "event": prediction}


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
        "iforest_baseline_mode": iforest_baseline_mode,
        "model_status": model_status,
        "preprocessing_status": "scaler_loaded" if preprocessing_ready else "scaler_missing_or_feature_mismatch",
        "storage_backends": storage.status(),
        "models_active": {
            "Federated IDSNet (PyTorch)": "Artifact loaded; metrics not verified" if ids_pretrained else "Initialized; untrained",
            "LSTM Autoencoder": "Artifact present; not used by API inference" if os.path.exists(os.path.join(MODEL_DIR, "lstm_autoencoder.pth")) else "Not trained",
            "Temporal Transformer IDS": transformer_calibration["status"] + " on reference/demo data",
            "Isolation Forest": (
                f"{iforest_calibration['status']} on {iforest_baseline_mode}"
            ),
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
    """Stream a CSV of any size and return aggregate results plus a bounded preview."""
    predictions: List[Dict[str, Any]] = []
    total_rows = 0
    total_rows_uploaded = 0
    rows_skipped_invalid_features = 0
    attack_count = 0
    critical_count = 0
    logged_attacks = 0
    try:
        chunks = pd.read_csv(
            file.file,
            low_memory=False,
            chunksize=CSV_UPLOAD_CHUNK_SIZE,
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    while True:
        try:
            df_chunk = next(chunks)
        except StopIteration:
            break
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

        total_rows_uploaded += len(df_chunk)
        try:
            X_scaled, skipped_rows = _scale_valid_dataframe_rows(df_chunk)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        rows_skipped_invalid_features += skipped_rows
        if not len(X_scaled):
            continue

        preview_slots = max(0, CSV_PREDICTION_PREVIEW_LIMIT - len(predictions))
        chunk_predictions = _evaluate_batch(
            X_scaled,
            include_xai_first_n=min(preview_slots, len(X_scaled)),
        )
        for prediction in chunk_predictions:
            prediction["sample_id"] += total_rows
            if prediction["predicted_attack"] != "BENIGN":
                attack_count += 1
                if logged_attacks < 5:
                    storage.log_attack(
                        attack_type=prediction["predicted_attack"],
                        severity=prediction["severity_tier"],
                        confidence=prediction["confidence"],
                        recon_error=prediction["iforest_anomaly_score"],
                    )
                    logged_attacks += 1
            if prediction["severity_tier"] == "CRITICAL":
                critical_count += 1

        predictions.extend(chunk_predictions[:preview_slots])
        total_rows += len(chunk_predictions)

    if not total_rows:
        if rows_skipped_invalid_features:
            raise HTTPException(
                status_code=422,
                detail=(
                    "No rows had finite numeric values for all required model features; "
                    f"{rows_skipped_invalid_features} rows were skipped."
                ),
            )
        raise HTTPException(status_code=400, detail="CSV contains no flow rows.")

    node_alerts = _derive_node_alerts(predictions)
    topology = gnn_engine.predict_topology_risk(node_alerts)

    return {
        "filename": file.filename,
        "total_rows_analyzed": total_rows,
        "total_rows_uploaded": total_rows_uploaded,
        "rows_skipped_invalid_features": rows_skipped_invalid_features,
        "attacks_detected": attack_count,
        "critical_threats": critical_count,
        "benign_count": total_rows - attack_count,
        "predictions_returned": len(predictions),
        "predictions_preview_limit": CSV_PREDICTION_PREVIEW_LIMIT,
        "predictions": predictions,
        "gnn_topology": topology,
    }


@app.get("/api/predict/sample", tags=["Detection"])
def predict_builtin_sample():
    """Run full multi-model pipeline on the built-in CICIDS2017 sample dataset."""
    sample = _ref_X_scaled[:20]
    predictions = _evaluate_batch(sample, include_xai_first_n=len(sample))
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
    """Classify one flow and return Integrated Gradients, LIME, and a DQN action."""
    if len(req.features) != len(feature_cols):
        raise HTTPException(status_code=422, detail=f"Expected {len(feature_cols)} features, got {len(req.features)}")
    arr = np.array(req.features, dtype=np.float32).reshape(1, -1)
    X_scaled = scaler.transform(arr).astype(np.float32) if scaler is not None else arr
    res = _evaluate_batch(X_scaled, include_xai_first_n=1)[0]
    res["lime_rules"] = xai_engine.explain_lime(X_scaled[0], top_k=6)
    return res


@app.get("/api/xai/sample/{sample_idx}", tags=["Explainability"])
def explain_sample_index(sample_idx: int = 1):
    """Explain a specific reference sample with Integrated Gradients and LIME."""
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
    """Stream scored flow records submitted by authorized local sensors."""
    try:
        settings = load_auth_settings()
    except AuthConfigurationError:
        await websocket.close(code=1008, reason="Authentication configuration error.")
        return
    if settings is None or not is_allowed_origin(websocket.headers.get("origin", "")):
        await websocket.close(code=1008, reason="Authentication required.")
        return
    username = verify_session_token(
        websocket.cookies.get(COOKIE_NAME), settings.secret
    )
    if username is None:
        await websocket.close(code=1008, reason="Authentication required.")
        return

    await websocket.accept()
    queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=100)
    telemetry_subscribers.add(queue)
    try:
        while True:
            if verify_session_token(
                websocket.cookies.get(COOKIE_NAME), settings.secret
            ) is None:
                await websocket.close(code=1008, reason="Session expired.")
                break
            try:
                event = await asyncio.wait_for(queue.get(), timeout=15)
            except asyncio.TimeoutError:
                continue
            await websocket.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        telemetry_subscribers.discard(queue)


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
