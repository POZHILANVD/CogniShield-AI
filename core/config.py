"""Shared configuration, artifact loading, and model definitions for CogniShield AI."""

import os
import pickle
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_dir(local_name: str, env_name: str) -> str:
    """Resolve an explicit artifact path or a workspace-local default."""
    configured_path = os.getenv(env_name)
    if configured_path:
        path = os.path.abspath(configured_path)
        os.makedirs(path, exist_ok=True)
        return path

    local_path = os.path.join(BASE_DIR, local_name)
    os.makedirs(local_path, exist_ok=True)
    return local_path


RAW_DATA_DIR = _resolve_dir("raw_data", "COGNISHIELD_RAW_DATA_DIR")
DATA_DIR = _resolve_dir("data", "COGNISHIELD_DATA_DIR")
MODEL_DIR = _resolve_dir("models", "COGNISHIELD_MODEL_DIR")
RESULT_DIR = _resolve_dir("results", "COGNISHIELD_RESULT_DIR")
DB_DIR = os.path.join(BASE_DIR, "database")
os.makedirs(DB_DIR, exist_ok=True)

DEFAULT_CLASSES: List[str] = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack  Brute Force",
    "Web Attack  Sql Injection",
    "Web Attack  XSS",
]

AGENT_MAP: Dict[str, str] = {
    "PortScan": "Agent 1 (Endpoint Monitoring Agent)",
    "Web Attack  Brute Force": "Agent 1 (Endpoint Monitoring Agent)",
    "Web Attack  Sql Injection": "Agent 5 (Server Monitoring Agent)",
    "Web Attack  XSS": "Agent 5 (Server Monitoring Agent)",
    "DDoS": "Agent 2 (Network Traffic Monitoring Agent)",
    "DoS Hulk": "Agent 2 (Network Traffic Monitoring Agent)",
    "DoS GoldenEye": "Agent 2 (Network Traffic Monitoring Agent)",
    "DoS slowloris": "Agent 2 (Network Traffic Monitoring Agent)",
    "DoS Slowhttptest": "Agent 2 (Network Traffic Monitoring Agent)",
    "FTP-Patator": "Agent 3 (User Behaviour Monitoring Agent)",
    "SSH-Patator": "Agent 3 (User Behaviour Monitoring Agent)",
    "Bot": "Agent 4 (IoT Monitoring Agent)",
    "Heartbleed": "Agent 4 (IoT Monitoring Agent)",
    "Infiltration": "Agent 5 (Server Monitoring Agent)",
    "BENIGN": "Distributed Fleet (Normal Flow)",
}

SEVERITY_LEVELS: Dict[str, str] = {
    "DDoS": "CRITICAL",
    "Bot": "CRITICAL",
    "Infiltration": "CRITICAL",
    "DoS Hulk": "HIGH",
    "DoS GoldenEye": "HIGH",
    "DoS slowloris": "HIGH",
    "DoS Slowhttptest": "HIGH",
    "Heartbleed": "HIGH",
    "PortScan": "MEDIUM",
    "FTP-Patator": "MEDIUM",
    "SSH-Patator": "MEDIUM",
    "Web Attack  Brute Force": "LOW",
    "Web Attack  Sql Injection": "LOW",
    "Web Attack  XSS": "LOW",
    "BENIGN": "SAFE",
}

MITIGATION_ACTIONS: Dict[str, str] = {
    "DDoS": "Rate-limit traffic at edge firewall; trigger DDoS mitigation scrubber; blackhole malicious source subnets.",
    "DoS Hulk": "Deploy rate-limiting on web server; enforce max keep-alive connections; engage WAF burst-protection.",
    "DoS GoldenEye": "Terminate idle HTTP sockets; apply connection throttling per source IP; inspect TLS handshake rates.",
    "DoS slowloris": "Enforce minimum HTTP transfer rates; configure short header read timeouts; proxy via NGINX/Cloudflare.",
    "DoS Slowhttptest": "Limit max HTTP request header & body buffer size; drop lingering half-open TCP connections.",
    "PortScan": "Enforce strict firewall ingress rules; close unused TCP/UDP ports; automatically block scanning source IP.",
    "Bot": "Isolate infected host from LAN; block external C2 IP/domain communications; initiate host EDR malware scan.",
    "FTP-Patator": "Enforce account lockout after 5 attempts; block aggressive IP; disable plaintext FTP in favor of SFTP.",
    "SSH-Patator": "Enforce public key authentication; disable root SSH; apply Fail2Ban automated IP jailing.",
    "Web Attack  Brute Force": "Apply CAPTCHA challenge on authentication endpoints; enforce account lockout and MFA.",
    "Web Attack  Sql Injection": "Sanitize & parameterize all database queries; enable WAF SQLi signature blocking.",
    "Web Attack  XSS": "Implement Content-Security-Policy (CSP) headers; sanitize user input and HTML-encode output.",
    "Heartbleed": "Upgrade OpenSSL to patched release; revoke and reissue TLS/SSL certificates; cycle compromised private keys.",
    "Infiltration": "Isolate compromised host immediately; audit lateral movement logs; rotate domain administrator secrets.",
    "BENIGN": "Normal network traffic — No mitigation action required. Routine telemetry logging active.",
}


class IDSNet(nn.Module):
    """Federated multi-class IDS neural network classifier."""

    def __init__(self, inp: int = 78, out: int = 15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(inp, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_classes() -> List[str]:
    classes_file = os.path.join(DATA_DIR, "classes.txt")
    if os.path.exists(classes_file):
        try:
            with open(classes_file, encoding="utf-8") as f:
                lines = f.read().strip().splitlines()
                if lines:
                    return lines
        except OSError:
            pass
    return list(DEFAULT_CLASSES)


def load_feature_cols() -> List[str]:
    fcols_path = os.path.join(DATA_DIR, "feature_cols.pkl")
    if os.path.exists(fcols_path):
        try:
            with open(fcols_path, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    sample_csv = os.path.join(BASE_DIR, "sample_upload_test.csv")
    if os.path.exists(sample_csv):
        df = pd.read_csv(sample_csv, nrows=1)
        return [c for c in df.columns if c != "Ground_Truth_Label"]
    return [f"Feature_{i}" for i in range(78)]


def load_scaler() -> Optional[Any]:
    scaler_path = os.path.join(DATA_DIR, "scaler.pkl")
    if not os.path.exists(scaler_path):
        return None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        with open(scaler_path, "rb") as f:
            saved_scaler = pickle.load(f)

    if not isinstance(saved_scaler, StandardScaler):
        raise TypeError(
            f"Expected a fitted scikit-learn StandardScaler at {scaler_path}."
        )

    expected_features = len(load_feature_cols())
    saved_features = getattr(saved_scaler, "n_features_in_", None)
    if saved_features != expected_features:
        raise ValueError(
            f"Scaler has {saved_features} features; expected {expected_features}."
        )

    scaler = StandardScaler(
        copy=saved_scaler.copy,
        with_mean=saved_scaler.with_mean,
        with_std=saved_scaler.with_std,
    )
    for attribute in (
        "mean_",
        "var_",
        "scale_",
        "n_features_in_",
        "n_samples_seen_",
        "feature_names_in_",
    ):
        if hasattr(saved_scaler, attribute):
            value = getattr(saved_scaler, attribute)
            setattr(
                scaler,
                attribute,
                value.copy() if isinstance(value, np.ndarray) else value,
            )

    version_warning = next(
        (
            warning.message
            for warning in caught
            if isinstance(warning.message, InconsistentVersionWarning)
        ),
        None,
    )
    if version_warning is not None:
        warnings.warn(
            "The scaler artifact was created with scikit-learn "
            f"{version_warning.original_sklearn_version}; copied its fitted "
            "statistics into the installed scikit-learn "
            f"{version_warning.current_sklearn_version} StandardScaler without refitting.",
            RuntimeWarning,
            stacklevel=2,
        )
    return scaler


def load_model_config() -> Dict[str, Any]:
    cfg_path = os.path.join(MODEL_DIR, "model_config.pkl")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    return {"input_size": 78, "hidden_size": 64, "latent_size": 32, "seq_len": 10, "threshold": 1.3286}


def load_fl_classifier() -> Tuple[IDSNet, bool]:
    """Load trained fl_global_model.pth if available, otherwise return initialized IDSNet."""
    classes = load_classes()
    cfg = load_model_config()
    model = IDSNet(int(cfg.get("input_size", 78)), len(classes))
    weights_path = os.path.join(MODEL_DIR, "fl_global_model.pth")
    loaded_pretrained = False
    if os.path.exists(weights_path):
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        loaded_pretrained = True
    model.eval()
    return model, loaded_pretrained


def calculate_threat_score(predicted_label: str, confidence: float, anomaly_score: float = 0.0) -> Tuple[float, str]:
    """Compute composite threat risk score (0-100) from severity, confidence, and anomaly signal."""
    weights = {"CRITICAL": 95.0, "HIGH": 75.0, "MEDIUM": 50.0, "LOW": 30.0, "SAFE": 0.0}
    sev = SEVERITY_LEVELS.get(predicted_label, "LOW")
    if sev == "SAFE":
        score = round(min(35.0, (1.0 - confidence) * 10.0 + anomaly_score * 25.0), 1)
    else:
        base = weights[sev]
        score = round(min(100.0, max(0.0, base * 0.6 + confidence * 25.0 + anomaly_score * 15.0)), 1)

    if score >= 85.0:
        tier = "CRITICAL"
    elif score >= 65.0:
        tier = "HIGH"
    elif score >= 40.0:
        tier = "MEDIUM"
    elif score >= 15.0:
        tier = "LOW"
    else:
        tier = "SAFE"
    return score, tier

