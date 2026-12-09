# ============================================================
# CogniShield AI — Explainable Federated Multi-Agent IDS Dashboard
# ============================================================

import os
import sys
import time
import pickle
import warnings
from datetime import datetime
import io

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import DATA_DIR, MODEL_DIR, RESULT_DIR
import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.gnn_propagation import GNNPropagationEngine
from models.transformer_ids import TransformerIDSEngine
from models.isolation_forest_ids import IsolationForestEngine
from models.dqn_response import DQNResponseEngine
from models.xai_engine import RealTimeXAIEngine
from algorithms.security_algorithms import (
    analyze_attack_paths,
    run_genetic_resource_optimization,
    run_bayesian_optimization,
    run_dynamic_programming_response,
)
from federated.flower_coordinator import MultiAgentFLCoordinator

def render_line_plot(x, y, title, xlabel="Round", ylabel="Score", color="#38bdf8", fill=False):
    fig, ax = plt.subplots(figsize=(6, 3.2), facecolor="#111c38")
    ax.set_facecolor("#111c38")
    ax.plot(x, y, marker="o", color=color, linewidth=2.5, markersize=5)
    if fill:
        ax.fill_between(x, y, color=color, alpha=0.25)
    ax.set_title(title, color="#ffffff", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=10, fontweight="bold")
    ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=10, fontweight="bold")
    ax.tick_params(colors="#94a3b8", labelsize=9)
    for s in ax.spines.values():
        s.set_color("#23335e")
        s.set_linewidth(1.2)
    ax.grid(True, linestyle="--", alpha=0.35, color="#334775")
    plt.tight_layout()
    return fig

def render_bar_plot(labels, values, title, xlabel="Count", color="#38bdf8", horizontal=True):
    fig, ax = plt.subplots(figsize=(6, 3.2), facecolor="#111c38")
    ax.set_facecolor("#111c38")
    if horizontal:
        y_pos = np.arange(len(labels))
        ax.barh(y_pos, values, color=color, edgecolor="#23335e", height=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, color="#f1f5f9", fontsize=9, fontweight="bold")
        ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=10, fontweight="bold")
        ax.invert_yaxis()
    else:
        x_pos = np.arange(len(labels))
        ax.bar(x_pos, values, color=color, edgecolor="#23335e", width=0.6)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, color="#f1f5f9", fontsize=9, rotation=30, ha="right", fontweight="bold")
        ax.set_ylabel(xlabel, color="#cbd5e1", fontsize=10, fontweight="bold")
    ax.set_title(title, color="#ffffff", fontsize=12, fontweight="bold", pad=10)
    ax.tick_params(colors="#94a3b8", labelsize=9)
    for s in ax.spines.values():
        s.set_color("#23335e")
        s.set_linewidth(1.2)
    ax.grid(True, linestyle="--", alpha=0.35, color="#334775")
    plt.tight_layout()
    return fig

def render_styled_table(df, max_rows=50):
    """Renders a responsive, high-contrast cyber-themed HTML table."""
    if df is None or (hasattr(df, 'empty') and df.empty):
        st.info("No data to display.")
        return
    df_disp = df.head(max_rows).copy()

    # Apply beautiful badges to Severity Tier if present
    if "Severity Tier" in df_disp.columns:
        def badge_severity(val):
            val_str = str(val).strip().upper()
            if val_str == "CRITICAL":
                return '<span class="badge-critical">CRITICAL</span>'
            elif val_str == "HIGH":
                return '<span class="badge-high">HIGH</span>'
            elif val_str == "MEDIUM":
                return '<span class="badge-medium">MEDIUM</span>'
            elif val_str == "LOW":
                return '<span class="badge-low">LOW</span>'
            else:
                return '<span class="badge-safe">SAFE</span>'
        df_disp["Severity Tier"] = df_disp["Severity Tier"].apply(badge_severity)

    # Highlight attack detection
    if "Predicted Attack" in df_disp.columns:
        def badge_attack(val):
            val_str = str(val).strip()
            if val_str == "BENIGN":
                return f'<span style="color:#4ade80; font-weight:bold;">{val_str}</span>'
            else:
                return f'<span style="color:#f87171; font-weight:bold;">🚨 {val_str}</span>'
        df_disp["Predicted Attack"] = df_disp["Predicted Attack"].apply(badge_attack)

    raw_html = df_disp.to_html(index=False, escape=False)
    styled_box = f"""
    <div style="max-height: 480px; overflow-y: auto; overflow-x: auto; border: 1px solid #23335e; border-radius: 10px; margin: 14px 0; box-shadow: 0 4px 14px rgba(0,0,0,0.4);">
        <style>
            .cyber-tbl {{
                width: 100%;
                border-collapse: collapse;
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                font-size: 13.5px;
                color: #f1f5f9;
                background-color: #0b1329;
            }}
            .cyber-tbl th {{
                background-color: #111c38;
                color: #38bdf8;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                padding: 12px 16px;
                text-align: left;
                position: sticky;
                top: 0;
                z-index: 10;
                border-bottom: 2px solid #0284c7;
            }}
            .cyber-tbl td {{
                padding: 10px 16px;
                border-bottom: 1px solid #162244;
                color: #e2e8f0;
            }}
            .cyber-tbl tr:nth-child(even) {{
                background-color: #0f1933;
            }}
            .cyber-tbl tr:hover {{
                background-color: #1a2a52 !important;
            }}
        </style>
        <div class="cyber-tbl">
            {raw_html}
        </div>
    </div>
    """
    st.markdown(styled_box, unsafe_allow_html=True)

warnings.filterwarnings("ignore")

# ── Streamlit Page Configuration ──────────────────────────────
st.set_page_config(
    page_title="CogniShield AI — Threat Prediction Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Executive Cybersecurity Styling — Ultra-Clean & High-Contrast
st.markdown(
    """
    <style>
    /* Global App Background */
    [data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at 50% 0%, #0d1733 0%, #080d1e 100%) !important;
        color: #f1f5f9 !important;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #070c1a !important;
        border-right: 1px solid #1e293b !important;
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    [data-testid="stSidebar"] h2 {
        color: #38bdf8 !important;
        font-weight: 800 !important;
        letter-spacing: 0.5px;
    }
    [data-testid="stSidebar"] h3 {
        color: #67e8f9 !important;
        font-weight: 700 !important;
        margin-top: 14px;
    }
    [data-testid="stSidebar"] strong {
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #1e293b !important;
    }

    /* Streamlit Tabs Navigation Styling — High Contrast & Visible */
    div[data-baseweb="tab-list"] {
        gap: 6px !important;
        border-bottom: 2px solid #1e293b !important;
        padding-bottom: 6px !important;
        margin-bottom: 20px !important;
    }
    button[data-baseweb="tab"] {
        background-color: #111c38 !important;
        border: 1px solid #23335e !important;
        border-radius: 8px !important;
        padding: 10px 20px !important;
        color: #e2e8f0 !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        transition: all 0.2s ease !important;
    }
    button[data-baseweb="tab"]:hover {
        background-color: #1b294e !important;
        color: #38bdf8 !important;
        border-color: #38bdf8 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #1d4ed8 0%, #0284c7 100%) !important;
        color: #ffffff !important;
        border: 1px solid #38bdf8 !important;
        box-shadow: 0 4px 14px rgba(14, 165, 233, 0.45) !important;
        font-weight: 700 !important;
    }

    /* Metric Cards */
    [data-testid="stMetric"] {
        background-color: #111c38 !important;
        border: 1px solid #23335e !important;
        border-radius: 10px !important;
        padding: 16px 20px !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35) !important;
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-size: 13.5px !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #38bdf8 !important;
        font-size: 28px !important;
        font-weight: 800 !important;
    }

    /* Agent Role Cards */
    .metric-card {
        background-color: #111c38;
        border: 1px solid #23335e;
        padding: 18px;
        border-radius: 10px;
        border-left: 5px solid #0284c7;
        margin-bottom: 14px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
    .metric-card h4 {
        color: #ffffff !important;
        margin-top: 8px;
        margin-bottom: 8px;
        font-size: 15px;
    }

    /* High Visibility Badges */
    .badge-critical {
        background-color: #b91c1c;
        color: #fee2e2;
        padding: 4px 10px;
        border-radius: 5px;
        font-weight: 800;
        font-size: 11.5px;
        letter-spacing: 0.5px;
        display: inline-block;
        border: 1px solid #ef4444;
    }
    .badge-high {
        background-color: #c2410c;
        color: #ffedd5;
        padding: 4px 10px;
        border-radius: 5px;
        font-weight: 800;
        font-size: 11.5px;
        letter-spacing: 0.5px;
        display: inline-block;
        border: 1px solid #f97316;
    }
    .badge-medium {
        background-color: #b45309;
        color: #fef3c7;
        padding: 4px 10px;
        border-radius: 5px;
        font-weight: 800;
        font-size: 11.5px;
        letter-spacing: 0.5px;
        display: inline-block;
        border: 1px solid #f59e0b;
    }
    .badge-low {
        background-color: #1d4ed8;
        color: #dbeafe;
        padding: 4px 10px;
        border-radius: 5px;
        font-weight: 800;
        font-size: 11.5px;
        letter-spacing: 0.5px;
        display: inline-block;
        border: 1px solid #3b82f6;
    }
    .badge-safe {
        background-color: #15803d;
        color: #dcfce7;
        padding: 4px 10px;
        border-radius: 5px;
        font-weight: 800;
        font-size: 11.5px;
        letter-spacing: 0.5px;
        display: inline-block;
        border: 1px solid #22c55e;
    }

    /* Primary and Secondary Buttons */
    button[kind="primary"] {
        background: linear-gradient(135deg, #1d4ed8 0%, #0284c7 100%) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.4) !important;
    }
    button[kind="primary"]:hover {
        box-shadow: 0 6px 20px rgba(14, 165, 233, 0.6) !important;
        transform: translateY(-1px);
    }
    button[kind="secondary"] {
        background-color: #111c38 !important;
        color: #38bdf8 !important;
        border: 1px solid #23335e !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    button[kind="secondary"]:hover {
        background-color: #1a2a52 !important;
        border-color: #38bdf8 !important;
    }

    /* File Uploader Container */
    [data-testid="stFileUploader"] {
        background-color: #111c38 !important;
        border: 2px dashed #0284c7 !important;
        border-radius: 10px !important;
        padding: 14px !important;
    }
    [data-testid="stFileUploader"] * {
        color: #f1f5f9 !important;
    }

    /* Headings */
    h1 { color: #ffffff !important; font-weight: 800 !important; }
    h2 { color: #ffffff !important; font-weight: 700 !important; }
    h3 { color: #38bdf8 !important; font-weight: 700 !important; }
    h4 { color: #f1f5f9 !important; font-weight: 600 !important; }
    p, span, label { color: #cbd5e1 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Simulated Multi-Agent Role Mapping ────────────────────────
AGENT_MAP = {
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

# ── Rule-Based Mitigation Strategy ────────────────────────────
MITIGATION_ACTIONS = {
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

# ── Severity & Risk Scoring ───────────────────────────────────
SEVERITY_LEVELS = {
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

SEVERITY_BASE_WEIGHTS = {
    "CRITICAL": 95,
    "HIGH": 75,
    "MEDIUM": 50,
    "LOW": 30,
    "SAFE": 0,
}

def calculate_threat_score(predicted_label: str, confidence: float) -> tuple[float, str]:
    """Calculate combined Threat Risk Score (0-100) and qualitative tier."""
    sev = SEVERITY_LEVELS.get(predicted_label, "LOW")
    if sev == "SAFE":
        # Benign is 0-5
        score = round((1.0 - confidence) * 5.0, 1)
        tier = "SAFE"
    else:
        base = SEVERITY_BASE_WEIGHTS[sev]
        # Blend base severity with model confidence
        score = round((base * 0.7) + (confidence * 30.0), 1)
        score = min(100.0, max(0.0, score))
        if score >= 85:
            tier = "CRITICAL"
        elif score >= 65:
            tier = "HIGH"
        elif score >= 40:
            tier = "MEDIUM"
        else:
            tier = "LOW"
    return score, tier

# ── Neural Network Architecture ───────────────────────────────
class IDSNet(nn.Module):
    def __init__(self, inp=78, out=15):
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

    def forward(self, x):
        return self.net(x)

# ── Cached Resource Loaders ───────────────────────────────────
@st.cache_resource
def load_classifier():
    model_path = os.path.join(MODEL_DIR, "fl_global_model.pth")
    model = IDSNet(len(feature_cols), len(classes))
    weights = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model

@st.cache_resource
def load_artifacts():
    with open(os.path.join(DATA_DIR, "classes.txt"), encoding="utf-8") as f:
        classes = f.read().strip().splitlines()

    with open(os.path.join(DATA_DIR, "feature_cols.pkl"), "rb") as f:
        feature_cols = pickle.load(f)

    with open(os.path.join(DATA_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)

    config = {"input_size": len(feature_cols)}

    shap_summary = None
    shap_path = os.path.join(RESULT_DIR, "xai_fl", "feature_summary.pkl")
    if os.path.exists(shap_path):
        with open(shap_path, "rb") as f:
            shap_summary = pickle.load(f)

    fl_log = None
    log_path = os.path.join(RESULT_DIR, "fl_log.txt")
    if os.path.exists(log_path):
        fl_log = pd.read_csv(log_path)

    test_errors = None
    y_true_bin = None
    err_p = os.path.join(RESULT_DIR, "test_errors.npy")
    bin_p = os.path.join(RESULT_DIR, "y_true_binary.npy")
    if os.path.exists(err_p) and os.path.exists(bin_p):
        test_errors = np.load(err_p)
        y_true_bin = np.load(bin_p)

    return classes, feature_cols, scaler, config, shap_summary, fl_log, test_errors, y_true_bin

@st.cache_resource
def load_test_data():
    X = np.load(os.path.join(DATA_DIR, "X_test.npy"), mmap_mode="r")
    y = np.load(os.path.join(DATA_DIR, "y_test.npy"), mmap_mode="r")
    return X, y

required_artifacts = [
    os.path.join(DATA_DIR, "classes.txt"),
    os.path.join(DATA_DIR, "feature_cols.pkl"),
    os.path.join(DATA_DIR, "scaler.pkl"),
    os.path.join(DATA_DIR, "X_test.npy"),
    os.path.join(DATA_DIR, "y_test.npy"),
    os.path.join(MODEL_DIR, "fl_global_model.pth"),
]
missing_artifacts = [path for path in required_artifacts if not os.path.isfile(path)]
if missing_artifacts:
    st.error(
        "The Streamlit research dashboard needs dataset and trained-model artifacts. "
        "Run `python preprocess.py` and `python federated_train.py` first. Missing: "
        + ", ".join(os.path.relpath(path) for path in missing_artifacts),
        title="Setup required",
    )
    st.stop()

classes, feature_cols, scaler, config, shap_summary, fl_log, test_errors, y_true_bin = load_artifacts()

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ CogniShield AI")
    st.markdown("*Explainable Federated Multi-Agent IDS*")
    st.markdown("---")

    st.markdown("### 🤖 Simulated Multi-Agent Fleet")
    st.markdown(
        """
        - 💻 **Agent 1:** Endpoint Monitoring
        - 🌐 **Agent 2:** Network Traffic Monitoring
        - 👤 **Agent 3:** User Behaviour Monitoring
        - 📱 **Agent 4:** IoT Monitoring
        - 🗄️ **Agent 5:** Server Monitoring
        """
    )
    st.markdown("---")

    st.markdown("### 📊 Model and run status")
    st.markdown(f"**Architecture:** Deep IDSNet (3 hidden layers)")
    st.markdown(f"**Input Features:** `{config['input_size']}`")
    st.markdown(f"**Attack Classes:** `{len(classes)}`")
    if fl_log is not None and not fl_log.empty:
        st.markdown(
            f"**Last round balanced-test accuracy:** "
            f"`{float(fl_log['Accuracy'].iloc[-1]) * 100:.2f}%`"
        )
        if "Heuristic_Noise_Indicator" in fl_log.columns:
            st.markdown(
                "**Parameter-noise indicator (not a DP guarantee):** "
                f"`{float(fl_log['Heuristic_Noise_Indicator'].iloc[-1]):.6f}`"
            )
    st.markdown("---")
    st.caption("CogniShield AI Prototype • Python 3.12 • PyTorch • FedAvg")

# ── Main Header ───────────────────────────────────────────────
st.markdown("# 🛡️ CogniShield AI")
st.markdown(
    "#### **Explainable Federated Multi-Agent Cyber Threat Prediction System**"
)
st.caption(
    "Research prototype for network-flow classification, feature attribution, and response recommendations. Validate results before operational use."
)
st.warning(
    "Federated clients and response policies are simulated locally. "
    "This prototype does not provide a formal privacy guarantee or live endpoint monitoring."
)
st.markdown("---")

# ── Tabs Navigation ───────────────────────────────────────────
tab_upload, tab_replay, tab_gnn, tab_rl, tab_agents, tab_fl, tab_xai, tab_analysis = st.tabs(
    [
        "📁 Dataset Upload & Threat Prediction",
        "📡 Saved Test Replay",
        "🕸️ GNN & Attack Path",
        "⚡ DQN RL & Algorithms",
        "🤖 Multi-Agent Architecture",
        "📈 Federated Learning Demo",
        "🔍 Explainable AI (SHAP)",
        "📊 Model Analysis",
    ]
)

@st.cache_resource
def load_advanced_engines():
    clf = load_classifier()
    gnn = GNNPropagationEngine()
    trans = TransformerIDSEngine(input_size=len(feature_cols), num_classes=len(classes))
    iforest = IsolationForestEngine()
    iforest.fit_baseline(None)
    dqn = DQNResponseEngine()
    xai = RealTimeXAIEngine(clf, feature_cols, classes)
    fl_coord = MultiAgentFLCoordinator(input_size=len(feature_cols), num_classes=len(classes))
    return gnn, trans, iforest, dqn, xai, fl_coord

# ==============================================================
# TAB 1: DATASET UPLOAD & INSTANT PREDICTION
# ==============================================================
with tab_upload:
    st.markdown("### 📁 Upload Network Traffic Dataset for Threat Assessment")
    st.write(
        "Upload any network flow CSV dataset (or load our built-in sample slice) to classify attack types, "
        "compute the Threat Risk Score, attribute detection to the responsible cybersecurity agent, and generate mitigation recommendations."
    )

    col_u1, col_u2 = st.columns([3, 1])
    with col_u1:
        uploaded_file = st.file_uploader(
            "Choose a CSV file (e.g. CICIDS2017 network traffic export)",
            type=["csv"],
            help="Upload a CSV with network traffic features. Missing columns will be auto-imputed with 0.",
        )
    with col_u2:
        st.markdown("**Quick Test Sample**")
        load_sample = st.button("📥 Load Built-in Test Sample", help="Load sample_upload_test.csv prepared from CICIDS2017")

    df_input = None
    source_name = ""
    if "sample_df" not in st.session_state:
        st.session_state.sample_df = None
        st.session_state.sample_source = ""

    if uploaded_file is not None:
        st.session_state.sample_df = None
        st.session_state.sample_source = ""
        try:
            df_input = pd.read_csv(uploaded_file, low_memory=False)
            source_name = uploaded_file.name
        except Exception as e:
            st.error(f"Error reading uploaded CSV: {e}")
    elif load_sample:
        sample_path = os.path.join(os.path.dirname(__file__), "..", "sample_upload_test.csv")
        if os.path.exists(sample_path):
            df_input = pd.read_csv(sample_path)
            source_name = "Built-in Sample (sample_upload_test.csv)"
            st.session_state.sample_df = df_input
            st.session_state.sample_source = source_name
        else:
            st.error("Sample file not found on disk.")
    elif st.session_state.sample_df is not None:
        df_input = st.session_state.sample_df
        source_name = st.session_state.sample_source

    if df_input is not None:
        st.success(f"Loaded **{len(df_input)} rows** from `{source_name}`")
        
        with st.expander("👀 Preview Uploaded Raw Data (First 5 Rows)"):
            render_styled_table(df_input.head(5))

        if st.button("🚀 Run CogniShield AI Prediction & Threat Assessment", type="primary"):
            with st.spinner("Processing network features and assessing risks..."):
                # Clean column headers
                df_clean = df_input.copy()
                df_clean.columns = df_clean.columns.str.strip()

                # Build feature matrix matching the 78 features expected by the model
                X_mat = np.zeros((len(df_clean), len(feature_cols)), dtype=np.float32)
                for i, col in enumerate(feature_cols):
                    if col in df_clean.columns:
                        series = pd.to_numeric(df_clean[col], errors='coerce').fillna(0.0)
                        series = series.replace([np.inf, -np.inf], 0.0)
                        X_mat[:, i] = series.values
                    else:
                        X_mat[:, i] = 0.0

                # Scale features using saved StandardScaler
                X_scaled = scaler.transform(X_mat)

                # Predict with Federated Global Model + Transformer + Isolation Forest + DQN RL
                model = load_classifier()
                _, trans_eng, ifor_eng, dqn_eng, xai_eng, _ = load_advanced_engines()
                tensor_in = torch.from_numpy(X_scaled.astype(np.float32))
                with torch.no_grad():
                    logits = model(tensor_in)
                    probs = torch.softmax(logits, dim=1).numpy()
                    pred_indices = np.argmax(probs, axis=1)
                    confidences = np.max(probs, axis=1)

                trans_preds = trans_eng.predict_batch(X_scaled, classes)
                ifor_preds = ifor_eng.score_batch(X_scaled)
                sev_norm_map = {"CRITICAL": 1.0, "HIGH": 0.78, "MEDIUM": 0.55, "LOW": 0.35, "SAFE": 0.05}

                # Assemble results table
                results = []
                for idx in range(len(df_clean)):
                    p_idx = pred_indices[idx]
                    pred_label = classes[p_idx] if p_idx < len(classes) else str(p_idx)
                    conf = float(confidences[idx])

                    risk_score, risk_tier = calculate_threat_score(pred_label, conf)
                    agent = AGENT_MAP.get(pred_label, "Agent 1 (Endpoint Monitoring Agent)")
                    mitigation = MITIGATION_ACTIONS.get(pred_label, "Monitor traffic flow.")
                    dqn_out = dqn_eng.recommend(
                        sev_norm_map.get(risk_tier, 0.2),
                        conf,
                        ifor_preds[idx]["iforest_anomaly_score"],
                        propagation_risk=risk_score / 100.0,
                        asset_criticality=0.8,
                    )

                    results.append({
                        "Sample #": idx + 1,
                        "Predicted Attack": pred_label,
                        "Confidence": f"{conf * 100:.2f}%",
                        "IForest Anomaly": f"{ifor_preds[idx]['iforest_anomaly_score']:.2f}",
                        "Threat Risk Score": risk_score,
                        "Severity Tier": risk_tier,
                        "DQN Adaptive Action": dqn_out["action_label"],
                        "Responsible Agent": agent,
                        "Recommended Mitigation": mitigation,
                    })

                res_df = pd.DataFrame(results)

                # Summary Statistics Cards
                total_samples = len(res_df)
                total_attacks = len(res_df[res_df["Predicted Attack"] != "BENIGN"])
                total_critical = len(res_df[res_df["Severity Tier"] == "CRITICAL"])
                total_safe = len(res_df[res_df["Predicted Attack"] == "BENIGN"])

                st.markdown("---")
                st.markdown("### 🛡️ Threat Assessment Summary")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("📦 Total Flows Analyzed", f"{total_samples:,}")
                m2.metric("🚨 Cyber Threats Detected", f"{total_attacks:,}", delta=f"{total_attacks/total_samples*100:.1f}% rate")
                m3.metric("🔥 Critical Severity Threats", f"{total_critical:,}")
                m4.metric("✅ Normal (Benign) Traffic", f"{total_safe:,}")

                # Visual distribution
                c_chart1, c_chart2 = st.columns(2)
                with c_chart1:
                    st.markdown("#### 🎯 Threat Detections by Type")
                    det_counts = res_df["Predicted Attack"].value_counts()
                    fig_det = render_bar_plot(det_counts.index.tolist(), det_counts.values.tolist(), "Predicted Attacks by Type", xlabel="Flows", color="#f59e0b")
                    st.pyplot(fig_det, alt="Bar chart showing predicted attack counts by type.")

                with c_chart2:
                    st.markdown("#### ⚠️ Severity Breakdown")
                    sev_counts = res_df["Severity Tier"].value_counts()
                    fig_sev = render_bar_plot(sev_counts.index.tolist(), sev_counts.values.tolist(), "Predicted Flows by Severity Tier", xlabel="Flows", color="#ef4444")
                    st.pyplot(fig_sev, alt="Bar chart showing predicted flow counts by severity.")

                # Detailed Table
                st.markdown("### 📋 Detailed Predictions & Mitigation Strategies")
                render_styled_table(res_df)

                # Export CSV button
                csv_buffer = io.StringIO()
                res_df.to_csv(csv_buffer, index=False)
                st.download_button(
                    label="💾 Download Prediction Report (CSV)",
                    data=csv_buffer.getvalue(),
                    file_name=f"CogniShield_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                )

# ==============================================================
# TAB 2: TEST REPLAY FEED
# ==============================================================
with tab_replay:
    st.markdown("### 📡 Saved Test-Set Replay")
    st.caption("Replays held-out CICIDS2017 flows; this is not live network capture.")

    if "replay_index" not in st.session_state:
        st.session_state.replay_index = 0
        st.session_state.replay_events = []
        st.session_state.replay_total = 0
        st.session_state.replay_attacks = 0

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        step_feed = st.button("▶️ Process Next 5 Flows", type="primary")

    if step_feed:
        X_test, y_test = load_test_data()
        model = load_classifier()

        for _ in range(5):
            idx = st.session_state.replay_index
            st.session_state.replay_index = (idx + 1) % len(y_test)

            sample_arr = np.asarray(X_test[idx], dtype=np.float32)
            sample_t = torch.from_numpy(sample_arr).unsqueeze(0)

            with torch.no_grad():
                logits = model(sample_t)
                probs = torch.softmax(logits, dim=1)
                p_idx = int(probs.argmax(dim=1).item())
                conf = float(probs.max(dim=1).values.item())

            t_idx = int(y_test[idx])
            pred_lbl = classes[p_idx] if p_idx < len(classes) else str(p_idx)
            true_lbl = classes[t_idx] if 0 <= t_idx < len(classes) else str(t_idx)

            risk_sc, risk_tr = calculate_threat_score(pred_lbl, conf)

            event = {
                "Timestamp": datetime.now().strftime("%H:%M:%S"),
                "Sample ID": idx,
                "Predicted Attack": pred_lbl,
                "True Label": true_lbl,
                "Confidence": f"{conf*100:.2f}%",
                "Threat Risk": f"{risk_sc} ({risk_tr})",
                "Agent Assigned": AGENT_MAP.get(pred_lbl, "Agent 1"),
                "Mitigation Action": MITIGATION_ACTIONS.get(pred_lbl, "Observe traffic"),
            }
            st.session_state.replay_total += 1
            if pred_lbl != "BENIGN":
                st.session_state.replay_attacks += 1
            st.session_state.replay_events.insert(0, event)

        st.session_state.replay_events = st.session_state.replay_events[:100]

    # Metrics
    rm1, rm2, rm3 = st.columns(3)
    rm1.metric("Flows Processed", f"{st.session_state.replay_total:,}")
    rm2.metric("Attacks Detected", f"{st.session_state.replay_attacks:,}")
    rate_val = (st.session_state.replay_attacks / max(st.session_state.replay_total, 1)) * 100
    rm3.metric("Predicted Attack Share", f"{rate_val:.1f}%")

    if st.session_state.replay_events:
        render_styled_table(pd.DataFrame(st.session_state.replay_events))
    else:
        st.info("Click 'Process Next 5 Flows' to replay saved test-set flows through the detection engine.")

# ==============================================================
# TAB 3: MULTI-AGENT ARCHITECTURE
# ==============================================================
with tab_agents:
    st.markdown("### 🤖 CogniShield Multi-Agent Cybersecurity Architecture")
    st.markdown(
        """
        In traditional IDS, a single central monolithic model tries to monitor everything. 
        In **CogniShield AI**, network defenses are partitioned among **5 specialized simulated agents**, 
        each responsible for a dedicated defense boundary.
        """
    )

    agent_cols = st.columns(5)
    agents_info = [
        {"title": "Agent 1: Endpoint", "focus": "Host & Port Anomalies", "attacks": "PortScan, Brute Force", "icon": "💻"},
        {"title": "Agent 2: Network Traffic", "focus": "High-Volume Flows", "attacks": "DDoS, DoS Hulk, GoldenEye", "icon": "🌐"},
        {"title": "Agent 3: User Behaviour", "focus": "Credential & Auth Abuse", "attacks": "FTP-Patator, SSH-Patator", "icon": "👤"},
        {"title": "Agent 4: IoT Monitoring", "focus": "Embedded & C2 Traffic", "attacks": "Botnets, Heartbleed", "icon": "📱"},
        {"title": "Agent 5: Server Monitoring", "focus": "Web App & DB Security", "attacks": "SQL Injection, XSS, Infiltration", "icon": "🗄️"},
    ]

    for i, a in enumerate(agents_info):
        with agent_cols[i]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div style="font-size:28px;">{a['icon']}</div>
                    <h4>{a['title']}</h4>
                    <p style="font-size:12px; color:#cbd5e1;"><b>Focus:</b> {a['focus']}</p>
                    <p style="font-size:12px; color:#94a3b8;"><b>Primary Threats:</b> {a['attacks']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown("#### 🔄 Federated Collaboration (FedAvg)")
    st.write(
        "The local experiment partitions data among simulated clients and averages model parameters in one process. "
        "It is not a multi-organization deployment, does not encrypt updates, and does not provide a formal privacy guarantee. "
        "The coordinator uses Federated Averaging (**FedAvg**):"
    )
    st.latex(r"W_{global} = \sum_{k=1}^{K} \frac{n_k}{N} W_k")

# ==============================================================
# TAB 4: FL TRAINING & PRIVACY
# ==============================================================
with tab_fl:
    st.markdown("### 📈 Federated Learning Training Progress")
    if fl_log is not None and not fl_log.empty:
        c_fl1, c_fl2 = st.columns(2)
        with c_fl1:
            st.markdown("#### Global Model Accuracy per Round")
            fig_acc = render_line_plot(fl_log["Round"], fl_log["Accuracy"], "Accuracy vs Round", xlabel="FL Round", ylabel="Accuracy", color="#38bdf8")
            st.pyplot(fig_acc, alt="Line chart of balanced held-out test accuracy by federated training round.")
        with c_fl2:
            st.markdown("#### Binary F1-Score per Round")
            fig_f1 = render_line_plot(fl_log["Round"], fl_log["F1"], "Binary F1-Score vs Round", xlabel="FL Round", ylabel="F1-Score", color="#10b981")
            st.pyplot(fig_f1, alt="Line chart of binary F1 score by federated training round.")

        if "Heuristic_Noise_Indicator" in fl_log.columns:
            st.caption("The plotted value is a parameter-noise indicator, not a differential-privacy epsilon.")
            fig_noise = render_line_plot(
                fl_log["Round"],
                fl_log["Heuristic_Noise_Indicator"],
                "Heuristic Parameter Noise by Round",
                xlabel="Training round",
                ylabel="Noise indicator",
                color="#a855f7",
                fill=True,
            )
            st.pyplot(fig_noise, alt="Line chart of the heuristic parameter-noise indicator by training round.")

        st.markdown("#### 📋 Round-by-Round Training Audit Log")
        render_styled_table(fl_log)
    else:
        st.warning("Federated training log not found in results directory.")

# ==============================================================
# TAB 5: EXPLAINABLE AI (SHAP)
# ==============================================================
with tab_xai:
    st.markdown("### 🔍 Explainable AI (XAI) via SHAP")
    st.write(
        "These SHAP plots are optional outputs from the standalone analysis script. "
        "They provide feature attributions for the analyzed model and data, not a guarantee that predictions are correct."
    )

    x1, x2 = st.columns(2)
    with x1:
        st.markdown("#### Global Feature Importance")
        shap_glob = os.path.join(RESULT_DIR, "xai_fl", "shap_global_importance.png")
        if os.path.exists(shap_glob):
            st.image(
                shap_glob,
                alt="Global SHAP feature-importance plot generated by the standalone analysis.",
                width="stretch",
            )
        else:
            st.info("Global SHAP importance visualization not found.")

    with x2:
        st.markdown("#### Single-Sample Feature Attribution")
        shap_single = os.path.join(RESULT_DIR, "xai_fl", "shap_single_explanation.png")
        if os.path.exists(shap_single):
            st.image(
                shap_single,
                alt="Single-sample SHAP attribution plot generated by the standalone analysis.",
                width="stretch",
            )
        else:
            st.info("Single sample explanation not found.")

    if shap_summary:
        st.markdown("---")
        st.markdown("#### 🏆 Top 10 Most Influential Network Features")
        top_feats = shap_summary[:10]
        feat_names = [f[0] for f in top_feats]
        feat_scores = [f[1] for f in top_feats]
        fig_shap = render_bar_plot(feat_names, feat_scores, "Top SHAP Feature Importances", xlabel="Mean |SHAP Value|", color="#06b6d4")
        st.pyplot(fig_shap, alt="Bar chart of the top global SHAP feature-importance values.")

# ==============================================================
# TAB 6: MODEL ANALYSIS & ANOMALY DETECTION
# ==============================================================
with tab_analysis:
    st.markdown("### 📊 Model Analysis & Unsupervised Anomaly Detection")
    st.write(
        "This section displays optional artifacts from the standalone LSTM autoencoder experiment. "
        "They are not part of the current classifier inference path and do not establish zero-day detection."
    )

    an1, an2 = st.columns(2)
    with an1:
        st.markdown("#### Reconstruction Error Distribution")
        err_img = os.path.join(RESULT_DIR, "error_distribution.png")
        if os.path.exists(err_img):
            st.image(
                err_img,
                alt="Reconstruction-error distribution from the standalone autoencoder experiment.",
                width="stretch",
            )

    with an2:
        st.markdown("#### Autoencoder Training Loss Convergence")
        loss_img = os.path.join(RESULT_DIR, "training_loss.png")
        if os.path.exists(loss_img):
            st.image(
                loss_img,
                alt="Training-loss curve from the standalone autoencoder experiment.",
                width="stretch",
            )

    if test_errors is not None and y_true_bin is not None:
        benign_errs = test_errors[y_true_bin == 0]
        attack_errs = test_errors[y_true_bin == 1]
        st.markdown("---")
        st.markdown("#### Anomaly Separation Metrics")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Avg Normal Reconstruction Error", f"{np.mean(benign_errs):.4f}")
        s2.metric("Avg Attack Reconstruction Error", f"{np.mean(attack_errs):.4f}")
        thresh = float(config.get("threshold", 0.05))
        s3.metric("Anomaly Detection Threshold", f"{thresh:.4f}")
        if len(benign_errs) > 0 and np.mean(benign_errs) > 0:
            sep = np.mean(attack_errs) / np.mean(benign_errs)
            s4.metric("Signal Separation", f"{sep:.1f}x")
            st.info(
                f"Available artifacts show a {sep:.1f}x ratio of mean attack to benign reconstruction error. "
                "This descriptive result is not a validated zero-day benchmark."
            )

# ==============================================================
# TAB 7: GNN & DIJKSTRA ATTACK PATH
# ==============================================================
with tab_gnn:
    st.markdown("### 🕸️ Synthetic GCN Topology Demo & Dijkstra Attack Path")
    st.caption("The GCN is trained on synthetic topology dynamics; this demo is not evaluated on real enterprise attack paths.")
    st.write("Explore risk propagation over a built-in sample topology and compute a shortest path using Dijkstra.")
    gnn_eng, _, _, _, _, _ = load_advanced_engines()
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        entry_node = st.selectbox("Attack Entry Node", ["internet_gw", "dmz_web", "endpoint_ws", "iot_hub"], index=0)
    with g_col2:
        target_node = st.selectbox("Target Crown-Jewel Asset", ["db_vault", "backup_nas", "auth_iam", "app_cluster"], index=0)

    topo = gnn_eng.predict_topology_risk()
    risk_map = {n["id"]: n["gnn_propagation_risk"] for n in topo["nodes"]}
    path_res = analyze_attack_paths(source=entry_node, target=target_node, node_risks=risk_map)

    gm1, gm2, gm3 = st.columns(3)
    gm1.metric("Shortest Attack Path", " -> ".join(path_res["shortest_attack_path"]))
    gm2.metric("Total Traversal Cost", f"{path_res['total_traversal_cost']}")
    gm3.metric("Compromise Probability", f"{path_res['compromise_probability']*100:.1f}%")

    node_df = pd.DataFrame(topo["nodes"])[["id", "label", "role", "agent", "gnn_propagation_risk", "status"]]
    render_styled_table(node_df)

# ==============================================================
# TAB 8: DQN RL & OPTIMIZATION ALGORITHMS
# ==============================================================
with tab_rl:
    st.markdown("### ⚡ Deep Q-Network (DQN) & Optimization Algorithms Lab")
    _, _, _, dqn_eng, _, fl_coord = load_advanced_engines()

    st.markdown("#### 1. Reinforcement Learning (DQN) Adaptive Response")
    st.caption("The policy is trained on synthetic scenarios at startup. Recommendations are demonstrations and require human review.")
    rc1, rc2, rc3 = st.columns(3)
    sev_in = rc1.slider("Threat Severity", 0.0, 1.0, 0.85, 0.05)
    conf_in = rc2.slider("Model Confidence", 0.5, 1.0, 0.92, 0.02)
    anom_in = rc3.slider("Anomaly Score", 0.0, 1.0, 0.75, 0.05)
    dqn_res = dqn_eng.recommend(sev_in, conf_in, anom_in, 0.7, 0.9)
    st.info(f"**DQN Selected Strategy:** `{dqn_res['recommended_action']}` — {dqn_res['action_label']}. {dqn_res['description']}")
    render_styled_table(pd.DataFrame(dqn_res["q_values"]))

    st.markdown("---")
    st.markdown("#### 2. Genetic Algorithm, Bayesian Optimization & Dynamic Programming")
    ac1, ac2 = st.columns(2)
    ga_budget = ac1.slider("Genetic Algorithm Security Budget", 30, 130, 75, 5)
    dp_budget = ac2.slider("Dynamic Programming SLA Downtime Budget", 10, 65, 35, 5)

    if st.button("🚀 Run Optimization Solvers", type="primary"):
        ga_out = run_genetic_resource_optimization(budget=ga_budget)
        bo_out = run_bayesian_optimization(n_iterations=10)
        dp_out = run_dynamic_programming_response(max_sla_budget=dp_budget)

        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("GA Risk Reduction", f"{ga_out['total_risk_reduction_score']}", delta=f"Cost {ga_out['total_cost_used']}/{ga_budget}")
        sc2.metric("Bayesian Optimal F1", f"{bo_out['best_estimated_f1']}", delta=f"Thresh {bo_out['best_anomaly_threshold']}")
        sc3.metric("DP Mitigation Impact", f"{dp_out['optimal_mitigation_impact']}", delta=f"SLA {dp_out['sla_cost_used']}/{dp_budget}")

        st.markdown("**Genetic Algorithm Selected Controls:**")
        render_styled_table(pd.DataFrame(ga_out["selected_controls"]))
        st.markdown("**Dynamic Programming Ordered Response Plan:**")
        render_styled_table(pd.DataFrame(dp_out["ordered_response_plan"]))

    st.markdown("---")
    if st.button("🔄 Simulate In-Process 5-Client FedAvg Round"):
        fl_res = fl_coord.run_federated_round()
        st.info(
            f"Round #{fl_res['round']} completed via {fl_res['framework']} | "
            f"Global digest: `{fl_res['global_model_digest']}`"
        )
        st.warning(fl_res["privacy_status"])
        render_styled_table(pd.DataFrame(fl_res["agent_reports"]))
