"""Reinforcement Learning (Deep Q-Network) for adaptive cyber defense response strategies."""

import random
from collections import deque
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RESPONSE_ACTIONS: List[Dict] = [
    {
        "id": 0,
        "code": "PASSIVE_MONITOR",
        "label": "Passive Telemetry & Logging",
        "disruption_cost": 0.02,
        "description": "Continue baseline observation and log flow metadata without throttling traffic.",
    },
    {
        "id": 1,
        "code": "RATE_LIMIT_TRAFFIC",
        "label": "Adaptive Rate Limiting",
        "disruption_cost": 0.15,
        "description": "Throttle connection rate and enforce burst quotas at edge firewall / WAF.",
    },
    {
        "id": 2,
        "code": "BLOCK_PORT_AND_IP",
        "label": "Dynamic Firewall Port & IP Block",
        "disruption_cost": 0.30,
        "description": "Drop packets from suspicious source subnet and restrict exposed destination ports.",
    },
    {
        "id": 3,
        "code": "ISOLATE_ENDPOINT_HOST",
        "label": "Micro-Segment & Isolate Host",
        "disruption_cost": 0.55,
        "description": "Quarantine affected endpoint/IoT node from lateral VLANs and trigger EDR scan.",
    },
    {
        "id": 4,
        "code": "FULL_INCIDENT_LOCKDOWN",
        "label": "Emergency Lockdown & Credential Rotation",
        "disruption_cost": 0.85,
        "description": "Isolate crown-jewel server, revoke active sessions/tokens, and enforce emergency patch.",
    },
]


class QNetwork(nn.Module):
    """Deep Q-Network mapping incident state vector (5-dim) to Q-values for 5 response strategies."""

    def __init__(self, state_dim: int = 5, action_dim: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CyberDefenseEnv:
    """Simulated cybersecurity environment rewarding proportional, effective containment."""

    @staticmethod
    def compute_reward(state: np.ndarray, action_id: int) -> float:
        # state = [severity_norm, confidence, anomaly_score, propagation_risk, asset_criticality]
        severity, conf, anom, prop, crit = state
        # Confidence amplifies threat only when severity or anomaly is non-trivial
        signal = 0.48 * severity + 0.28 * anom + 0.24 * prop
        threat_intensity = float(np.clip(signal * (0.65 + 0.35 * conf) + 0.10 * crit * signal, 0.0, 1.0))

        # Containment effectiveness per action level [0..4]
        mitigation_power = [0.05, 0.35, 0.62, 0.85, 0.99][action_id]
        disruption = RESPONSE_ACTIONS[action_id]["disruption_cost"]

        # Penalize both under-reaction (residual breach damage) and over-reaction (unnecessary downtime)
        residual_risk = max(0.0, threat_intensity - mitigation_power)
        if threat_intensity < 0.18:
            # Benign traffic should use passive monitoring
            return float(1.2 if action_id == 0 else -2.5 * disruption - 0.5)
        reward = 2.0 * min(threat_intensity, mitigation_power) - 3.2 * residual_risk - 0.85 * disruption
        return float(reward)


class DQNResponseEngine:
    """DQN Agent trained via Experience Replay + Target Network to choose adaptive defense actions."""

    def __init__(self):
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        self.policy_net = QNetwork(5, len(RESPONSE_ACTIONS))
        self.target_net = QNetwork(5, len(RESPONSE_ACTIONS))
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=0.006)
        self.replay_buffer: deque = deque(maxlen=4000)
        self.training_history: List[Dict] = []
        self.train(episodes=480)

    def train(self, episodes: int = 480) -> Dict:
        """Train DQN on simulated threat states so Q-values converge to proportional defense policies."""
        gamma = 0.90
        batch_size = 64
        epsilon = 0.85
        rng = np.random.default_rng(42)
        self.policy_net.train()

        for ep in range(episodes):
            # Sample realistic threat scenarios across benign, medium, high, and critical regimes
            regime = ep % 4
            if regime == 0:
                state = rng.uniform([0.0, 0.7, 0.0, 0.02, 0.1], [0.1, 1.0, 0.15, 0.15, 0.5])
            elif regime == 1:
                state = rng.uniform([0.35, 0.6, 0.3, 0.25, 0.3], [0.55, 0.95, 0.6, 0.5, 0.7])
            elif regime == 2:
                state = rng.uniform([0.65, 0.7, 0.55, 0.5, 0.5], [0.85, 0.99, 0.85, 0.8, 0.9])
            else:
                state = rng.uniform([0.85, 0.8, 0.75, 0.7, 0.8], [1.0, 1.0, 1.0, 1.0, 1.0])

            if rng.random() < epsilon:
                action = int(rng.integers(0, len(RESPONSE_ACTIONS)))
            else:
                with torch.no_grad():
                    q_vals = self.policy_net(torch.tensor(state, dtype=torch.float32).unsqueeze(0))
                    action = int(q_vals.argmax(dim=1).item())

            reward = CyberDefenseEnv.compute_reward(state, action)
            mit_power = [0.05, 0.35, 0.62, 0.85, 0.99][action]
            next_state = np.clip(state * np.array([1 - 0.5 * mit_power, 1.0, 1 - 0.4 * mit_power, 1 - 0.6 * mit_power, 1.0]), 0.0, 1.0)
            done = True

            self.replay_buffer.append((state.astype(np.float32), action, reward, next_state.astype(np.float32), done))

            if len(self.replay_buffer) >= batch_size:
                for _ in range(2):
                    batch = random.sample(self.replay_buffer, batch_size)
                    s_b, a_b, r_b, ns_b, d_b = zip(*batch)
                    s_t = torch.tensor(np.array(s_b), dtype=torch.float32)
                    a_t = torch.tensor(a_b, dtype=torch.long).unsqueeze(1)
                    r_t = torch.tensor(r_b, dtype=torch.float32)
                    ns_t = torch.tensor(np.array(ns_b), dtype=torch.float32)
                    d_t = torch.tensor(d_b, dtype=torch.float32)

                    q_curr = self.policy_net(s_t).gather(1, a_t).squeeze(1)
                    with torch.no_grad():
                        q_next = self.target_net(ns_t).max(dim=1).values
                        q_target = r_t + gamma * q_next * (1.0 - d_t)

                    loss = F.mse_loss(q_curr, q_target)
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

            epsilon = max(0.20, epsilon * 0.995)
            if (ep + 1) % 30 == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())
                self.training_history.append({"episode": ep + 1, "reward": round(reward, 3), "epsilon": round(epsilon, 3)})

        self.policy_net.eval()
        return {"status": "trained", "episodes": episodes, "checkpoints": self.training_history}

    def recommend(
        self,
        severity_norm: float,
        confidence: float,
        anomaly_score: float,
        propagation_risk: float = 0.4,
        asset_criticality: float = 0.7,
    ) -> Dict:
        """Select optimal adaptive response action and return Q-value breakdown."""
        state = np.clip(
            [severity_norm, confidence, anomaly_score, propagation_risk, asset_criticality],
            0.0,
            1.0,
        ).astype(np.float32)

        with torch.no_grad():
            q_values = self.policy_net(torch.tensor(state).unsqueeze(0)).squeeze(0).numpy()

        best_idx = int(np.argmax(q_values))
        chosen = RESPONSE_ACTIONS[best_idx]

        return {
            "recommended_action": chosen["code"],
            "action_label": chosen["label"],
            "description": chosen["description"],
            "disruption_cost": chosen["disruption_cost"],
            "q_values": [
                {
                    "code": act["code"],
                    "label": act["label"],
                    "q_value": round(float(q_values[i]), 3),
                    "selected": i == best_idx,
                }
                for i, act in enumerate(RESPONSE_ACTIONS)
            ],
            "state_vector": {
                "severity": round(float(state[0]), 3),
                "confidence": round(float(state[1]), 3),
                "anomaly_score": round(float(state[2]), 3),
                "propagation_risk": round(float(state[3]), 3),
                "asset_criticality": round(float(state[4]), 3),
            },
        }
