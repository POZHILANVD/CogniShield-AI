"""In-process federated-learning demonstration; not a production coordinator."""

import hashlib
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from core.config import IDSNet

try:
    import flwr as fl  # noqa: F401
    HAS_FLOWER = True
except ImportError:
    HAS_FLOWER = False


AGENT_PROFILES: List[Dict] = [
    {"id": 0, "name": "Agent 1 — Endpoint Monitoring Agent", "specialty": "PortScan, Host Brute Force", "samples": 480},
    {"id": 1, "name": "Agent 2 — Network Traffic Monitoring Agent", "specialty": "DDoS, DoS Hulk, GoldenEye", "samples": 620},
    {"id": 2, "name": "Agent 3 — User Behaviour Monitoring Agent", "specialty": "FTP-Patator, SSH-Patator", "samples": 310},
    {"id": 3, "name": "Agent 4 — IoT Monitoring Agent", "specialty": "Botnet C2, Heartbleed", "samples": 290},
    {"id": 4, "name": "Agent 5 — Server Monitoring Agent", "specialty": "SQL Injection, XSS, Infiltration", "samples": 440},
]


class MultiAgentFLCoordinator:
    """Runs an in-process FedAvg demonstration; this is not secure aggregation or formal DP."""

    def __init__(self, input_size: int = 78, num_classes: int = 15, noise_mult: float = 0.0001, clip_norm: float = 1.0):
        self.input_size = input_size
        self.num_classes = num_classes
        self.noise_mult = noise_mult
        self.clip_norm = clip_norm
        self.global_model = IDSNet(input_size, num_classes)
        self.round_num = 0
        self.cumulative_noise_indicator = 0.0

    @staticmethod
    def _get_weights(model: nn.Module) -> List[np.ndarray]:
        return [p.detach().cpu().numpy().copy() for p in model.state_dict().values()]

    @staticmethod
    def _set_weights(model: nn.Module, weights: List[np.ndarray]) -> None:
        keys = list(model.state_dict().keys())
        sd = {k: torch.tensor(v) for k, v in zip(keys, weights)}
        model.load_state_dict(sd, strict=True)

    @staticmethod
    def _hash_weights(weights: List[np.ndarray]) -> str:
        h = hashlib.sha256()
        for w in weights[:2]:
            h.update(w.tobytes()[:256])
        return h.hexdigest()[:16]

    def run_federated_round(self, X_batch: np.ndarray | None = None, y_batch: np.ndarray | None = None) -> Dict:
        """Simulate one FedAvg round across synthetic client shards for UI/testing."""
        self.round_num += 1
        rng = np.random.default_rng(100 + self.round_num)
        if X_batch is None and y_batch is None:
            X_batch = rng.normal(0.0, 1.0, size=(120, self.input_size)).astype(np.float32)
            y_batch = rng.integers(0, self.num_classes, size=(120,), dtype=np.int64)
        elif X_batch is None or y_batch is None:
            raise ValueError("X_batch and y_batch must both be provided for labeled client data.")
        elif len(X_batch) != len(y_batch):
            raise ValueError("X_batch and y_batch must contain the same number of samples.")
        elif len(X_batch) < 25:
            raise ValueError("At least 25 labeled samples are required for a federated round.")

        global_weights = self._get_weights(self.global_model)
        client_updates = []
        agent_reports = []

        # Deterministic demonstration masks; the coordinator can still see each update.
        masks = [rng.normal(0.0, 0.01, size=w.shape).astype(np.float32) for w in global_weights]
        total_samples = sum(p["samples"] for p in AGENT_PROFILES)

        for i, profile in enumerate(AGENT_PROFILES):
            local_model = IDSNet(self.input_size, self.num_classes)
            self._set_weights(local_model, global_weights)
            local_model.train()

            # Slice non-IID subset for this agent
            start = (i * len(X_batch)) // len(AGENT_PROFILES)
            end = max(start + 8, ((i + 1) * len(X_batch)) // len(AGENT_PROFILES))
            x_loc = torch.tensor(X_batch[start:end], dtype=torch.float32)
            y_loc = torch.tensor(y_batch[start:end], dtype=torch.long)

            opt = torch.optim.Adam(local_model.parameters(), lr=0.001)
            loss_fn = nn.CrossEntropyLoss()
            loss_val = 0.0
            for _ in range(2):
                logits = local_model(x_loc)
                loss = loss_fn(logits, y_loc)
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_val = float(loss.item())

            local_w = self._get_weights(local_model)
            # Apply heuristic weight scaling, noise, and masking without a privacy guarantee.
            dp_w = []
            sign = 1.0 if i < 4 else -4.0  # sum of masks cancels out across the 5 clients
            for idx_layer, w in enumerate(local_w):
                if w.dtype.kind == "f":
                    norm = float(np.linalg.norm(w))
                    scale = max(1.0, norm / self.clip_norm)
                    noisy = w / scale + rng.normal(0.0, self.noise_mult, size=w.shape).astype(np.float32)
                    noisy = noisy + sign * masks[idx_layer] * (1.0 / max(profile["samples"], 1))
                    dp_w.append(noisy)
                else:
                    dp_w.append(w)

            client_updates.append((dp_w, profile["samples"]))
            agent_reports.append(
                {
                    "agent": profile["name"],
                    "specialty": profile["specialty"],
                    "local_samples": profile["samples"],
                    "local_loss": round(loss_val, 4),
                    "update_digest": self._hash_weights(dp_w),
                    "status": "Simulated update (not encrypted)",
                }
            )

        # FedAvg aggregation
        agg_weights = []
        for layer_idx in range(len(global_weights)):
            if global_weights[layer_idx].dtype.kind == "f":
                acc = np.zeros_like(global_weights[layer_idx], dtype=np.float32)
                for w_list, n_samples in client_updates:
                    acc += w_list[layer_idx] * (n_samples / total_samples)
                agg_weights.append(acc)
            else:
                agg_weights.append(global_weights[layer_idx])

        self._set_weights(self.global_model, agg_weights)
        self.cumulative_noise_indicator += self.noise_mult

        return {
            "round": self.round_num,
            "framework": "In-process FedAvg simulation",
            "data_mode": "synthetic_demo",
            "privacy_status": "No formal differential-privacy guarantee or cryptographic secure aggregation",
            "participating_agents": len(AGENT_PROFILES),
            "cumulative_noise_indicator": round(self.cumulative_noise_indicator, 6),
            "global_model_digest": self._hash_weights(agg_weights),
            "agent_reports": agent_reports,
        }


if HAS_FLOWER:
    class CogniShieldFlowerClient(fl.client.NumPyClient):
        """Flower NumPyClient implementation for federated agent deployment."""

        def __init__(self, model: nn.Module, X_train: np.ndarray, y_train: np.ndarray):
            self.model = model
            self.X_train = torch.tensor(X_train, dtype=torch.float32)
            self.y_train = torch.tensor(y_train, dtype=torch.long)

        def get_parameters(self, config):
            return [val.cpu().numpy() for val in self.model.state_dict().values()]

        def set_parameters(self, parameters):
            params_dict = zip(self.model.state_dict().keys(), parameters)
            state_dict = {k: torch.tensor(v) for k, v in params_dict}
            self.model.load_state_dict(state_dict, strict=True)

        def fit(self, parameters, config):
            self.set_parameters(parameters)
            self.model.train()
            opt = torch.optim.Adam(self.model.parameters(), lr=0.001)
            loss_fn = nn.CrossEntropyLoss()
            for _ in range(2):
                logits = self.model(self.X_train[:256])
                loss = loss_fn(logits, self.y_train[:256])
                opt.zero_grad()
                loss.backward()
                opt.step()
            return self.get_parameters(config={}), len(self.X_train), {}

        def evaluate(self, parameters, config):
            self.set_parameters(parameters)
            self.model.eval()
            with torch.no_grad():
                logits = self.model(self.X_train[:256])
                loss = nn.CrossEntropyLoss()(logits, self.y_train[:256])
                acc = float((logits.argmax(dim=1) == self.y_train[:256]).float().mean())
            return float(loss.item()), len(self.X_train), {"accuracy": acc}

