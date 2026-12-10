"""Flower ClientApp that runs SecAgg+ and per-round local differential privacy."""

from pathlib import Path
from typing import Any

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from flwr.app import Context, Message
from flwr.client.mod import LocalDpMod, secaggplus_mod
from flwr.clientapp import ClientApp
from flwr.clientapp.typing import ClientAppCallable
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from core.config import IDSNet

from .config import SecureRunnerConfig
from .privacy import allocate_round_budget


class SecureIDSClient(fl.client.NumPyClient):
    """Train one local shard; only floating-point IDSNet state is transmitted."""

    def __init__(
        self,
        client_id: int,
        data_dir: Path,
        batch_size: int,
        max_weight: float,
    ) -> None:
        if client_id < 0:
            raise ValueError("client_id must be non-negative.")
        self.client_id = client_id
        self.batch_size = batch_size
        client_dir = data_dir / f"client_{client_id}"
        self.features = np.load(client_dir / "X_train.npy").astype(
            np.float32, copy=False
        )
        self.labels = np.load(client_dir / "y_train.npy").astype(
            np.int64, copy=False
        )
        if (
            self.features.ndim != 2
            or len(self.features) != len(self.labels)
            or len(self.labels) < self.batch_size
        ):
            raise ValueError(f"Invalid feature/label arrays for client {client_id}.")
        if len(self.labels) > max_weight:
            raise ValueError(
                f"Client {client_id} has {len(self.labels)} rows, exceeding "
                f"SecAgg+'s configured max_weight={max_weight}."
            )

        classes_path = data_dir / "classes.txt"
        self.num_classes = len(classes_path.read_text(encoding="utf-8").splitlines())
        if self.num_classes < 2 or self.labels.min() < 0 or self.labels.max() >= self.num_classes:
            raise ValueError(f"Client {client_id} contains invalid class labels.")
        self.model = IDSNet(self.features.shape[1], self.num_classes)
        self.parameter_names = [
            name
            for name, value in self.model.state_dict().items()
            if value.is_floating_point()
        ]

    def get_parameters(self, config: dict[str, Any]) -> list[np.ndarray]:
        state = self.model.state_dict()
        return [
            state[name].detach().cpu().numpy().copy()
            for name in self.parameter_names
        ]

    def set_parameters(self, parameters: list[np.ndarray]) -> None:
        state = self.model.state_dict()
        if len(parameters) != len(self.parameter_names):
            raise ValueError("Received parameter count does not match IDSNet.")
        updated_state = dict(state)
        for name, incoming in zip(self.parameter_names, parameters, strict=True):
            current = state[name]
            value = torch.as_tensor(incoming, dtype=current.dtype)
            if value.shape != current.shape:
                raise ValueError(f"Received incompatible model tensor: {name}")
            updated_state[name] = value
        self.model.load_state_dict(updated_state, strict=True)

    def fit(
        self, parameters: list[np.ndarray], config: dict[str, Any]
    ) -> tuple[list[np.ndarray], int, dict[str, float]]:
        self.set_parameters(parameters)
        epochs = int(config.get("local_epochs", 1))
        learning_rate = float(config.get("learning_rate", 0.001))
        round_number = int(config.get("server_round", 0))
        if epochs < 1 or learning_rate <= 0:
            raise ValueError("Invalid local training configuration.")

        labels = torch.from_numpy(self.labels)
        class_counts = np.bincount(self.labels, minlength=self.num_classes)
        sample_weights = 1.0 / class_counts[self.labels]
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(self.labels),
            replacement=True,
            generator=torch.Generator().manual_seed(round_number + self.client_id),
        )
        loader = DataLoader(
            TensorDataset(torch.from_numpy(self.features), labels),
            batch_size=self.batch_size,
            sampler=sampler,
            drop_last=True,
        )

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        total_loss = 0.0
        trained_rows = 0
        for _ in range(epochs):
            for batch_features, batch_labels in loader:
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(
                    self.model(batch_features), batch_labels
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                rows = len(batch_labels)
                total_loss += float(loss.item()) * rows
                trained_rows += rows

        if trained_rows == 0:
            raise RuntimeError(f"Client {self.client_id} produced no training batches.")
        return (
            self.get_parameters({}),
            len(self.labels),
            {"train_loss": total_loss / trained_rows},
        )

    def evaluate(
        self, parameters: list[np.ndarray], config: dict[str, Any]
    ) -> tuple[float, int, dict[str, float]]:
        self.set_parameters(parameters)
        self.model.eval()
        labels = torch.from_numpy(self.labels)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(self.features))
            loss = nn.functional.cross_entropy(logits, labels)
            accuracy = float((logits.argmax(dim=1) == labels).float().mean().item())
        return float(loss.item()), len(self.labels), {"accuracy": accuracy}


def _client_id(context: Context, num_clients: int) -> int:
    configured = context.node_config.get(
        "client-id", context.node_config.get("partition-id")
    )
    if configured is None:
        raise ValueError(
            "Each Flower SuperNode must provide a unique client-id or partition-id."
        )
    client_id = int(configured)
    if not 0 <= client_id < num_clients:
        raise ValueError(f"client-id must be in [0, {num_clients - 1}].")
    return client_id


def _local_dp_mod_for_config(
    config: SecureRunnerConfig,
    message: Message,
    context: Context,
    call_next: ClientAppCallable,
) -> Message:
    """Apply the supported Flower LocalDpMod only inside SecAgg+'s fit stage."""
    modifier = build_local_dp_mod(config)
    return modifier(message, context, call_next)


def build_local_dp_mod(config: SecureRunnerConfig) -> LocalDpMod:
    """Create Flower's supported LocalDpMod from the composed round budget."""
    budget = allocate_round_budget(
        config.total_epsilon, config.total_delta, config.num_rounds
    )
    return LocalDpMod(
        clipping_norm=config.clipping_norm,
        sensitivity=2.0 * config.clipping_norm,
        epsilon=budget.epsilon,
        delta=budget.delta,
    )


def create_client_app(config: SecureRunnerConfig | None = None) -> ClientApp:
    """Compose the protocol mod outside the local-DP mod and legacy client."""

    def effective_config(context: Context) -> SecureRunnerConfig:
        return config or SecureRunnerConfig.from_mapping(context.run_config)

    def client_fn(context: Context) -> fl.client.Client:
        client_config = effective_config(context)
        client = SecureIDSClient(
            client_id=_client_id(context, client_config.num_clients),
            data_dir=client_config.data_dir,
            batch_size=client_config.batch_size,
            max_weight=client_config.max_weight,
        )
        return client.to_client()

    def local_dp_mod(
        message: Message, context: Context, call_next: ClientAppCallable
    ) -> Message:
        return _local_dp_mod_for_config(
            effective_config(context), message, context, call_next
        )

    return ClientApp(
        client_fn=client_fn,
        mods=[secaggplus_mod, local_dp_mod],
    )


app = create_client_app()
