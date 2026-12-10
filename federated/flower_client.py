"""Run one local Flower client for the CogniShield IDS model."""

import argparse
from pathlib import Path

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from core.config import DATA_DIR, IDSNet
from federated.flower_utils import validate_loopback_address


class LocalIDSClient(fl.client.NumPyClient):
    """Train one client's IDS model on its local shard."""

    def __init__(
        self,
        client_id: int,
        data_dir: Path,
        batch_size: int = 128,
        seed: int = 42,
    ) -> None:
        self.client_id = client_id
        self.batch_size = batch_size
        self.seed = seed
        client_dir = data_dir / f"client_{client_id}"
        self.features = np.load(client_dir / "X_train.npy").astype(
            np.float32, copy=False
        )
        self.labels = np.load(client_dir / "y_train.npy").astype(
            np.int64, copy=False
        )
        if self.features.ndim != 2 or len(self.features) != len(self.labels):
            raise ValueError(f"Invalid feature/label arrays for client {client_id}")
        if len(self.labels) < self.batch_size:
            raise ValueError(
                f"Client {client_id} has fewer than {self.batch_size} training rows."
            )

        classes_path = data_dir / "classes.txt"
        self.num_classes = len(classes_path.read_text(encoding="utf-8").splitlines())
        if len(self.labels) and (
            self.labels.min() < 0 or self.labels.max() >= self.num_classes
        ):
            raise ValueError(f"Client {client_id} contains labels outside classes.txt.")
        self.model = IDSNet(self.features.shape[1], self.num_classes)

    def get_parameters(self, config):
        return [
            value.detach().cpu().numpy().copy()
            for value in self.model.state_dict().values()
        ]

    def set_parameters(self, parameters) -> None:
        state = self.model.state_dict()
        if len(parameters) != len(state):
            raise ValueError("Received model parameter count does not match IDSNet.")
        updated_state = {}
        for (name, current), incoming in zip(state.items(), parameters):
            value = torch.as_tensor(incoming, dtype=current.dtype)
            if value.shape != current.shape:
                raise ValueError(f"Received incompatible model tensor: {name}")
            updated_state[name] = value
        self.model.load_state_dict(updated_state, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        local_epochs = int(config.get("local_epochs", 1))
        learning_rate = float(config.get("learning_rate", 0.001))
        round_number = int(config.get("server_round", 0))
        if local_epochs < 1 or learning_rate <= 0:
            raise ValueError("Invalid local training configuration from server.")

        features = torch.from_numpy(self.features)
        labels = torch.from_numpy(self.labels)
        class_counts = np.bincount(self.labels, minlength=self.num_classes)
        sample_weights = 1.0 / class_counts[self.labels]
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(self.labels),
            replacement=True,
            generator=torch.Generator().manual_seed(
                self.seed + round_number + self.client_id
            ),
        )
        loader = DataLoader(
            TensorDataset(features, labels),
            batch_size=self.batch_size,
            sampler=sampler,
            drop_last=True,
        )

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        loss_function = nn.CrossEntropyLoss()
        total_loss = 0.0
        total_rows = 0
        for _ in range(local_epochs):
            for batch_features, batch_labels in loader:
                optimizer.zero_grad()
                loss = loss_function(self.model(batch_features), batch_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                batch_rows = len(batch_labels)
                total_loss += float(loss.item()) * batch_rows
                total_rows += batch_rows

        if total_rows == 0:
            raise RuntimeError(f"Client {self.client_id} produced no training batches.")
        return (
            self.get_parameters({}),
            len(self.labels),
            {"train_loss": total_loss / total_rows},
        )

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.from_numpy(self.features))
            loss = nn.functional.cross_entropy(logits, torch.from_numpy(self.labels))
            accuracy = float(
                (logits.argmax(dim=1) == torch.from_numpy(self.labels))
                .float()
                .mean()
                .item()
            )
        return float(loss.item()), len(self.labels), {"accuracy": accuracy}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client-id", type=int, required=True)
    parser.add_argument("--server-address", default="127.0.0.1:8080")
    parser.add_argument("--data-dir", type=Path, default=Path(DATA_DIR))
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.client_id < 0:
        parser.error("--client-id must be non-negative")
    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2")
    try:
        validate_loopback_address(args.server_address)
    except ValueError as exc:
        parser.error(str(exc))

    client = LocalIDSClient(
        client_id=args.client_id,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
    )
    print(
        f"Starting Flower client {args.client_id} with "
        f"{len(client.labels):,} local rows at {args.server_address}"
    )
    fl.client.start_client(
        server_address=args.server_address,
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()
