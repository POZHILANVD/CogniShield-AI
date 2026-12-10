"""Flower ServerApp using the supported SecAgg+ workflow and FedAvg strategy."""

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from flwr.app import Context
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerConfig, SimpleClientManager
from flwr.server.compat.legacy_context import LegacyContext
from flwr.server.strategy import FedAvg
from flwr.server.workflow import DefaultWorkflow, SecAggPlusWorkflow
from flwr.serverapp import Grid, ServerApp

from core.config import IDSNet
from sklearn.metrics import accuracy_score, classification_report, f1_score

from .config import SecureRunnerConfig


class SecureFedAvg(FedAvg):
    """FedAvg server strategy that checkpoints only secure aggregates."""

    def __init__(
        self,
        model: IDSNet,
        config: SecureRunnerConfig,
    ) -> None:
        self.model = model
        self.config = config
        self.rounds_completed = 0
        initial_arrays = _floating_state_arrays(model)
        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=config.num_clients,
            min_available_clients=config.num_clients,
            accept_failures=False,
            initial_parameters=ndarrays_to_parameters(initial_arrays),
            on_fit_config_fn=self._fit_config,
        )

    def _fit_config(self, server_round: int) -> dict[str, int | float]:
        return {
            "server_round": server_round,
            "local_epochs": self.config.local_epochs,
            "learning_rate": self.config.learning_rate,
        }

    def aggregate_fit(
        self, server_round: int, results: Any, failures: Any
    ) -> tuple[Any, Any]:
        parameters, metrics = super().aggregate_fit(server_round, results, failures)
        if parameters is None:
            return parameters, metrics

        state = self.model.state_dict()
        names = [name for name, value in state.items() if value.is_floating_point()]
        arrays = parameters_to_ndarrays(parameters)
        if len(names) != len(arrays):
            raise ValueError("Secure aggregate does not match the floating IDSNet state.")
        updated = dict(state)
        for name, array in zip(names, arrays, strict=True):
            value = torch.as_tensor(array, dtype=state[name].dtype)
            if value.shape != state[name].shape:
                raise ValueError(f"Secure aggregate has an invalid tensor: {name}")
            updated[name] = value
        self.model.load_state_dict(updated, strict=True)

        self.config.model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            self.model.state_dict(),
            self.config.model_dir / "fl_global_model.pth",
        )
        self.rounds_completed = server_round
        return parameters, metrics


def _floating_state_arrays(model: IDSNet) -> list[np.ndarray]:
    return [
        value.detach().cpu().numpy().copy()
        for value in model.state_dict().values()
        if value.is_floating_point()
    ]


def create_secagg_workflow(config: SecureRunnerConfig) -> DefaultWorkflow:
    """Install Flower's SecAgg+ workflow as the default per-round fit workflow."""
    return DefaultWorkflow(
        fit_workflow=SecAggPlusWorkflow(
            num_shares=1.0,
            reconstruction_threshold=0.67,
            max_weight=config.max_weight,
            timeout=900.0,
        )
    )


def _load_model_inputs(config: SecureRunnerConfig) -> tuple[IDSNet, list[str]]:
    classes = (config.data_dir / "classes.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    if len(classes) < 2:
        raise ValueError("classes.txt must contain at least two labels.")
    with (config.data_dir / "feature_cols.pkl").open("rb") as stream:
        feature_columns = pickle.load(stream)
    model = IDSNet(len(feature_columns), len(classes))
    return model, classes


def _write_privacy_report(
    config: SecureRunnerConfig, completed_rounds: int, parameter_count: int
) -> Path:
    per_round = config.round_privacy_budget
    noise_standard_deviation = (
        2.0
        * config.clipping_norm
        * np.sqrt(2 * np.log(1.25 / per_round.delta))
        / per_round.epsilon
    )
    report = {
        "mechanism": "Flower 1.46 LocalDpMod with Flower SecAggPlusWorkflow",
        "privacy_unit": (
            "one participating client/organization and its entire local shard; "
            "not an individual record"
        ),
        "guarantee": "client-level local (epsilon, delta)-DP for each client's model update",
        "configured_budget": {
            "epsilon": config.total_epsilon,
            "delta": config.total_delta,
        },
        "per_round_budget": {
            "epsilon": per_round.epsilon,
            "delta": per_round.delta,
        },
        "update_clipping": {
            "norm": "global L2",
            "maximum_l2_norm": config.clipping_norm,
            "replacement_adjacency_sensitivity": 2.0 * config.clipping_norm,
            "floating_parameter_count": parameter_count,
            "gaussian_noise_standard_deviation_per_parameter": float(
                noise_standard_deviation
            ),
        },
        "rounds_planned": config.num_rounds,
        "secure_aggregate_rounds_completed": completed_rounds,
        "composed_budget_for_completed_rounds": {
            "epsilon": min(
                config.total_epsilon, completed_rounds * per_round.epsilon
            ),
            "delta": min(config.total_delta, completed_rounds * per_round.delta),
        },
        "composition": (
            "basic sequential composition across the planned rounds; no "
            "participation-sampling amplification is claimed"
        ),
        "assumptions": [
            "Each logical client represents one privacy unit and contributes one clipped update per round.",
            "Replacement adjacency is used; the full client update is globally L2-clipped before noising.",
            "The same client can participate in every round; the full planned budget is reserved.",
            "Flower LocalDpMod clips the model update and adds independent Gaussian noise before SecAgg+ masks it.",
            "SecAgg+ protects individual updates in transit to the server; it does not replace the DP guarantee.",
            "The guarantee is not record-level DP and does not cover duplicated client identities or other data releases.",
        ],
    }
    config.result_dir.mkdir(parents=True, exist_ok=True)
    report_path = config.result_dir / "flower_secure_privacy_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return report_path


def _write_secure_evaluation_report(
    config: SecureRunnerConfig,
    model: IDSNet,
    classes: list[str],
    completed_rounds: int,
) -> Path:
    features_path = config.data_dir / "X_test.npy"
    labels_path = config.data_dir / "y_test.npy"
    if not features_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError(
            "Secure evaluation requires X_test.npy and y_test.npy in the data directory."
        )
    features = np.load(features_path, mmap_mode="r")
    labels = np.load(labels_path, mmap_mode="r").astype(np.int64, copy=False)
    if (
        features.ndim != 2
        or features.shape[1] != model.net[0].in_features
        or len(features) != len(labels)
        or len(labels) == 0
        or labels.min() < 0
        or labels.max() >= len(classes)
    ):
        raise ValueError("Held-out arrays do not match the secure model's input schema.")

    model.eval()
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(labels), 4096):
            batch = torch.from_numpy(
                np.asarray(
                    features[start : start + 4096], dtype=np.float32
                ).copy()
            )
            predictions.append(model(batch).argmax(dim=1).cpu().numpy())
    predicted_labels = np.concatenate(predictions)
    report = {
        "evaluation_type": "internal stratified holdout; exploratory, not independent",
        "rounds_completed": completed_rounds,
        "rows_evaluated": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predicted_labels)),
        "macro_f1": float(
            f1_score(labels, predicted_labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(labels, predicted_labels, average="weighted", zero_division=0)
        ),
        "per_class": classification_report(
            labels,
            predicted_labels,
            labels=list(range(len(classes))),
            target_names=classes,
            output_dict=True,
            zero_division=0,
        ),
    }
    config.result_dir.mkdir(parents=True, exist_ok=True)
    report_path = config.result_dir / "flower_secure_evaluation_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return report_path


def create_server_app(config: SecureRunnerConfig | None = None) -> ServerApp:
    def main(grid: Grid, context: Context) -> None:
        server_config = config or SecureRunnerConfig.from_mapping(context.run_config)
        model, classes = _load_model_inputs(server_config)
        strategy = SecureFedAvg(model, server_config)
        legacy_context = LegacyContext(
            context,
            config=ServerConfig(num_rounds=server_config.num_rounds, round_timeout=900),
            strategy=strategy,
            client_manager=SimpleClientManager(),
        )
        create_secagg_workflow(server_config)(grid, legacy_context)
        parameter_count = sum(array.size for array in _floating_state_arrays(model))
        _write_privacy_report(
            server_config, strategy.rounds_completed, parameter_count
        )
        _write_secure_evaluation_report(
            server_config, model, classes, strategy.rounds_completed
        )

    server_app = ServerApp()
    server_app.main()(main)
    return server_app


app = create_server_app()
