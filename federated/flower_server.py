"""Run a local Flower FedAvg coordinator for CogniShield IDS clients."""

import argparse
import csv
import json
import pickle
from pathlib import Path

import flwr as fl
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score

from core.config import DATA_DIR, IDSNet, MODEL_DIR, RESULT_DIR
from federated.flower_utils import validate_loopback_address


def _aggregate_fit_metrics(metrics):
    total_examples = sum(num_examples for num_examples, _ in metrics)
    if total_examples == 0:
        return {}
    weighted_loss = sum(
        num_examples * float(client_metrics.get("train_loss", 0.0))
        for num_examples, client_metrics in metrics
    ) / total_examples
    return {"weighted_train_loss": weighted_loss}


class CheckpointFedAvg(fl.server.strategy.FedAvg):
    """FedAvg strategy that checkpoints each successful global round."""

    def __init__(
        self,
        model: IDSNet,
        num_clients: int,
        local_epochs: int,
        learning_rate: float,
        model_path: Path,
        metrics_path: Path,
    ) -> None:
        self.model = model
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.metrics_path = metrics_path
        initial_arrays = [
            value.detach().cpu().numpy().copy()
            for value in model.state_dict().values()
        ]
        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=0.0,
            min_fit_clients=num_clients,
            min_available_clients=num_clients,
            accept_failures=False,
            initial_parameters=fl.common.ndarrays_to_parameters(initial_arrays),
            on_fit_config_fn=self._fit_config,
            fit_metrics_aggregation_fn=_aggregate_fit_metrics,
        )
        self.model_path = model_path
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(
                ["round", "participating_clients", "training_rows", "weighted_train_loss"]
            )

    def _fit_config(self, server_round: int) -> dict[str, int | float]:
        return {
            "server_round": server_round,
            "local_epochs": self.local_epochs,
            "learning_rate": self.learning_rate,
        }

    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )
        if aggregated_parameters is None:
            return aggregated_parameters, aggregated_metrics

        arrays = fl.common.parameters_to_ndarrays(aggregated_parameters)
        state = self.model.state_dict()
        if len(arrays) != len(state):
            raise ValueError("Aggregated Flower weights do not match IDSNet.")
        updated_state = {}
        for (name, current), incoming in zip(state.items(), arrays):
            if current.is_floating_point():
                value = torch.as_tensor(incoming, dtype=current.dtype)
                if value.shape != current.shape:
                    raise ValueError(f"Aggregated tensor has an invalid shape: {name}")
                updated_state[name] = value
            else:
                updated_state[name] = current
        self.model.load_state_dict(updated_state, strict=True)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), self.model_path)

        training_rows = sum(result.num_examples for _, result in results)
        loss_weight = sum(
            result.num_examples * float(result.metrics.get("train_loss", 0.0))
            for _, result in results
        )
        weighted_loss = loss_weight / training_rows if training_rows else 0.0
        with self.metrics_path.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(
                [server_round, len(results), training_rows, f"{weighted_loss:.8f}"]
            )
        print(
            f"Round {server_round}: aggregated {len(results)} clients "
            f"({training_rows:,} rows), weighted train loss {weighted_loss:.5f}"
        )
        return aggregated_parameters, aggregated_metrics


def _evaluate(model: IDSNet, data_dir: Path, result_dir: Path, classes: list[str]) -> dict:
    X_test = np.load(data_dir / "X_test.npy")
    y_test = np.load(data_dir / "y_test.npy")
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(X_test), 512):
            batch = torch.from_numpy(X_test[start:start + 512]).to(torch.float32)
            predictions.extend(model(batch).argmax(dim=1).cpu().numpy().tolist())

    y_pred = np.asarray(predictions, dtype=np.int64)
    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(classes)),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    preprocessing_manifest_path = data_dir / "preprocessing_manifest.json"
    preprocessing_manifest = (
        json.loads(preprocessing_manifest_path.read_text(encoding="utf-8"))
        if preprocessing_manifest_path.exists()
        else {}
    )
    result = {
        "evaluation_set": "complete stratified held-out split from capped per-class sample",
        "test_rows": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "class_support": {
            label: int(np.sum(y_test == index))
            for index, label in enumerate(classes)
        },
        "capture_file_label_counts": preprocessing_manifest.get(
            "input_label_counts_by_file"
        ),
        "per_class": report,
        "privacy": {
            "secure_aggregation": False,
            "differential_privacy": False,
            "network_scope": "loopback-only local research experiment",
        },
        "limitations": [
            "The source sample is capped per class and does not represent deployment prevalence.",
            "Per-class metrics with fewer than 30 test examples are unstable.",
            "The split is stratified by row, not grouped by capture file.",
            "Flower FedAvg does not encrypt client updates or provide a privacy guarantee.",
        ],
    }
    result_dir.mkdir(parents=True, exist_ok=True)
    report_path = result_dir / "flower_evaluation_report.json"
    report_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-address", default="127.0.0.1:8080")
    parser.add_argument("--data-dir", type=Path, default=Path(DATA_DIR))
    parser.add_argument("--model-dir", type=Path, default=Path(MODEL_DIR))
    parser.add_argument("--result-dir", type=Path, default=Path(RESULT_DIR))
    parser.add_argument("--num-clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--round-timeout", type=int, default=900)
    args = parser.parse_args()
    if min(args.num_clients, args.rounds, args.local_epochs, args.round_timeout) < 1:
        parser.error("client count, rounds, local epochs, and timeout must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    try:
        validate_loopback_address(args.server_address)
    except ValueError as exc:
        parser.error(str(exc))

    classes = (args.data_dir / "classes.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    input_size = len(pickle.loads((args.data_dir / "feature_cols.pkl").read_bytes()))
    torch.manual_seed(42)
    model = IDSNet(input_size, len(classes))
    model_path = args.model_dir / "fl_global_model.pth"
    strategy = CheckpointFedAvg(
        model=model,
        num_clients=args.num_clients,
        local_epochs=args.local_epochs,
        learning_rate=args.learning_rate,
        model_path=model_path,
        metrics_path=args.result_dir / "flower_round_metrics.csv",
    )

    args.result_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "framework": f"Flower {fl.__version__}",
        "topology": "separate client processes on one local host",
        "server_address": args.server_address,
        "num_clients": args.num_clients,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "learning_rate": args.learning_rate,
        "secure_aggregation": False,
        "differential_privacy": False,
    }
    (args.result_dir / "flower_run.json").write_text(
        json.dumps(run_config, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Starting local Flower server. Start the configured clients in other terminals.")
    fl.server.start_server(
        server_address=args.server_address,
        config=fl.server.ServerConfig(
            num_rounds=args.rounds,
            round_timeout=args.round_timeout,
        ),
        strategy=strategy,
    )

    if not model_path.exists():
        raise RuntimeError("Flower completed without producing a global model.")
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    result = _evaluate(model, args.data_dir, args.result_dir, classes)
    print(
        f"Flower run complete: accuracy={result['accuracy']:.4f}, "
        f"macro_f1={result['macro_f1']:.4f}. "
        "No secure aggregation or formal DP was enabled."
    )
    print(f"Global model: {model_path}")
    print(f"Evaluation report: {args.result_dir / 'flower_evaluation_report.json'}")


if __name__ == "__main__":
    main()
