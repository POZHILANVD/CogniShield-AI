"""Run the secure Flower app through Flower's local simulation runtime."""

import argparse

from flwr.simulation import run_simulation

from .client_app import create_client_app
from .config import SecureRunnerConfig
from .server_app import create_server_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--data-dir")
    parser.add_argument("--model-dir")
    parser.add_argument("--result-dir")
    args = parser.parse_args()

    values = {
        "num_clients": args.clients,
        "num_rounds": args.rounds,
        "total_epsilon": args.epsilon,
        "total_delta": args.delta,
    }
    if args.data_dir:
        values["data_dir"] = args.data_dir
    if args.model_dir:
        values["model_dir"] = args.model_dir
    if args.result_dir:
        values["result_dir"] = args.result_dir
    config = SecureRunnerConfig.from_mapping(values)

    run_simulation(
        server_app=create_server_app(config),
        client_app=create_client_app(config),
        num_supernodes=config.num_clients,
        backend_name="ray",
        backend_config={
            "client_resources": {"num_cpus": 1},
        },
    )


if __name__ == "__main__":
    main()
