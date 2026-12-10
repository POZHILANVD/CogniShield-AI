import json
import tempfile
import unittest
from pathlib import Path

from flwr.client.mod import LocalDpMod, secaggplus_mod
from flwr.server.workflow import DefaultWorkflow, SecAggPlusWorkflow
import numpy as np
import torch

from federated_secure.client_app import (
    build_local_dp_mod,
    create_client_app,
)
from federated_secure.config import SecureRunnerConfig, validate_transport_address
from federated_secure.network import FlowerTransportSecurity
from federated_secure.privacy import allocate_round_budget
from federated_secure.server_app import (
    _write_privacy_report,
    _write_secure_evaluation_report,
    create_secagg_workflow,
)
from core.config import IDSNet


class PrivacyBudgetTests(unittest.TestCase):
    def test_round_allocations_compose_to_the_configured_totals(self):
        budget = allocate_round_budget(1.0, 1e-5, 5)

        self.assertAlmostEqual(budget.epsilon, 0.2)
        self.assertAlmostEqual(budget.delta, 2e-6)
        self.assertLessEqual(5 * budget.epsilon, 1.0)
        self.assertLessEqual(5 * budget.delta, 1e-5)

    def test_rejects_unaccounted_epsilon_for_gaussian_calibration(self):
        with self.assertRaisesRegex(ValueError, "less than 1"):
            allocate_round_budget(2.0, 1e-5, 1)


class SecureRunnerConfigTests(unittest.TestCase):
    def test_rejects_too_few_clients_and_invalid_round_budget(self):
        with self.assertRaisesRegex(ValueError, "at least three"):
            SecureRunnerConfig(num_clients=2)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            SecureRunnerConfig(num_rounds=0)
        with self.assertRaisesRegex(ValueError, "must be an integer"):
            SecureRunnerConfig.from_mapping({"num_clients": True})
        with self.assertRaisesRegex(ValueError, "at least two"):
            SecureRunnerConfig(batch_size=1)

    def test_remote_network_requires_tls_and_authenticated_supernodes(self):
        with self.assertRaisesRegex(ValueError, "Non-loopback"):
            validate_transport_address("192.0.2.10:8080")

        with tempfile.TemporaryDirectory() as directory:
            files = []
            for name in ("ca.pem", "server.pem", "server-key.pem", "node-key.pem"):
                path = Path(directory) / name
                path.write_text("test credential", encoding="utf-8")
                files.append(path)
            security = FlowerTransportSecurity(
                server_ca_certificate=files[0],
                server_certificate=files[1],
                server_private_key=files[2],
                supernode_private_key=files[3],
                superlink_auth_enabled=True,
            )
            self.assertEqual(
                validate_transport_address("192.0.2.10:8080", security),
                "192.0.2.10:8080",
            )
            config = SecureRunnerConfig(
                server_address="192.0.2.10:8080",
                transport_security=security,
            )
            self.assertEqual(config.server_address, "192.0.2.10:8080")


class SecureAggregationWiringTests(unittest.TestCase):
    def test_server_uses_flower_secagg_plus_per_round_workflow(self):
        config = SecureRunnerConfig()
        workflow = create_secagg_workflow(config)

        self.assertIsInstance(workflow, DefaultWorkflow)
        self.assertIsInstance(workflow.fit_workflow, SecAggPlusWorkflow)

    def test_client_protocol_mod_wraps_local_dp_mod(self):
        client_app = create_client_app()

        self.assertIs(client_app._mods[0], secaggplus_mod)
        self.assertEqual(client_app._mods[1].__name__, "local_dp_mod")

        config = SecureRunnerConfig(num_rounds=5)
        local_dp = build_local_dp_mod(config)
        self.assertIsInstance(local_dp, LocalDpMod)
        self.assertEqual(local_dp.clipping_norm, config.clipping_norm)
        self.assertEqual(local_dp.sensitivity, 2.0 * config.clipping_norm)
        self.assertAlmostEqual(local_dp.epsilon, 0.2)
        self.assertAlmostEqual(local_dp.delta, 2e-6)

    def test_privacy_report_documents_composed_budget_and_l2_sensitivity(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = SecureRunnerConfig(
                result_dir=Path(temp_dir),
                total_epsilon=1.0,
                total_delta=1e-5,
                num_rounds=2,
            )
            path = _write_privacy_report(config, completed_rounds=2, parameter_count=123)
            report = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(report["secure_aggregate_rounds_completed"], 2)
        self.assertEqual(
            report["composed_budget_for_completed_rounds"],
            {"epsilon": 1.0, "delta": 1e-5},
        )
        self.assertEqual(
            report["update_clipping"]["replacement_adjacency_sensitivity"], 2.0
        )
        self.assertEqual(report["update_clipping"]["floating_parameter_count"], 123)

    def test_secure_model_evaluation_writes_internal_holdout_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            result_dir = root / "results"
            data_dir.mkdir()
            np.save(data_dir / "X_test.npy", np.zeros((4, 2), dtype=np.float32))
            np.save(data_dir / "y_test.npy", np.array([0, 0, 1, 1], dtype=np.int64))
            config = SecureRunnerConfig(
                data_dir=data_dir, result_dir=result_dir, num_rounds=2
            )
            model = IDSNet(inp=2, out=2)
            report_path = _write_secure_evaluation_report(
                config, model, ["BENIGN", "ATTACK"], completed_rounds=2
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(report["rows_evaluated"], 4)
        self.assertEqual(report["rounds_completed"], 2)
        self.assertIn("exploratory", report["evaluation_type"])
        self.assertEqual(set(report["per_class"]), {"BENIGN", "ATTACK", "accuracy", "macro avg", "weighted avg"})


if __name__ == "__main__":
    unittest.main()
