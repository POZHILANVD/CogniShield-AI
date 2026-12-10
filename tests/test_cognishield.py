"""Automated end-to-end verification tests for CogniShield AI."""

import asyncio
import io
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi import UploadFile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.security_algorithms import (
    analyze_attack_paths,
    run_bayesian_optimization,
    run_dynamic_programming_response,
    run_genetic_resource_optimization,
)
from api.rest_api import (
    AlgoRequest,
    RLRequest,
    explain_sample_index,
    get_graph_topology,
    get_overview,
    health,
    predict_csv,
    predict_builtin_sample,
    rl_recommend,
    run_all_algorithms,
    simulate_fl_round,
)
from federated.flower_coordinator import MultiAgentFLCoordinator
from federated.flower_utils import validate_loopback_address
from models.dqn_response import DQNResponseEngine
from models.gnn_propagation import GNNPropagationEngine
from models.isolation_forest_ids import IsolationForestEngine
from models.transformer_ids import TransformerIDSEngine
from preprocess import canonicalize_labels


class TestCogniShieldAI(unittest.TestCase):
    def test_flower_runner_restricts_network_to_loopback(self):
        self.assertEqual(
            validate_loopback_address("127.0.0.1:8080"),
            "127.0.0.1:8080",
        )
        self.assertEqual(validate_loopback_address("localhost:8080"), "localhost:8080")
        for address in ("0.0.0.0:8080", "192.0.2.10:8080", "localhost:0"):
            with self.subTest(address=address):
                with self.assertRaises(ValueError):
                    validate_loopback_address(address)

    def test_cicids_label_normalization(self):
        labels = pd.Series(
            [
                "Web Attack \ufffd Brute Force",
                "Web Attack - Sql Injection",
                "Infilteration",
            ]
        )
        self.assertEqual(
            canonicalize_labels(labels).tolist(),
            [
                "Web Attack  Brute Force",
                "Web Attack  Sql Injection",
                "Infiltration",
            ],
        )

    def test_gnn_propagation_and_dijkstra(self):
        gnn = GNNPropagationEngine()
        topo = gnn.predict_topology_risk({"internet_gw": 0.9, "dmz_web": 0.85})
        self.assertEqual(len(topo["nodes"]), 8)
        risk_map = {n["id"]: n["gnn_propagation_risk"] for n in topo["nodes"]}
        path = analyze_attack_paths("internet_gw", "db_vault", risk_map)
        self.assertEqual(path["shortest_attack_path"][0], "internet_gw")
        self.assertEqual(path["shortest_attack_path"][-1], "db_vault")
        self.assertGreater(path["total_traversal_cost"], 0.0)

    def test_transformer_and_isolation_forest(self):
        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 1.0, size=(12, 78)).astype(np.float32)
        trans = TransformerIDSEngine(input_size=78, num_classes=15)
        t_out = trans.predict_batch(X, [f"C{i}" for i in range(15)])
        self.assertEqual(len(t_out), 12)
        self.assertTrue(0.0 <= t_out[0]["temporal_anomaly_score"] <= 1.0)

        ifor = IsolationForestEngine()
        ifor.fit_baseline(X)
        i_out = ifor.score_batch(X)
        self.assertEqual(len(i_out), 12)
        self.assertTrue(0.0 <= i_out[0]["iforest_anomaly_score"] <= 1.0)

    def test_dqn_reinforcement_learning(self):
        dqn = DQNResponseEngine()
        low = dqn.recommend(0.05, 0.95, 0.05, 0.05, 0.2)
        high = dqn.recommend(0.95, 0.98, 0.90, 0.85, 0.95)
        self.assertEqual(low["recommended_action"], "PASSIVE_MONITOR")
        self.assertIn(high["recommended_action"], {"ISOLATE_ENDPOINT_HOST", "FULL_INCIDENT_LOCKDOWN"})

    def test_optimization_algorithms(self):
        ga = run_genetic_resource_optimization(budget=75)
        self.assertLessEqual(ga["total_cost_used"], 75)
        self.assertGreater(ga["total_risk_reduction_score"], 50)

        bo = run_bayesian_optimization(n_iterations=8)
        self.assertGreater(bo["best_estimated_f1"], 0.85)

        dp = run_dynamic_programming_response(max_sla_budget=35)
        self.assertLessEqual(dp["sla_cost_used"], 35)
        self.assertGreater(dp["optimal_mitigation_impact"], 60)

    def test_federated_round_simulation(self):
        fl = MultiAgentFLCoordinator(input_size=78, num_classes=15)
        res = fl.run_federated_round()
        self.assertEqual(res["round"], 1)
        self.assertEqual(res["participating_agents"], 5)
        self.assertEqual(len(res["agent_reports"]), 5)
        self.assertEqual(res["data_mode"], "synthetic_demo")
        self.assertIn("No formal", res["privacy_status"])
        self.assertNotIn("cumulative_dp_epsilon", res)

    def test_federated_round_rejects_unlabeled_client_data(self):
        fl = MultiAgentFLCoordinator(input_size=78, num_classes=15)
        X = np.zeros((30, 78), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "both be provided"):
            fl.run_federated_round(X_batch=X)

    def test_api_handlers(self):
        health_report = health()
        overview = get_overview()
        self.assertEqual(health_report["status"], "online")
        self.assertIn("models_active", overview)
        self.assertIn(
            health_report["iforest_baseline_mode"],
            {
                "benign_training_shards",
                "bundled_benign_reference",
                "synthetic_demo",
            },
        )
        self.assertEqual(
            overview["iforest_baseline_mode"],
            health_report["iforest_baseline_mode"],
        )
        sample = predict_builtin_sample()
        self.assertGreater(sample["total_rows_analyzed"], 0)
        self.assertTrue(
            all(prediction["feature_attributions"] for prediction in sample["predictions"])
        )
        self.assertIn(
            sample["predictions"][0]["prediction_mode"],
            {"research_model", "demo_only"},
        )
        topo = get_graph_topology()
        self.assertIn("shortest_attack_path", topo["attack_path_analysis"])
        xai = explain_sample_index(0)
        self.assertGreater(len(xai["feature_attributions"]), 0)
        self.assertGreater(len(xai["lime_rules"]), 0)
        algos = run_all_algorithms(AlgoRequest())
        self.assertIn("genetic_algorithm", algos)
        self.assertIn("recommended_action", rl_recommend(RLRequest()))
        self.assertEqual(simulate_fl_round()["round"], 1)

    def test_csv_predictions_include_attributions_for_each_flow(self):
        sample_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "sample_upload_test.csv",
        )
        content = pd.read_csv(sample_path, nrows=3).to_csv(index=False).encode()
        upload = UploadFile(
            filename="sample.csv",
            file=io.BytesIO(content),
        )

        with patch("api.rest_api.storage.log_attack"):
            result = asyncio.run(predict_csv(upload))

        self.assertEqual(result["total_rows_analyzed"], 3)
        self.assertTrue(
            all(prediction["feature_attributions"] for prediction in result["predictions"])
        )

    def test_large_csv_is_streamed_and_every_row_is_analyzed(self):
        sample_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "sample_upload_test.csv",
        )
        sample_row = pd.read_csv(sample_path, nrows=1)
        sample_row["unused_padding"] = "x" * 2600
        csv_lines = sample_row.to_csv(index=False, header=True).splitlines()
        row_count = 4097
        content = (
            (csv_lines[0] + "\n" + (csv_lines[1] + "\n") * row_count).encode()
        )
        self.assertGreater(len(content), 10 * 1024 * 1024)
        upload = UploadFile(
            filename="large.csv",
            file=io.BytesIO(content),
        )

        processed_rows = 0

        def fake_evaluate_batch(X_scaled, include_xai_first_n):
            nonlocal processed_rows
            records = []
            for _ in X_scaled:
                is_attack = processed_rows == row_count - 1
                records.append(
                    {
                        "sample_id": len(records) + 1,
                        "predicted_attack": "DDoS" if is_attack else "BENIGN",
                        "severity_tier": "CRITICAL" if is_attack else "SAFE",
                        "threat_risk_score": 99 if is_attack else 0,
                        "confidence": 99.0,
                        "iforest_anomaly_score": 1.0 if is_attack else 0.0,
                        "feature_attributions": [],
                    }
                )
                processed_rows += 1
            return records

        with (
            patch("api.rest_api._evaluate_batch", side_effect=fake_evaluate_batch) as evaluate,
            patch("api.rest_api.storage.log_attack"),
        ):
            result = asyncio.run(predict_csv(upload))

        self.assertEqual(result["total_rows_analyzed"], row_count)
        self.assertEqual(result["predictions_returned"], 200)
        self.assertEqual(result["attacks_detected"], 1)
        self.assertEqual(result["critical_threats"], 1)
        self.assertEqual(result["predictions"][-1]["sample_id"], 200)
        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(evaluate.call_args_list[0].kwargs["include_xai_first_n"], 200)
        self.assertEqual(evaluate.call_args_list[1].kwargs["include_xai_first_n"], 0)

    def test_csv_upload_skips_invalid_feature_rows_and_reports_count(self):
        sample_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "sample_upload_test.csv",
        )
        frame = pd.read_csv(sample_path, nrows=4)
        frame.loc[1, "Flow Bytes/s"] = np.nan
        frame.loc[2, "Flow Packets/s"] = np.inf
        upload = UploadFile(
            filename="invalid-feature-rows.csv",
            file=io.BytesIO(frame.to_csv(index=False).encode()),
        )

        with patch("api.rest_api.storage.log_attack"):
            result = asyncio.run(predict_csv(upload))

        self.assertEqual(result["total_rows_uploaded"], 4)
        self.assertEqual(result["total_rows_analyzed"], 2)
        self.assertEqual(result["rows_skipped_invalid_features"], 2)
        self.assertEqual(len(result["predictions"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

