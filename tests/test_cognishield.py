"""Automated end-to-end verification tests for CogniShield AI."""

import os
import sys
import unittest

import numpy as np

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
    predict_builtin_sample,
    rl_recommend,
    run_all_algorithms,
    simulate_fl_round,
)
from federated.flower_coordinator import MultiAgentFLCoordinator
from models.dqn_response import DQNResponseEngine
from models.gnn_propagation import GNNPropagationEngine
from models.isolation_forest_ids import IsolationForestEngine
from models.transformer_ids import TransformerIDSEngine


class TestCogniShieldAI(unittest.TestCase):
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
        self.assertEqual(health()["status"], "online")
        self.assertIn("models_active", get_overview())
        sample = predict_builtin_sample()
        self.assertGreater(sample["total_rows_analyzed"], 0)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)

