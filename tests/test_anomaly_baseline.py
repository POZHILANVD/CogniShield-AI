import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.anomaly_baseline import load_benign_training_rows
from evaluate_zero_day import evaluate_benign_only_detector


class AnomalyBaselineTests(unittest.TestCase):
    def test_baseline_loader_excludes_non_benign_shard_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            client_dir = Path(temp_dir) / "client_0"
            client_dir.mkdir()
            np.save(
                client_dir / "X_train.npy",
                np.array([[1, 1], [9, 9], [2, 2]], dtype=np.float32),
            )
            np.save(client_dir / "y_train.npy", np.array([0, 1, 0]))

            rows = load_benign_training_rows(
                Path(temp_dir),
                benign_index=0,
                feature_count=2,
            )

        np.testing.assert_array_equal(rows, [[1, 1], [2, 2]])

    def test_baseline_loader_returns_none_without_client_shards(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            rows = load_benign_training_rows(
                Path(temp_dir),
                benign_index=0,
                feature_count=2,
            )

        self.assertIsNone(rows)

    def test_baseline_loader_rejects_incomplete_shard(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            (Path(temp_dir) / "client_0").mkdir()

            with self.assertRaises(FileNotFoundError):
                load_benign_training_rows(
                    Path(temp_dir),
                    benign_index=0,
                    feature_count=2,
                )

    def test_detector_report_confirms_attack_free_calibration(self):
        rng = np.random.default_rng(42)
        benign_train = rng.normal(0.0, 0.1, size=(100, 2)).astype(np.float32)
        X_test = np.array(
            [[0.0, 0.0], [0.1, -0.1], [8.0, 8.0], [-9.0, 9.0]],
            dtype=np.float32,
        )
        report = evaluate_benign_only_detector(
            benign_train,
            X_test,
            np.array([0, 0, 1, 2]),
            ["BENIGN", "DDoS", "PortScan"],
        )

        self.assertEqual(report["attack_rows_used_for_detector_training"], 0)
        self.assertEqual(report["test_rows"], 4)
        self.assertIn("attack_recall", report["metrics"])
        self.assertEqual(report["per_attack_class"]["PortScan"]["support"], 1)


if __name__ == "__main__":
    unittest.main()
