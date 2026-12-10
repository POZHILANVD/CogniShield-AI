import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_capture_holdout import (
    _add_to_reservoir,
    _aggregate_fold_reports,
    _binary_metrics,
    evaluate_capture_holdout,
)


class CaptureHoldoutTests(unittest.TestCase):
    def test_binary_metrics_report_false_positives_and_attack_recall(self):
        metrics = _binary_metrics(
            np.array([0, 0, 1, 1], dtype=np.int8),
            np.array([0, 1, 0, 1], dtype=np.int8),
        )

        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["false_positive_rate"], 0.5)
        self.assertEqual(metrics["attack_recall"], 0.5)

    def test_reservoir_is_bounded_and_reproducible(self):
        values = np.arange(60, dtype=np.float32).reshape(30, 2)

        first = _add_to_reservoir(
            np.empty((0, 2), dtype=np.float32),
            np.empty(0, dtype=np.float64),
            values,
            7,
            np.random.default_rng(42),
        )
        second = _add_to_reservoir(
            np.empty((0, 2), dtype=np.float32),
            np.empty(0, dtype=np.float64),
            values,
            7,
            np.random.default_rng(42),
        )

        self.assertEqual(len(first[0]), 7)
        np.testing.assert_array_equal(first[0], second[0])

    def test_fold_aggregation_reports_pooled_and_macro_attack_recall(self):
        summary = _aggregate_fold_reports(
            [
                {
                    "metrics": {"confusion_matrix": [[8, 2], [3, 7]]},
                    "per_class": {
                        "BENIGN": {"recall": None},
                        "DDoS": {"recall": 0.7},
                    },
                    "rows_evaluated": 20,
                    "rows_skipped_invalid_features": 1,
                },
                {
                    "metrics": {"confusion_matrix": [[4, 1], [1, 4]]},
                    "per_class": {
                        "BENIGN": {"recall": None},
                        "PortScan": {"recall": 0.8},
                    },
                    "rows_evaluated": 10,
                    "rows_skipped_invalid_features": 2,
                },
            ]
        )

        self.assertEqual(summary["rows_evaluated"], 30)
        self.assertEqual(summary["rows_skipped_invalid_features"], 3)
        self.assertEqual(summary["metrics"]["confusion_matrix"], [[12, 3], [4, 11]])
        self.assertEqual(summary["metrics"]["macro_attack_class_recall"], 0.75)

    def test_holdout_file_is_excluded_from_benign_baseline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            pd.DataFrame(
                {
                    "Flow Bytes/s": np.linspace(0.0, 1.0, 30),
                    "Label": ["BENIGN"] * 28 + ["DDoS"] * 2,
                }
            ).to_csv(data_dir / "training.csv", index=False)
            pd.DataFrame(
                {
                    "Flow Bytes/s": [0.2, 0.4, 100.0],
                    "Label": ["BENIGN", "BENIGN", "PortScan"],
                }
            ).to_csv(data_dir / "heldout.csv", index=False)
            pd.DataFrame(
                {
                    "Flow Bytes/s": np.linspace(0.1, 0.9, 25),
                    "Label": ["BENIGN"] * 25,
                }
            ).to_csv(data_dir / "calibration.csv", index=False)

            report = evaluate_capture_holdout(
                raw_dir=data_dir,
                feature_cols=["Flow Bytes/s"],
                aliases={},
                batch_size=10,
                max_benign_rows_per_capture=20,
                contamination=0.1,
                holdout_file="heldout.csv",
                calibration_file="calibration.csv",
                target_false_positive_rate=0.05,
            )

        result = report["holdout_reports"][0]
        self.assertEqual(result["holdout_capture"], "heldout.csv")
        self.assertEqual(result["training_captures"], ["training.csv"])
        self.assertEqual(
            result["threshold_calibration"]["capture"],
            "calibration.csv",
        )
        self.assertEqual(
            result["threshold_calibration"]["target_false_positive_rate"],
            0.05,
        )
        self.assertEqual(result["attack_rows_used_for_detector_training"], 0)
        self.assertEqual(result["attack_rows_in_holdout"], 1)
        self.assertEqual(result["per_class"]["PortScan"]["support"], 1)

    def test_threshold_calibration_requires_a_benign_only_capture(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            pd.DataFrame(
                {
                    "Flow Bytes/s": [0.0, 1.0] * 10,
                    "Label": ["BENIGN"] * 20,
                }
            ).to_csv(data_dir / "training.csv", index=False)
            pd.DataFrame(
                {
                    "Flow Bytes/s": [0.0, 1.0, 100.0],
                    "Label": ["BENIGN", "BENIGN", "DDoS"],
                }
            ).to_csv(data_dir / "calibration.csv", index=False)
            pd.DataFrame(
                {
                    "Flow Bytes/s": [0.1, 0.2, 100.0],
                    "Label": ["BENIGN", "BENIGN", "PortScan"],
                }
            ).to_csv(data_dir / "heldout.csv", index=False)

            with self.assertRaisesRegex(ValueError, "only BENIGN labels"):
                evaluate_capture_holdout(
                    raw_dir=data_dir,
                    feature_cols=["Flow Bytes/s"],
                    aliases={},
                    batch_size=10,
                    max_benign_rows_per_capture=20,
                    holdout_file="heldout.csv",
                    calibration_file="calibration.csv",
                    target_false_positive_rate=0.05,
                )


if __name__ == "__main__":
    unittest.main()
