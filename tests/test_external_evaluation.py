import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate_external import (
    _metrics_from_confusion,
    binary_truth_labels,
    evaluate_external_dataset,
    resolve_feature_positions,
)


class IdentityScaler:
    def transform(self, values):
        return values


class BinaryFeatureModel(torch.nn.Module):
    def forward(self, values):
        signal = values[:, 0]
        return torch.stack((1.0 - signal, signal), dim=1)


class ExternalEvaluationTests(unittest.TestCase):
    def test_feature_alias_mapping_and_missing_feature_guard(self):
        positions = resolve_feature_positions(
            ["Label", "Dst Port", "Flow Duration"],
            ["Destination Port", "Flow Duration"],
            {"Destination Port": ["Dst Port"]},
        )
        self.assertEqual(positions, [1, 2])
        with self.assertRaisesRegex(ValueError, "missing model features"):
            resolve_feature_positions(
                ["Label"], ["Flow Duration"], {}
            )

    def test_cicids2018_aliases_cover_abbreviated_and_duplicate_headers(self):
        aliases_path = (
            Path(__file__).parents[1]
            / "evaluation"
            / "cicids2018_feature_map.json"
        )
        aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
        positions = resolve_feature_positions(
            [
                "Flow Byts/s",
                "Fwd Header Len",
                "FIN Flag Cnt",
                "Subflow Fwd Pkts",
            ],
            [
                "Flow Bytes/s",
                "Fwd Header Length",
                "Fwd Header Length_duplicated_0",
                "FIN Flag Count",
                "Subflow Fwd Packets",
            ],
            aliases,
        )
        self.assertEqual(positions, [0, 1, 1, 2, 3])

    def test_external_dataset_reports_binary_metrics_and_skipped_invalid_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_file = Path(temp_dir) / "external.csv"
            pd.DataFrame(
                {
                    "Dst Port": [0.0, 1.0, 0.0],
                    "Flow Duration": [3.0, 4.0, 5.0],
                    "Label": ["BENIGN", "DDoS attacks-LOIC-HTTP", "BENIGN"],
                }
            ).to_csv(data_file, index=False)
            frame = pd.read_csv(data_file)
            frame.loc[2, "Dst Port"] = float("inf")
            frame.to_csv(data_file, index=False)

            report = evaluate_external_dataset(
                dataset_path=data_file,
                model=BinaryFeatureModel(),
                scaler=IdentityScaler(),
                model_features=["Destination Port", "Flow Duration"],
                class_names=["BENIGN", "Bot"],
                aliases={"Destination Port": ["Dst Port"]},
                label_map={"benign": "BENIGN"},
                label_column="Label",
                batch_size=2,
            )

        self.assertEqual(report["metrics"]["rows_evaluated"], 2)
        self.assertEqual(report["rows_skipped_invalid_label_or_feature"], 1)
        self.assertEqual(report["metrics"]["confusion_matrix"], [[1, 0], [0, 1]])
        self.assertEqual(
            report["original_label_counts"],
            {"BENIGN": 1, "DDoS attacks-LOIC-HTTP": 1},
        )
        self.assertIn("no model, scaler, or threshold was refit", report["interpretation"])

    def test_binary_label_mapping_and_metrics(self):
        truth, valid = binary_truth_labels(
            pd.Series([" BENIGN ", "Bot", None, ""]),
            {"benign": "BENIGN", "normal": "BENIGN"},
        )
        self.assertEqual(truth.tolist(), [0, 1, 0, 0])
        self.assertEqual(valid.tolist(), [True, True, False, False])

        metrics = _metrics_from_confusion(
            np.array([[8, 2], [1, 9]], dtype=int)
        )
        self.assertEqual(metrics["rows_evaluated"], 20)
        self.assertEqual(metrics["confusion_matrix"], [[8, 2], [1, 9]])


if __name__ == "__main__":
    unittest.main(verbosity=2)