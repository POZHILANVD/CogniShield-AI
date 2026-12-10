import csv
import tempfile
import unittest
from pathlib import Path

from live_capture import (
    _iter_csv_rows,
    _prepare_feature_vector,
    _validate_api_url,
)


class TelemetryAgentTests(unittest.TestCase):
    def test_remote_http_is_rejected_but_local_development_http_is_allowed(self):
        self.assertEqual(
            _validate_api_url("http://127.0.0.1:8000"),
            "http://127.0.0.1:8000",
        )
        self.assertEqual(
            _validate_api_url("https://sensor.example"),
            "https://sensor.example",
        )
        with self.assertRaisesRegex(ValueError, "require HTTPS"):
            _validate_api_url("http://sensor.example")

    def test_flow_rows_are_read_and_features_must_be_finite(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "flows.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["Flow Duration", "Label"])
                writer.writeheader()
                writer.writerow({"Flow Duration": "12.5", "Label": "BENIGN"})
            row = next(_iter_csv_rows(path, follow=False, poll_seconds=0.1))

        self.assertEqual(
            _prepare_feature_vector(row, ["Flow Duration"], row_number=2),
            [12.5],
        )
        self.assertEqual(
            _prepare_feature_vector(
                {
                    "Fwd Header Length": "3",
                    "Fwd Header Length.1": "4",
                },
                ["Fwd Header Length", "Fwd Header Length_duplicated_0"],
                row_number=2,
                feature_aliases={
                    "Fwd Header Length_duplicated_0": ["Fwd Header Length.1"],
                },
            ),
            [3.0, 4.0],
        )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            _prepare_feature_vector(
                {"Flow Duration": "inf"}, ["Flow Duration"], row_number=3
            )
        with self.assertRaisesRegex(ValueError, "missing model features"):
            _prepare_feature_vector({}, ["Flow Duration"], row_number=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
