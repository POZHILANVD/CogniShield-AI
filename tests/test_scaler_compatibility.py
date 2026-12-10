import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.preprocessing import StandardScaler

from core.config import load_scaler


class ScalerCompatibilityTests(unittest.TestCase):
    def test_load_scaler_preserves_fitted_transform_without_refitting(self):
        samples = np.array([[1.0, 10.0], [3.0, 30.0], [5.0, 50.0]])
        saved_scaler = StandardScaler().fit(samples)
        expected = saved_scaler.transform(samples)

        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            (data_dir / "feature_cols.pkl").write_bytes(pickle.dumps(["a", "b"]))
            (data_dir / "scaler.pkl").write_bytes(pickle.dumps(saved_scaler))
            with patch("core.config.DATA_DIR", str(data_dir)):
                loaded_scaler = load_scaler()

        self.assertIsInstance(loaded_scaler, StandardScaler)
        np.testing.assert_allclose(loaded_scaler.transform(samples), expected)
        np.testing.assert_allclose(loaded_scaler.mean_, saved_scaler.mean_)


if __name__ == "__main__":
    unittest.main(verbosity=2)
