import unittest

import numpy as np
import torch

from models.xai_engine import RealTimeXAIEngine


class XAIEngineTests(unittest.TestCase):
    def test_integrated_gradients_direction_is_relative_to_predicted_class(self):
        model = torch.nn.Linear(2, 2)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[-1.0, 0.0], [0.0, 0.0]]))
            model.bias.copy_(torch.tensor([2.0, 0.0]))

        engine = RealTimeXAIEngine(
            model=model,
            feature_names=["signal", "unused"],
            class_names=["BENIGN", "ATTACK"],
            background_X=np.zeros((20, 2), dtype=np.float32),
        )
        attribution = engine.explain_integrated_gradients(
            np.array([1.0, 0.0], dtype=np.float32),
            top_k=1,
        )[0]

        self.assertEqual(attribution["feature"], "signal")
        self.assertLess(attribution["feature_attribution"], 0)
        self.assertEqual(attribution["direction"], "Opposes predicted class")


if __name__ == "__main__":
    unittest.main()
