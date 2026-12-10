"""Real-time Explainable AI (XAI) Engine providing SHAP-style & LIME per-flow attributions."""

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from lime.lime_tabular import LimeTabularExplainer


class RealTimeXAIEngine:
    """Computes fast per-prediction SHAP (Integrated Gradients / Gradient×Input) and LIME explanations."""

    def __init__(self, model: nn.Module, feature_names: List[str], class_names: List[str], background_X: np.ndarray | None = None):
        self.model = model
        self.model.eval()
        self.feature_names = feature_names
        self.class_names = class_names
        if background_X is None or len(background_X) < 20:
            rng = np.random.default_rng(42)
            background_X = rng.normal(0.0, 0.5, size=(60, len(feature_names)))
        self.background = background_X[:100].astype(np.float32)

        self.lime_explainer = LimeTabularExplainer(
            training_data=self.background,
            feature_names=self.feature_names,
            class_names=self.class_names,
            mode="classification",
            discretize_continuous=True,
            random_state=42,
        )

    def _predict_proba(self, x_np: np.ndarray) -> np.ndarray:
        x_t = torch.tensor(x_np, dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(x_t)
            return torch.softmax(logits, dim=-1).numpy()

    def explain_integrated_gradients(self, x_scaled: np.ndarray, top_k: int = 8) -> List[Dict]:
        """Compute Integrated Gradients feature attributions for the predicted class."""
        x_t = torch.tensor(x_scaled.reshape(1, -1), dtype=torch.float32)
        baseline = torch.tensor(np.mean(self.background, axis=0, keepdims=True), dtype=torch.float32)

        with torch.no_grad():
            logits = self.model(x_t)
            probs = torch.softmax(logits, dim=-1)
            target_cls = int(probs.argmax(dim=-1).item())

        steps = 12
        alphas = torch.linspace(0.0, 1.0, steps).view(-1, 1)
        interp = baseline + alphas * (x_t - baseline)
        interp.requires_grad_(True)

        out = self.model(interp)[:, target_cls].sum()
        self.model.zero_grad()
        out.backward()

        avg_grads = interp.grad.mean(dim=0, keepdim=True)
        ig_attributions = ((x_t - baseline) * avg_grads).squeeze(0).detach().numpy()

        top_idx = np.argsort(np.abs(ig_attributions))[::-1][:top_k]
        results = []
        for idx in top_idx:
            val = float(ig_attributions[idx])
            results.append(
                {
                    "feature": self.feature_names[idx] if idx < len(self.feature_names) else f"Feature_{idx}",
                    "feature_attribution": round(val, 5),
                    "abs_importance": round(abs(val), 5),
                    "scaled_value": round(float(x_scaled[idx]), 4),
                    "direction": (
                        "Supports predicted class"
                        if val >= 0
                        else "Opposes predicted class"
                    ),
                }
            )
        return results

    def explain_lime(self, x_scaled: np.ndarray, top_k: int = 6) -> List[Dict]:
        """Compute LIME local surrogate feature rules for a single scaled sample."""
        probs = self._predict_proba(x_scaled.reshape(1, -1))[0]
        target_cls = int(np.argmax(probs))
        exp = self.lime_explainer.explain_instance(
            data_row=x_scaled.astype(np.float64),
            predict_fn=self._predict_proba,
            labels=(target_cls,),
            num_features=top_k,
            num_samples=250,
        )
        items = exp.as_list(label=target_cls)
        return [
            {
                "rule": rule,
                "lime_weight": round(float(weight), 5),
                "direction": "Positive Contributor" if weight >= 0 else "Negative Contributor",
            }
            for rule, weight in items
        ]

