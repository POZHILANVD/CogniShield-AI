"""Isolation Forest unsupervised anomaly detector for zero-day outlier detection."""

from typing import Dict, List

import numpy as np
from sklearn.ensemble import IsolationForest


class IsolationForestEngine:
    """Scikit-learn Isolation Forest calibrated on normal network baselines."""

    def __init__(self, contamination: float = 0.08, random_state: int = 42):
        self.model = IsolationForest(
            n_estimators=120,
            contamination=contamination,
            max_samples="auto",
            random_state=random_state,
            n_jobs=1,
        )
        self.is_fitted = False
        self._min_score = -0.25
        self._max_score = 0.25

    def fit_baseline(self, X_normal: np.ndarray) -> Dict:
        """Fit Isolation Forest on benign traffic or synthetic standard-normal baseline."""
        if X_normal is None or len(X_normal) < 10:
            rng = np.random.default_rng(42)
            X_normal = rng.normal(0.0, 0.35, size=(300, 78))

        self.model.fit(X_normal)
        raw_scores = self.model.decision_function(X_normal)
        self._min_score = float(np.percentile(raw_scores, 1))
        self._max_score = float(np.percentile(raw_scores, 99))
        self.is_fitted = True
        return {
            "status": "fitted",
            "baseline_samples": int(len(X_normal)),
            "decision_range": [round(self._min_score, 4), round(self._max_score, 4)],
        }

    def score_batch(self, X_scaled: np.ndarray) -> List[Dict]:
        """Return anomaly flag and normalized anomaly score [0, 1] for each sample."""
        if not self.is_fitted:
            self.fit_baseline(None)

        preds = self.model.predict(X_scaled)  # -1 = anomaly, 1 = normal
        raw = self.model.decision_function(X_scaled)
        span = max(1e-5, self._max_score - self._min_score)

        results = []
        for p, r in zip(preds, raw):
            # Lower raw score => higher anomaly probability
            norm_anom = float(np.clip((self._max_score - r) / span, 0.0, 1.0))
            results.append(
                {
                    "iforest_is_anomaly": bool(p == -1),
                    "iforest_anomaly_score": round(norm_anom, 4),
                    "iforest_raw_score": round(float(r), 4),
                }
            )
        return results

