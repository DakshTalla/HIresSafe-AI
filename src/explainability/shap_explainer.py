"""
shap_explainer.py

Provides per-prediction explainability using SHAP, so a user (or
recruiter) can see *why* a given job posting was flagged as
potentially fraudulent, not just the raw probability.
"""

import numpy as np
import shap

from src.utils.logger import get_logger

logger = get_logger(__name__)


class SHAPExplainer:
    """Wraps a SHAP TreeExplainer around the trained fraud classifier."""

    def __init__(self, model):
        """
        Args:
            model: a fitted tree-based classifier (e.g. RandomForestClassifier).
        """
        self.model = model
        self._explainer = shap.TreeExplainer(model)

    def explain_instance(self, X_instance, feature_names: list, top_n: int = 10) -> list:
        """
        Explain a single prediction.

        Args:
            X_instance: a single-row feature matrix (sparse or dense),
                matching the model's training feature space.
            feature_names: names corresponding to X_instance's columns.
            top_n: number of top contributing features to return.

        Returns:
            list of dicts: [{"feature": str, "impact": float, "direction": str}, ...]
            sorted by absolute impact, descending. `direction` indicates
            whether the feature pushed the prediction toward "Fraudulent"
            or "Legitimate".
        """
        if hasattr(X_instance, "toarray"):
            X_dense = X_instance.toarray()
        else:
            X_dense = np.asarray(X_instance)

        shap_values = self._explainer.shap_values(X_dense)

        # Binary classifiers: shap_values may be a list [class_0, class_1]
        # or a single array depending on the SHAP/sklearn version.
        if isinstance(shap_values, list):
            values = shap_values[1][0]
        elif shap_values.ndim == 3:
            values = shap_values[0, :, 1]
        else:
            values = shap_values[0]

        order = np.argsort(np.abs(values))[::-1][:top_n]

        explanation = []
        for idx in order:
            if idx >= len(feature_names):
                continue
            impact = float(values[idx])
            explanation.append({
                "feature": feature_names[idx],
                "impact": round(impact, 4),
                "direction": "Fraudulent" if impact > 0 else "Legitimate",
            })
        return explanation
