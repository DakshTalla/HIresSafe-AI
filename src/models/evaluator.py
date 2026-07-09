"""
evaluator.py

Computes standard classification metrics for the fraud model and
formats them for both CLI logging and the Streamlit dashboard.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    """Evaluates a fitted classifier against a held-out test set."""

    def __init__(self, model):
        self.model = model

    def evaluate(self, X_test, y_test) -> dict:
        """
        Compute accuracy, precision, recall, F1, ROC-AUC, and the
        confusion matrix on the test set.

        Args:
            X_test: held-out feature matrix.
            y_test: held-out true labels.

        Returns:
            dict of metrics, ready to be persisted as model metadata or
            rendered directly in the dashboard.
        """
        y_pred = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(y_test, y_pred, zero_division=0),
        }

        logger.info(
            "Evaluation — accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f roc_auc=%.4f",
            metrics["accuracy"], metrics["precision"], metrics["recall"],
            metrics["f1_score"], metrics["roc_auc"],
        )
        return metrics

    @staticmethod
    def top_feature_importances(model, feature_names: list, top_n: int = 20) -> list:
        """
        Return the top-N most important features (model-level, not
        per-instance — per-instance explanations live in
        `src.explainability.shap_explainer`).

        Returns:
            list of (feature_name, importance) tuples, sorted descending.
        """
        if not hasattr(model, "feature_importances_"):
            return []

        importances = model.feature_importances_
        order = np.argsort(importances)[::-1][:top_n]
        return [(feature_names[i], float(importances[i])) for i in order if i < len(feature_names)]
