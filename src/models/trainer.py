"""
trainer.py

Trains the fraud-classification model on combined TF-IDF + structured
features, and persists all training artifacts (model, vectorizer,
feature engineer, metadata) to disk via joblib.
"""

from dataclasses import dataclass, field

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TrainingArtifacts:
    """Container for everything produced by a training run."""

    model: object
    X_train: sp.csr_matrix
    X_test: sp.csr_matrix
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list = field(default_factory=list)


class ModelTrainer:
    """Builds, trains, and persists the fraud-detection classifier."""

    def __init__(self, model_type: str = Config.MODEL_TYPE):
        self.model_type = model_type
        self.model = self._build_model()

    def _build_model(self):
        """Instantiate the configured classifier with sane defaults for imbalance."""
        if self.model_type == "logistic_regression":
            return LogisticRegression(
                max_iter=1000,
                class_weight=Config.CLASS_WEIGHT,
                random_state=Config.RANDOM_STATE,
            )

        # Default: RandomForest — robust to mixed sparse feature spaces
        # and provides feature_importances_ for explainability fallback.
        return RandomForestClassifier(
            n_estimators=Config.N_ESTIMATORS,
            max_depth=Config.MAX_DEPTH,
            class_weight=Config.CLASS_WEIGHT,
            random_state=Config.RANDOM_STATE,
            n_jobs=-1,
        )

    def train(self, X: sp.csr_matrix, y: np.ndarray, feature_names: list = None) -> TrainingArtifacts:
        """
        Split data and fit the model.

        Args:
            X: combined (TF-IDF + structured) feature matrix.
            y: binary fraud labels.
            feature_names: ordered names of columns in X (for explainability).

        Returns:
            TrainingArtifacts with the fitted model and the train/test split
            (the test split is reused by ModelEvaluator).
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=Config.TEST_SIZE,
            random_state=Config.RANDOM_STATE,
            stratify=y,
        )

        logger.info("Training %s on %d samples (%d features)...",
                    self.model_type, X_train.shape[0], X_train.shape[1])
        self.model.fit(X_train, y_train)
        logger.info("Training complete.")

        return TrainingArtifacts(
            model=self.model,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            feature_names=feature_names or [],
        )

    def save(self, vectorizer, feature_engineer, metadata: dict) -> None:
        """
        Persist the trained model plus every artifact needed to reproduce
        its exact feature space at inference time.

        Args:
            vectorizer: fitted `TextVectorizer` instance.
            feature_engineer: fitted `FeatureEngineer` instance.
            metadata: evaluation metrics / training info to store alongside
                      the model (used by the dashboard's "model info" panel).
        """
        Config.ensure_directories()
        joblib.dump(self.model, Config.MODEL_PATH)
        joblib.dump(vectorizer, Config.VECTORIZER_PATH)
        joblib.dump(feature_engineer, Config.FEATURE_ENGINEER_PATH)
        joblib.dump(metadata, Config.METADATA_PATH)
        logger.info("Model artifacts saved to %s", Config.MODELS_DIR)
