"""
engineering.py

Builds structured (non-text) numeric features from the cleaned
dataset: binary flags, text-length signals, and one-hot encoded
categorical variables. These are combined with TF-IDF text features
downstream in `src.models.trainer.ModelTrainer`.

The `FeatureEngineer` is fit once on training data and then reused
(via joblib) at prediction time so that new job postings are encoded
identically to how the model was trained.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from src.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Derives and encodes structured features from cleaned job postings."""

    def __init__(self):
        self._encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self._is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Fit the categorical encoder on `df` and return the full
        structured feature matrix (sparse).

        Args:
            df: cleaned dataset (must include `text`, binary, and
                categorical columns).

        Returns:
            scipy.sparse matrix of structured (non-text) features.
        """
        derived = self._derive_numeric_features(df)
        categorical = self._encoder.fit_transform(self._categorical_frame(df))
        self._is_fitted = True

        logger.info("FeatureEngineer fitted: %d categorical dims.", categorical.shape[1])
        return self._combine(derived, categorical)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Apply a previously-fitted encoder to new data (inference time).

        Raises:
            RuntimeError: if called before `fit_transform`.
        """
        if not self._is_fitted:
            raise RuntimeError("FeatureEngineer must be fitted before calling transform().")

        derived = self._derive_numeric_features(df)
        categorical = self._encoder.transform(self._categorical_frame(df))
        return self._combine(derived, categorical)

    @staticmethod
    def _categorical_frame(df: pd.DataFrame) -> pd.DataFrame:
        """Return the categorical columns, filling any that are absent."""
        frame = pd.DataFrame(index=df.index)
        for column in Config.CATEGORICAL_COLUMNS:
            frame[column] = df[column] if column in df.columns else "Unknown"
        return frame.fillna("Unknown")

    @staticmethod
    def _derive_numeric_features(df: pd.DataFrame) -> np.ndarray:
        """
        Engineer simple, interpretable numeric signals:
          - the three existing binary flags (telecommuting, has_company_logo, has_questions)
          - has_salary_range: whether a salary range was disclosed
          - title_length / description_length / requirements_length (char counts)
          - text_word_count: word count of the merged `text` corpus
        """
        n = len(df)
        features = {}

        for column in Config.BINARY_COLUMNS:
            features[column] = df[column].fillna(0).astype(int).values if column in df.columns else np.zeros(n)

        features["has_salary_range"] = (
            df["salary_range"].notna().astype(int).values if "salary_range" in df.columns else np.zeros(n)
        )
        features["title_length"] = df["title"].fillna("").str.len().values if "title" in df.columns else np.zeros(n)
        features["description_length"] = (
            df["description"].fillna("").str.len().values if "description" in df.columns else np.zeros(n)
        )
        features["requirements_length"] = (
            df["requirements"].fillna("").str.len().values if "requirements" in df.columns else np.zeros(n)
        )
        features["text_word_count"] = (
            df["text"].fillna("").str.split().str.len().values if "text" in df.columns else np.zeros(n)
        )

        return np.column_stack(list(features.values())).astype(float)

    @staticmethod
    def _combine(derived: np.ndarray, categorical) -> np.ndarray:
        """Horizontally stack dense numeric features with sparse categorical features."""
        from scipy.sparse import csr_matrix, hstack

        return hstack([csr_matrix(derived), categorical]).tocsr()

    @property
    def feature_names(self) -> list:
        """Human-readable names for every engineered feature, in order."""
        numeric_names = list(Config.BINARY_COLUMNS) + [
            "has_salary_range",
            "title_length",
            "description_length",
            "requirements_length",
            "text_word_count",
        ]
        categorical_names = list(self._encoder.get_feature_names_out(Config.CATEGORICAL_COLUMNS)) if self._is_fitted else []
        return numeric_names + categorical_names
