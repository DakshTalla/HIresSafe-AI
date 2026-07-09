"""
predictor.py

The prediction engine used at inference time (Streamlit dashboard,
batch scoring, etc). Loads the persisted model + vectorizer + feature
engineer produced by `ModelTrainer.save()` and exposes a simple
`predict(job_posting)` API that mirrors the training-time feature
pipeline exactly, so predictions are consistent with training.
"""

import joblib
import pandas as pd
import scipy.sparse as sp

from src.config import Config
from src.preprocessing.cleaner import DataCleaner
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelNotFoundError(Exception):
    """Raised when prediction is attempted before a model has been trained."""


class FraudPredictor:
    """Loads trained artifacts and scores new job postings for fraud risk."""

    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.feature_engineer = None
        self.metadata = None
        self._loaded = False

    def load(self) -> "FraudPredictor":
        """
        Load model, vectorizer, feature engineer, and metadata from disk.

        Raises:
            ModelNotFoundError: if artifacts have not been trained/saved yet.
        """
        required = [Config.MODEL_PATH, Config.VECTORIZER_PATH, Config.FEATURE_ENGINEER_PATH]
        if not all(p.exists() for p in required):
            raise ModelNotFoundError(
                "Trained model artifacts not found. Run the training pipeline "
                "(python main.py) before requesting predictions."
            )

        self.model = joblib.load(Config.MODEL_PATH)
        self.vectorizer = joblib.load(Config.VECTORIZER_PATH)
        self.feature_engineer = joblib.load(Config.FEATURE_ENGINEER_PATH)
        self.metadata = joblib.load(Config.METADATA_PATH) if Config.METADATA_PATH.exists() else {}
        self._loaded = True
        logger.info("Prediction artifacts loaded successfully.")
        return self

    def predict(self, job_posting: dict) -> dict:
        """
        Score a single job posting.

        Args:
            job_posting: dict of raw fields matching the dataset schema
                (title, company_profile, description, requirements,
                benefits, telecommuting, has_company_logo, has_questions,
                employment_type, required_experience, required_education,
                industry, function, salary_range).

        Returns:
            dict: {
                "is_fraudulent": bool,
                "fraud_probability": float,
                "risk_level": "Low" | "Medium" | "High",
            }
        """
        df = pd.DataFrame([job_posting])
        return self.predict_batch(df).iloc[0].to_dict()

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score a batch of job postings.

        Args:
            df: DataFrame of raw job postings (same schema as training data,
                minus the target column).

        Returns:
            pd.DataFrame with added columns: fraud_probability,
            is_fraudulent, risk_level.
        """
        self._ensure_loaded()

        cleaned = DataCleaner(df).clean()
        X_text = self.vectorizer.transform(cleaned["text"])
        X_structured = self.feature_engineer.transform(cleaned)
        X = sp.hstack([X_text, X_structured]).tocsr()

        probabilities = self.model.predict_proba(X)[:, 1]

        result = df.copy()
        result["fraud_probability"] = probabilities.round(4)
        result["is_fraudulent"] = probabilities >= 0.5
        result["risk_level"] = [self._risk_level(p) for p in probabilities]
        return result

    def get_feature_vector(self, job_posting: dict):
        """
        Build the exact feature vector used by the model for a single
        posting, for downstream SHAP explanation.

        Returns:
            (X, feature_names) tuple.
        """
        self._ensure_loaded()
        df = pd.DataFrame([job_posting])
        cleaned = DataCleaner(df).clean()
        X_text = self.vectorizer.transform(cleaned["text"])
        X_structured = self.feature_engineer.transform(cleaned)
        X = sp.hstack([X_text, X_structured]).tocsr()
        feature_names = list(self.vectorizer.feature_names) + list(self.feature_engineer.feature_names)
        return X, feature_names

    @staticmethod
    def _risk_level(probability: float) -> str:
        """Bucket a raw probability into a human-readable risk tier."""
        if probability >= Config.RISK_THRESHOLD_HIGH:
            return "High"
        if probability >= Config.RISK_THRESHOLD_MEDIUM:
            return "Medium"
        return "Low"

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            raise ModelNotFoundError("Call .load() before requesting predictions.")
