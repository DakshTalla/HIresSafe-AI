"""
pipeline.py

Orchestrates the full offline training pipeline end-to-end:
load -> validate -> clean -> engineer features -> vectorize text ->
train -> evaluate -> save artifacts.

This is the single entry point `main.py` calls, and is kept separate
from any CLI/print concerns so it can also be triggered from a
Streamlit "retrain model" button if desired.
"""

import scipy.sparse as sp

from src.config import Config
from src.data.eda import EDA
from src.data.loader import DataLoader
from src.features.engineering import FeatureEngineer
from src.features.vectorizer import TextVectorizer
from src.models.evaluator import ModelEvaluator
from src.models.trainer import ModelTrainer
from src.preprocessing.cleaner import DataCleaner
from src.preprocessing.validator import DataValidator
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TrainingPipeline:
    """Coordinates every stage of the HireSafe AI training workflow."""

    def __init__(self, raw_data_path=Config.RAW_DATA_PATH):
        self.raw_data_path = raw_data_path

    def run(self) -> dict:
        """
        Execute the full pipeline.

        Returns:
            dict: evaluation metrics for the trained model.
        """
        Config.ensure_directories()

        # 1-2. Load + validate ------------------------------------------------
        df = DataLoader(self.raw_data_path).load_data()
        DataValidator(df).validate()

        # (optional) quick EDA summary, useful for CLI/log visibility
        eda = EDA(df)
        logger.info("Fraud distribution: %s", eda.fraud_distribution().to_dict())

        # 3. Clean -------------------------------------------------------------
        cleaned_df = DataCleaner(df).clean()

        # 4-5. Feature engineering + TF-IDF vectorization ----------------------
        feature_engineer = FeatureEngineer()
        X_structured = feature_engineer.fit_transform(cleaned_df)

        vectorizer = TextVectorizer()
        X_text = vectorizer.fit_transform(cleaned_df["text"])

        X = sp.hstack([X_text, X_structured]).tocsr()
        y = cleaned_df[Config.TARGET_COLUMN].values
        feature_names = list(vectorizer.feature_names) + list(feature_engineer.feature_names)

        # 6. Train ---------------------------------------------------------------
        trainer = ModelTrainer()
        artifacts = trainer.train(X, y, feature_names=feature_names)

        # 7. Evaluate --------------------------------------------------------------
        evaluator = ModelEvaluator(artifacts.model)
        metrics = evaluator.evaluate(artifacts.X_test, artifacts.y_test)
        metrics["top_feature_importances"] = evaluator.top_feature_importances(
            artifacts.model, feature_names,
        )
        metrics["feature_names"] = feature_names
        metrics["model_type"] = trainer.model_type
        metrics["training_rows"] = int(X.shape[0])

        # 8. Save ------------------------------------------------------------------
        trainer.save(vectorizer, feature_engineer, metadata=metrics)

        logger.info("Training pipeline finished successfully.")
        return metrics
