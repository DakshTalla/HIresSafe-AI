"""
config.py

Centralized, single-source-of-truth configuration for the HireSafe AI
project. All file paths, model hyperparameters, and shared constants
live here so that no other module hard-codes a path or "magic number".

Import the `Config` class wherever paths/constants are needed:

    from src.config import Config
    df = pd.read_csv(Config.RAW_DATA_PATH)
"""

from pathlib import Path


class Config:
    """Static configuration container for the HireSafe AI project."""

    # ------------------------------------------------------------------
    # Base directories
    # ------------------------------------------------------------------
    BASE_DIR: Path = Path(__file__).resolve().parent.parent

    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

    MODELS_DIR: Path = BASE_DIR / "models"
    DATABASE_DIR: Path = BASE_DIR / "database"
    REPORTS_DIR: Path = BASE_DIR / "reports"

    # ------------------------------------------------------------------
    # File paths
    # ------------------------------------------------------------------
    RAW_DATA_PATH: Path = RAW_DATA_DIR / "fake_job_postings.csv"
    PROCESSED_DATA_PATH: Path = PROCESSED_DATA_DIR / "cleaned_job_postings.csv"

    MODEL_PATH: Path = MODELS_DIR / "fraud_model.joblib"
    VECTORIZER_PATH: Path = MODELS_DIR / "tfidf_vectorizer.joblib"
    FEATURE_ENGINEER_PATH: Path = MODELS_DIR / "feature_engineer.joblib"
    METADATA_PATH: Path = MODELS_DIR / "model_metadata.joblib"

    DATABASE_PATH: Path = DATABASE_DIR / "hiresafe.db"

    # ------------------------------------------------------------------
    # Dataset schema
    # ------------------------------------------------------------------
    TARGET_COLUMN: str = "fraudulent"
    ID_COLUMN: str = "job_id"

    # Free-text columns that are merged into a single corpus for TF-IDF.
    TEXT_COLUMNS: tuple = (
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits",
    )

    # Columns that must exist for the dataset to be considered valid.
    REQUIRED_COLUMNS: tuple = (
        "job_id",
        "title",
        "location",
        "company_profile",
        "description",
        "requirements",
        "benefits",
        "telecommuting",
        "has_company_logo",
        "has_questions",
        "employment_type",
        "required_experience",
        "required_education",
        "industry",
        "function",
        "fraudulent",
    )

    CATEGORICAL_COLUMNS: tuple = (
        "employment_type",
        "required_experience",
        "required_education",
        "industry",
        "function",
    )

    BINARY_COLUMNS: tuple = (
        "telecommuting",
        "has_company_logo",
        "has_questions",
    )

    # ------------------------------------------------------------------
    # Feature engineering / vectorization
    # ------------------------------------------------------------------
    TFIDF_MAX_FEATURES: int = 5000
    TFIDF_NGRAM_RANGE: tuple = (1, 2)
    TFIDF_MIN_DF: int = 2

    # ------------------------------------------------------------------
    # Model training
    # ------------------------------------------------------------------
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    MODEL_TYPE: str = "random_forest"  # "random_forest" | "logistic_regression"
    N_ESTIMATORS: int = 300
    MAX_DEPTH: int = 20
    CLASS_WEIGHT: str = "balanced"

    # ------------------------------------------------------------------
    # SQLite
    # ------------------------------------------------------------------
    PREDICTIONS_TABLE: str = "predictions"

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    APP_TITLE: str = "HireSafe AI — Fraudulent Job Posting Detector"
    RISK_THRESHOLD_HIGH: float = 0.70
    RISK_THRESHOLD_MEDIUM: float = 0.35

    @classmethod
    def ensure_directories(cls) -> None:
        """Create every directory this project writes to, if missing."""
        for directory in (
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.MODELS_DIR,
            cls.DATABASE_DIR,
            cls.REPORTS_DIR,
        ):
            directory.mkdir(parents=True, exist_ok=True)
