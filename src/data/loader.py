"""
loader.py

Responsible solely for reading the raw dataset off disk and reporting
basic dataset information. Validation of *content* (schema, required
columns, target distribution sanity) is delegated to
`src.preprocessing.validator.DataValidator` to keep responsibilities
separated (single-responsibility principle).
"""

from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataLoader:
    """Loads the raw job-postings dataset from a CSV file on disk."""

    def __init__(self, file_path: str | Path):
        """
        Args:
            file_path: path to the raw CSV dataset.
        """
        self.file_path = Path(file_path)

    def load_data(self) -> pd.DataFrame:
        """
        Read the CSV dataset into a DataFrame.

        Raises:
            FileNotFoundError: if `file_path` does not exist.

        Returns:
            pd.DataFrame: the raw, unmodified dataset.
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.file_path}")

        df = pd.read_csv(self.file_path)
        logger.info("Dataset loaded successfully: %s (%d rows, %d cols)",
                    self.file_path.name, df.shape[0], df.shape[1])
        return df

    @staticmethod
    def dataset_info(df: pd.DataFrame) -> dict:
        """
        Summarize a dataset's shape, columns, missing values, and target
        distribution. Returns a dict so callers (CLI, Streamlit, tests)
        can render it however they like instead of relying on print().

        Args:
            df: dataset to summarize.

        Returns:
            dict with keys: rows, columns, column_names, missing_values,
            target_distribution.
        """
        info = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "missing_values": df.isnull().sum().to_dict(),
            "target_distribution": (
                df["fraudulent"].value_counts().to_dict()
                if "fraudulent" in df.columns
                else {}
            ),
        }
        return info
