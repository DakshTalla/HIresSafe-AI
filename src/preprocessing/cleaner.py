"""
cleaner.py

Cleans the raw job-postings dataset: handles missing values, strips
HTML/noise from free-text fields, and builds the single merged text
corpus that downstream TF-IDF vectorization consumes.
"""

import re

import pandas as pd

from src.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


class DataCleaner:
    """Cleans and normalizes the raw dataset prior to feature engineering."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy()

    def clean(self) -> pd.DataFrame:
        """
        Run the full cleaning pipeline.

        Returns:
            pd.DataFrame: cleaned dataset with an added `text` column
            (merged, normalized free text ready for vectorization).
        """
        self._fill_missing_text_columns()
        self._fill_missing_categorical_columns()
        self._build_merged_text_column()
        self._drop_duplicate_ids()

        logger.info("Cleaning complete: %d rows remain.", len(self.df))
        return self.df

    def _fill_missing_text_columns(self) -> None:
        """Replace NaNs in free-text columns with empty strings."""
        for column in Config.TEXT_COLUMNS:
            if column in self.df.columns:
                self.df[column] = self.df[column].fillna("")

    def _fill_missing_categorical_columns(self) -> None:
        """Replace NaNs in categorical columns with an explicit 'Unknown' label."""
        for column in Config.CATEGORICAL_COLUMNS:
            if column in self.df.columns:
                self.df[column] = self.df[column].fillna("Unknown")

    def _build_merged_text_column(self) -> None:
        """
        Concatenate all free-text fields into a single normalized `text`
        column: this is what the TF-IDF vectorizer will operate on.
        """
        available_cols = [c for c in Config.TEXT_COLUMNS if c in self.df.columns]
        merged = self.df[available_cols].agg(" ".join, axis=1)
        self.df["text"] = merged.map(self._normalize_text)

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Lowercase, strip HTML tags, remove non-alphabetic noise."""
        text = _HTML_TAG_RE.sub(" ", text)
        text = text.lower()
        text = _NON_ALPHA_RE.sub(" ", text)
        text = _MULTI_SPACE_RE.sub(" ", text).strip()
        return text

    def _drop_duplicate_ids(self) -> None:
        """Drop duplicate job postings by ID, keeping the first occurrence."""
        if Config.ID_COLUMN in self.df.columns:
            before = len(self.df)
            self.df = self.df.drop_duplicates(subset=[Config.ID_COLUMN], keep="first")
            dropped = before - len(self.df)
            if dropped:
                logger.info("Dropped %d duplicate rows by '%s'.", dropped, Config.ID_COLUMN)
