"""
eda.py

Exploratory Data Analysis (EDA) utilities for the HireSafe AI project.
Every method returns plain Python/pandas structures (dict, Series,
DataFrame) rather than printing directly, so the same class can power
both a CLI report (main.py) and the Streamlit dashboard (app/app.py).
"""

import pandas as pd

from src.config import Config


class EDA:
    """Computes exploratory statistics over the job-postings dataset."""

    def __init__(self, dataframe: pd.DataFrame):
        """
        Args:
            dataframe: dataset to analyze.
        """
        self.df = dataframe

    def basic_info(self) -> dict:
        """Return row/column counts and dtypes."""
        return {
            "rows": int(self.df.shape[0]),
            "columns": int(self.df.shape[1]),
            "dtypes": self.df.dtypes.astype(str).to_dict(),
        }

    def missing_values(self) -> pd.Series:
        """Return non-zero missing-value counts, sorted descending."""
        missing = self.df.isnull().sum()
        return missing[missing > 0].sort_values(ascending=False)

    def fraud_distribution(self) -> pd.Series:
        """Return counts of fraudulent (1) vs. legitimate (0) postings."""
        return self.df[Config.TARGET_COLUMN].value_counts()

    def descriptive_statistics(self) -> pd.DataFrame:
        """Return `describe(include="all")` for the full dataset."""
        return self.df.describe(include="all")

    def fraud_rate_by_category(self, column: str) -> pd.DataFrame:
        """
        Compute the fraud rate (%) for each category of a given column.
        Useful for dashboard charts such as "fraud rate by industry".

        Args:
            column: a categorical column present in the dataset.

        Returns:
            pd.DataFrame with columns [column, total, fraud_count, fraud_rate].
        """
        if column not in self.df.columns:
            raise ValueError(f"Column '{column}' not found in dataset")

        grouped = (
            self.df.groupby(column)[Config.TARGET_COLUMN]
            .agg(total="count", fraud_count="sum")
            .reset_index()
        )
        grouped["fraud_rate"] = (grouped["fraud_count"] / grouped["total"] * 100).round(2)
        return grouped.sort_values("fraud_rate", ascending=False)

    def text_length_summary(self) -> pd.DataFrame:
        """
        Compare average description length between fraudulent and
        legitimate postings — a commonly predictive signal.
        """
        df = self.df.copy()
        df["description_length"] = df["description"].fillna("").str.len()
        return (
            df.groupby(Config.TARGET_COLUMN)["description_length"]
            .agg(["mean", "median", "min", "max"])
            .round(1)
        )
