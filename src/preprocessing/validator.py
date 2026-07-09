"""
validator.py

Validates that a loaded dataset conforms to the schema HireSafe AI
expects before it enters the cleaning / feature-engineering pipeline.
Fails fast with clear error messages rather than letting a malformed
dataset silently propagate downstream.
"""

import pandas as pd

from src.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataValidationError(Exception):
    """Raised when the dataset fails a required validation check."""


class DataValidator:
    """Runs a series of structural and content checks on the dataset."""

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe

    def validate(self) -> dict:
        """
        Run all validation checks.

        Raises:
            DataValidationError: if any critical check fails.

        Returns:
            dict: a validation report summarizing warnings (non-fatal
            issues) alongside confirmation that critical checks passed.
        """
        report = {"errors": [], "warnings": []}

        self._check_not_empty(report)
        self._check_required_columns(report)
        self._check_target_column(report)
        self._check_duplicate_ids(report)

        if report["errors"]:
            raise DataValidationError("; ".join(report["errors"]))

        logger.info("Validation passed with %d warning(s).", len(report["warnings"]))
        return report

    def _check_not_empty(self, report: dict) -> None:
        if self.df.empty:
            report["errors"].append("Dataset is empty")

    def _check_required_columns(self, report: dict) -> None:
        missing = [c for c in Config.REQUIRED_COLUMNS if c not in self.df.columns]
        if missing:
            report["errors"].append(f"Missing required columns: {missing}")

    def _check_target_column(self, report: dict) -> None:
        if Config.TARGET_COLUMN not in self.df.columns:
            return  # already captured by required-columns check

        valid_values = set(self.df[Config.TARGET_COLUMN].dropna().unique())
        if not valid_values.issubset({0, 1}):
            report["errors"].append(
                f"Target column '{Config.TARGET_COLUMN}' must be binary (0/1), "
                f"found values: {valid_values}"
            )

    def _check_duplicate_ids(self, report: dict) -> None:
        if Config.ID_COLUMN in self.df.columns:
            duplicates = self.df[Config.ID_COLUMN].duplicated().sum()
            if duplicates > 0:
                report["warnings"].append(f"{duplicates} duplicate '{Config.ID_COLUMN}' values found")
