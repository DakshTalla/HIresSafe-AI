"""
helpers.py

Small, reusable Streamlit helpers: cached artifact loaders and display
formatting utilities shared across dashboard pages/tabs.
"""

import streamlit as st

from src.database.db_manager import DatabaseManager
from src.models.predictor import FraudPredictor, ModelNotFoundError


@st.cache_resource(show_spinner=False)
def load_predictor():
    """
    Load (and cache) the trained FraudPredictor for the lifetime of the
    Streamlit process, avoiding a disk read on every interaction.

    Returns:
        FraudPredictor | None: loaded predictor, or None if no trained
        model exists yet.
    """
    try:
        return FraudPredictor().load()
    except ModelNotFoundError:
        return None


@st.cache_resource(show_spinner=False)
def get_database() -> DatabaseManager:
    """Return a cached DatabaseManager instance (one SQLite connection pool)."""
    return DatabaseManager()


def risk_badge_color(risk_level: str) -> str:
    """Map a risk level to a hex color used for badges/metrics."""
    return {
        "High": "#D32F2F",
        "Medium": "#F9A825",
        "Low": "#2E7D32",
    }.get(risk_level, "#616161")


def format_percentage(value: float) -> str:
    """Format a 0-1 float probability as a percentage string."""
    return f"{value * 100:.1f}%"


def empty_job_posting_template() -> dict:
    """Return a blank job-posting dict matching the schema the model expects."""
    return {
        "title": "",
        "location": "",
        "company_profile": "",
        "description": "",
        "requirements": "",
        "benefits": "",
        "salary_range": None,
        "telecommuting": 0,
        "has_company_logo": 0,
        "has_questions": 0,
        "employment_type": "Full-time",
        "required_experience": "Not Applicable",
        "required_education": "Unknown",
        "industry": "Unknown",
        "function": "Unknown",
    }
