"""
session.py

Centralizes Streamlit `st.session_state` initialization so every page
of the dashboard can rely on the same keys existing, instead of
scattering `if "x" not in st.session_state` checks throughout app.py.
"""

import streamlit as st


class SessionStateManager:
    """Initializes and provides typed access to Streamlit session state."""

    DEFAULTS = {
        "last_prediction": None,
        "last_job_posting": None,
        "last_top_factors": None,
        "last_pdf_path": None,
    }

    @classmethod
    def initialize(cls) -> None:
        """Populate any missing session_state keys with their defaults."""
        for key, default in cls.DEFAULTS.items():
            if key not in st.session_state:
                st.session_state[key] = default

    @staticmethod
    def set(key: str, value) -> None:
        st.session_state[key] = value

    @staticmethod
    def get(key: str):
        return st.session_state.get(key)
