"""
vectorizer.py

Thin, explicit wrapper around scikit-learn's TfidfVectorizer. Keeping
it as its own class (rather than calling sklearn directly all over the
codebase) makes it trivial to swap vectorization strategies later and
gives the prediction engine one obvious place to load/save it from.
"""

import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TextVectorizer:
    """Fits and applies TF-IDF vectorization over the merged job-posting text."""

    def __init__(self):
        self._vectorizer = TfidfVectorizer(
            max_features=Config.TFIDF_MAX_FEATURES,
            ngram_range=Config.TFIDF_NGRAM_RANGE,
            min_df=Config.TFIDF_MIN_DF,
            stop_words="english",
        )
        self._is_fitted = False

    def fit_transform(self, text_series) -> sp.csr_matrix:
        """Fit the vectorizer on training text and return the TF-IDF matrix."""
        matrix = self._vectorizer.fit_transform(text_series)
        self._is_fitted = True
        logger.info("TF-IDF fitted: vocabulary size = %d", len(self._vectorizer.vocabulary_))
        return matrix

    def transform(self, text_series) -> sp.csr_matrix:
        """Apply a previously-fitted vectorizer to new text (inference time)."""
        if not self._is_fitted:
            raise RuntimeError("TextVectorizer must be fitted before calling transform().")
        return self._vectorizer.transform(text_series)

    @property
    def feature_names(self) -> list:
        """Vocabulary terms, in the same order as the TF-IDF matrix columns."""
        return list(self._vectorizer.get_feature_names_out()) if self._is_fitted else []

    @property
    def sklearn_vectorizer(self) -> TfidfVectorizer:
        """Expose the underlying fitted sklearn object (e.g. for joblib saving)."""
        return self._vectorizer
