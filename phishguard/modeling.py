"""Hybrid URL classifier combining the 22 lexical features with character n-grams.

Fits TF-IDF character n-grams strictly on scheme-stripped training URL strings
(no external lookups or test leakage) and weights hard HTTPS-root phishing
examples so tree splits learn real hostname/domain patterns instead of relying
solely on scheme and path shortcuts.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.feature_extraction.text import TfidfVectorizer

from phishguard.features import FEATURE_NAMES


def _strip_scheme(url: str) -> str:
    """Normalize a URL string to scheme-stripped text for lexical n-grams."""
    cleaned = url.strip()
    if "://" in cleaned:
        return cleaned.split("://", 1)[1]
    return cleaned


class HybridURLClassifier(BaseEstimator, ClassifierMixin):
    """Wrap a tree classifier with URL character n-gram TF-IDF features."""

    def __init__(
        self,
        base_estimator: Any,
        max_tfidf_features: int = 600,
        min_df: int = 15,
        hard_phish_weight: float = 12.0,
    ) -> None:
        self.base_estimator = base_estimator
        self.max_tfidf_features = max_tfidf_features
        self.min_df = min_df
        self.hard_phish_weight = hard_phish_weight

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        urls: Iterable[str] | None = None,
    ) -> "HybridURLClassifier":
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        url_list = list(urls) if urls is not None else ["" for _ in range(len(y_arr))]

        effective_min_df = self.min_df if len(url_list) >= 500 else 1
        self.vectorizer_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=effective_min_df,
            max_features=self.max_tfidf_features,
            lowercase=True,
            sublinear_tf=True,
        )
        stripped_urls = [_strip_scheme(u) for u in url_list]
        try:
            X_tfidf = self.vectorizer_.fit_transform(stripped_urls)
        except ValueError:
            self.vectorizer_ = None
            X_tfidf = sparse.csr_matrix((len(y_arr), 0), dtype=np.float32)

        self.tfidf_dim_ = int(X_tfidf.shape[1])
        X_combined = sparse.hstack([sparse.csr_matrix(X_arr), X_tfidf], format="csr")

        sample_weight = np.ones(len(y_arr), dtype=np.float32)
        if X_arr.shape[1] == len(FEATURE_NAMES) and self.hard_phish_weight > 1.0:
            idx_https = FEATURE_NAMES.index("has_https")
            idx_path = FEATURE_NAMES.index("path_length")
            hard_phish_mask = (
                (y_arr == 1)
                & (X_arr[:, idx_https] == 1)
                & (X_arr[:, idx_path] == 0)
            )
            sample_weight[hard_phish_mask] = float(self.hard_phish_weight)

        self.estimator_ = clone(self.base_estimator)
        self.estimator_.fit(X_combined, y_arr, sample_weight=sample_weight)
        self.classes_ = getattr(self.estimator_, "classes_", np.array([0, 1]))
        return self

    def _build_matrix(
        self, X: np.ndarray, urls: Iterable[str] | None = None
    ) -> sparse.csr_matrix:
        X_arr = np.asarray(X, dtype=np.float32)
        if self.vectorizer_ is None or self.tfidf_dim_ == 0:
            return sparse.csr_matrix(X_arr)

        if urls is None:
            X_tfidf = sparse.csr_matrix((X_arr.shape[0], self.tfidf_dim_), dtype=np.float32)
        else:
            X_tfidf = self.vectorizer_.transform([_strip_scheme(u) for u in urls])
        return sparse.hstack([sparse.csr_matrix(X_arr), X_tfidf], format="csr")

    def predict_from_inputs(self, X: np.ndarray, urls: Iterable[str]) -> np.ndarray:
        return self.estimator_.predict(self._build_matrix(X, urls))

    def predict_proba_from_inputs(self, X: np.ndarray, urls: Iterable[str]) -> np.ndarray:
        return self.estimator_.predict_proba(self._build_matrix(X, urls))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.estimator_.predict(self._build_matrix(X, None))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.estimator_.predict_proba(self._build_matrix(X, None))

    @property
    def feature_importances_(self) -> np.ndarray:
        """Return importances aligned to the 22 canonical FEATURE_NAMES."""
        raw = getattr(self.estimator_, "feature_importances_", None)
        if raw is None:
            raise AttributeError("Underlying estimator has no feature_importances_")
        return np.asarray(raw[: len(FEATURE_NAMES)], dtype=np.float64)
