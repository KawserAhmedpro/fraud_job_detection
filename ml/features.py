"""Reusable Scikit-learn feature engineering pipelines for Quick Scan and Detailed Scan."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder

from ml.config import BINARY_COLUMNS, CATEGORICAL_COLUMNS

_UPPER_RE = re.compile(r"[A-Z]")
_DIGIT_RE = re.compile(r"\d")
_CURRENCY_RE = re.compile(r"[$£€¥]")
_URL_TOK_RE = re.compile(r"\btok_url\b")
_EMAIL_TOK_RE = re.compile(r"\btok_email\b")
_PHONE_TOK_RE = re.compile(r"\btok_phone\b")

DETAILED_MISSING_INDICATOR_COLS = [
    "company_profile_missing",
    "requirements_missing",
    "benefits_missing",
    "salary_range_missing",
    "location_missing",
    "department_missing",
]

DETAILED_CATEGORICAL_COLS = CATEGORICAL_COLUMNS + ["country_code"]


class TextStatsExtractor(BaseEstimator, TransformerMixin):
    """Extract non-negative structural and lexical statistics from cleaned text.

    Designed for sparse compatibility and MultinomialNB non-negativity when paired
    with MaxAbsScaler (outputs are strictly >= 0).
    """

    FEATURE_NAMES = [
        "char_len",
        "word_count",
        "avg_word_len",
        "uppercase_ratio",
        "digit_ratio",
        "exclamation_count",
        "currency_count",
        "url_token_count",
        "email_token_count",
        "phone_token_count",
    ]

    def fit(self, X: Iterable[str] | pd.Series | pd.DataFrame, y=None):
        return self

    def transform(self, X: Iterable[str] | pd.Series | pd.DataFrame) -> sparse.csr_matrix:
        if isinstance(X, pd.DataFrame):
            series = X.iloc[:, 0]
        elif isinstance(X, pd.Series):
            series = X
        else:
            series = pd.Series(list(X))

        rows = []
        for val in series.fillna("").astype(str):
            char_len = len(val)
            words = val.split()
            word_count = len(words)
            avg_word_len = (sum(map(len, words)) / word_count) if word_count else 0.0
            if char_len:
                upper_ratio = sum(map(str.isupper, val)) / char_len
                digit_ratio = sum(map(str.isdigit, val)) / char_len
            else:
                upper_ratio = 0.0
                digit_ratio = 0.0
            excl_count = float(val.count("!"))
            curr_count = float(val.count("$") + val.count("£") + val.count("€") + val.count("¥"))
            url_count = float(val.count("tok_url"))
            email_count = float(val.count("tok_email"))
            phone_count = float(val.count("tok_phone"))
            rows.append([
                float(char_len),
                float(word_count),
                float(avg_word_len),
                float(upper_ratio),
                float(digit_ratio),
                excl_count,
                curr_count,
                url_count,
                email_count,
                phone_count,
            ])

        arr = np.asarray(rows, dtype=np.float64)
        return sparse.csr_matrix(arr)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.FEATURE_NAMES, dtype=object)


class NonNegativePassThrough(BaseEstimator, TransformerMixin):
    """Cast binary/missingness indicator columns into a non-negative sparse CSR matrix."""

    def fit(self, X: pd.DataFrame, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        else:
            self.feature_names_in_ = None
        return self

    def transform(self, X: pd.DataFrame) -> sparse.csr_matrix:
        arr = np.asarray(X, dtype=np.float64)
        arr = np.clip(arr, a_min=0.0, a_max=None)
        return sparse.csr_matrix(arr)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if getattr(self, "feature_names_in_", None) is not None:
            return self.feature_names_in_
        return np.asarray([], dtype=object)


def build_quick_feature_transformer(
    max_features: int = 40000,
    min_df: int = 2,
    ngram_range: tuple[int, int] = (1, 2),
) -> ColumnTransformer:
    """Build sparse, non-negative feature pipeline for Quick Scan (raw circular text only).

    Avoids all structured metadata fields (such as has_company_logo or missingness
    indicators) so pasted job circulars never suffer training-serving skew.
    """
    text_stats_pipe = Pipeline([
        ("stats", TextStatsExtractor()),
        ("scale", MaxAbsScaler()),
    ])

    return ColumnTransformer(
        transformers=[
            (
                "text_tfidf",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    sublinear_tf=True,
                    min_df=min_df,
                    max_features=max_features,
                    strip_accents="unicode",
                    token_pattern=r"(?u)\b\w\w+\b",
                ),
                "combined_text",
            ),
            (
                "text_stats",
                text_stats_pipe,
                "combined_text",
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def build_detailed_feature_transformer(
    max_features: int = 40000,
    title_max_features: int = 6000,
    min_df: int = 2,
    ngram_range: tuple[int, int] = (1, 2),
) -> ColumnTransformer:
    """Build sparse, non-negative feature pipeline for Detailed Scan (text + metadata).

    Excludes job_id, target, and content_group_id. Preserves non-negativity across
    TF-IDF, scaled text statistics, missingness indicators, binary flags, and
    one-hot categorical features for MultinomialNB compatibility.
    """
    text_stats_pipe = Pipeline([
        ("stats", TextStatsExtractor()),
        ("scale", MaxAbsScaler()),
    ])

    return ColumnTransformer(
        transformers=[
            (
                "combined_tfidf",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    sublinear_tf=True,
                    min_df=min_df,
                    max_features=max_features,
                    strip_accents="unicode",
                    token_pattern=r"(?u)\b\w\w+\b",
                ),
                "combined_text",
            ),
            (
                "title_tfidf",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    sublinear_tf=True,
                    min_df=min_df,
                    max_features=title_max_features,
                    strip_accents="unicode",
                    token_pattern=r"(?u)\b\w\w+\b",
                ),
                "title",
            ),
            (
                "text_stats",
                text_stats_pipe,
                "combined_text",
            ),
            (
                "missing_flags",
                NonNegativePassThrough(),
                DETAILED_MISSING_INDICATOR_COLS,
            ),
            (
                "binary_flags",
                NonNegativePassThrough(),
                BINARY_COLUMNS,
            ),
            (
                "categorical_ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=5,
                    sparse_output=True,
                ),
                DETAILED_CATEGORICAL_COLS,
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def build_feature_transformer(mode: str = "detailed", **kwargs) -> ColumnTransformer:
    """Factory returning Quick Scan or Detailed Scan ColumnTransformer."""
    if mode == "quick":
        return build_quick_feature_transformer(**kwargs)
    if mode == "detailed":
        return build_detailed_feature_transformer(**kwargs)
    raise ValueError(f"Unsupported feature mode: {mode!r}. Expected 'quick' or 'detailed'.")
