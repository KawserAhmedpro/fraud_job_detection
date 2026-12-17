"""Deterministic text, placeholder, and metadata cleaning shared across training and inference."""

from __future__ import annotations

import hashlib
import html
import re
from typing import Any, Mapping

import pandas as pd

from ml.config import (
    BINARY_COLUMNS,
    CATEGORICAL_COLUMNS,
    DATASET_PATH,
    OPTIONAL_TEXT_META_COLUMNS,
    TEXT_COLUMNS,
)

# EMSCAD anonymization token patterns
_EMSCAD_URL_RE = re.compile(r"#URL_[^#\s]*#", re.IGNORECASE)
_EMSCAD_EMAIL_RE = re.compile(r"#EMAIL_[^#\s]*#", re.IGNORECASE)
_EMSCAD_PHONE_RE = re.compile(r"#PHONE_[^#\s]*#", re.IGNORECASE)

# Real-world URL, email, and phone patterns (normalized identically to EMSCAD tokens)
_REAL_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_REAL_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_REAL_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]+")


def is_missing(value: Any) -> bool:
    """Return True if value is None, NaN, or whitespace-only string."""
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(value, str) and not value.strip():
        return True
    return False


def clean_text(value: Any) -> str:
    """Normalize HTML entities, tags, EMSCAD/real URLs/emails/phones, and whitespace.

    Preserves letter casing and punctuation so downstream feature extractors can
    still capture emphasis signals (uppercase ratio, exclamation marks, currency).
    """
    if is_missing(value):
        return ""
    text = html.unescape(str(value))
    text = _HTML_TAG_RE.sub(" ", text)
    text = _EMSCAD_URL_RE.sub(" tok_url ", text)
    text = _EMSCAD_EMAIL_RE.sub(" tok_email ", text)
    text = _EMSCAD_PHONE_RE.sub(" tok_phone ", text)
    text = _REAL_URL_RE.sub(" tok_url ", text)
    text = _REAL_EMAIL_RE.sub(" tok_email ", text)
    text = _REAL_PHONE_RE.sub(" tok_phone ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def normalize_for_grouping(value: Any) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for duplicate/group detection."""
    cleaned = clean_text(value).lower()
    cleaned = _NON_ALNUM_SPACE_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def clean_categorical(value: Any, missing_token: str = "missing") -> str:
    """Normalize categorical field values and represent missing values explicitly."""
    if is_missing(value):
        return missing_token
    text = html.unescape(str(value))
    return _WHITESPACE_RE.sub(" ", text).strip()


def clean_binary(value: Any, default: int = 0) -> int:
    """Convert binary flag values safely to integer 0 or 1."""
    if is_missing(value):
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return 1 if int(value) != 0 else 0
    s = str(value).strip().lower()
    if s in {"1", "true", "yes"}:
        return 1
    if s in {"0", "false", "no"}:
        return 0
    return default


def extract_country_code(location: Any) -> str:
    """Extract normalized country code prefix from EMSCAD-style location (e.g. 'US, NY, New York')."""
    if is_missing(location):
        return "missing"
    part = str(location).split(",")[0].strip().upper()
    return part if part else "missing"


def compute_content_group_id(title: Any, description: Any) -> str:
    """Compute a deterministic SHA-1 group identifier from normalized title + description."""
    norm_title = normalize_for_grouping(title)
    norm_desc = normalize_for_grouping(description)
    # Fall back to title if description is empty (e.g., whitespace-only edge case)
    payload = f"{norm_title}||{norm_desc}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def clean_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Clean a single job posting dictionary identically for batch training and live inference."""
    cleaned: dict[str, Any] = {}
    for col in TEXT_COLUMNS:
        raw_val = record.get(col, "")
        cleaned[col] = clean_text(raw_val)
        cleaned[f"{col}_missing"] = int(is_missing(raw_val))

    for col in OPTIONAL_TEXT_META_COLUMNS:
        raw_val = record.get(col, "")
        cleaned[col] = clean_categorical(raw_val, missing_token="")
        cleaned[f"{col}_missing"] = int(is_missing(raw_val))

    cleaned["country_code"] = extract_country_code(record.get("location", ""))

    for col in CATEGORICAL_COLUMNS:
        cleaned[col] = clean_categorical(record.get(col), missing_token="missing")

    for col in BINARY_COLUMNS:
        cleaned[col] = clean_binary(record.get(col), default=0)

    cleaned["combined_text"] = " ".join(
        part for part in (
            cleaned["title"],
            cleaned["company_profile"],
            cleaned["description"],
            cleaned["requirements"],
            cleaned["benefits"],
        ) if part
    ).strip()

    cleaned["content_group_id"] = compute_content_group_id(
        cleaned["title"], cleaned["description"]
    )
    return cleaned


def load_raw_dataset(path=DATASET_PATH) -> pd.DataFrame:
    """Load the original EMSCAD CSV read-only without altering the source file."""
    return pd.read_csv(path, keep_default_na=True, low_memory=False)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic cleaning to a DataFrame while preserving target column if present."""
    records = [clean_record(row) for row in df.to_dict(orient="records")]
    cleaned_df = pd.DataFrame(records, index=df.index)
    if "fraudulent" in df.columns:
        cleaned_df["fraudulent"] = df["fraudulent"].astype(int).values
    if "job_id" in df.columns:
        cleaned_df["job_id"] = df["job_id"].values
    return cleaned_df
