"""Unit and integrity tests for preprocessing, placeholder normalization, and group splitting."""

import hashlib

import pandas as pd

from ml.config import DATASET_PATH, RANDOM_SEED, TARGET_COLUMN
from ml.preprocessing import (
    clean_binary,
    clean_categorical,
    clean_record,
    clean_text,
    compute_content_group_id,
    load_raw_dataset,
    preprocess_dataframe,
)
from ml.splitting import create_grouped_stratified_split


def test_original_dataset_unchanged_and_readable() -> None:
    """Verify original EMSCAD CSV exists, is intact, and matches Phase 0 SHA-256."""
    assert DATASET_PATH.exists()
    sha256 = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
    assert sha256 == "59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60"


def test_clean_text_normalizes_html_placeholders_and_real_contacts() -> None:
    """Verify HTML entities/tags, EMSCAD hashes, and real URLs/emails/phones normalize identically."""
    emscad_sample = "Apply at &amp; <p>visit #URL_abc123# or #EMAIL_999# or #PHONE_111#</p>   today!"
    live_sample = "Apply at &amp; visit https://example.com/jobs or hr@example.com or +1-555-234-5678 today!"

    cleaned_emscad = clean_text(emscad_sample)
    cleaned_live = clean_text(live_sample)

    assert cleaned_emscad == "Apply at & visit tok_url or tok_email or tok_phone today!"
    assert cleaned_live == "Apply at & visit tok_url or tok_email or tok_phone today!"


def test_clean_text_handles_missing_and_whitespace() -> None:
    """Verify None, NaN, and whitespace-only strings return empty strings safely."""
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text("   \n\t  ") == ""


def test_clean_categorical_and_binary_helpers() -> None:
    """Verify categorical missing representation and binary conversions."""
    assert clean_categorical(None) == "missing"
    assert clean_categorical("   ") == "missing"
    assert clean_categorical(" Full-time ") == "Full-time"

    assert clean_binary("1") == 1
    assert clean_binary("0") == 0
    assert clean_binary(None, default=0) == 0
    assert clean_binary(True) == 1


def test_clean_record_is_deterministic_and_excludes_target_leakage() -> None:
    """Verify single-record cleaning works for Quick Scan style minimal dicts."""
    rec = {
        "title": "Data Entry Clerk",
        "description": "Earn $500 daily! Email scammer@example.com",
    }
    cleaned = clean_record(rec)
    assert cleaned["title"] == "Data Entry Clerk"
    assert "tok_email" in cleaned["description"]
    assert cleaned["company_profile_missing"] == 1
    assert cleaned["employment_type"] == "missing"
    assert TARGET_COLUMN not in cleaned


def test_group_id_deterministic_across_punctuation_and_case() -> None:
    """Verify near-identical title+description share identical deterministic group IDs."""
    g1 = compute_content_group_id("Remote Data Entry!", "Work from home   today.")
    g2 = compute_content_group_id("remote data entry", "Work from home today")
    assert g1 == g2
    assert len(g1) == 16


def test_grouped_stratified_split_zero_leakage_and_ratio() -> None:
    """Verify ~80/20 grouped stratified split on EMSCAD has zero group overlap."""
    raw_df = load_raw_dataset()
    clean_df = preprocess_dataframe(raw_df)
    dev_df, test_df, manifest = create_grouped_stratified_split(clean_df, random_state=RANDOM_SEED)

    assert len(dev_df) + len(test_df) == len(clean_df)
    assert 0.18 <= manifest["test_ratio"] <= 0.22
    assert manifest["group_overlap_count"] == 0

    dev_groups = set(dev_df["content_group_id"])
    test_groups = set(test_df["content_group_id"])
    assert len(dev_groups.intersection(test_groups)) == 0

    # Ensure no job_id overlap
    assert len(set(dev_df["job_id"]).intersection(set(test_df["job_id"]))) == 0

    # Ensure stratification preserves ~4.84% fraud rate within reasonable grouped tolerance
    assert abs(manifest["dev_fraud_rate"] - manifest["test_fraud_rate"]) < 0.01
